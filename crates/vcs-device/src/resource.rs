// Method places and argument orders follow VIctory (GPL-3.0),
// crates/victory-gpu/src/resource.rs at 3126bff1; the rest is new.
//! Heaps and resources. A resource is bytes of title memory (the GPU address is the
//! CPU address): a committed resource takes its own block from the title's allocator, a
//! placed one lies in a heap or at an address the title owns. Each is registered with
//! the front ([`crate::registry::Registry`]) and declared to the work graph.
//!
//! Sizes: buffers take their width. Textures take the console's tiled layout (the
//! texture layout library's, `vcs_formats::texture`: whole swizzle blocks, mip tails,
//! stencil planes), rounded to the alignment the console's placement rules give them
//! ([`placement`]). A title that carves a block of its own by these sizes expects them
//! exact: a 1080-line target, for one, takes 9 rows of 128-line blocks, not 1080 lines.
//! Formats the layout library does not know take an estimate (each mip's texels at the
//! format's size).

use std::sync::{Arc, PoisonError, RwLock};

use vcs_gpu_back::{ResKind, TitleResourceDesc, TitleResources};
use vcs_graph::{Declared, ResourceId, State};
use vcs_mem::{Span, UseHint};
use vcs_res::object::{self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_FALSE, S_OK, Table, This, guid};

use crate::memory::{self, MemType, ObjectType};
use crate::registry::DepthCompanions;

pub const RESOURCE_IIDS: [Iid; 6] = [
    guid(0x6964_42be, 0xa72e, 0x4059, [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad]),
    // ID3D12Resource1, ID3D12Resource2.
    guid(0x9d5e_227a, 0x4430, 0x4161, [0x88, 0xb3, 0x3e, 0xca, 0x6b, 0xb1, 0x6e, 0x19]),
    guid(0xbe36_ec3b, 0xea85, 0x4aeb, [0xa4, 0x5a, 0xe9, 0xd7, 0x64, 0x04, 0xa4, 0x95]),
    vcs_res::format::PAGEABLE_IIDS[0],
    vcs_res::format::PAGEABLE_IIDS[1],
    vcs_res::format::PAGEABLE_IIDS[2],
];

pub const HEAP_IIDS: [Iid; 5] = [
    guid(0x6b3b_2502, 0x6e51, 0x45b3, [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3]),
    // ID3D12Heap1.
    guid(0x572f_7389, 0x2168, 0x49e3, [0x96, 0x93, 0xd6, 0xdf, 0x58, 0x71, 0xbf, 0x6d]),
    vcs_res::format::PAGEABLE_IIDS[0],
    vcs_res::format::PAGEABLE_IIDS[1],
    vcs_res::format::PAGEABLE_IIDS[2],
];

/// `D3D12_RESOURCE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ResourceDesc {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub layout: u32,
    pub flags: u32,
}
const _: () = assert!(size_of::<ResourceDesc>() == 56);

/// `D3D12_HEAP_PROPERTIES`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HeapProperties {
    pub kind: u32,
    pub cpu_page: u32,
    pub pool: u32,
    pub creation_nodes: u32,
    pub visible_nodes: u32,
}

/// `D3D12_HEAP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HeapDesc {
    pub size: u64,
    pub properties: HeapProperties,
    pub alignment: u64,
    pub flags: u32,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationInfo {
    pub size: u64,
    pub alignment: u64,
}

/// `D3D12_RESOURCE_ALLOCATION_INFO1`: where one resource of several goes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationInfo1 {
    pub offset: u64,
    pub alignment: u64,
    pub size: u64,
}

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;
/// Resource flags that rule out the small placement of single-sampled textures.
const RENDER_TARGET: u32 = 0x1;
const DEPTH_STENCIL: u32 = 0x2;
/// The console's resource flag for buffers indirect execution reads.
const ALLOW_INDIRECT_BUFFER: u32 = 0x2_0000;
/// The resource state of indirect arguments.
const INDIRECT_ARGUMENT: u32 = 0x200;
/// Heap type: read-back (CPU-cached; everything else write-combined).
const READBACK: u32 = 3;

/// The default placement alignment, and the multiple buffer sizes are rounded to.
const PAGE: u64 = 64 << 10;
/// The placement a single-sampled texture of at most a page may ask for.
const SMALL: u64 = 4 << 10;
/// The default placement alignment of multi-sampled textures, and the largest a
/// multi-sampled texture may be to ask for a page instead.
const MSAA: u64 = 4 << 20;

/// Bytes per element and the element's width and height in texels (4x4 blocks for
/// block compression, 2x1 for the packed 4:2:2 formats), by DXGI format number;
/// `None` for formats with no element (1-bit, video). The console adds 116/117 (10-bit
/// float colour), 118-120 (16-bit depth with 8-bit stencil, two planes: 3 bytes a
/// texel together), 189 (signed 10-bit colour), 190 (two 4-bit channels) and 191 (24/8
/// colour).
fn element(format: u32) -> Option<(u64, u64, u64)> {
    Some(match format {
        1..=4 => (16, 1, 1),
        5..=8 => (12, 1, 1),
        9..=22 => (8, 1, 1),
        68 | 69 => (4, 2, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1, 1),
        118..=120 => (3, 1, 1),
        48..=59 | 85 | 86 | 115 => (2, 1, 1),
        60..=65 | 190 => (1, 1, 1),
        70..=72 | 79..=81 => (8, 4, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4, 4),
        _ => return None,
    })
}

/// The mip levels a texture has: 0 asks for the whole chain, down to 1x1x1.
fn mip_count(d: &ResourceDesc) -> u32 {
    if d.mip_levels != 0 {
        return u32::from(d.mip_levels);
    }
    let depth = if d.dimension == TEXTURE_3D { u64::from(d.depth_or_array_size) } else { 1 };
    let largest = d.width.max(u64::from(d.height)).max(depth).max(1);
    64 - largest.leading_zeros()
}

/// A texture's bytes and alignment in the console's tiled layout, by the swizzle mode
/// its layout field names (or the one the console picks for it); `None` for a
/// description the layout library does not lay out (unknown format, bad mode).
fn tiled(d: &ResourceDesc) -> Option<(u64, u64)> {
    use vcs_formats::texture::{Dimension, Texture, TextureDesc, layout_swizzle};
    let dimension = match d.dimension {
        2 => Dimension::Tex1d,
        3 => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let t = Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(d.width).ok()?,
        height: d.height,
        depth_or_array: u32::from(d.depth_or_array_size.max(1)),
        mips: u32::from(d.mip_levels),
        format: d.format,
        samples: d.sample_count.max(1),
        swizzle: layout_swizzle(dimension, d.layout, d.flags)?,
    })
    .ok()?;
    Some((t.size, t.alignment))
}

/// The bytes of a texture's texels when the layout library has no layout for it
/// ([`tiled`]): an estimate, before any rounding; `None` on overflow. Formats with no
/// element count 4 bytes a texel.
fn texture_bytes(d: &ResourceDesc) -> Option<u64> {
    let (bytes, bw, bh) = element(d.format).unwrap_or((4, 1, 1));
    let (depth, layers) = if d.dimension == TEXTURE_3D {
        (u64::from(d.depth_or_array_size.max(1)), 1)
    } else {
        (1, u64::from(d.depth_or_array_size.max(1)))
    };
    let mut total = 0u64;
    for m in 0..mip_count(d).min(64) {
        let w = (d.width >> m).max(1).div_ceil(bw);
        let h = (u64::from(d.height) >> m).max(1).div_ceil(bh);
        let z = (depth >> m).max(1);
        total = total.checked_add(w.checked_mul(h)?.checked_mul(z)?.checked_mul(bytes)?)?;
    }
    total.checked_mul(layers)?.checked_mul(u64::from(d.sample_count.max(1)))
}

/// Where a resource may be placed: its size and alignment as the console's allocation
/// info gives them, or `None` for a description it refuses.
///
/// - Buffers take their width rounded up to 64 KiB, at 64 KiB (or the larger
///   power of two they ask for).
/// - Textures are aligned at 64 KiB, 4 MiB when multi-sampled. A texture that asks
///   for less (the small placements: 4 KiB single-sampled, 64 KiB multi-sampled) gets
///   it when it is no larger than its default alignment and, single-sampled, is
///   neither a render target nor a depth buffer; otherwise it gets the default.
/// - A larger power of two asked for is kept; an alignment that is not a power of
///   two is refused.
/// - The tiled layout's own alignment (its swizzle block) is a floor: a texture in
///   64 KiB blocks never takes the small placement.
/// - The size, the tiled layout's ([`tiled`]), is rounded up to the alignment.
#[must_use]
pub fn placement(d: &ResourceDesc) -> Option<AllocationInfo> {
    if d.alignment != 0 && !d.alignment.is_power_of_two() {
        return None;
    }
    if d.dimension == BUFFER {
        let alignment = d.alignment.max(PAGE);
        let size = d.width.max(1).checked_next_multiple_of(PAGE)?.checked_next_multiple_of(alignment)?;
        return Some(AllocationInfo { size, alignment });
    }
    if !(2..=TEXTURE_3D).contains(&d.dimension) || d.width == 0 || d.height == 0 {
        return None;
    }
    let (bytes, block) = match tiled(d) {
        Some(t) => t,
        None => (texture_bytes(d)?, 1),
    };
    let multi = d.sample_count > 1;
    let (small, default) = if multi { (PAGE, MSAA) } else { (SMALL, PAGE) };
    let fits = bytes <= default && (multi || d.flags & (RENDER_TARGET | DEPTH_STENCIL) == 0);
    let alignment = match d.alignment {
        0 => default,
        a if a < default => {
            if fits {
                a.max(small)
            } else {
                default
            }
        }
        a => a,
    }
    .max(block);
    Some(AllocationInfo { size: bytes.max(1).checked_next_multiple_of(alignment)?, alignment })
}

/// The bytes a resource takes: a buffer its width, a texture its [`placement`] size
/// (64 KiB pages for descriptions [`placement`] refuses).
#[must_use]
pub fn size_of_resource(d: &ResourceDesc) -> u64 {
    if d.dimension == BUFFER {
        return d.width.max(1);
    }
    placement(d).map_or_else(|| texture_bytes(d).unwrap_or(0).max(1).next_multiple_of(PAGE), |p| p.size)
}

/// Resources one after another as the fields of a C structure, as the console's
/// allocation info lays them out: each at the next multiple of its alignment, the
/// whole aligned at the largest and its size rounded up to it. `each` learns where
/// each one goes. A description refused ([`placement`]) makes the whole size
/// `u64::MAX` (the console's failure) and is told `u64::MAX` for its offset and size.
fn place<'a>(descs: impl Iterator<Item = &'a ResourceDesc>, mut each: impl FnMut(usize, AllocationInfo1)) -> AllocationInfo {
    let (mut end, mut alignment, mut refused) = (0u64, 1, false);
    for (i, d) in descs.enumerate() {
        let Some(p) = placement(d) else {
            tracing::warn!(?d, "allocation info: a description refused");
            refused = true;
            each(i, AllocationInfo1 { offset: u64::MAX, alignment: 0, size: u64::MAX });
            continue;
        };
        let offset = end.next_multiple_of(p.alignment);
        each(i, AllocationInfo1 { offset, alignment: p.alignment, size: p.size });
        end = offset.saturating_add(p.size);
        alignment = alignment.max(p.alignment);
    }
    if refused {
        return AllocationInfo { size: u64::MAX, alignment: 0 };
    }
    AllocationInfo { size: end.next_multiple_of(alignment), alignment }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    address: u64,
    kind: MemType,
    /// The alignment (log2) its memory was taken at, or `None` when the memory is the
    /// title's own (a heap opened on an existing allocation).
    owned: Option<u32>,
}

impl Drop for Heap {
    fn drop(&mut self) {
        if let Some(align_log2) = self.owned {
            memory::free_as(ObjectType::Resource, self.address, self.kind, align_log2, false, self.desc.size);
        }
    }
}

fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: the title passes one of our heaps.
    unsafe { &*this.cast::<Heap>() }
}

const fn mem_type(heap_kind: u32) -> MemType {
    if heap_kind == READBACK { MemType::GraphicsCacheable } else { MemType::GraphicsWriteCombined }
}

/// The alignment (log2) of a heap's memory: the one its description asks for, 64 KiB
/// when it asks none (4 MiB is the other the console takes, for multi-sampled
/// resources); `None` when that is not a power of two.
fn heap_alignment(desc: &HeapDesc) -> Option<u32> {
    let alignment = desc.alignment.max(PAGE);
    alignment.is_power_of_two().then(|| alignment.trailing_zeros())
}

/// Device method `CreateHeap(desc, iid, out)`: memory of the heap type's memory type, asked
/// of the allocator at the alignment the description gives (the resources placed in it
/// are aligned from its start; the allocator's attributes hold at most 512 KiB, larger
/// blocks come in 2 MiB pages).
pub extern "system" fn create_heap(_: This, desc: *const HeapDesc, iid: *const Iid, out: *mut This) -> HRESULT {
    let _timed = crate::timing::Timed::new("device CreateHeap");
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(align_log2) = heap_alignment(&desc) else {
        return E_INVALIDARG;
    };
    if out.is_null() && object::is(iid, &HEAP_IIDS) {
        // Asked only whether creation would succeed: nothing is made.
        return S_FALSE;
    }
    let kind = mem_type(desc.properties.kind);
    let Some(address) = memory::alloc_as(ObjectType::Resource, desc.size, kind, align_log2, false) else {
        return E_OUTOFMEMORY;
    };
    let h = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        address,
        kind,
        owned: Some(align_log2),
    });
    object::hand_out(HEAP, h, iid, &HEAP_IIDS, out)
}

/// Device method `CreateHeap1(desc, protected session, iid, out)`: [`create_heap`] with a
/// protected session, which means nothing here (content protection is not emulated).
pub extern "system" fn create_heap1(this: This, desc: *const HeapDesc, _protected: This, iid: *const Iid, out: *mut This) -> HRESULT {
    create_heap(this, desc, iid, out)
}

/// The whole allocation `address` lies in, as the host's (and so the title's) memory
/// query gives it: its base and the bytes of all its regions; `None` for an address no
/// allocation holds.
fn allocation_around(address: u64) -> Option<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let query = |at: u64| {
        // SAFETY: an all-zero structure is valid; the query only reads the address map.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of any address is safe; it writes at most the structure.
        let n = unsafe { VirtualQuery(at as *const std::ffi::c_void, &raw mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        (n != 0 && info.State != MEM_FREE).then_some(info)
    };
    let first = query(address)?;
    let base = first.AllocationBase as u64;
    let mut end = base;
    while let Some(info) = query(end).filter(|i| i.AllocationBase as u64 == base) {
        end = info.BaseAddress as u64 + info.RegionSize as u64;
    }
    (end > base).then_some((base, end - base))
}

/// Device method `OpenExistingHeapFromAddress(address, iid, out)`: a heap over the whole
/// allocation the title made that `address` lies in, in system memory the CPU reaches
/// (custom properties: write-back pages, the system pool); placed resources lie in it as
/// in any heap. Its memory stays the title's.
pub extern "system" fn open_heap_at(_: This, address: *const u8, iid: *const Iid, out: *mut This) -> HRESULT {
    const CUSTOM: u32 = 4;
    const WRITE_BACK: u32 = 3;
    const SYSTEM_POOL: u32 = 1;
    let Some((base, size)) = (!address.is_null()).then(|| allocation_around(address as u64)).flatten() else {
        return E_INVALIDARG;
    };
    let properties = HeapProperties { kind: CUSTOM, cpu_page: WRITE_BACK, pool: SYSTEM_POOL, creation_nodes: 1, visible_nodes: 1 };
    let h = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc: HeapDesc { size, properties, alignment: PAGE, flags: 0 },
        address: base,
        kind: MemType::GraphicsCacheable,
        owned: None,
    });
    object::hand_out(HEAP, h, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}

extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}

extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}

/// `GetGpuAddressX`.
extern "system" fn heap_address(this: This) -> u64 {
    heap(this).address
}

static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40 GetDesc
    f[10] = heap_address as *const (); // 0x50 GetGpuAddressX
    Table(f)
};
const _: () = assert!(object::slots(&HEAP_FUNCTIONS) >= object::console_slots::HEAP);

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    properties: HeapProperties,
    address: u64,
    size: u64,
    id: ResourceId,
    /// Memory taken for it (committed resources).
    owned: Option<MemType>,
    /// Formats its views may take besides its own (`DXGI_FORMAT`s), as created.
    castable: Box<[u32]>,
}

impl Drop for Resource {
    fn drop(&mut self) {
        crate::layer().registry.remove_resource(self.id);
        if let Some(h) = host() {
            h.released(self.id);
        }
        if let Some(kind) = self.owned {
            memory::free_as(ObjectType::Resource, self.address, kind, 16, false, self.size);
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: the title passes one of our resources.
    unsafe { &*this.cast::<Resource>() }
}

/// A resource's number, or `None` for null.
#[must_use]
pub fn id(this: This) -> Option<ResourceId> {
    (!this.is_null()).then(|| resource(this).id)
}

/// A resource's address (0 for null).
#[must_use]
pub fn address(this: This) -> u64 {
    if this.is_null() { 0 } else { resource(this).address }
}

/// A resource's address and description (`None` for null): what its views describe.
#[must_use]
pub fn described(this: This) -> Option<(u64, ResourceDesc)> {
    (!this.is_null()).then(|| {
        let r = resource(this);
        (r.address, r.desc)
    })
}

/// A resource's format (`DXGI_FORMAT`).
#[must_use]
pub fn format(this: This) -> u32 {
    if this.is_null() { 0 } else { resource(this).desc.format }
}

/// What a present shows of a resource: its number, width and height.
#[must_use]
pub fn shown(this: This) -> Option<(ResourceId, u32, u32)> {
    let r = (!this.is_null()).then(|| resource(this))?;
    Some((r.id, u32::try_from(r.desc.width).unwrap_or(u32::MAX), r.desc.height))
}

/// The formats a resource's views may take besides its own, as it was created with
/// them (empty: none named).
#[must_use]
pub fn castable_formats<'a>(this: This) -> &'a [u32] {
    if this.is_null() { &[] } else { &resource(this).castable }
}

/// The host told of each resource the title creates and releases (`gpu-back`'s), when a
/// back end runs the title's work.
static HOST: RwLock<Option<Arc<dyn TitleResources>>> = RwLock::new(None);

/// Tells `host` of every resource the title creates from now on, before any work can
/// name it (`None`: no host, tests and runs with no back end).
pub fn set_host(host: Option<Arc<dyn TitleResources>>) {
    *HOST.write().unwrap_or_else(PoisonError::into_inner) = host;
}

fn host() -> Option<Arc<dyn TitleResources>> {
    HOST.read().unwrap_or_else(PoisonError::into_inner).clone()
}

impl From<&ResourceDesc> for TitleResourceDesc {
    fn from(d: &ResourceDesc) -> Self {
        Self {
            dimension: d.dimension,
            width: d.width,
            height: d.height,
            depth_or_array_size: d.depth_or_array_size,
            mip_levels: d.mip_levels,
            format: d.format,
            sample_count: d.sample_count,
            flags: d.flags,
            layout: d.layout,
            address: 0,
        }
    }
}

fn make(desc: &ResourceDesc, properties: HeapProperties, address: u64, owned: Option<MemType>, state: u32, iid: *const Iid, out: *mut This) -> HRESULT {
    make_castable(desc, properties, address, owned, state, Box::default(), iid, out)
}

#[allow(clippy::too_many_arguments)]
fn make_castable(
    desc: &ResourceDesc,
    properties: HeapProperties,
    address: u64,
    owned: Option<MemType>,
    state: u32,
    castable: Box<[u32]>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _timed = crate::timing::Timed::new("device Create*Resource");
    let size = size_of_resource(desc);
    let buffer = desc.dimension == BUFFER;
    let kind = if buffer { ResKind::Buffer } else { ResKind::Texture };
    let Some((subresources, plane_subresources)) = subresource_counts(desc) else {
        return E_INVALIDARG;
    };
    let layer = crate::layer();
    let id = layer.registry.add_resource_with_planes(
        Span::new(address, address + size),
        kind,
        subresources,
        plane_subresources,
    );
    layer.front.declare(Declared {
        resource: id,
        subresources,
        state: State::COMMON,
    });
    if buffer && (desc.flags & ALLOW_INDIRECT_BUFFER != 0 || state & INDIRECT_ARGUMENT != 0)
        && let (Ok(at), Ok(len)) = (usize::try_from(address), usize::try_from(size))
    {
        vcs_hle::seam::mem::hinted(at, len, UseHint::IndirectArgs);
    }
    if let Some(h) = host() {
        match h.created(id, &TitleResourceDesc { address, ..desc.into() }) {
            Err(e) => {
                tracing::warn!(%e, ?desc, id = id.0, "the host made no copy of a title resource: work naming it is not recorded");
            }
            Ok(()) => {
                // A depth buffer also written through unordered access: the host's
                // companions stand for its planes in those writes (#187).
                let planes = h.companion_planes(id);
                if planes.contains(&true) {
                    let layers = u32::from(desc.depth_or_array_size.max(1));
                    let companions = DepthCompanions { mips: plane_subresources / layers, layers, planes };
                    layer.registry.add_depth_companions(id, companions);
                }
            }
        }
    }
    tracing::debug!(?desc, address = format_args!("{address:#x}"), size, id = id.0, "resource");
    let r = Box::new(Resource {
        object: Object::new(&FUNCTIONS),
        desc: *desc,
        properties,
        address,
        size,
        id,
        owned,
        castable,
    });
    object::hand_out(RESOURCE, r, iid, &RESOURCE_IIDS, out)
}

/// Total D3D12 sub-resources and the count in each plane. A depth/stencil texture's planes
/// each contain the same mip/slice range, and D3D12 numbers the stencil plane after depth.
fn subresource_counts(desc: &ResourceDesc) -> Option<(u32, u32)> {
    let buffer = desc.dimension == BUFFER;
    let per_plane = if buffer {
        1
    } else {
        let layers = if desc.dimension == TEXTURE_3D {
            1
        } else {
            u32::from(desc.depth_or_array_size.max(1))
        };
        mip_count(desc).checked_mul(layers)?
    };
    let plane_count = if buffer { 1 } else { planes(desc.format).1 };
    Some((per_plane.checked_mul(plane_count)?, per_plane))
}

/// Device method `CreateCommittedResource(heap properties, heap flags, desc, state, clear,
/// iid, out)`.
pub extern "system" fn create_committed(
    _: This,
    properties: *const HeapProperties,
    _heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    committed(properties, desc, state, Box::default(), iid, out)
}

/// A committed resource: its own block of title memory, of the heap type's memory type.
fn committed(properties: *const HeapProperties, desc: *const ResourceDesc, state: u32, castable: Box<[u32]>, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description and properties (null is tolerated).
    let (Some(desc), props) = (unsafe { desc.as_ref() }, unsafe { properties.as_ref() }.copied().unwrap_or_default()) else {
        return E_INVALIDARG;
    };
    if out.is_null() && object::is(iid, &RESOURCE_IIDS) {
        // Asked only whether creation would succeed: nothing is made.
        return S_FALSE;
    }
    let kind = mem_type(props.kind);
    let Some(address) = memory::alloc_as(ObjectType::Resource, size_of_resource(desc), kind, 16, false) else {
        return E_OUTOFMEMORY;
    };
    make_castable(desc, props, address, Some(kind), state, castable, iid, out)
}

/// Device method `CreateCommittedResource3(heap properties, heap flags, desc1, initial
/// layout, clear, protected session, castable format count, castable formats, iid, out)`:
/// a committed resource created in a layout rather than a state (the work graph starts
/// every resource in the common state either way). The newer description is the older
/// one with a sampler-feedback mip region after its flags, not used here, so only the
/// older one's fields are read. The formats its views may be cast to are kept with it. A
/// protected session means nothing here: content protection is not emulated.
pub extern "system" fn create_committed3(
    _: This,
    properties: *const HeapProperties,
    _heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    _clear: *const u8,
    _protected: This,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let castable: Box<[u32]> = if castable.is_null() || castable_count == 0 {
        Box::default()
    } else {
        // SAFETY: the title passes `castable_count` formats.
        unsafe { std::slice::from_raw_parts(castable, castable_count as usize) }.into()
    };
    tracing::trace!(layout, castable = castable.len(), "committed resource in a layout");
    committed(properties, desc, 0, castable, iid, out)
}

/// Device method `CreateCommittedResource1(heap properties, heap flags, desc, state,
/// clear, protected session, iid, out)`: [`create_committed`] with a protected session,
/// which means nothing here (content protection is not emulated).
#[allow(clippy::too_many_arguments)]
pub extern "system" fn create_committed1(
    _: This,
    properties: *const HeapProperties,
    _heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const u8,
    _protected: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    committed(properties, desc, state, Box::default(), iid, out)
}

/// Device method `CreateCommittedResource2(heap properties, heap flags, desc1, state,
/// clear, protected session, iid, out)`: [`create_committed1`] for the newer description.
#[allow(clippy::too_many_arguments)]
pub extern "system" fn create_committed2(
    _: This,
    properties: *const HeapProperties,
    _heap_flags: u32,
    desc: *const ResourceDesc1,
    state: u32,
    _clear: *const u8,
    _protected: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let plain = unsafe { desc.as_ref() }.map(ResourceDesc1::plain);
    committed(properties, plain.as_ref().map_or(std::ptr::null(), std::ptr::from_ref), state, Box::default(), iid, out)
}

/// Device method `CreatePlacedResource(heap, offset, desc, state, clear, iid, out)`.
pub extern "system" fn create_placed(
    _: This,
    h: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if h.is_null() {
        return E_INVALIDARG;
    }
    let heap = heap(h);
    make(desc, heap.desc.properties, heap.address + offset, None, state, iid, out)
}

/// Device method `CreatePlacedResourceX(address, desc, state, clear, iid, out)`: at an
/// address the title owns. Also `CreatePlacedResourceX1`, which passes the newer
/// description (read here by its leading plain fields) and a layout where the state is
/// (no layout value has the indirect-argument state's bit).
pub extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    state: u32,
    _clear: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    make(desc, HeapProperties::default(), address, None, state, iid, out)
}

/// The formats a creation names its views may be cast to.
fn castable_list(count: u32, formats: *const u32) -> Box<[u32]> {
    if formats.is_null() || count == 0 {
        Box::default()
    } else {
        // SAFETY: the title passes `count` formats.
        unsafe { std::slice::from_raw_parts(formats, count as usize) }.into()
    }
}

/// A placed resource at `offset` in heap `h`, from the plain description `desc` (null
/// for none).
#[allow(clippy::too_many_arguments)]
fn placed(h: This, offset: u64, desc: Option<ResourceDesc>, state: u32, castable: Box<[u32]>, iid: *const Iid, out: *mut This) -> HRESULT {
    let Some(desc) = desc else {
        return E_INVALIDARG;
    };
    if h.is_null() {
        return E_INVALIDARG;
    }
    let heap = heap(h);
    make_castable(&desc, heap.desc.properties, heap.address + offset, None, state, castable, iid, out)
}

/// Device method `CreateReservedResource(desc, state, clear, iid, out)`: on the console a
/// range of graphics addresses with no memory behind it until the title maps tiles of
/// a heap into it (the queue's tile mappings).
///
/// **Shortcut, until tile mappings are answered**: the range is given its own memory, as
/// a committed resource of the default heap type is, so the resource reads and writes
/// as plain memory; tiles the title maps into it from a heap do not alias that heap.
/// Its memory is counted as a committed resource's would be.
pub extern "system" fn create_reserved(_: This, desc: *const ResourceDesc, state: u32, _clear: *const u8, iid: *const Iid, out: *mut This) -> HRESULT {
    reserved(desc, state, Box::default(), iid, out)
}

fn reserved(desc: *const ResourceDesc, state: u32, castable: Box<[u32]>, iid: *const Iid, out: *mut This) -> HRESULT {
    const DEFAULT: u32 = 1;
    static SAID: std::sync::Once = std::sync::Once::new();
    // SAFETY: the title passes a description (null is tolerated).
    if let Some(d) = unsafe { desc.as_ref() } {
        SAID.call_once(|| tracing::warn!(?d, "a reserved resource, given memory of its own: tile mappings into it are not followed (first of them)"));
    }
    let props = HeapProperties { kind: DEFAULT, ..HeapProperties::default() };
    committed(&raw const props, desc, state, castable, iid, out)
}

/// Device method `CreateReservedResource1(desc, state, clear, protected session, iid,
/// out)`: [`create_reserved`] with a protected session, which means nothing here.
pub extern "system" fn create_reserved1(_: This, desc: *const ResourceDesc, state: u32, _clear: *const u8, _protected: This, iid: *const Iid, out: *mut This) -> HRESULT {
    reserved(desc, state, Box::default(), iid, out)
}

/// Device method `CreateReservedResource2(desc, initial layout, clear, protected session,
/// castable format count, castable formats, iid, out)`: [`create_reserved`] in a layout
/// rather than a state, keeping the formats its views may be cast to.
#[allow(clippy::too_many_arguments)]
pub extern "system" fn create_reserved2(
    _: This,
    desc: *const ResourceDesc,
    _layout: u32,
    _clear: *const u8,
    _protected: This,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    reserved(desc, 0, castable_list(castable_count, castable), iid, out)
}

/// Device method `CreatePlacedResource1(heap, offset, desc1, state, clear, iid, out)`:
/// [`create_placed`] for the newer description.
#[allow(clippy::too_many_arguments)]
pub extern "system" fn create_placed1(_: This, h: This, offset: u64, desc: *const ResourceDesc1, state: u32, _clear: *const u8, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    placed(h, offset, unsafe { desc.as_ref() }.map(ResourceDesc1::plain), state, Box::default(), iid, out)
}

/// Device method `CreatePlacedResource2(heap, offset, desc1, initial layout, clear,
/// castable format count, castable formats, iid, out)`: [`create_placed1`] in a layout
/// rather than a state (the work graph starts every resource in the common state either
/// way), keeping the formats its views may be cast to.
#[allow(clippy::too_many_arguments)]
pub extern "system" fn create_placed2(
    _: This,
    h: This,
    offset: u64,
    desc: *const ResourceDesc1,
    _layout: u32,
    _clear: *const u8,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    placed(h, offset, unsafe { desc.as_ref() }.map(ResourceDesc1::plain), 0, castable_list(castable_count, castable), iid, out)
}

/// Device methods `CreateComponentPlacedResourceX(addresses, desc, state, clear, iid,
/// out)` and `CreateComponentPlacedResourceX1` (the console's description: the plain one
/// followed by colour-compression options, which change nothing here): a resource whose
/// parts the title places at addresses of its own. Every form of the addresses starts
/// with the samples' (or the whole resource's); the compression and hierarchical-depth
/// metadata the others place are not emulated, so the resource lies at that first
/// address.
pub extern "system" fn create_component_placed(_: This, addresses: *const u64, desc: *const ResourceDesc, state: u32, _clear: *const u8, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes its addresses and a description (null is tolerated).
    let (Some(&address), Some(desc)) = (unsafe { addresses.as_ref() }, unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    make(desc, HeapProperties::default(), address, None, state, iid, out)
}

/// Device method `CreateComponentPlacedResourceX2(addresses, desc1, initial layout,
/// clear, iid, out)`: [`create_component_placed`] for the newer description, in a layout.
pub extern "system" fn create_component_placed2(_: This, addresses: *const u64, desc: *const ResourceDesc1, _layout: u32, _clear: *const u8, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes its addresses and a description (null is tolerated).
    let (Some(&address), Some(desc)) = (unsafe { addresses.as_ref() }, unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    make(&desc.plain(), HeapProperties::default(), address, None, 0, iid, out)
}

/// Bytes of the view description a raw view starts with: the standard shader-resource
/// view's (format, dimension, component mapping, then its union of 24 bytes). The
/// unordered-access one is shorter; the GPU address follows at this offset in both.
pub const RAW_VIEW_LOCATION: usize = 40;

/// Device methods `CreatePlacedRawShaderResourceViewX(resource desc, view desc, handle)`
/// and `CreatePlacedRawUnorderedAccessViewX` (same arguments): a view of bytes at a GPU
/// address the title owns, described by a resource description instead of a resource
/// object. The console's view description is the standard one followed by that address
/// ([`RAW_VIEW_LOCATION`]) and by console fields (image format, memory type, and for
/// shader-resource views level-of-detail hints).
///
/// They write through `heap`'s encoder of the card's words
/// ([`crate::heap::create_raw_srv_x`]): the resource description passed here, at the
/// address in the view description.
pub extern "system" fn create_raw_srv(this: This, resource: *const ResourceDesc, desc: *const u8, handle: u64) {
    crate::heap::create_raw_srv_x(this, resource, desc.cast(), handle);
}

/// [`create_raw_srv`]'s unordered-access twin (its counter address follows the view's).
pub extern "system" fn create_raw_uav(this: This, resource: *const ResourceDesc, desc: *const u8, handle: u64) {
    crate::heap::create_raw_uav_x(this, resource, desc.cast(), handle);
}

/// Device method `GetResourceAllocationInfo(visible, count, descs)`, returned through
/// the caller's room (the first argument, before the device: the console's table is
/// of plain function pointers). The node mask means nothing on one GPU.
pub extern "system" fn allocation_info(out: *mut AllocationInfo, _: This, _visible: u32, count: u32, descs: *const ResourceDesc) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let answer = place(descs.iter(), |_, _| ());
    if !out.is_null() {
        // SAFETY: the caller's room for the answer.
        unsafe { out.write(answer) };
    }
    out
}

/// `D3D12_RESOURCE_DESC1`: the plain description's fields, then a sampler-feedback mip
/// region (width, height, depth) in the 4 bytes the plain one ends with as padding and
/// after: 64 bytes, read at that stride in an array.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ResourceDesc1 {
    pub dimension: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub layout: u32,
    pub flags: u32,
    pub mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 64);
const _: () = assert!(std::mem::offset_of!(ResourceDesc1, mip_region) == 52);

impl ResourceDesc1 {
    /// The plain description it starts with.
    #[must_use]
    pub const fn plain(&self) -> ResourceDesc {
        ResourceDesc {
            dimension: self.dimension,
            alignment: self.alignment,
            width: self.width,
            height: self.height,
            depth_or_array_size: self.depth_or_array_size,
            mip_levels: self.mip_levels,
            format: self.format,
            sample_count: self.sample_count,
            sample_quality: self.sample_quality,
            layout: self.layout,
            flags: self.flags,
        }
    }
}

/// [`allocation_info`] that also writes where each resource goes into `each` (null:
/// not wanted; else room for `descs.len()` entries).
fn allocation_info_each(out: *mut AllocationInfo, descs: &[ResourceDesc], each: *mut AllocationInfo1) -> *mut AllocationInfo {
    let answer = place(descs.iter(), |i, one| {
        if !each.is_null() {
            // SAFETY: the title passes room for one entry per description.
            unsafe { each.add(i).write(one) };
        }
    });
    if !out.is_null() {
        // SAFETY: the caller's room for the answer.
        unsafe { out.write(answer) };
    }
    out
}

/// Device method `GetResourceAllocationInfo1(visible, count, descs, each)`:
/// [`allocation_info`], also telling where each resource goes in the whole (its offset,
/// alignment and size).
pub extern "system" fn allocation_info1(out: *mut AllocationInfo, _: This, _visible: u32, count: u32, descs: *const ResourceDesc, each: *mut AllocationInfo1) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    allocation_info_each(out, descs, each)
}

/// Device method `GetResourceAllocationInfo2(visible, count, descs1, each)`:
/// [`allocation_info1`] for the newer descriptions (the mip region changes nothing here:
/// sampler-feedback maps are sized as their own format says).
pub extern "system" fn allocation_info2(out: *mut AllocationInfo, _: This, _visible: u32, count: u32, descs: *const ResourceDesc1, each: *mut AllocationInfo1) -> *mut AllocationInfo {
    let plain: Vec<ResourceDesc> = if descs.is_null() {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }.iter().map(ResourceDesc1::plain).collect()
    };
    allocation_info_each(out, &plain, each)
}

/// `D3D12_PLACED_SUBRESOURCE_FOOTPRINT`: where a subresource lies in a buffer, and its
/// format, size in texels and row pitch.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacedFootprint {
    pub offset: u64,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

/// The console's row-pitch and placement alignments of subresources in buffers (both
/// 256 bytes, where a PC asks 512 for placement).
const PITCH: u64 = 256;
const PLACEMENT: u64 = 256;
/// The most subresources a resource may have.
const MAX_SUBRESOURCES: u32 = 30_720;
const R32_TYPELESS: u32 = 39;
const R16_TYPELESS: u32 = 53;
const R8_TYPELESS: u32 = 60;

/// A texture format's planes as copies see them: the format each plane copies as. Depth
/// with stencil has two (the depth plane, then the stencil plane at a byte a texel);
/// every other format one, itself.
fn planes(format: u32) -> ([u32; 2], u32) {
    match format {
        19..=22 | 44..=47 => ([R32_TYPELESS, R8_TYPELESS], 2),
        118..=120 => ([R16_TYPELESS, R8_TYPELESS], 2),
        _ => ([format, 0], 1),
    }
}

/// One subresource's footprint (at offset 0), its row count and its unpadded row size;
/// `None` for an index past the resource's subresources or a format with no element.
fn subresource(d: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    if d.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(d.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(d.width.checked_next_multiple_of(PITCH)?).ok()?,
        };
        return (index == 0).then_some((footprint, 1, d.width));
    }
    if !(2..=TEXTURE_3D).contains(&d.dimension) || d.width == 0 || d.height == 0 {
        return None;
    }
    let mips = mip_count(d);
    let layers = if d.dimension == TEXTURE_3D { 1 } else { u32::from(d.depth_or_array_size.max(1)) };
    let ([depth_plane, stencil_plane], count) = planes(d.format);
    let mip = index % mips;
    let format = match index / mips / layers {
        0 => depth_plane,
        1 if count == 2 => stencil_plane,
        _ => return None,
    };
    let (bytes, bw, bh) = element(format)?;
    let width = (d.width >> mip).max(1).next_multiple_of(bw);
    let height = (u64::from(d.height) >> mip).max(1).next_multiple_of(bh);
    let depth = if d.dimension == TEXTURE_3D { (u32::from(d.depth_or_array_size) >> mip).max(1) } else { 1 };
    let row_size = width / bw * bytes;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.checked_next_multiple_of(PITCH)?).ok()?,
    };
    Some((footprint, u32::try_from(height / bh).ok()?, row_size))
}

/// The bytes a footprint placed in a buffer covers: from its offset to the end of its
/// last row (`None` for a format with no element or a size that overflows).
pub fn placed_bytes(f: &PlacedFootprint) -> Option<u64> {
    let (bytes, bw, bh) = element(f.format)?;
    let rows = u64::from(f.height).div_ceil(bh) * u64::from(f.depth.max(1));
    let row = u64::from(f.width).div_ceil(bw).checked_mul(bytes)?;
    u64::from(f.row_pitch).checked_mul(rows.checked_sub(1)?)?.checked_add(row)
}

/// Subresources `first..first + count` of a resource laid out one after another in a
/// buffer from `base`, as the console's copyable footprints give them: rows at a 256-byte
/// pitch, each subresource at the next multiple of 256 bytes past `base`, the total the
/// bytes from `base` to the end of the last one's last row. Each out array is null or
/// holds `count` entries. A description or range it refuses fills every output with all
/// ones (the console's failure).
#[allow(clippy::too_many_arguments)]
fn footprints(d: Option<&ResourceDesc>, first: u32, count: u32, base: u64, layouts: *mut PlacedFootprint, rows: *mut u32, row_sizes: *mut u64, total: *mut u64) {
    let all: Option<Vec<_>> = d.filter(|_| first.checked_add(count).is_some_and(|end| end <= MAX_SUBRESOURCES)).and_then(|d| {
        let mut end = 0u64;
        (first..first + count)
            .map(|s| {
                let (mut footprint, row_count, row_size) = subresource(d, s)?;
                let offset = end.next_multiple_of(PLACEMENT);
                footprint.offset = base.checked_add(offset)?;
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = offset.checked_add(u64::from(footprint.row_pitch).checked_mul(lines.saturating_sub(1))?)?.checked_add(row_size)?;
                Some((footprint, row_count, row_size, end))
            })
            .collect()
    });
    let none = PlacedFootprint { offset: u64::MAX, format: u32::MAX, width: u32::MAX, height: u32::MAX, depth: u32::MAX, row_pitch: u32::MAX };
    if all.is_none() {
        tracing::warn!(?d, first, count, "copyable footprints: a description refused");
    }
    for i in 0..count as usize {
        let (layout, row_count, row_size) = all.as_ref().map_or((none, u32::MAX, u64::MAX), |a| (a[i].0, a[i].1, a[i].2));
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !total.is_null() {
        let bytes = all.map_or(u64::MAX, |a| a.last().map_or(0, |l| l.3));
        // SAFETY: checked non-null.
        unsafe { total.write(bytes) };
    }
}

/// Device method `GetCopyableFootprints(desc, first, count, base, layouts, rows, row
/// sizes, total)` ([`footprints`]).
#[allow(clippy::too_many_arguments)]
pub extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    // SAFETY: the title passes a description (null is tolerated).
    footprints(unsafe { desc.as_ref() }, first, count, base, layouts, rows, row_sizes, total);
}

/// Device method `GetCopyableFootprints1`: [`copyable_footprints`] for the newer
/// description.
#[allow(clippy::too_many_arguments)]
pub extern "system" fn copyable_footprints1(
    _: This,
    desc: *const ResourceDesc1,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    // SAFETY: the title passes a description (null is tolerated).
    let plain = unsafe { desc.as_ref() }.map(ResourceDesc1::plain);
    footprints(plain.as_ref(), first, count, base, layouts, rows, row_sizes, total);
}

/// The device methods this module answers besides those the device's own list places:
/// (byte offset in the console's device table, method).
#[must_use]
pub fn device_methods() -> [(usize, *const ()); 17] {
    [
        (0xf0, create_reserved as *const ()),
        (0x130, copyable_footprints as *const ()),
        (0x160, create_at_address as *const ()),
        (0x168, create_component_placed as *const ()),
        (0x268, create_component_placed as *const ()),
        (0x2b8, open_heap_at as *const ()),
        (0x2e0, create_committed1 as *const ()),
        (0x2e8, create_heap1 as *const ()),
        (0x2f0, create_reserved1 as *const ()),
        (0x2f8, allocation_info1 as *const ()),
        (0x360, allocation_info2 as *const ()),
        (0x368, create_committed2 as *const ()),
        (0x370, create_placed1 as *const ()),
        (0x380, copyable_footprints1 as *const ()),
        (0x400, create_placed2 as *const ()),
        (0x408, create_reserved2 as *const ()),
        (0x430, create_component_placed2 as *const ()),
    ]
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(RESOURCE, iid, object::is(iid, &RESOURCE_IIDS).then_some(this), out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}

extern "system" fn map(this: This, _sub: u32, _read: *const u8, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; room for a pointer.
        unsafe { out.write(resource(this).address as *mut u8) };
    }
    S_OK
}

extern "system" fn unmap(_: This, _sub: u32, _written: *const u8) {}

extern "system" fn desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}

extern "system" fn gpu_address(this: This) -> u64 {
    resource(this).address
}

extern "system" fn heap_properties(this: This, props: *mut HeapProperties, flags: *mut u32) -> HRESULT {
    if !props.is_null() {
        // SAFETY: checked non-null.
        unsafe { props.write(resource(this).properties) };
    }
    if !flags.is_null() {
        // SAFETY: checked non-null.
        unsafe { flags.write(0) };
    }
    S_OK
}

static FUNCTIONS: Table<28> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 28>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40 Map
    f[9] = unmap as *const (); // 0x48 Unmap
    f[10] = desc as *const (); // 0x50 GetDesc
    f[11] = gpu_address as *const (); // 0x58 GetGPUVirtualAddress
    f[14] = heap_properties as *const (); // 0x70 GetHeapProperties
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::RESOURCE);

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    #[test]
    fn sizes_are_buffers_exact_and_textures_estimated() {
        assert_eq!(size_of_resource(&buffer(100)), 100);
        let tex = ResourceDesc {
            dimension: 3,
            width: 256,
            height: 256,
            mip_levels: 1,
            format: 28,
            ..buffer(0)
        };
        assert_eq!(size_of_resource(&tex), 256 * 256 * 4);
        let bc1 = ResourceDesc { format: 71, ..tex };
        assert_eq!(size_of_resource(&bc1), PAGE, "32 KiB of blocks, a page");
        let chain = ResourceDesc { mip_levels: 0, ..tex };
        assert_eq!(mip_count(&chain), 9, "0 mips: the whole chain");
        let volume = ResourceDesc { dimension: TEXTURE_3D, width: 64, height: 64, depth_or_array_size: 16, mip_levels: 2, ..tex };
        assert_eq!(texture_bytes(&volume), Some(64 * 64 * 16 * 4 + 32 * 32 * 8 * 4), "depth halves with each mip");
    }

    fn texture(width: u64, height: u32, samples: u32, alignment: u64, flags: u32) -> ResourceDesc {
        ResourceDesc { dimension: 3, alignment, width, height, mip_levels: 1, format: 28, sample_count: samples, flags, ..buffer(0) }
    }

    fn info(descs: &[ResourceDesc]) -> AllocationInfo {
        let mut out = AllocationInfo { size: 1, alignment: 1 };
        let back = allocation_info(&mut out, std::ptr::null(), 0, descs.len() as u32, descs.as_ptr());
        assert_eq!(back, &raw mut out, "the answer's room comes back");
        out
    }

    /// The console's placement rules: buffers in 64 KiB pages, textures at 64 KiB or
    /// 4 MiB multi-sampled, the small placements only for textures that fit them, a
    /// larger alignment asked for kept, and the size a multiple of the alignment.
    #[test]
    fn allocation_info_follows_the_consoles_alignment_rules() {
        let page = AllocationInfo { size: PAGE, alignment: PAGE };
        assert_eq!(info(&[buffer(100)]), page, "buffers: their width in 64 KiB pages");
        assert_eq!(info(&[buffer(PAGE + 1)]), AllocationInfo { size: 2 * PAGE, alignment: PAGE });
        assert_eq!(info(&[ResourceDesc { alignment: SMALL, ..buffer(100) }]), page, "buffers never take the small placement");
        assert_eq!(info(&[texture(16, 16, 1, 0, 0)]), page, "a small texture asking nothing: a page");
        assert_eq!(info(&[texture(16, 16, 1, SMALL, 0)]), AllocationInfo { size: SMALL, alignment: SMALL }, "small placement");
        assert_eq!(info(&[texture(64, 64, 1, SMALL, 0)]), AllocationInfo { size: 16 << 10, alignment: SMALL }, "16 KiB at 4 KiB");
        assert_eq!(info(&[texture(256, 256, 1, SMALL, 0)]), AllocationInfo { size: 256 << 10, alignment: PAGE }, "too large for it: the default");
        assert_eq!(info(&[texture(16, 16, 1, SMALL, RENDER_TARGET)]), page, "render targets never take it");
        assert_eq!(info(&[texture(16, 16, 1, SMALL, DEPTH_STENCIL)]), page, "nor depth buffers");
        let msaa = AllocationInfo { size: MSAA, alignment: MSAA };
        assert_eq!(info(&[texture(64, 64, 4, 0, RENDER_TARGET)]), msaa, "multi-sampled: 4 MiB");
        assert_eq!(info(&[texture(64, 64, 4, PAGE, RENDER_TARGET)]), page, "small multi-sampled placement: a page");
        assert_eq!(info(&[texture(1024, 1024, 4, PAGE, RENDER_TARGET)]), AllocationInfo { size: 16 << 20, alignment: MSAA }, "16 MiB: too large for it");
        assert_eq!(info(&[texture(16, 16, 1, MSAA, 0)]), AllocationInfo { size: MSAA, alignment: MSAA }, "a larger alignment is kept");
        assert_eq!(info(&[texture(16, 16, 1, 3 << 10, 0)]).size, u64::MAX, "not a power of two: refused");
        assert_eq!(info(&[texture(0, 16, 1, 0, 0)]).size, u64::MAX, "no texels: refused");
        assert_eq!(info(&[]), AllocationInfo { size: 0, alignment: 1 }, "none: nothing to align");
    }

    /// Textures take their tiled layout's size, as the console answers. A 1920x1080
    /// 4-byte render target lies in 64 KiB blocks of 128x128 texels, 15 by 9 of them:
    /// half a MiB more than its texels. A title that carves a block of its own by these
    /// sizes and checks what is left over stopped on its check when told the texels.
    /// Without a mode named, a plain texture takes 4 KiB blocks of 32x32 texels (34 rows
    /// of them); a texture in 64 KiB blocks never takes the small placement. No size
    /// depends on the console's pipes, so both Series consoles get these answers.
    #[test]
    fn textures_take_their_tiled_layout() {
        let target = ResourceDesc { layout: 0, ..texture(1920, 1080, 1, 0, RENDER_TARGET) };
        assert_eq!(info(&[target]), AllocationInfo { size: 15 * 9 * PAGE, alignment: PAGE }, "64 KiB blocks");
        let depth = ResourceDesc { format: 40, ..texture(1920, 1080, 1, 0, DEPTH_STENCIL) };
        assert_eq!(info(&[ResourceDesc { layout: 0, ..depth }]).size, 15 * 9 * PAGE, "depth: the same blocks");
        let plain = ResourceDesc { layout: 0, ..texture(1920, 1080, 1, 0, 0) };
        let blocks = 60 * 34 * SMALL;
        assert_eq!(info(&[plain]), AllocationInfo { size: blocks.next_multiple_of(PAGE), alignment: PAGE }, "4 KiB blocks");
        assert_eq!(size_of_resource(&target), 15 * 9 * PAGE, "a committed target gets its blocks too");
        let in_pages = ResourceDesc { layout: 0x100 | 9, ..texture(16, 16, 1, SMALL, 0) };
        assert_eq!(info(&[in_pages]), AllocationInfo { size: PAGE, alignment: PAGE }, "a 64 KiB mode keeps 64 KiB");
    }

    /// Several descriptions are laid out as the fields of a C structure: two small
    /// page-aligned resources and a small 4 MiB-aligned one take 12 MiB with the
    /// latter in the middle and 8 MiB otherwise, always at 4 MiB.
    #[test]
    fn several_resources_are_laid_out_as_a_structure() {
        let (a, big) = (buffer(100), texture(64, 64, 4, 0, RENDER_TARGET));
        let mb = |n: u64| AllocationInfo { size: n << 20, alignment: MSAA };
        assert_eq!(info(&[a, big, a]), mb(12));
        assert_eq!(info(&[big, a, a]), mb(8));
        assert_eq!(info(&[a, a, big]), mb(8));
        assert_eq!(info(&[a, texture(16, 16, 1, 3 << 10, 0)]).size, u64::MAX, "one refused: the whole refused");
    }

    fn desc1(d: ResourceDesc) -> ResourceDesc1 {
        ResourceDesc1 {
            dimension: d.dimension,
            alignment: d.alignment,
            width: d.width,
            height: d.height,
            depth_or_array_size: d.depth_or_array_size,
            mip_levels: d.mip_levels,
            format: d.format,
            sample_count: d.sample_count,
            sample_quality: d.sample_quality,
            layout: d.layout,
            flags: d.flags,
            mip_region: [4, 4, 1],
        }
    }

    /// The newer allocation infos give the same whole as the plain one and say where
    /// each resource goes; the newest reads its descriptions at their 64-byte stride.
    #[test]
    fn allocation_infos_with_each_resource_tell_where_each_goes() {
        let descs = [buffer(100), texture(64, 64, 4, 0, RENDER_TARGET), texture(16, 16, 1, SMALL, 0)];
        let whole = AllocationInfo { size: 12 << 20, alignment: MSAA };
        let want = [
            AllocationInfo1 { offset: 0, alignment: PAGE, size: PAGE },
            AllocationInfo1 { offset: MSAA, alignment: MSAA, size: MSAA },
            AllocationInfo1 { offset: 2 * MSAA, alignment: SMALL, size: SMALL },
        ];
        let blank = AllocationInfo1 { offset: 1, alignment: 1, size: 1 };
        let (mut out, mut each) = (AllocationInfo { size: 1, alignment: 1 }, [blank; 3]);
        allocation_info1(&mut out, std::ptr::null(), 0, 3, descs.as_ptr(), each.as_mut_ptr());
        assert_eq!((out, each), (whole, want));
        let descs1 = descs.map(desc1);
        (out, each) = (AllocationInfo { size: 1, alignment: 1 }, [blank; 3]);
        allocation_info2(&mut out, std::ptr::null(), 1, 3, descs1.as_ptr(), each.as_mut_ptr());
        assert_eq!((out, each), (whole, want), "same answer from the newer descriptions");
        (out, each) = (AllocationInfo { size: 1, alignment: 1 }, [blank; 3]);
        allocation_info2(&mut out, std::ptr::null(), 0, 3, descs1.as_ptr(), std::ptr::null_mut());
        assert_eq!(out, whole, "each resource's info is optional");
        let bad = [buffer(100), texture(16, 16, 1, 3 << 10, 0)].map(desc1);
        allocation_info2(&mut out, std::ptr::null(), 0, 2, bad.as_ptr(), each.as_mut_ptr());
        assert_eq!(out.size, u64::MAX);
        assert_eq!(each[0], want[0]);
        assert_eq!((each[1].offset, each[1].size), (u64::MAX, u64::MAX), "the refused one is told so");
    }

    struct Footprints {
        layouts: Vec<PlacedFootprint>,
        rows: Vec<u32>,
        row_sizes: Vec<u64>,
        total: u64,
    }

    fn footprints_of(d: &ResourceDesc, first: u32, count: u32, base: u64) -> Footprints {
        let blank = PlacedFootprint { offset: 7, format: 7, width: 7, height: 7, depth: 7, row_pitch: 7 };
        let n = count as usize;
        let mut f = Footprints { layouts: vec![blank; n], rows: vec![7; n], row_sizes: vec![7; n], total: 7 };
        copyable_footprints(std::ptr::null(), d, first, count, base, f.layouts.as_mut_ptr(), f.rows.as_mut_ptr(), f.row_sizes.as_mut_ptr(), &mut f.total);
        f
    }

    /// Copyable footprints at the console's alignments: rows at a 256-byte pitch,
    /// subresources at 256-byte multiples past the base, blocks whole, a total that
    /// stops at the last row's end.
    #[test]
    fn copyable_footprints_use_the_consoles_alignments() {
        let b = footprints_of(&buffer(1000), 0, 1, 16);
        assert_eq!(b.layouts[0], PlacedFootprint { offset: 16, format: 0, width: 1000, height: 1, depth: 1, row_pitch: 1024 });
        assert_eq!((b.rows[0], b.row_sizes[0], b.total), (1, 1000, 1000));
        // 100x10 RGBA8, 3 mips: rows of 400, 200, 100 bytes.
        let t = ResourceDesc { dimension: 3, width: 100, height: 10, mip_levels: 3, format: 28, ..buffer(0) };
        let f = footprints_of(&t, 0, 3, 0);
        let at = |offset, width, height, row_pitch| PlacedFootprint { offset, format: 28, width, height, depth: 1, row_pitch };
        assert_eq!(f.layouts, [at(0, 100, 10, 512), at(5120, 50, 5, 256), at(6400, 25, 2, 256)]);
        assert_eq!((f.rows, f.row_sizes), (vec![10, 5, 2], vec![400, 200, 100]));
        assert_eq!(f.total, 6400 + 256 + 100, "a pitch per row but the last");
        assert_eq!(f.layouts[1].offset % PLACEMENT, 0, "256-byte placement, not 512");
        // BC1 10x10: 3x3 blocks of 8 bytes, the footprint in whole blocks.
        let bc = footprints_of(&ResourceDesc { width: 10, format: 71, mip_levels: 1, ..t }, 0, 1, 0);
        assert_eq!((bc.layouts[0].width, bc.layouts[0].height, bc.layouts[0].row_pitch), (12, 12, 256));
        assert_eq!((bc.rows[0], bc.row_sizes[0], bc.total), (3, 24, 2 * 256 + 24));
        // A volume: each slice its rows, slices one after another.
        let v = footprints_of(&ResourceDesc { dimension: TEXTURE_3D, width: 64, height: 4, depth_or_array_size: 3, mip_levels: 1, format: 28, ..buffer(0) }, 0, 1, 0);
        assert_eq!((v.layouts[0].depth, v.rows[0], v.total), (3, 4, 256 * 11 + 256));
    }

    /// Depth with stencil copies as two planes, each with all mips and slices; an array
    /// slice or mip picks its subresource from the first asked for.
    #[test]
    fn copyable_footprints_split_depth_and_stencil_and_count_subresources() {
        let ds = ResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 2, mip_levels: 1, format: 45, ..buffer(0) };
        let f = footprints_of(&ds, 0, 4, 0);
        let formats: Vec<u32> = f.layouts.iter().map(|l| l.format).collect();
        assert_eq!(formats, [R32_TYPELESS, R32_TYPELESS, R8_TYPELESS, R8_TYPELESS]);
        assert_eq!(f.row_sizes, [256, 256, 64, 64]);
        let d16 = footprints_of(&ResourceDesc { format: 118, ..ds }, 2, 1, 0);
        assert_eq!((d16.layouts[0].format, d16.row_sizes[0]), (R8_TYPELESS, 64), "the console's 16-bit depth: its stencil plane");
        assert_eq!(footprints_of(&ResourceDesc { format: 118, ..ds }, 0, 1, 0).row_sizes[0], 128, "and its 16-bit depth plane");
        // Past the last subresource, or no description: everything all ones.
        let past = footprints_of(&ResourceDesc { format: 28, ..ds }, 1, 2, 0);
        assert_eq!((past.total, past.rows[0], past.layouts[1].offset), (u64::MAX, u32::MAX, u64::MAX));
        let mut total = 0;
        copyable_footprints(std::ptr::null(), std::ptr::null(), 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &mut total);
        assert_eq!(total, u64::MAX);
        // The newer description gives the same.
        let mut total1 = 0;
        copyable_footprints1(std::ptr::null(), &desc1(ds), 0, 4, 0, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &mut total1);
        assert_eq!(total1, f.total);
    }

    #[test]
    fn resource_subresource_counts_include_depth_stencil_planes() {
        let color = ResourceDesc {
            dimension: 3,
            width: 64,
            height: 64,
            depth_or_array_size: 2,
            mip_levels: 3,
            format: 28,
            ..buffer(0)
        };
        assert_eq!(subresource_counts(&color), Some((6, 6)));
        let depth_stencil = ResourceDesc { format: 45, ..color };
        assert_eq!(subresource_counts(&depth_stencil), Some((12, 6)));
        let full_mips = ResourceDesc { mip_levels: 0, ..depth_stencil };
        assert_eq!(subresource_counts(&full_mips), Some((28, 14)));
    }

    /// What the host was told.
    #[derive(Default)]
    struct Told(std::sync::Mutex<(Made, Vec<ResourceId>)>);

    type Made = Vec<(ResourceId, TitleResourceDesc)>;

    impl TitleResources for Told {
        fn created(&self, id: ResourceId, desc: &TitleResourceDesc) -> Result<(), vcs_gpu_back::HostError> {
            self.0.lock().unwrap().0.push((id, *desc));
            Ok(())
        }
        fn released(&self, id: ResourceId) {
            self.0.lock().unwrap().1.push(id);
        }
    }

    /// A render target the title makes is told to the host before the call returns (so
    /// before any work can name it), with the title's number and shape, and its release
    /// too.
    #[test]
    fn the_host_is_told_of_resources_before_work_names_them() {
        let told = Arc::new(Told::default());
        set_host(Some(told.clone()));
        let (null, clear): (This, *const u8) = (std::ptr::null(), std::ptr::null());
        let target = texture(1920, 1080, 1, 0, RENDER_TARGET);
        let mut r = null;
        assert_eq!(create_reserved(null, &target, 0, clear, &RESOURCE_IIDS[0], &mut r), S_OK);
        let id = resource(r).id;
        let seen = told.0.lock().unwrap().0.iter().find(|(i, _)| *i == id).map(|(_, d)| *d);
        let seen = seen.expect("told at creation");
        assert_eq!((seen.width, seen.height, seen.format, seen.flags), (1920, 1080, 28, RENDER_TARGET));
        assert!(seen.host_made());
        assert_eq!(release(r), 0);
        assert!(told.0.lock().unwrap().1.contains(&id), "and its release");
        set_host(None);
    }

    /// Reserved resources of every version are made with memory of their own (the
    /// module's shortcut), the newest with its castable formats; a capability test makes
    /// nothing and no description is refused.
    #[test]
    fn reserved_resources_are_given_memory_of_their_own() {
        let (null, clear): (This, *const u8) = (std::ptr::null(), std::ptr::null());
        let tex = texture(256, 256, 1, 0, 0);
        let mut r = null;
        assert_eq!(create_reserved(null, &tex, 0, clear, &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!((resource(r).size, resource(r).owned), (256 << 10, Some(MemType::GraphicsWriteCombined)));
        assert_ne!(gpu_address(r), 0);
        assert_eq!(release(r), 0);
        assert_eq!(create_reserved1(null, &tex, 0, clear, null, &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!(release(r), 0);
        let castable = [28u32, 29];
        assert_eq!(create_reserved2(null, &tex, 0, clear, null, 2, castable.as_ptr(), &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!(castable_formats(r), &castable);
        assert_eq!(release(r), 0);
        assert_eq!(create_reserved(null, &tex, 0, clear, &RESOURCE_IIDS[0], std::ptr::null_mut()), S_FALSE);
        assert_eq!(create_reserved(null, std::ptr::null(), 0, clear, &RESOURCE_IIDS[0], &mut r), E_INVALIDARG);
    }

    /// The module's device methods each have a slot of their own, in the console's
    /// table.
    #[test]
    fn device_methods_have_slots_of_their_own() {
        let offsets: Vec<usize> = device_methods().iter().map(|m| m.0).collect();
        assert!(offsets.windows(2).all(|w| w[0] < w[1]), "sorted, none twice: {offsets:x?}");
        assert!(offsets.iter().all(|&o| o % 8 == 0 && o / 8 < object::console_slots::DEVICE));
    }

    /// Heaps take the alignment their description asks (64 KiB when none, 4 MiB for
    /// multi-sampled resources), refuse one that is not a power of two, answer a
    /// capability test without making anything, and the newer creation is the same.
    #[test]
    fn heaps_take_the_alignment_they_ask_for() {
        let hd = |alignment| HeapDesc { size: 1 << 20, properties: HeapProperties::default(), alignment, flags: 0 };
        assert_eq!(heap_alignment(&hd(0)), Some(16));
        assert_eq!(heap_alignment(&hd(PAGE)), Some(16));
        assert_eq!(heap_alignment(&hd(MSAA)), Some(22));
        assert_eq!(heap_alignment(&hd(3 << 16)), None);
        let null: This = std::ptr::null();
        let mut h = null;
        assert_eq!(create_heap(null, &hd(3 << 16), &HEAP_IIDS[0], &mut h), E_INVALIDARG);
        assert_eq!(create_heap(null, &hd(0), &HEAP_IIDS[0], std::ptr::null_mut()), S_FALSE);
        assert_eq!(create_heap1(null, &hd(MSAA), null, &HEAP_IIDS[1], &mut h), S_OK);
        assert_eq!(heap(h).owned, Some(22), "given back at the alignment it was taken at");
        let mut back = hd(0);
        heap_desc(h, &mut back);
        assert_eq!((back.size, back.alignment), (1 << 20, MSAA));
        assert_eq!(heap_release(h), 0);
    }

    /// A heap opened on an allocation the title made covers all of it from its base,
    /// whatever address inside it is given, in CPU-reachable system memory, and leaves
    /// the memory to the title; an address no allocation holds is refused.
    #[test]
    fn heaps_opened_on_an_allocation_cover_it_and_leave_it_to_the_title() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let len = 3 * PAGE as usize;
        // SAFETY: a fresh reservation of our own, committed, freed at the end.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        let null: This = std::ptr::null();
        let mut h = null;
        // SAFETY: inside the allocation.
        let inside = unsafe { at.cast::<u8>().add(PAGE as usize + 8) };
        assert_eq!(open_heap_at(null, inside, &HEAP_IIDS[0], &mut h), S_OK);
        assert_eq!((heap_address(h), heap(h).desc.size, heap(h).owned), (at as u64, len as u64, None));
        assert_eq!((heap(h).desc.properties.kind, heap(h).desc.properties.cpu_page), (4, 3));
        let mut r = null;
        let d = buffer(100);
        assert_eq!(create_placed(null, h, PAGE, &d, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!(gpu_address(r), at as u64 + PAGE);
        assert_eq!(release(r), 0);
        assert_eq!(heap_release(h), 0);
        // SAFETY: the allocation is still the test's: writing to it shows it was not freed.
        unsafe { inside.write(7) };
        assert_eq!(open_heap_at(null, std::ptr::null(), &HEAP_IIDS[0], &mut h), E_INVALIDARG);
        // SAFETY: our reservation, released once.
        assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
    }

    /// The newer placed creations lie in their heap at their offset, from the newer
    /// description, the newest with its castable formats; component-placed resources lie
    /// at their first address; the plain address-placed one at its address.
    #[test]
    fn placed_resources_of_every_version_lie_where_they_are_placed() {
        let (null, clear): (This, *const u8) = (std::ptr::null(), std::ptr::null());
        let hd = HeapDesc { size: 4 << 20, properties: HeapProperties::default(), alignment: 0, flags: 0 };
        let mut h = null;
        assert_eq!(create_heap(null, &hd, &HEAP_IIDS[0], &mut h), S_OK);
        let d1 = desc1(texture(64, 64, 1, 0, 0));
        let mut r = null;
        assert_eq!(create_placed1(null, h, PAGE, &d1, 0, clear, &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!((gpu_address(r), resource(r).desc.width), (heap_address(h) + PAGE, 64));
        assert_eq!(release(r), 0);
        let castable = [28u32];
        assert_eq!(create_placed2(null, h, 2 * PAGE, &d1, 0, clear, 1, castable.as_ptr(), &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!((gpu_address(r), castable_formats(r)), (heap_address(h) + 2 * PAGE, &castable[..]));
        assert_eq!(release(r), 0);
        assert_eq!(create_placed1(null, null, 0, &d1, 0, clear, &RESOURCE_IIDS[0], &mut r), E_INVALIDARG, "no heap");
        assert_eq!(create_placed2(null, h, 0, std::ptr::null(), 0, clear, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut r), E_INVALIDARG);
        // Depth samples, then hierarchical depth: the resource lies at the samples.
        let at = heap_address(h);
        let parts = [at + MSAA / 2, at + MSAA - PAGE];
        let tex = texture(64, 64, 1, 0, DEPTH_STENCIL);
        assert_eq!(create_component_placed(null, parts.as_ptr(), &tex, 0, clear, &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!(gpu_address(r), parts[0]);
        assert_eq!(release(r), 0);
        assert_eq!(create_component_placed2(null, parts.as_ptr(), &desc1(tex), 0, clear, &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!(gpu_address(r), parts[0]);
        assert_eq!(release(r), 0);
        assert_eq!(create_component_placed(null, std::ptr::null(), &tex, 0, clear, &RESOURCE_IIDS[0], &mut r), E_INVALIDARG);
        assert_eq!(create_at_address(null, at + 3 * PAGE, &tex, 0, clear, &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!(gpu_address(r), at + 3 * PAGE);
        assert_eq!(release(r), 0);
        assert_eq!(heap_release(h), 0);
    }

    /// The committed creations with a protected session take the description of their
    /// version (the newer at its own layout) and make a resource of the heap type's
    /// memory; a capability test makes nothing; no description is refused.
    #[test]
    fn committed_resources_with_a_session_are_made_from_their_descriptions() {
        let props = HeapProperties { kind: READBACK, ..HeapProperties::default() };
        let tex = texture(64, 64, 1, 0, 0);
        let (null, clear): (This, *const u8) = (std::ptr::null(), std::ptr::null());
        let mut r = null;
        assert_eq!(create_committed1(null, &props, 0, &tex, 0, clear, null, &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!((resource(r).desc.width, resource(r).size, resource(r).owned), (64, PAGE, Some(MemType::GraphicsCacheable)));
        assert_eq!(release(r), 0);
        let d1 = ResourceDesc1 { mip_region: [8, 8, 1], ..desc1(texture(256, 128, 1, 0, 0)) };
        assert_eq!(create_committed2(null, &props, 0, &d1, 0, clear, null, &RESOURCE_IIDS[1], &mut r), S_OK);
        assert_eq!((resource(r).desc.width, resource(r).desc.height, resource(r).size), (256, 128, 128 << 10));
        assert_eq!(heap_properties(r, &mut HeapProperties::default(), std::ptr::null_mut()), S_OK);
        assert_eq!(release(r), 0);
        assert_eq!(create_committed2(null, &props, 0, &d1, 0, clear, null, &RESOURCE_IIDS[0], std::ptr::null_mut()), S_FALSE);
        assert_eq!(create_committed2(null, &props, 0, std::ptr::null(), 0, clear, null, &RESOURCE_IIDS[0], &mut r), E_INVALIDARG);
    }

    /// The newer committed creation reads the newer description (the older one, then a
    /// mip region), keeps the castable formats, and answers a capability test (no out
    /// pointer) without making anything.
    #[test]
    fn committed_resources_in_a_layout_keep_their_castable_formats() {
        #[repr(C)]
        struct Desc1 {
            fields: [u8; 52],
            mip_region: [u32; 3],
        }
        let d = buffer(3000);
        let mut desc1 = Desc1 { fields: [0; 52], mip_region: [7, 7, 7] };
        // SAFETY: the older description's first 52 bytes are its fields.
        desc1.fields.copy_from_slice(unsafe { &std::slice::from_raw_parts((&raw const d).cast::<u8>(), 56)[..52] });
        let props = HeapProperties { kind: 1, ..HeapProperties::default() };
        let castable = [28u32, 29];
        let (p, dp) = (&raw const props, (&raw const desc1).cast::<ResourceDesc>());
        let mut r = std::ptr::null();
        let hr = create_committed3(std::ptr::null(), p, 0, dp, 0, std::ptr::null(), std::ptr::null(), 2, castable.as_ptr(), &RESOURCE_IIDS[0], &mut r);
        assert_eq!(hr, S_OK);
        assert_ne!(gpu_address(r), 0);
        assert_eq!(resource(r).desc.width, 3000);
        assert_eq!(resource(r).size, 3000);
        assert_eq!(castable_formats(r), &castable);
        assert_eq!(release(r), 0);
        let hr = create_committed3(std::ptr::null(), p, 0, dp, 0, std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), &RESOURCE_IIDS[0], std::ptr::null_mut());
        assert_eq!(hr, S_FALSE);
        let hr = create_committed3(std::ptr::null(), p, 0, std::ptr::null(), 0, std::ptr::null(), std::ptr::null(), 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut r);
        assert_eq!(hr, E_INVALIDARG);
    }

    /// Raw views write the card's words for the resource description at the address the
    /// console's description puts after the standard one.
    #[test]
    fn raw_views_are_the_cards_words_at_the_descriptions_address() {
        #[repr(C)]
        struct RawSrv {
            format: u32,
            dimension: u32,
            mapping: u32,
            union: [u64; 3],
            location: u64,
            image_format: u32,
            memory_type: u32,
            warn_lod: f32,
            perf: i32,
        }
        assert_eq!(std::mem::offset_of!(RawSrv, location), RAW_VIEW_LOCATION);
        assert_eq!(size_of::<RawSrv>(), 64);
        let d = ResourceDesc { dimension: 3, width: 64, height: 64, mip_levels: 1, format: 28, ..buffer(0) };
        let v = RawSrv { format: 28, dimension: 4, mapping: 0x1688, union: [1 << 32, 0, 0], location: 0x1_0000, image_format: 0, memory_type: 0, warn_lod: 0.0, perf: 0 };
        let mut slot = [0xABu8; 64];
        create_raw_srv(std::ptr::null(), &d, (&raw const v).cast(), slot.as_mut_ptr() as u64);
        let words: [u32; 8] = std::array::from_fn(|k| u32::from_le_bytes(slot[4 * k..4 * k + 4].try_into().unwrap()));
        let Ok(vcs_desc::View::Image(i)) = vcs_desc::decode_view(words) else { panic!("not an image: {words:x?}") };
        assert_eq!((i.address, i.width, i.height), (0x1_0000, 64, 64), "at the description's address");
        assert_eq!(slot[32..], [0xAB; 32], "nothing past the slot");
        // The unordered-access description: format, dimension, a 32-byte union, then the
        // address at the same offset.
        let u = crate::heap::UavDescX { uav: crate::heap::UavDesc { format: 28, dimension: 4, u: [0; 8] }, location: 0x2_0000, ..Default::default() };
        assert_eq!(std::mem::offset_of!(crate::heap::UavDescX, location), RAW_VIEW_LOCATION);
        slot = [0xAB; 64];
        create_raw_uav(std::ptr::null(), &d, (&raw const u).cast(), slot.as_mut_ptr() as u64);
        let words: [u32; 8] = std::array::from_fn(|k| u32::from_le_bytes(slot[4 * k..4 * k + 4].try_into().unwrap()));
        let Ok(vcs_desc::View::Image(i)) = vcs_desc::decode_view(words) else { panic!("not an image") };
        assert_eq!(i.address, 0x2_0000);
    }

    #[test]
    fn placed_resources_lie_in_their_heap_and_map_to_their_address() {
        let hd = HeapDesc {
            size: 1 << 20,
            properties: HeapProperties::default(),
            alignment: 0,
            flags: 0,
        };
        let mut h = std::ptr::null();
        assert_eq!(create_heap(std::ptr::null(), &hd, &HEAP_IIDS[0], &mut h), S_OK);
        let mut r = std::ptr::null();
        let d = buffer(4096);
        assert_eq!(create_placed(std::ptr::null(), h, 0x1000, &d, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut r), S_OK);
        assert_eq!(gpu_address(r), heap_address(h) + 0x1000);
        let mut p = std::ptr::null_mut();
        assert_eq!(map(r, 0, std::ptr::null(), &mut p), S_OK);
        assert_eq!(p as u64, gpu_address(r));
        use vcs_gpu_front::Objects;
        let found = crate::layer().registry.resource_at(gpu_address(r) + 10).map(|x| x.0);
        assert_eq!(found, id(r));
        assert_eq!(release(r), 0);
        assert_eq!(crate::layer().registry.resource_at(heap_address(h) + 0x1010).map(|x| x.0), None);
    }
}
