// Method places and argument orders follow VIctory (GPL-3.0),
// crates/victory-gpu/src/resource.rs at 3126bff1; the rest is new.
//! Heaps and resources. A resource is bytes of title memory (the GPU address is the
//! CPU address): a committed resource takes its own block from the title's allocator, a
//! placed one lies in a heap or at an address the title owns. Each is registered with
//! the front ([`crate::registry::Registry`]) and declared to the work graph.
//!
//! Sizes: buffers take their width. **Textures take an estimate** (each mip's texels at
//! the format's size, rounded to 64 KiB), not the console's tiled layout: a title that
//! places textures by the sizes it is told is given room, not the console's exact
//! numbers. The console's layouts come with the detiling work in `vcs-res`.

use vcs_gpu_back::ResKind;
use vcs_graph::{Declared, ResourceId, State};
use vcs_mem::{Span, UseHint};
use vcs_res::object::{self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_FALSE, S_OK, Table, This, guid};

use crate::memory::{self, MemType, ObjectType};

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
pub struct AllocationInfo {
    pub size: u64,
    pub alignment: u64,
}

const BUFFER: u32 = 1;
/// The console's resource flag for buffers indirect execution reads.
const ALLOW_INDIRECT_BUFFER: u32 = 0x2_0000;
/// The resource state of indirect arguments.
const INDIRECT_ARGUMENT: u32 = 0x200;
/// Heap type: read-back (CPU-cached; everything else write-combined).
const READBACK: u32 = 3;

const PAGE: u64 = 64 << 10;

/// Bytes per 4x4 block (block-compressed formats) or per texel, and whether blocks.
fn texel_bytes(format: u32) -> (u64, bool) {
    match format {
        70..=72 | 79..=81 => (8, true),
        73..=78 | 82..=84 | 94..=99 => (16, true),
        1..=4 => (16, false),
        5..=8 => (12, false),
        9..=22 => (8, false),
        48..=60 | 85..=86 => (2, false),
        61..=65 => (1, false),
        _ => (4, false),
    }
}

/// The bytes a resource takes (module documentation), rounded to 64 KiB.
#[must_use]
pub fn size_of_resource(d: &ResourceDesc) -> u64 {
    if d.dimension == BUFFER {
        return d.width.max(1);
    }
    let (bytes, blocks) = texel_bytes(d.format);
    let mips = u32::from(d.mip_levels.max(1));
    let layers = u64::from(d.depth_or_array_size.max(1));
    let samples = u64::from(d.sample_count.max(1));
    let mut total = 0u64;
    for m in 0..mips {
        let w = (d.width >> m).max(1);
        let h = u64::from((d.height >> m).max(1));
        let texels = if blocks { w.div_ceil(4) * h.div_ceil(4) } else { w * h };
        total = total.saturating_add(texels * bytes * layers * samples);
    }
    total.next_multiple_of(PAGE)
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    address: u64,
    kind: MemType,
}

impl Drop for Heap {
    fn drop(&mut self) {
        memory::free_as(ObjectType::Resource, self.address, self.kind, 16, false, self.desc.size);
    }
}

fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: the title passes one of our heaps.
    unsafe { &*this.cast::<Heap>() }
}

const fn mem_type(heap_kind: u32) -> MemType {
    if heap_kind == READBACK { MemType::GraphicsCacheable } else { MemType::GraphicsWriteCombined }
}

/// Device method `CreateHeap(desc, iid, out)`.
pub extern "system" fn create_heap(_: This, desc: *const HeapDesc, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let kind = mem_type(desc.properties.kind);
    let Some(address) = memory::alloc_as(ObjectType::Resource, desc.size, kind, 16, false) else {
        return E_OUTOFMEMORY;
    };
    let h = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        address,
        kind,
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
    let size = size_of_resource(desc);
    let buffer = desc.dimension == BUFFER;
    let kind = if buffer { ResKind::Buffer } else { ResKind::Texture };
    let subresources = if buffer {
        1
    } else {
        u32::from(desc.mip_levels.max(1)) * if desc.dimension == 4 { 1 } else { u32::from(desc.depth_or_array_size.max(1)) }
    };
    let layer = crate::layer();
    let id = layer.registry.add_resource(Span::new(address, address + size), kind, subresources);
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
/// address the title owns.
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
/// the caller's room.
pub extern "system" fn allocation_info(out: *mut AllocationInfo, _: This, _visible: u32, count: u32, descs: *const ResourceDesc) -> *mut AllocationInfo {
    let mut size = 0u64;
    let mut alignment = PAGE;
    if !descs.is_null() {
        // SAFETY: the title passes `count` descriptions.
        for d in unsafe { std::slice::from_raw_parts(descs, count as usize) } {
            alignment = alignment.max(d.alignment);
            size = size.next_multiple_of(alignment) + size_of_resource(d).next_multiple_of(PAGE);
        }
    }
    if !out.is_null() {
        // SAFETY: the caller's room for the answer.
        unsafe { out.write(AllocationInfo { size, alignment }) };
    }
    out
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
