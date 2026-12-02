// The heap object, its placement form and its method places follow VIctory (GPL-3.0),
// crates/victory-gpu/src/descriptor.rs at 3126bff1; the rest is new.
//! Descriptor heaps and the device's descriptor methods.
//!
//! Descriptors are the card's own words, in heap memory the title writes with plain
//! stores as well as with our calls; a CPU handle is the address of a slot and a GPU
//! handle the same address (one address space). Heaps live in the 32-bit window (root
//! descriptor tables carry 32 bits of address). Shader-visible heaps are write-combined,
//! render-target and depth heaps CPU-cached. Every heap is told to `mem` as descriptors,
//! so its range starts Interpreted.
//!
//! What the calls write:
//! - constant buffer views: the console's buffer descriptor (address with the native
//!   stride, size in 16-byte units with the native format word);
//! - render-target and depth views: our own record (the resource and format), kept by
//!   the registry by the slot's address, read when a list binds or clears them;
//! - shader-resource and unordered-access views (and their placed and raw forms): the
//!   card's image or buffer words (`vcs-desc`'s encoder), the same kind the title copies
//!   and writes itself, which `vcs-desc` reads back at submission; a view that cannot be
//!   described is written null and the first of each reason is logged;
//! - samplers (D3D12's and the console's description): the card's sampler words.
//!
//! The console's texture layout library hands out image words too
//! (`GetTextureViewDescriptor`): [`install_xg_views`] gives the HLE the same encoder.

use std::sync::{Arc, Mutex, PoisonError, RwLock};

use vcs_desc::encode::{self, ALL, BufferRange, DEFAULT_MAPPING, EncodeError, ResDim, Resource, SamplerDesc, SamplerDescX, Shape, ViewDesc};
use vcs_desc::formats::dxgi;
use vcs_gpu_front::stream::TargetView;
use vcs_graph::Subresource;
use vcs_mem::UseHint;
use vcs_res::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, E_OUTOFMEMORY, HRESULT, Iid, Object, Table, This, guid};

use crate::memory::{self, MemType};
use crate::resource;

pub const HEAP_IIDS: [Iid; 4] = [
    guid(0x8efb_471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]),
    vcs_res::format::PAGEABLE_IIDS[0],
    vcs_res::format::PAGEABLE_IIDS[1],
    vcs_res::format::PAGEABLE_IIDS[2],
];

/// Bytes of a render-target view slot (7 owords).
pub const RTV_BYTES: u32 = 112;

/// Slot bytes per heap type: views (an image view, 2 owords), samplers, render targets,
/// depth, and the console's unbounded samplers.
#[must_use]
pub fn increment(kind: u32) -> Option<u32> {
    [32, 16, RTV_BYTES, 128, 16].get(kind as usize).copied()
}

const SHADER_VISIBLE: u32 = 1;

/// `D3D12_DESCRIPTOR_HEAP_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// What newer titles pass after the description: memory of their own for the slots (an
/// address and its size), or a null address to have the heap allocate.
#[repr(C)]
#[derive(Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
struct DescriptorHeap {
    object: Object,
    desc: HeapDesc,
    start: u64,
    /// Memory we took for it (`None`: the title's own).
    owned: Option<(u64, u64, MemType)>,
}

/// Told of each shader-visible view and sampler heap the title makes and releases:
/// `vcs-desc` places their slots on the host's view and sampler heaps.
pub trait ViewHeaps: Send + Sync {
    /// A shader-visible view heap of `slots` slots at `base`.
    fn made(&self, base: u64, slots: u32);
    /// The heap at `base` was released.
    fn gone(&self, base: u64);
    /// A shader-visible sampler heap (bounded or unbounded) of `slots` slots at `base`.
    fn samplers_made(&self, _base: u64, _slots: u32) {}
    /// The sampler heap at `base` was released.
    fn samplers_gone(&self, _base: u64) {}
}

static VIEW_HEAPS: RwLock<Option<Arc<dyn ViewHeaps>>> = RwLock::new(None);

/// Tells `to` of every shader-visible view heap the title makes from now on (`None`: no
/// one).
pub fn set_view_heaps(to: Option<Arc<dyn ViewHeaps>>) {
    *VIEW_HEAPS.write().unwrap_or_else(PoisonError::into_inner) = to;
}

fn view_heaps() -> Option<Arc<dyn ViewHeaps>> {
    VIEW_HEAPS.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// A shader-visible view heap (the kind shaders read views from).
const fn visible_views(desc: &HeapDesc) -> bool {
    desc.kind == 0 && desc.flags & SHADER_VISIBLE != 0
}

/// A shader-visible sampler heap: the bounded kind (1) or the console's unbounded one (4),
/// whose slots are the same 16-byte sampler words.
const fn visible_samplers(desc: &HeapDesc) -> bool {
    (desc.kind == 1 || desc.kind == 4) && desc.flags & SHADER_VISIBLE != 0
}

impl Drop for DescriptorHeap {
    fn drop(&mut self) {
        if let Some(v) = view_heaps() {
            if visible_views(&self.desc) {
                v.gone(self.start);
            } else if visible_samplers(&self.desc) {
                v.samplers_gone(self.start);
            }
        }
        if let Some((at, size, kind)) = self.owned {
            memory::free(at, kind, 16, true, size);
        }
    }
}

fn heap<'a>(this: This) -> &'a DescriptorHeap {
    // SAFETY: the title passes one of our heaps.
    unsafe { &*this.cast::<DescriptorHeap>() }
}

/// Device method `CreateDescriptorHeap(desc, iid, out)`.
pub extern "system" fn create_heap(_: This, desc_ptr: *const HeapDesc, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1))) else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title passing the plain description has its own
    // data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut (as VIctory): a placement is told apart by its size matching the count.
    let placed = placement.address != 0 && placement.size == size;
    let (start, owned) = if placed {
        (placement.address, None)
    } else {
        let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, 0 | 1 | 4);
        let kind = if visible { MemType::GraphicsWriteCombined } else { MemType::GraphicsCacheable };
        let Some(at) = memory::alloc(size, kind, 16, true) else {
            return E_OUTOFMEMORY;
        };
        (at, Some((at, size, kind)))
    };
    tracing::debug!(?desc, placed, start = format_args!("{start:#x}"), "descriptor heap");
    if let (Ok(at), Ok(len)) = (usize::try_from(start), usize::try_from(size)) {
        vcs_hle::seam::mem::hinted(at, len, UseHint::Descriptors);
    }
    if let Some(v) = view_heaps() {
        if visible_views(&desc) {
            v.made(start, desc.count);
        } else if visible_samplers(&desc) {
            v.samplers_made(start, desc.count);
        }
    }
    let h = Box::new(DescriptorHeap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        owned,
    });
    object::hand_out(DESCRIPTOR_HEAP, h, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(DESCRIPTOR_HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<DescriptorHeap>(this)
}

extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}

extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40 GetDesc
    f[9] = start as *const (); // 0x48 CPU start
    f[10] = start as *const (); // 0x50 GPU start
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::DESCRIPTOR_HEAP);

/// Device method `GetDescriptorHandleIncrementSize(type)`.
pub extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// The console's buffer descriptor: the stride and format words of a constant buffer.
const CBV_STRIDE: u64 = 0x0010_0000_0000_0000;
const CBV_FORMAT: u64 = 0x0002_403C_0000_0000;

/// The two qwords of a constant-buffer view at `address` of `size` bytes.
#[must_use]
pub fn cbv_words(address: u64, size: u32) -> [u64; 2] {
    [address.wrapping_add(CBV_STRIDE), ((u64::from(size) + 15) >> 4) + CBV_FORMAT]
}

/// `D3D12_CONSTANT_BUFFER_VIEW_DESC`.
#[repr(C)]
pub struct CbvDesc {
    address: u64,
    size: u32,
}

/// Device method `CreateConstantBufferView(desc, handle)`, as the console's inline form
/// writes it (a null description: the device's null buffer, 16 bytes).
pub extern "system" fn create_cbv(_: This, desc: *const CbvDesc, handle: u64) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let words = match unsafe { desc.as_ref() } {
        Some(d) => cbv_words(d.address, d.size),
        None => cbv_words(crate::device::null_constant_buffer(), 16),
    };
    // SAFETY: a slot of a descriptor heap (16 bytes and more).
    unsafe { (handle as *mut [u64; 2]).write_unaligned(words) };
}

/// Logs the first view written null for each reason.
fn said_null(what: &str, why: &str) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let key = format!("{what}: {why}");
    let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
    if !said.contains(&key) {
        tracing::warn!("{key}; written as a null view (first of them)");
        said.push(key);
    }
}

/// The resource a view describes, as `vcs-desc` names it: `d` at `address`.
fn resource_at(address: u64, d: &resource::ResourceDesc) -> Option<Resource> {
    use vcs_formats::texture::{self as tex, Dimension};
    let dim = ResDim::from_d3d12(d.dimension)?;
    let fdim = match dim {
        ResDim::Buffer => None,
        ResDim::Tex1d => Some(Dimension::Tex1d),
        ResDim::Tex2d => Some(Dimension::Tex2d),
        ResDim::Tex3d => Some(Dimension::Tex3d),
    };
    // The swizzle mode by the rule the texture layout library uses too.
    let swizzle = fdim.and_then(|f| tex::layout_swizzle(f, d.layout, d.flags));
    let stencil_offset = match (fdim, swizzle) {
        (Some(dimension), Some(swizzle)) if tex::format(d.format).is_some_and(|f| f.stencil) => tex::Texture::new(&tex::TextureDesc {
            dimension,
            width: u32::try_from(d.width).ok()?,
            height: d.height,
            depth_or_array: u32::from(d.depth_or_array_size),
            mips: u32::from(d.mip_levels),
            format: d.format,
            samples: d.sample_count,
            swizzle,
        })
        .ok()
        .and_then(|t| t.planes.get(1).map(|p| p.offset)),
        _ => None,
    };
    Some(Resource {
        address,
        dim,
        width: d.width,
        height: d.height,
        depth_or_array: u32::from(d.depth_or_array_size),
        mips: u32::from(d.mip_levels),
        format: d.format,
        samples: d.sample_count.max(1),
        tiling: swizzle.map_or(0, |s| s.0 as u8),
        stencil_offset,
    })
}

/// Our resource `this`, at `location` when the console's placed form names one.
fn resource_of(this: This, location: u64) -> Option<Resource> {
    let (address, d) = resource::described(this)?;
    resource_at(if location != 0 { location } else { address }, &d)
}

/// Writes the view slot at `handle`: the words of `view` of `resource` (the card's
/// format `image_format` instead of the view's when the console names one), or a null
/// view for a null resource or a view that cannot be described.
fn write_view(what: &str, handle: u64, resource: Option<Resource>, view: impl FnOnce(&Resource) -> Result<ViewDesc, &'static str>, image_format: u32) {
    if handle == 0 {
        return;
    }
    let made: Result<[u32; 8], String> = match resource {
        None => Ok([0; 8]),
        Some(r) => view(&r)
            .map_err(str::to_owned)
            .and_then(|v| encode::view_words(&r, &v).map_err(|e: EncodeError| e.to_string()))
            .map(|w| with_image_format(w, image_format)),
    };
    let words = made.unwrap_or_else(|why| {
        if !why.is_empty() {
            said_null(what, &why);
        }
        [0; 8]
    });
    // SAFETY: a slot of a view heap (32 bytes).
    unsafe { (handle as *mut [u32; 8]).write_unaligned(words) };
}

/// `words` with the card's image format `format` (0: as they are).
fn with_image_format(words: [u32; 8], format: u32) -> [u32; 8] {
    match vcs_desc::decode_view(words) {
        Ok(vcs_desc::View::Image(mut i)) if format != 0 && format < 512 => {
            i.format = format as u16;
            i.encode()
        }
        _ => words,
    }
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC`: format, dimension, component mapping, then the
/// union (8-byte aligned) as dwords.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SrvDesc {
    pub format: u32,
    pub dimension: u32,
    pub mapping: u32,
    pub pad: u32,
    pub u: [u32; 6],
}
const _: () = assert!(size_of::<SrvDesc>() == 40);

/// The console's placed form of [`SrvDesc`]: where the resource lies, and the card's
/// format.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SrvDescX {
    pub srv: SrvDesc,
    pub location: u64,
    pub image_format: u32,
    pub memory_type: u32,
    pub warn_lod: f32,
    pub perf_mod: i32,
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC`: format, dimension, then the union as dwords.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct UavDesc {
    pub format: u32,
    pub dimension: u32,
    pub u: [u32; 8],
}
const _: () = assert!(size_of::<UavDesc>() == 40);

/// The console's placed form of [`UavDesc`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct UavDescX {
    pub uav: UavDesc,
    pub location: u64,
    pub counter_location: u64,
    pub memory_type: u32,
}

const fn qword(lo: u32, hi: u32) -> u64 {
    lo as u64 | (hi as u64) << 32
}

/// The view a shader-resource description asks for.
fn srv_view(r: &Resource, d: Option<&SrvDesc>) -> Result<ViewDesc, &'static str> {
    let Some(d) = d else {
        return Ok(ViewDesc::whole(r));
    };
    let u = d.u;
    let clamp = |k: usize| f32::from_bits(u[k]);
    let v = ViewDesc {
        format: d.format,
        shape: Shape::Tex2d,
        first_mip: u[0],
        mips: u[1],
        first_layer: 0,
        layers: ALL,
        plane: 0,
        min_lod: 0.0,
        mapping: if d.mapping == 0 { DEFAULT_MAPPING } else { d.mapping },
    };
    Ok(match d.dimension {
        1 => ViewDesc {
            shape: Shape::Buffer(BufferRange { first: qword(u[0], u[1]), count: u[2], stride: u[3], flags: u[4] }),
            first_mip: 0,
            mips: ALL,
            ..v
        },
        2 => ViewDesc { shape: Shape::Tex1d, min_lod: clamp(2), ..v },
        3 => ViewDesc { shape: Shape::Tex1dArray, first_layer: u[2], layers: u[3], min_lod: clamp(4), ..v },
        4 => ViewDesc { shape: Shape::Tex2d, plane: u[2], min_lod: clamp(3), ..v },
        5 => ViewDesc { shape: Shape::Tex2dArray, first_layer: u[2], layers: u[3], plane: u[4], min_lod: clamp(5), ..v },
        6 => ViewDesc { shape: Shape::Tex2dMs, first_mip: 0, mips: ALL, ..v },
        7 => ViewDesc { shape: Shape::Tex2dMsArray, first_mip: 0, mips: ALL, first_layer: u[0], layers: u[1], ..v },
        8 => ViewDesc { shape: Shape::Tex3d, min_lod: clamp(2), ..v },
        9 => ViewDesc { shape: Shape::Cube, min_lod: clamp(2), ..v },
        10 => ViewDesc {
            shape: Shape::CubeArray,
            first_layer: u[2],
            layers: if u[3] == ALL { ALL } else { u[3].saturating_mul(6) },
            min_lod: clamp(4),
            ..v
        },
        _ => return Err("a view dimension the card has no descriptor for here (acceleration structures)"),
    })
}

/// The view an unordered-access description asks for.
fn uav_view(r: &Resource, d: Option<&UavDesc>) -> Result<ViewDesc, &'static str> {
    let Some(d) = d else {
        return Ok(ViewDesc { mips: 1, ..ViewDesc::whole(r) });
    };
    let u = d.u;
    let v = ViewDesc {
        format: d.format,
        shape: Shape::Tex2d,
        first_mip: u[0],
        mips: 1,
        first_layer: 0,
        layers: ALL,
        plane: 0,
        min_lod: 0.0,
        mapping: DEFAULT_MAPPING,
    };
    Ok(match d.dimension {
        1 => ViewDesc {
            shape: Shape::Buffer(BufferRange { first: qword(u[0], u[1]), count: u[2], stride: u[3], flags: u[6] }),
            first_mip: 0,
            mips: ALL,
            ..v
        },
        2 => ViewDesc { shape: Shape::Tex1d, ..v },
        3 => ViewDesc { shape: Shape::Tex1dArray, first_layer: u[1], layers: u[2], ..v },
        4 => ViewDesc { shape: Shape::Tex2d, plane: u[1], ..v },
        5 => ViewDesc { shape: Shape::Tex2dArray, first_layer: u[1], layers: u[2], plane: u[3], ..v },
        // shortcut: a 3D view covers every depth slice (the card's image words name the
        // whole volume); a W range is not narrowed.
        8 => ViewDesc { shape: Shape::Tex3d, ..v },
        _ => return Err("an unordered-access dimension the card has no descriptor for"),
    })
}

fn counters_not_carried(counter: bool) {
    if counter {
        said_null("unordered access view", "its append/consume counter is not carried (the view itself is written)");
    }
}

/// Device method `CreateShaderResourceView(resource, desc, handle)`.
pub extern "system" fn create_srv(_: This, resource: This, desc: *const SrvDesc, handle: u64) {
    // SAFETY: the title passes a description or null.
    let d = unsafe { desc.as_ref() };
    write_view("shader resource view", handle, resource_of(resource, 0), |r| srv_view(r, d), 0);
}

/// Device method `CreatePlacedShaderResourceViewX(resource, desc, handle)`: at the
/// description's location when it names one, in the card's format when it names one.
pub extern "system" fn create_srv_x(_: This, resource: This, desc: *const SrvDescX, handle: u64) {
    // SAFETY: the title passes a description or null.
    let d = unsafe { desc.as_ref() };
    let location = d.map_or(0, |d| d.location);
    write_view("placed shader resource view", handle, resource_of(resource, location), |r| srv_view(r, d.map(|d| &d.srv)), d.map_or(0, |d| d.image_format));
}

/// Device method `CreatePlacedRawShaderResourceViewX(resource desc, desc, handle)`: no
/// resource object, the description's location.
pub extern "system" fn create_raw_srv_x(_: This, resource: *const resource::ResourceDesc, desc: *const SrvDescX, handle: u64) {
    // SAFETY: the title passes both descriptions.
    let (Some(rd), Some(d)) = (unsafe { resource.as_ref() }, unsafe { desc.as_ref() }) else {
        return write_view("raw shader resource view", handle, None, |_| Err(""), 0);
    };
    write_view("raw shader resource view", handle, resource_at(d.location, rd), |r| srv_view(r, Some(&d.srv)), d.image_format);
}

/// Device method `CreateUnorderedAccessView(resource, counter, desc, handle)`.
pub extern "system" fn create_uav(_: This, resource: This, counter: This, desc: *const UavDesc, handle: u64) {
    counters_not_carried(!counter.is_null());
    // SAFETY: the title passes a description or null.
    let d = unsafe { desc.as_ref() };
    write_view("unordered access view", handle, resource_of(resource, 0), |r| uav_view(r, d), 0);
}

/// Device method `CreatePlacedUnorderedAccessViewX(resource, desc, handle)`.
pub extern "system" fn create_uav_x(_: This, resource: This, desc: *const UavDescX, handle: u64) {
    // SAFETY: the title passes a description or null.
    let d = unsafe { desc.as_ref() };
    counters_not_carried(d.is_some_and(|d| d.counter_location != 0));
    let location = d.map_or(0, |d| d.location);
    write_view("placed unordered access view", handle, resource_of(resource, location), |r| uav_view(r, d.map(|d| &d.uav)), 0);
}

/// Device method `CreatePlacedRawUnorderedAccessViewX(resource desc, desc, handle)`.
pub extern "system" fn create_raw_uav_x(_: This, resource: *const resource::ResourceDesc, desc: *const UavDescX, handle: u64) {
    // SAFETY: the title passes both descriptions.
    let (Some(rd), Some(d)) = (unsafe { resource.as_ref() }, unsafe { desc.as_ref() }) else {
        return write_view("raw unordered access view", handle, None, |_| Err(""), 0);
    };
    counters_not_carried(d.counter_location != 0);
    write_view("raw unordered access view", handle, resource_at(d.location, rd), |r| uav_view(r, Some(&d.uav)), 0);
}

/// `D3D12_SAMPLER_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplerDescRaw {
    pub filter: u32,
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
}

/// The console's `D3D12XBOX_SAMPLER_DESC` (the fields after the border colour, which
/// tune the card's performance trade-offs, are not read).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplerDescXRaw {
    pub flags: u32,
    pub mag: u32,
    pub min: u32,
    pub mip: u32,
    pub z: u32,
    pub mode: u32,
    pub address: [u32; 3],
    pub min_lod: f32,
    pub max_lod: f32,
    pub mip_lod_bias: f32,
    pub mip_lod_bias_secondary: f32,
    pub max_anisotropy: u32,
    pub anisotropy_bias: f32,
    pub anisotropy_threshold: u32,
    pub comparison: u32,
    pub border: [f32; 4],
}

fn write_sampler(handle: u64, words: [u32; 4]) {
    if handle != 0 {
        // SAFETY: a slot of a sampler heap (16 bytes).
        unsafe { (handle as *mut [u32; 4]).write_unaligned(words) };
    }
}

/// Device method `CreateSampler(desc, handle)`.
pub extern "system" fn create_sampler(_: This, desc: *const SamplerDescRaw, handle: u64) {
    // SAFETY: the title passes a description (null: a null sampler).
    let Some(d) = (unsafe { desc.as_ref() }) else {
        return write_sampler(handle, [0; 4]);
    };
    let s = encode::sampler(&SamplerDesc {
        filter: d.filter,
        address: d.address,
        mip_lod_bias: d.mip_lod_bias,
        max_anisotropy: d.max_anisotropy,
        comparison: d.comparison,
        border: d.border,
        min_lod: d.min_lod,
        max_lod: d.max_lod,
    });
    write_sampler(handle, s.encode());
}

/// Device method `CreateSamplerX(desc, handle)`: the console's description.
pub extern "system" fn create_sampler_x(_: This, desc: *const SamplerDescXRaw, handle: u64) {
    // SAFETY: the title passes a description (null: a null sampler).
    let Some(d) = (unsafe { desc.as_ref() }) else {
        return write_sampler(handle, [0; 4]);
    };
    let s = encode::sampler_x(&SamplerDescX {
        flags: d.flags,
        mag: d.mag,
        min: d.min,
        mip: d.mip,
        z: d.z,
        mode: d.mode,
        address: d.address,
        min_lod: d.min_lod,
        max_lod: d.max_lod,
        mip_lod_bias: d.mip_lod_bias,
        max_anisotropy: d.max_anisotropy,
        comparison: d.comparison,
        border: d.border,
    });
    write_sampler(handle, s.encode());
}

/// The texture layout library's view descriptors (`GetTextureViewDescriptor`), from the
/// same encoder as the device's views: the whole texture, its base address zero for the
/// title to fill in.
pub struct XgViews;

impl vcs_hle::seam::desc::Descriptors for XgViews {
    fn texture_view(&self, v: &vcs_hle::seam::desc::TextureView) -> Option<[u32; 8]> {
        let dim = ResDim::from_d3d12(v.dimension).filter(|&d| d != ResDim::Buffer)?;
        let stencil = matches!(v.format, 19 | 20 | 44 | 45);
        if v.plane > 1 || (v.plane == 1 && !stencil) {
            return None;
        }
        let r = Resource {
            address: 0,
            dim,
            width: v.width,
            height: v.height,
            depth_or_array: u32::from(v.depth_or_array),
            mips: v.mips,
            format: v.format,
            samples: v.samples.max(1),
            tiling: (v.swizzle_mode & 0x1F) as u8,
            stencil_offset: None,
        };
        let mut view = ViewDesc::whole(&r);
        if v.plane == 1 {
            view.plane = 1;
            view.format = if matches!(v.format, 19 | 20) { dxgi::X32_TYPELESS_G8X24_UINT } else { dxgi::X24_TYPELESS_G8_UINT };
        }
        encode::view_words(&r, &view).ok()
    }
}

/// The encoder the HLE's texture layout library hands out.
pub static XG_VIEWS: XgViews = XgViews;

/// Gives the HLE's texture layout library [`XG_VIEWS`]; false if it had one.
pub fn install_xg_views() -> bool {
    vcs_hle::seam::desc::install(&XG_VIEWS)
}

/// The leading fields of `D3D12_RENDER_TARGET_VIEW_DESC` and of the depth view's (whose
/// flags come before its mip): format, dimension, then the first field of the union.
#[repr(C)]
pub struct TargetDesc {
    format: u32,
    dimension: u32,
    first: u32,
    second: u32,
}

fn target(resource: This, format: Option<u32>, mip: u32, handle: u64) {
    let view = resource::id(resource).map(|id| TargetView {
        sub: Subresource::new(id.0, mip),
        format: format.filter(|&f| f != 0).unwrap_or_else(|| resource::format(resource)),
    });
    crate::layer().registry.set_view(handle, view);
}

/// Device method `CreateRenderTargetView(resource, desc, handle)`.
pub extern "system" fn create_rtv(_: This, resource: This, desc: *const TargetDesc, handle: u64) {
    // SAFETY: the title passes a description or null.
    let d = unsafe { desc.as_ref() };
    target(resource, d.map(|d| d.format), d.map_or(0, |d| d.first), handle);
}

/// Device method `CreateDepthStencilView(resource, desc, handle)`.
pub extern "system" fn create_dsv(_: This, resource: This, desc: *const TargetDesc, handle: u64) {
    // SAFETY: the title passes a description or null.
    let d = unsafe { desc.as_ref() };
    target(resource, d.map(|d| d.format), d.map_or(0, |d| d.second), handle);
}

fn copy_range(dst: u64, src: u64, count: u64, kind: u32) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    if dst == 0 || src == 0 || count == 0 {
        return;
    }
    // SAFETY: slots of descriptor heaps, `count` of them on each side; the console lets
    // either side be any heap.
    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, (count * step) as usize) };
    if matches!(kind, 2 | 3) {
        crate::layer().registry.copy_views(dst, src, count, step);
    }
}

/// Device method `CopyDescriptorsSimple(count, dst, src, type)`.
pub extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    copy_range(dst, src, u64::from(count), kind);
}

/// Device method `CopyDescriptors(dst ranges, src ranges, type)`: slot by slot across the
/// two lists of ranges (a null size: ranges of one).
pub extern "system" fn copy(
    _: This,
    dst_count: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_count: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<u64> {
        let mut slots = Vec::new();
        for i in 0..n as usize {
            // SAFETY: the title passes `n` starts and sizes (null sizes: 1 each).
            let (start, size) = unsafe { (*starts.add(i), if sizes.is_null() { 1 } else { *sizes.add(i) }) };
            slots.extend((0..u64::from(size)).map(|k| start + k * step));
        }
        slots
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let (d, s) = (ranges(dst_count, dst_starts, dst_sizes), ranges(src_count, src_starts, src_sizes));
    for (&d, &s) in d.iter().zip(&s) {
        copy_range(d, s, 1, kind);
    }
}

#[cfg(test)]
mod tests {
    use vcs_res::object::S_OK;

    use super::*;

    #[test]
    fn increments_follow_the_console_sizes() {
        assert_eq!(increment_size(std::ptr::null(), 0), 32);
        assert_eq!(increment_size(std::ptr::null(), 1), 16);
        assert_eq!(increment_size(std::ptr::null(), 2), 112);
        assert_eq!(increment_size(std::ptr::null(), 3), 128);
        assert_eq!(increment_size(std::ptr::null(), 9), 0);
    }

    /// The out-of-line view is the one the inline form writes.
    #[test]
    fn constant_buffer_views_are_the_consoles_words() {
        let mut slot = [0u64; 4];
        let d = CbvDesc {
            address: 0x1_2345_6700,
            size: 100,
        };
        create_cbv(std::ptr::null(), &d, slot.as_mut_ptr() as u64);
        assert_eq!(slot[0], 0x1_2345_6700 + CBV_STRIDE);
        assert_eq!(slot[1], 7 + CBV_FORMAT);
        assert_eq!(slot[2], 0, "nothing past the view");
    }

    #[test]
    fn heaps_hand_out_their_start_and_copy_slots() {
        let d = [HeapDesc { kind: 0, count: 4, flags: 1, nodes: 0 }];
        let mut h = std::ptr::null();
        assert_eq!(create_heap(std::ptr::null(), d.as_ptr(), &HEAP_IIDS[0], &mut h), S_OK);
        let at = start(h);
        assert_ne!(at, 0);
        // SAFETY: the heap's four slots.
        unsafe { (at as *mut u8).write_bytes(0xAB, 32) };
        copy_simple(std::ptr::null(), 1, at + 64, at, 0);
        // SAFETY: as above.
        assert_eq!(unsafe { *((at + 64) as *const [u8; 32]) }, [0xAB; 32]);
        // A placement of the title's own memory, its size matching the count.
        let mine = [0u8; 64];
        #[repr(C)]
        struct Placed(HeapDesc, Placement);
        let p = Placed(HeapDesc { kind: 1, count: 4, flags: 1, nodes: 0 }, Placement { address: mine.as_ptr() as u64, size: 64 });
        assert_eq!(create_heap(std::ptr::null(), &p.0, &HEAP_IIDS[0], &mut h), S_OK);
        assert_eq!(start(h), mine.as_ptr() as u64);
    }

    /// `vcs-desc` is told of each shader-visible view and sampler heap (bounded or
    /// unbounded) the title makes and releases, and of no other heap.
    #[test]
    fn shader_visible_view_and_sampler_heaps_are_told() {
        #[derive(Default)]
        struct Told(Mutex<Vec<(&'static str, u64, u32)>>);
        impl ViewHeaps for Told {
            fn made(&self, base: u64, slots: u32) {
                self.0.lock().unwrap().push(("views", base, slots));
            }
            fn gone(&self, base: u64) {
                self.0.lock().unwrap().push(("views gone", base, 0));
            }
            fn samplers_made(&self, base: u64, slots: u32) {
                self.0.lock().unwrap().push(("samplers", base, slots));
            }
            fn samplers_gone(&self, base: u64) {
                self.0.lock().unwrap().push(("samplers gone", base, 0));
            }
        }
        let told = Arc::new(Told::default());
        set_view_heaps(Some(Arc::clone(&told) as Arc<dyn ViewHeaps>));
        let make = |kind: u32, count: u32, flags: u32| {
            let mut h = std::ptr::null();
            let d = [HeapDesc { kind, count, flags, nodes: 0 }];
            assert_eq!(create_heap(std::ptr::null(), d.as_ptr(), &HEAP_IIDS[0], &mut h), S_OK);
            h
        };
        let heaps = [make(0, 8, 1), make(1, 6, 1), make(4, 5000, 1), make(1, 4, 0), make(2, 4, 0)];
        let bases: Vec<u64> = heaps.iter().map(|&h| start(h)).collect();
        for h in heaps {
            release(h);
        }
        set_view_heaps(None);
        let seen: Vec<_> = told.0.lock().unwrap().iter().copied().filter(|&(_, b, _)| bases.contains(&b)).collect();
        assert_eq!(
            seen,
            [
                ("views", bases[0], 8),
                ("samplers", bases[1], 6),
                ("samplers", bases[2], 5000),
                ("views gone", bases[0], 0),
                ("samplers gone", bases[1], 0),
                ("samplers gone", bases[2], 0),
            ]
        );
    }

    use vcs_desc::{Dim, Sel, View, decode_view};

    fn tex2d() -> resource::ResourceDesc {
        resource::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 256,
            height: 128,
            depth_or_array_size: 4,
            mip_levels: 0,
            format: dxgi::B8G8R8A8_UNORM,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    fn committed(d: &resource::ResourceDesc) -> This {
        let mut r = std::ptr::null();
        let hr = resource::create_committed(std::ptr::null(), std::ptr::null(), 0, d, 0, std::ptr::null(), &resource::RESOURCE_IIDS[0], &mut r);
        assert_eq!(hr, S_OK);
        r
    }

    fn slot_view(slot: &[u32; 8]) -> View {
        decode_view(*slot).expect("the card's words")
    }

    /// A view made through the device is the card's image words, which `vcs-desc`
    /// reads back at submission: the resource's address and size, the view's ranges.
    #[test]
    fn shader_resource_views_are_the_cards_image_words() {
        let r = committed(&tex2d());
        let at = resource::address(r);
        let mut slot = [0xFFFF_FFFFu32; 8];
        create_srv(std::ptr::null(), r, std::ptr::null(), slot.as_mut_ptr() as u64);
        let View::Image(i) = slot_view(&slot) else { panic!("not an image: {slot:x?}") };
        assert_eq!((i.address, i.width, i.height, i.dim), (at, 256, 128, Dim::D2Array));
        assert_eq!((i.base_level, i.last_level, i.layers()), (0, 8, 4));
        assert_eq!(i.swizzle, [Sel::Z, Sel::Y, Sel::X, Sel::W], "blue first");
        assert_eq!(i.tiling, 5, "the library's pick for a plain 2D texture: 4 KiB standard");

        // Texture2DArray: mips 2..4, layers 1..3.
        let d = SrvDesc { format: dxgi::B8G8R8A8_UNORM_SRGB, dimension: 5, mapping: 0x1688, pad: 0, u: [2, 3, 1, 2, 0, 0] };
        create_srv(std::ptr::null(), r, &d, slot.as_mut_ptr() as u64);
        let View::Image(i) = slot_view(&slot) else { panic!() };
        assert_eq!((i.base_level, i.last_level, i.base_array, i.layers()), (2, 4, 1, 2));
        assert_eq!(i.format, vcs_desc::formats::gpu::RGBA8_SRGB);

        // A null resource: a null view.
        create_srv(std::ptr::null(), std::ptr::null(), &d, slot.as_mut_ptr() as u64);
        assert_eq!(slot_view(&slot), View::Null);
        // A view the card cannot describe: null, not left as it was.
        slot = [0x1234_5678; 8];
        let bad = SrvDesc { format: 27, ..d };
        create_srv(std::ptr::null(), r, &bad, slot.as_mut_ptr() as u64);
        assert_eq!(slot, [0; 8]);
    }

    #[test]
    fn buffer_and_unordered_views_are_the_cards_words() {
        let buf = resource::ResourceDesc { dimension: 1, width: 4096, height: 1, depth_or_array_size: 1, mip_levels: 1, format: 0, layout: 1, ..tex2d() };
        let data = committed(&buf);
        let at = resource::address(data);
        let mut slot = [0u32; 8];
        // A raw view from byte 64, 32 words.
        let d = SrvDesc { format: dxgi::R32_TYPELESS, dimension: 1, mapping: 0x1688, pad: 0, u: [16, 0, 32, 0, 1, 0] };
        create_srv(std::ptr::null(), data, &d, slot.as_mut_ptr() as u64);
        let View::Buffer(view) = slot_view(&slot) else { panic!() };
        assert_eq!((view.address, view.bytes(), view.raw_range()), (at + 64, 128, true));
        // A structured UAV of 16-byte records, with a counter (not carried).
        let u = UavDesc { format: 0, dimension: 1, u: [2, 0, 10, 16, 0, 0, 0, 0] };
        let counter = committed(&resource::ResourceDesc { width: 4, ..buf });
        create_uav(std::ptr::null(), data, counter, &u, slot.as_mut_ptr() as u64);
        let View::Buffer(view) = slot_view(&slot) else { panic!() };
        assert_eq!((view.address, view.stride, view.records), (at + 32, 16, 10));
        // A texture UAV of mip 3.
        let texture = committed(&tex2d());
        let u = UavDesc { format: dxgi::B8G8R8A8_UNORM, dimension: 5, u: [3, 0, 4, 0, 0, 0, 0, 0] };
        create_uav(std::ptr::null(), texture, std::ptr::null(), &u, slot.as_mut_ptr() as u64);
        let View::Image(i) = slot_view(&slot) else { panic!() };
        assert_eq!((i.base_level, i.last_level, i.layers()), (3, 3, 4));
    }

    /// The console's placed forms: at the description's location, in the card's format
    /// when it names one; the raw form with no resource object.
    #[test]
    fn placed_and_raw_views_lie_where_the_description_says() {
        let r = committed(&tex2d());
        let mut slot = [0u32; 8];
        let d = SrvDescX {
            srv: SrvDesc { format: dxgi::R8G8B8A8_UNORM, dimension: 4, mapping: 0x1688, pad: 0, u: [0, 1, 0, 0, 0, 0] },
            location: 0x40_0000,
            image_format: u32::from(vcs_desc::formats::gpu::RGBA8_SRGB),
            ..SrvDescX::default()
        };
        create_srv_x(std::ptr::null(), r, &d, slot.as_mut_ptr() as u64);
        let View::Image(i) = slot_view(&slot) else { panic!() };
        assert_eq!((i.address, i.format, i.last_level), (0x40_0000, vcs_desc::formats::gpu::RGBA8_SRGB, 0));
        create_raw_srv_x(std::ptr::null(), &tex2d(), &d, slot.as_mut_ptr() as u64);
        let View::Image(i) = slot_view(&slot) else { panic!() };
        assert_eq!((i.address, i.width), (0x40_0000, 256));
        let u = UavDescX { uav: UavDesc { format: dxgi::R8G8B8A8_UNORM, dimension: 4, u: [1, 0, 0, 0, 0, 0, 0, 0] }, location: 0x80_0000, ..UavDescX::default() };
        create_raw_uav_x(std::ptr::null(), &tex2d(), &u, slot.as_mut_ptr() as u64);
        let View::Image(i) = slot_view(&slot) else { panic!() };
        assert_eq!((i.address, i.base_level, i.last_level), (0x80_0000, 1, 1));
    }

    #[test]
    fn samplers_are_the_cards_words() {
        let mut slot = [0u32; 4];
        let d = SamplerDescRaw { filter: 0x15, address: [1, 3, 4], mip_lod_bias: 0.0, max_anisotropy: 1, comparison: 1, border: [1.0; 4], min_lod: 0.0, max_lod: 4.0 };
        create_sampler(std::ptr::null(), &d, slot.as_mut_ptr() as u64);
        let s = vcs_desc::Sampler::decode(slot).expect("sampler words");
        assert_eq!((s.address, s.border, s.lod), ([0, 2, 6], 2, [0, 1024]));
        let x = SamplerDescXRaw { flags: 1, mag: 1, min: 1, mip: 2, address: [6, 6, 6], max_lod: 1.0, ..SamplerDescXRaw::default() };
        create_sampler_x(std::ptr::null(), &x, slot.as_mut_ptr() as u64);
        let s = vcs_desc::Sampler::decode(slot).expect("sampler words");
        assert!(s.unnormalized);
        assert_eq!(s.address, [4; 3], "half border");
    }

    /// The texture layout library's descriptor: the whole texture in its layout's
    /// swizzle mode, address zero; the stencil plane of a depth-stencil texture.
    #[test]
    fn the_layout_library_hands_out_the_same_words() {
        use vcs_hle::seam::desc::{Descriptors, TextureView};
        let v = TextureView { dimension: 3, width: 1920, height: 1080, depth_or_array: 1, mips: 1, format: 27, samples: 1, swizzle_mode: 27, pitch: 1920, plane: 0 };
        let w = XG_VIEWS.texture_view(&v).expect("words");
        // Address zero reads as null until the title fills it in.
        let mut filled = w;
        filled[0] = 0x10_0000 >> 8;
        let View::Image(i) = slot_view(&filled) else { panic!() };
        assert_eq!((i.width, i.height, i.tiling, i.format), (1920, 1080, 27, vcs_desc::formats::gpu::RGBA8_UNORM));
        let ds = TextureView { format: 45, plane: 1, swizzle_mode: 24, ..v };
        let mut w = XG_VIEWS.texture_view(&ds).expect("stencil words");
        w[0] = 1;
        let View::Image(i) = slot_view(&w) else { panic!() };
        assert_eq!(i.format, vcs_desc::formats::gpu::R8_UINT);
        assert_eq!(XG_VIEWS.texture_view(&TextureView { plane: 1, ..v }), None, "no second plane");
    }
}
