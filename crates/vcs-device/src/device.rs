// The device object's layout, interface ids and method places follow VIctory
// (GPL-3.0), crates/victory-gpu/src/device.rs at 3126bff1; the rest is new.
//! The device the title gets from device creation, and the HLE's GPU side
//! ([`vcs_hle::seam::gpu::GpuSide`]) that hands it out.
//!
//! **Layout**: the object header, the address of a null constant buffer, then 16
//! words whose first byte non-zero sends every call the title would otherwise inline
//! (constant-buffer views, descriptor copies) to the table. Titles compiled without
//! that check still inline them; the null buffer then serves their null views.
//!
//! **Table**: the console's newest device interface, every slot present; methods not
//! written log their table offset once and fail (`vcs-res`'s missing slots).

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock, PoisonError};

use vcs_hle::seam::gpu::{DeviceHooks, GpuSide};
use vcs_res::object::{self, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, HRESULT, Iid, Object, S_FALSE, S_OK, Table, This, guid};

use crate::memory::{self, MemType};
use crate::{fence, frame, heap, list, page_pool, query, queue, resource};

/// The device's interface ids: `ID3D12Device`, then `ID3D12Device1` to `11` (the
/// Windows SDK's ids, which the console's share).
pub const DEVICE_IIDS: [Iid; 12] = [
    guid(0x1898_19f1, 0x1db6, 0x4b57, [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7]),
    guid(0x77ac_ce80, 0x638e, 0x4e65, [0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e]),
    guid(0x30ba_a41e, 0xb15b, 0x475c, [0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28]),
    guid(0x81da_dc15, 0x2bad, 0x4392, [0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98]),
    guid(0xe865_df17, 0xa9ee, 0x46f9, [0xa4, 0x63, 0x30, 0x98, 0x31, 0x5a, 0xa2, 0xe5]),
    guid(0x8b4f_173b, 0x2fea, 0x4b80, [0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d]),
    guid(0xc70b_221b, 0x40e4, 0x4a17, [0x89, 0xaf, 0x02, 0x5a, 0x07, 0x27, 0xa6, 0xdc]),
    guid(0x5c01_4b53, 0x68a1, 0x4b9b, [0x8b, 0xd1, 0xdd, 0x60, 0x46, 0xb9, 0x35, 0x8b]),
    guid(0x728f_1fa2, 0xea11, 0x4a9f, [0x9b, 0x52, 0x9b, 0x42, 0xa4, 0x84, 0xd5, 0xc9]),
    guid(0x4c80_e962, 0xf032, 0x4f60, [0xbc, 0x9e, 0xeb, 0xc2, 0xcf, 0xa1, 0xd8, 0x3c]),
    guid(0x517f_8718, 0xaa66, 0x49f9, [0xb0, 0x2b, 0xa7, 0xab, 0x89, 0xc0, 0x60, 0x31]),
    guid(0x5405_c344, 0xd457, 0x444e, [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39]),
];

/// Feature level `12_2`, the console hardware's.
const HIGHEST_FEATURE_LEVEL: u32 = 0xc200;

#[repr(C)]
pub struct Device {
    object: Object,
    null_constant_buffer: u64,
    out_of_line: [u32; 16],
}
const _: () = assert!(size_of::<Device>() == 0x58);

// SAFETY: the table is immutable; the count is atomic.
unsafe impl Send for Device {}

static DEVICE: OnceLock<&'static Device> = OnceLock::new();

/// The device, made the first time it is asked.
pub fn device() -> &'static Device {
    DEVICE.get_or_init(|| {
        // The console's null buffer: 64 KiB of zeros the GPU reads.
        let null = memory::alloc(64 << 10, MemType::GraphicsWriteCombined, 16, false).unwrap_or(0);
        if null != 0 {
            // SAFETY: the block just taken.
            unsafe { std::ptr::write_bytes(null as *mut u8, 0, 64 << 10) };
        }
        Box::leak(Box::new(Device {
            object: Object::new(table()),
            null_constant_buffer: null,
            out_of_line: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        }))
    })
}

fn this() -> This {
    std::ptr::from_ref(device()).cast()
}

/// The address of the null constant buffer.
#[must_use]
pub fn null_constant_buffer() -> u64 {
    device().null_constant_buffer
}

#[must_use]
pub fn is_device(iid: *const Iid) -> bool {
    object::is(iid, &DEVICE_IIDS)
}

/// The device answers for its own interfaces and hands out its DXGI side
/// ([`crate::dxgi`]) for the DXGI device's.
extern "system" fn query_interface(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    if crate::dxgi::is_device(iid) {
        return object::answer(object::DEVICE, iid, Some(crate::dxgi::device()), out);
    }
    object::answer(object::DEVICE, iid, is_device(iid).then_some(this), out)
}

/// The device lives as long as the process.
extern "system" fn device_release(_: This) -> u32 {
    1
}

extern "system" fn node_count(_: This) -> u32 {
    1
}

extern "system" fn removed_reason(_: This) -> HRESULT {
    S_OK
}

/// Feature query 0, what the console's GPU reports (its layout has one field more than
/// PC's, index 11).
const OPTIONS: [u32; 16] = [1, 1, 2, 3, 3, 1, 1, 1, 3, 40, 0, 0, 0, 0, 1, 2];

#[repr(C)]
struct FeatureLevels {
    count: u32,
    requested: *const u32,
    highest: u32,
}

/// `CheckFeatureSupport(feature, data, size)`: options, architecture, feature levels,
/// format support (every use, for now), multisampling (1, 2, 4, 8 samples), shader
/// cache (none); other
/// queries are refused and the first of each logged.
extern "system" fn check_feature_support(_: This, feature: u32, data: *mut c_void, size: u32) -> HRESULT {
    let words = |n: usize| -> Option<&mut [u32]> {
        // SAFETY: the title's `size` bytes at `data`, checked to be `n` words.
        (!data.is_null() && size as usize == n * 4).then(|| unsafe { std::slice::from_raw_parts_mut(data.cast::<u32>(), n) })
    };
    match feature {
        0 => match words(16) {
            Some(w) => {
                w.copy_from_slice(&OPTIONS);
                S_OK
            }
            None => E_INVALIDARG,
        },
        1 => match words(4) {
            Some(w) if w[0] == 0 => {
                w[1..].copy_from_slice(&[0, 1, 1]);
                S_OK
            }
            _ => E_INVALIDARG,
        },
        2 if !data.is_null() && size as usize == size_of::<FeatureLevels>() => {
            // SAFETY: checked size and non-null.
            let f = unsafe { &mut *data.cast::<FeatureLevels>() };
            if f.requested.is_null() {
                return E_INVALIDARG;
            }
            // SAFETY: the title passes `count` levels.
            let asked = unsafe { std::slice::from_raw_parts(f.requested, f.count as usize) };
            f.highest = asked.iter().copied().filter(|&l| l <= HIGHEST_FEATURE_LEVEL).max().unwrap_or(0);
            S_OK
        }
        3 => match words(3) {
            Some(w) => {
                (w[1], w[2]) = (u32::MAX, u32::MAX);
                S_OK
            }
            None => E_INVALIDARG,
        },
        4 => match words(4) {
            Some(w) => {
                w[3] = u32::from(matches!(w[1], 1 | 2 | 4 | 8));
                S_OK
            }
            None => E_INVALIDARG,
        },
        // Shader cache: no pipeline library (`CreatePipelineLibrary` is
        // unsupported), no cache of the title's own.
        19 => match words(1) {
            Some(w) => {
                w[0] = 0;
                S_OK
            }
            None => E_INVALIDARG,
        },
        _ => {
            static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
            if !said.contains(&feature) {
                said.push(feature);
                tracing::warn!(feature, size, "feature query not answered yet");
            }
            E_INVALIDARG
        }
    }
}

/// `D3D12_HEAP_PROPERTIES`: type, CPU page property, memory pool, creation and visible
/// node masks.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapProperties {
    kind: u32,
    cpu_page: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

/// `GetCustomHeapProperties(nodes, type)`: the custom heap that stands for a standard
/// one. The console's memory is one pool the CPU and the GPU share coherently (the
/// architecture query says so), so every standard type is in pool L0: default heaps
/// with no CPU access, upload and readback heaps written back by the CPU. The answer is
/// a structure of 20 bytes, so it is returned through the caller's room, whose address
/// comes first, before the device; the type of the answer is always custom. A custom
/// or unknown type is answered with zeros (the first of each logged).
pub extern "system" fn custom_heap_properties(out: *mut HeapProperties, _: This, nodes: u32, kind: u32) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = if nodes == 0 { 1 } else { nodes };
    let cpu_page = match kind {
        1 => Some(NOT_AVAILABLE),
        2 | 3 => Some(WRITE_BACK),
        _ => None,
    };
    let answer = if let Some(cpu_page) = cpu_page {
        HeapProperties { kind: CUSTOM, cpu_page, pool: L0, creation_nodes: nodes, visible_nodes: nodes }
    } else {
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
        if !said.contains(&kind) {
            said.push(kind);
            tracing::warn!(kind, "custom heap properties asked for a heap type that has none");
        }
        HeapProperties::default()
    };
    if !out.is_null() {
        // SAFETY: the caller's room for the answer.
        unsafe { out.write(answer) };
    }
    out
}

type CreateSignature = extern "system" fn(This, *const u8, This, *const Iid, *mut This) -> HRESULT;

/// `CreateCommandSignature(desc, root, iid, out)`: the resource side makes it; the
/// front learns its records.
extern "system" fn create_signature(this: This, desc: *const u8, root: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let made = vcs_res::device_methods().iter().find(|m| m.0 == 0x148).map(|m| m.1);
    let Some(made) = made else {
        return E_NOTIMPL;
    };
    // SAFETY: the resource side's `CreateCommandSignature`, of this signature.
    let made: CreateSignature = unsafe { std::mem::transmute(made) };
    let hr = made(this, desc, root, iid, out);
    // SAFETY: the title's out pointer, written on success.
    if hr == S_OK && let Some(&s) = (unsafe { out.as_ref() }) && !s.is_null() && let Some((stride, args)) = vcs_res::command_signature(s) {
        // Every argument is kept, an unknown type too: a signature read with one missing
        // would put the others at the wrong offsets.
        let args: Vec<_> = args.iter().map(|a| vcs_gpu_front::Argument::of_desc(a[0], [a[1], a[2], a[3]])).collect();
        let id = crate::layer().registry.add_signature(s as usize, vcs_gpu_front::Signature { stride, args: args.clone() });
        vcs_gpu_front::indirect::note_registered();
        tracing::info!(id = id.0, stride, ?args, "command signature made by the title");
    } else if hr < 0 {
        tracing::warn!(hr = format_args!("{hr:#x}"), "CreateCommandSignature refused");
    }
    hr
}

type CreateRoot = extern "system" fn(This, u32, *const u8, usize, *const Iid, *mut This) -> HRESULT;

/// `CreateRootSignature(nodes, blob, size, iid, out)`: the resource side makes it; the
/// registry keeps where its tables hold unordered-access views
/// ([`crate::registry::Registry::set_root_signature`]).
extern "system" fn create_root_signature(this: This, nodes: u32, blob: *const u8, size: usize, iid: *const Iid, out: *mut This) -> HRESULT {
    let made = vcs_res::device_methods().iter().find(|m| m.0 == 0x80).map(|m| m.1);
    let Some(made) = made else {
        return E_NOTIMPL;
    };
    // SAFETY: the resource side's `CreateRootSignature`, of this signature.
    let made: CreateRoot = unsafe { std::mem::transmute(made) };
    let hr = made(this, nodes, blob, size, iid, out);
    // SAFETY: the title's out pointer, written on success.
    if hr == S_OK && !blob.is_null() && let Some(&s) = (unsafe { out.as_ref() }) && !s.is_null() {
        // SAFETY: the title passes `size` bytes at `blob` (the resource side read them too).
        let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
        crate::layer().registry.set_root_signature(s as usize, bytes);
    }
    hr
}

/// `IUnknown` 3, object 4, device methods 76, then the newer levels' and the console's:
/// 139 slots, all present.
fn table() -> &'static Table<160> {
    static TABLE: OnceLock<&'static Table<160>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut f = object::d3d12_object(object::missing_table::<{ object::DEVICE }, 160>());
        for (offset, method) in vcs_res::device_methods() {
            f[offset / 8] = method;
        }
        let ours: [(usize, *const ()); 46] = [
            (0x00, query_interface as *const ()),
            (0x10, device_release as *const ()),
            (0x38, node_count as *const ()),
            (0x40, queue::create as *const ()),
            (0x48, list::create_allocator as *const ()),
            (0x60, list::create as *const ()),
            (0x68, check_feature_support as *const ()),
            (0x70, heap::create_heap as *const ()),
            (0x78, heap::increment_size as *const ()),
            (0x88, heap::create_cbv as *const ()),
            (0x90, heap::create_srv as *const ()),
            (0x98, heap::create_uav as *const ()),
            (0xa0, heap::create_rtv as *const ()),
            (0xa8, heap::create_dsv as *const ()),
            (0xb0, heap::create_sampler as *const ()),
            (0xb8, heap::copy as *const ()),
            (0xc0, heap::copy_simple as *const ()),
            (0xc8, resource::allocation_info as *const ()),
            (0xd0, custom_heap_properties as *const ()),
            (0xd8, resource::create_committed as *const ()),
            (0xe0, resource::create_heap as *const ()),
            (0xe8, resource::create_placed as *const ()),
            (0x120, fence::create as *const ()),
            (0x128, removed_reason as *const ()),
            (0x138, query::create as *const ()),
            (0x148, create_signature as *const ()),
            (0x80, create_root_signature as *const ()),
            (0x180, queue::create_x as *const ()),
            (0x170, heap::create_srv_x as *const ()),
            (0x178, heap::create_uav_x as *const ()),
            (0x1e8, heap::create_sampler_x as *const ()),
            (0x248, list::create_x as *const ()),
            (0x250, page_pool::register as *const ()),
            (0x258, page_pool::unregister as *const ()),
            (0x3c0, page_pool::register2 as *const ()),
            (0x260, resource::create_committed as *const ()),
            (0x270, frame::set_interval as *const ()),
            (0x278, frame::schedule as *const ()),
            (0x280, frame::wait as *const ()),
            (0x288, frame::statistics as *const ()),
            (0x230, resource::create_raw_srv as *const ()),
            (0x238, resource::create_raw_uav as *const ()),
            (0x3f8, resource::create_committed3 as *const ()),
            (0x428, resource::create_at_address as *const ()),
            (0x228, object::quiet::<{ object::DEVICE }, { 0x228 / 8 }> as *const ()),
            (0x08, object::add_ref as *const ()),
        ];
        for (offset, method) in ours {
            f[offset / 8] = method;
        }
        for (offset, method) in resource::device_methods() {
            f[offset / 8] = method;
        }
        Box::leak(Box::new(Table(f)))
    })
}

/// The resource side's view of the device.
pub struct ConsoleDevice;

impl vcs_res::seam::ConsoleDevice for ConsoleDevice {
    fn device(&self) -> This {
        this()
    }
    fn is_device(&self, iid: *const Iid) -> bool {
        is_device(iid)
    }
    fn unknown_pipeline(&self, slot: usize, _desc: *const u8, _iid: *const Iid, out: *mut This) -> HRESULT {
        static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
        if !said.contains(&slot) {
            said.push(slot);
            tracing::warn!(slot = format_args!("{slot:#x}"), "a pipeline description that cannot be loaded: refused");
        }
        if !out.is_null() {
            // SAFETY: the title's out pointer.
            unsafe { *out = std::ptr::null() };
        }
        E_NOTIMPL
    }
}

/// `D3D12XBOX_VIRTUAL_MEMORY_CONFIGURATION`: flags, page-table size in 4 MB pages, frame
/// buffer kept across processes; out: the range graphics addresses fall in.
#[repr(C)]
struct VirtualMemory {
    flags: u32,
    page_table_pages: u32,
    preserved_bytes: u32,
    lowest: u64,
    highest: u64,
}
const _: () = assert!(size_of::<VirtualMemory>() == 0x20);

/// The HLE's GPU side.
pub struct DeviceLayer;

fn hand_out_device(iid: *const Iid, out: *mut *const c_void) -> HRESULT {
    if !is_device(iid) {
        object::unknown_interface(object::DEVICE, iid);
        return E_NOINTERFACE;
    }
    if out.is_null() {
        return S_FALSE;
    }
    // Creating the device configures graphics memory with defaults, as the console does.
    vcs_hle::modules::xmem::configure_default();
    let d = this();
    object::add_ref(d);
    // SAFETY: checked non-null; room for a pointer.
    unsafe { *out = d.cast() };
    tracing::info!(device = ?d, "device handed out");
    S_OK
}

impl GpuSide for DeviceLayer {
    fn prepare(&self, hooks: DeviceHooks) {
        memory::set_hooks(hooks);
    }

    fn configure_virtual_memory(&self, config: *mut c_void) -> HRESULT {
        // SAFETY: the title passes its configuration (null is tolerated).
        let Some(c) = (unsafe { config.cast::<VirtualMemory>().as_mut() }) else {
            return E_INVALIDARG;
        };
        let (hr, (low, high)) = match vcs_hle::modules::xmem::configure_virtual_memory(c.flags, c.page_table_pages) {
            Ok(range) => (S_OK, range),
            Err(range) => (0x8000_4005_u32 as i32, range),
        };
        // The range is given with its end; the console gives its last valid address.
        (c.lowest, c.highest) = (low, high.saturating_sub(1));
        tracing::info!(flags = c.flags, pages = c.page_table_pages, low = format_args!("{low:#x}"), high = format_args!("{high:#x}"), hr, "graphics memory configured");
        hr
    }

    fn create_device(&self, _adapter: *const c_void, parameters: *const u32, iid: *const Iid, out: *mut *const c_void) -> HRESULT {
        // SAFETY: the title passes its parameters (null is tolerated).
        if let Some(&version) = unsafe { parameters.as_ref() } {
            tracing::info!(version = format_args!("{version:#x}"), "console device asked for");
        }
        hand_out_device(iid, out)
    }

    fn create_device_with_level(&self, _adapter: *const c_void, minimum: u32, iid: *const Iid, out: *mut *const c_void) -> HRESULT {
        if minimum > HIGHEST_FEATURE_LEVEL {
            return 0x887A_0004_u32 as i32;
        }
        hand_out_device(iid, out)
    }

    fn serialize_root_signature(&self, desc: *const c_void, version: u32, blob: *mut *mut c_void, error: *mut *mut c_void) -> HRESULT {
        vcs_res::root::serialize(desc.cast(), version, blob, error)
    }

    fn serialize_versioned_root_signature(&self, desc: *const c_void, blob: *mut *mut c_void, error: *mut *mut c_void) -> HRESULT {
        vcs_res::root::serialize_versioned(desc.cast(), blob, error)
    }

    fn create_root_signature_deserializer(&self, versioned: bool, blob: *const u8, size: usize, iid: *const Iid, out: *mut *mut c_void) -> HRESULT {
        if versioned {
            vcs_res::root::create_versioned_deserializer(blob, size, iid, out)
        } else {
            vcs_res::root::create_deserializer(blob, size, iid, out)
        }
    }

    fn create_blob(&self, size: usize, out: *mut *mut c_void) -> HRESULT {
        vcs_res::root::create_blob(size, out)
    }

    /// Translated shaders in `dir`, the host pipeline library and the list of
    /// pipelines to start early beside it (`pipelines`).
    fn use_shader_cache(&self, dir: std::path::PathBuf) {
        vcs_res::pipeline::known::use_library(dir);
    }

    fn precompile(&self, container: &[u8]) -> Result<bool, String> {
        vcs_res::shader_cache::precompile(container)
    }

    fn save_pipeline_cache(&self) {
        vcs_res::pipeline::save_pipeline_cache();
    }

    fn frames_begun(&self) -> u64 {
        frame::presents()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(offset: usize) -> *const () {
        table().0[offset / 8]
    }

    /// The methods sit where the console's device puts them.
    #[test]
    fn device_slots_are_where_the_console_puts_them() {
        for (offset, method, name) in [
            (0x40, queue::create as *const (), "CreateCommandQueue"),
            (0x48, list::create_allocator as *const (), "CreateCommandAllocator"),
            (0x60, list::create as *const (), "CreateCommandList"),
            (0x70, heap::create_heap as *const (), "CreateDescriptorHeap"),
            (0x78, heap::increment_size as *const (), "GetDescriptorHandleIncrementSize"),
            (0x88, heap::create_cbv as *const (), "CreateConstantBufferView"),
            (0xc0, heap::copy_simple as *const (), "CopyDescriptorsSimple"),
            (0x90, heap::create_srv as *const (), "CreateShaderResourceView"),
            (0x98, heap::create_uav as *const (), "CreateUnorderedAccessView"),
            (0xb0, heap::create_sampler as *const (), "CreateSampler"),
            (0x170, heap::create_srv_x as *const (), "CreatePlacedShaderResourceViewX"),
            (0x178, heap::create_uav_x as *const (), "CreatePlacedUnorderedAccessViewX"),
            (0x1e8, heap::create_sampler_x as *const (), "CreateSamplerX"),
            (0xd0, custom_heap_properties as *const (), "GetCustomHeapProperties"),
            (0xd8, resource::create_committed as *const (), "CreateCommittedResource"),
            (0xe8, resource::create_placed as *const (), "CreatePlacedResource"),
            (0x120, fence::create as *const (), "CreateFence"),
            (0x138, query::create as *const (), "CreateQueryHeap"),
            (0x180, queue::create_x as *const (), "CreateCommandQueueX"),
            (0x248, list::create_x as *const (), "CreateCommandListX"),
            (0x250, page_pool::register as *const (), "RegisterPagePoolX"),
            (0x258, page_pool::unregister as *const (), "UnregisterPagePoolX"),
            (0x3c0, page_pool::register2 as *const (), "RegisterPagePool2X"),
            (0x280, frame::wait as *const (), "WaitFrameEventX"),
            (0x230, resource::create_raw_srv as *const (), "CreatePlacedRawShaderResourceViewX"),
            (0x238, resource::create_raw_uav as *const (), "CreatePlacedRawUnorderedAccessViewX"),
            (0x3f8, resource::create_committed3 as *const (), "CreateCommittedResource3"),
        ] {
            assert_eq!(at(offset), method, "{name} at {offset:#x}");
        }
        for (offset, method) in resource::device_methods() {
            assert_eq!(at(offset), method, "{offset:#x}");
        }
        // The resource side's methods, but those the device layer wraps (it learns the
        // command signature's records and the root signature's tables).
        for (offset, method) in vcs_res::device_methods() {
            if offset != 0x148 && offset != 0x80 {
                assert_eq!(at(offset), method, "{offset:#x}");
            }
        }
        assert_eq!(at(0x148), create_signature as *const (), "CreateCommandSignature at 0x148");
        assert_eq!(at(0x80), create_root_signature as *const (), "CreateRootSignature at 0x80");
        assert!(table().0.len() >= object::console_slots::DEVICE);
    }

    /// The device's fields sit where the title's inlined code reads them, and calls it
    /// would inline come to the table.
    #[test]
    fn the_device_sends_inline_calls_to_its_table() {
        let d = this();
        // SAFETY: our device: the null buffer's address at 0x10, the flags at 0x18.
        let (null, flags) = unsafe { (d.cast::<u8>().add(0x10).cast::<u64>().read(), d.cast::<u8>().add(0x18).read()) };
        assert_eq!(null, null_constant_buffer());
        assert_eq!(flags, 1);
        let mut out = std::ptr::null();
        assert_eq!(hand_out_device(&DEVICE_IIDS[11], &mut out), S_OK);
        assert_eq!(out, d.cast());
        let other = guid(1, 2, 3, [4; 8]);
        assert_eq!(hand_out_device(&other, &mut out), E_NOINTERFACE);
    }

    /// Standard heaps as the console's coherent single pool: default with no CPU
    /// access, upload and readback written back, all in L0, the type custom; the
    /// answer goes through the caller's room, given before the device.
    #[test]
    fn custom_heap_properties_are_those_of_one_coherent_pool() {
        type Get = extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        // SAFETY: the slot's signature, as the title's code calls it.
        let get: Get = unsafe { std::mem::transmute(at(0xd0)) };
        let props = |nodes, kind| {
            let mut room = HeapProperties { kind: 9, cpu_page: 9, pool: 9, creation_nodes: 9, visible_nodes: 9 };
            assert_eq!(get(&raw mut room, this(), nodes, kind), &raw mut room);
            room
        };
        let p = |cpu_page, nodes| HeapProperties { kind: 4, cpu_page, pool: 1, creation_nodes: nodes, visible_nodes: nodes };
        assert_eq!(props(1, 1), p(1, 1));
        assert_eq!(props(0, 2), p(3, 1));
        assert_eq!(props(1, 3), p(3, 1));
        assert_eq!(props(1, 4), HeapProperties::default());
        assert!(get(std::ptr::null_mut(), this(), 1, 1).is_null());
    }

    /// The shader-cache query says no pipeline library, as
    /// `CreatePipelineLibrary` answers.
    #[test]
    fn the_shader_cache_query_reports_no_library() {
        let mut flags = 0xFFu32;
        assert_eq!(check_feature_support(std::ptr::null(), 19, (&raw mut flags).cast(), 4), S_OK);
        assert_eq!(flags, 0);
        assert_eq!(check_feature_support(std::ptr::null(), 19, (&raw mut flags).cast(), 8), E_INVALIDARG);
    }

    /// Every pipeline creation the console's device has is answered by the
    /// resource side (none is left to the missing-method stub).
    #[test]
    fn pipeline_creation_slots_are_answered() {
        let methods = vcs_res::device_methods();
        for slot in [0x50, 0x58, 0x80, 0x1b8, 0x1c0, 0x1c8, 0x1e0, 0x1f0, 0x1f8, 0x210, 0x218, 0x298, 0x2b0] {
            assert!(methods.iter().any(|m| m.0 == slot), "{slot:#x}");
            assert_ne!(at(slot), object::missing_table::<{ object::DEVICE }, 160>()[slot / 8], "{slot:#x}");
        }
    }

    #[test]
    fn feature_levels_answer_the_highest_asked_for_that_the_console_has() {
        let asked = [0xb000u32, 0xc100, 0xc200, 0xc300];
        let mut q = FeatureLevels {
            count: 4,
            requested: asked.as_ptr(),
            highest: 0,
        };
        let hr = check_feature_support(std::ptr::null(), 2, (&raw mut q).cast(), size_of::<FeatureLevels>() as u32);
        assert_eq!((hr, q.highest), (S_OK, 0xc200));
    }
}
