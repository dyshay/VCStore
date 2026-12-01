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
//! - shader-resource, unordered-access and sampler views: no encoder of the card's image
//!   and sampler words exists yet; the slot is cleared (a null view) and the first of
//!   each is logged.

use std::sync::Once;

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

impl Drop for DescriptorHeap {
    fn drop(&mut self) {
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

fn null_view(what: &'static str, said: &'static Once, handle: u64, bytes: usize) {
    said.call_once(|| tracing::warn!("{what}: no encoder of the card's words yet; written as a null view (first of them)"));
    if handle != 0 {
        // SAFETY: a slot of a descriptor heap of at least `bytes`.
        unsafe { std::ptr::write_bytes(handle as *mut u8, 0, bytes) };
    }
}

/// Device method `CreateShaderResourceView(resource, desc, handle)`.
pub extern "system" fn create_srv(_: This, _resource: This, _desc: *const u8, handle: u64) {
    static SAID: Once = Once::new();
    null_view("shader resource view", &SAID, handle, 32);
}

/// Device method `CreateUnorderedAccessView(resource, counter, desc, handle)`.
pub extern "system" fn create_uav(_: This, _resource: This, _counter: This, _desc: *const u8, handle: u64) {
    static SAID: Once = Once::new();
    null_view("unordered access view", &SAID, handle, 32);
}

/// Device method `CreateSampler(desc, handle)`.
pub extern "system" fn create_sampler(_: This, _desc: *const u8, handle: u64) {
    static SAID: Once = Once::new();
    null_view("sampler", &SAID, handle, 16);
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
}
