//! Memory the device layer takes from the title's allocator for its objects: fence
//! values, descriptor heaps, resources, the null constant buffer.
//!
//! New code. The console runtime allocates such memory with the title's general
//! allocator, whose attributes say the memory type (CPU caching and GPU access), the
//! alignment and whether the address must fit in 32 bits; the HLE passes those
//! attributes on to `mem` as its class hints. Without the title's allocator (tests) the
//! memory comes from the host heap, zeroed.

use std::sync::{Mutex, PoisonError};

use vcs_hle::seam::gpu::DeviceHooks;

/// The title's allocator, from the HLE before the device is made.
static HOOKS: Mutex<Option<DeviceHooks>> = Mutex::new(None);

pub fn set_hooks(hooks: DeviceHooks) {
    *HOOKS.lock().unwrap_or_else(PoisonError::into_inner) = Some(hooks);
}

fn hooks() -> Option<DeviceHooks> {
    *HOOKS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The allocator's memory types the layer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum MemType {
    /// CPU write-combined, GPU read-write.
    GraphicsWriteCombined = 0x1,
    /// CPU cached, GPU coherent read-write.
    GraphicsCacheable = 0x3,
    /// CPU cached, GPU-uncached and coherent: fence memory, written by the card and
    /// polled by the CPU.
    GpuUncached = 0xA,
}

/// What a block is for, as the allocator's attributes name it (the object type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum ObjectType {
    Unspecified = 0,
    /// A resource's or a heap's memory.
    Resource = 4,
}

/// The allocator id of the graphics runtime: every block the layer takes carries it, so
/// a title's allocation hooks can tell the runtime's blocks from its own (a title routes
/// them by this id, and may place some in a block of its own).
const GRAPHICS_ALLOCATOR: u64 = 128;

/// The allocator's attributes: the object type in bits 0-13, the page size in 14-15
/// (64 KiB: 1, 2 MiB: 2), the allocator id in 16-23, the alignment (log2) in 24-28, the
/// memory type in 29-32, the 32-bit-address flag at 33.
///
/// Page size by block size: 2 MiB pages for a block of 2 MiB or more (32-bit blocks
/// excepted: those are long-lived and taken in 64 KiB pages), else 64 KiB pages from
/// 64 KiB up. A title that places the runtime's large blocks in a block of its own (its
/// back buffers) picks them out by these 2 MiB pages and checks they fill it.
#[must_use]
pub fn attributes(kind: MemType, object: ObjectType, align_log2: u32, low32: bool, size: u64) -> u64 {
    const PAGES_64K: u64 = 1;
    const PAGES_2M: u64 = 2;
    let pages = if size >= 2 << 20 && !low32 {
        PAGES_2M
    } else if size >= 64 << 10 {
        PAGES_64K
    } else {
        0
    };
    object as u64
        | pages << 14
        | GRAPHICS_ALLOCATOR << 16
        | (u64::from(align_log2.min(0x13)) << 24)
        | (kind as u64) << 29
        | u64::from(low32) << 33
}

/// A block of `size` bytes; its address (CPU and GPU: one address space), or `None`.
#[must_use]
pub fn alloc(size: u64, kind: MemType, align_log2: u32, low32: bool) -> Option<u64> {
    alloc_as(ObjectType::Unspecified, size, kind, align_log2, low32)
}

/// [`alloc`], naming what the block is for.
#[must_use]
pub fn alloc_as(object: ObjectType, size: u64, kind: MemType, align_log2: u32, low32: bool) -> Option<u64> {
    let size = size.max(1);
    let attrs = attributes(kind, object, align_log2, low32, size);
    let size = usize::try_from(size).ok()?;
    if let Some(h) = hooks() {
        let at = (h.alloc)(size, attrs);
        if !at.is_null() && vcs_mem::traced::hits(at as u64, size as u64) {
            tracing::info!(at = format_args!("{:#x}", at as u64), size, ?kind, ?object, attrs = format_args!("{attrs:#x}"), "trace-addr device: a block the device layer took holds it");
        }
        return (!at.is_null()).then_some(at as u64);
    }
    let layout = std::alloc::Layout::from_size_align(size, 1 << align_log2.min(16)).ok()?;
    // SAFETY: a non-zero size; the block is kept for the process.
    let at = unsafe { std::alloc::alloc_zeroed(layout) };
    (!at.is_null()).then_some(at as u64)
}

/// Gives a block from [`alloc`] back (the host heap's are kept).
pub fn free(at: u64, kind: MemType, align_log2: u32, low32: bool, size: u64) {
    free_as(ObjectType::Unspecified, at, kind, align_log2, low32, size);
}

/// Gives a block from [`alloc_as`] back, with the attributes it was taken with.
pub fn free_as(object: ObjectType, at: u64, kind: MemType, align_log2: u32, low32: bool, size: u64) {
    if let Some(h) = hooks() {
        (h.free)(at as *mut std::ffi::c_void, attributes(kind, object, align_log2, low32, size.max(1)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fields sit where the allocator's attributes put them.
    #[test]
    fn attributes_are_laid_out_as_the_allocator_reads_them() {
        let a = attributes(MemType::GpuUncached, ObjectType::Unspecified, 3, true, 8);
        assert_eq!(a >> 24 & 0x1f, 3);
        assert_eq!(a >> 29 & 0xf, 0xA);
        assert_eq!(a >> 33 & 1, 1);
        assert_eq!(a >> 14 & 3, 0);
        let r = attributes(MemType::GraphicsWriteCombined, ObjectType::Resource, 16, false, 64 << 10);
        assert_eq!(r >> 14 & 3, 1);
        assert_eq!(r & 0x3fff, 4);
    }

    /// Every block names the graphics runtime as its allocator (id 128, bits 16-23).
    #[test]
    fn blocks_name_the_graphics_runtime_as_allocator() {
        for size in [8, 64 << 10, 32 << 20] {
            let a = attributes(MemType::GraphicsWriteCombined, ObjectType::Resource, 16, false, size);
            assert_eq!(a >> 16 & 0xff, 128);
        }
    }

    /// A 3840x2160 four-byte render target (about 31.7 MiB) is taken in 2 MiB pages, as a
    /// title's hook expects of the runtime's large blocks; 64 KiB up to 2 MiB; 32-bit
    /// blocks stay in 64 KiB pages.
    #[test]
    fn large_blocks_are_taken_in_2mib_pages() {
        let target = (3840u64 * 2160 * 4).next_multiple_of(64 << 10);
        let a = attributes(MemType::GraphicsWriteCombined, ObjectType::Resource, 16, false, target);
        assert_eq!(a & 0xc000, 0x8000);
        let just = attributes(MemType::GraphicsWriteCombined, ObjectType::Resource, 16, false, 2 << 20);
        assert_eq!(just >> 14 & 3, 2);
        let below = attributes(MemType::GraphicsWriteCombined, ObjectType::Resource, 16, false, (2 << 20) - (64 << 10));
        assert_eq!(below >> 14 & 3, 1);
        let low = attributes(MemType::GraphicsWriteCombined, ObjectType::Unspecified, 16, true, 32 << 20);
        assert_eq!(low >> 14 & 3, 1);
    }

    #[test]
    fn host_heap_blocks_are_aligned() {
        let at = alloc(100, MemType::GraphicsCacheable, 8, false).unwrap();
        assert_eq!(at % 256, 0);
    }
}
