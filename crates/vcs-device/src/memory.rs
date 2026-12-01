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

/// The allocator's attributes: alignment (log2) at bit 24, memory type at bit 29, the
/// 32-bit-address flag at bit 33, the page size (64 KiB: 1) at bit 14.
#[must_use]
pub fn attributes(kind: MemType, align_log2: u32, low32: bool, pages_64k: bool) -> u64 {
    (u64::from(align_log2.min(0x13)) << 24)
        | (kind as u64) << 29
        | u64::from(low32) << 33
        | u64::from(pages_64k) << 14
}

/// A block of `size` bytes; its address (CPU and GPU: one address space), or `None`.
#[must_use]
pub fn alloc(size: u64, kind: MemType, align_log2: u32, low32: bool) -> Option<u64> {
    let size = usize::try_from(size.max(1)).ok()?;
    let attrs = attributes(kind, align_log2, low32, size >= 64 << 10);
    if let Some(h) = hooks() {
        let at = (h.alloc)(size, attrs);
        return (!at.is_null()).then_some(at as u64);
    }
    let layout = std::alloc::Layout::from_size_align(size, 1 << align_log2.min(16)).ok()?;
    // SAFETY: a non-zero size; the block is kept for the process.
    let at = unsafe { std::alloc::alloc_zeroed(layout) };
    (!at.is_null()).then_some(at as u64)
}

/// Gives a block from [`alloc`] back (the host heap's are kept).
pub fn free(at: u64, kind: MemType, align_log2: u32, low32: bool, size: u64) {
    if let Some(h) = hooks() {
        (h.free)(at as *mut std::ffi::c_void, attributes(kind, align_log2, low32, size >= 64 << 10));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fields sit where the allocator's attributes put them.
    #[test]
    fn attributes_are_laid_out_as_the_allocator_reads_them() {
        let a = attributes(MemType::GpuUncached, 3, true, false);
        assert_eq!(a >> 24 & 0x1f, 3);
        assert_eq!(a >> 29 & 0xf, 0xA);
        assert_eq!(a >> 33 & 1, 1);
        assert_eq!(attributes(MemType::GraphicsWriteCombined, 16, false, true) >> 14 & 3, 1);
    }

    #[test]
    fn host_heap_blocks_are_aligned() {
        let at = alloc(100, MemType::GraphicsCacheable, 8, false).unwrap();
        assert_eq!(at % 256, 0);
    }
}
