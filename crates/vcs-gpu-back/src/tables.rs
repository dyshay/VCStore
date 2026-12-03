//! Host tables translated shaders read, kept on the card: the directory of title memory by
//! address ([`crate::directory`]) and the heap's table of strides ([`D3d12Strides`]).
//!
//! Each is a buffer on the card that shaders bind as a root read-only view. Its CPU side
//! says what changed; the changes are copied in on the card's queue at a submission's
//! mapping (`CardShared`'s `map_on`), before the card's signal that the submission's queue
//! waits for, so the submission and everything after it on that queue read them.
//! [`Uploader`] keeps a few lists and upload buffers in turn, so a new upload waits on
//! the CPU only for the one sent [`LISTS`] uploads before.
//!
//! **The table of strides** (`vcs_desc::strides`): a dword per slot of the host's view heap
//! (8 MiB), the stride of the buffer view the slot holds. `desc` marks the 4 KiB blocks
//! whose slots changed (a check at submission, a table made in the ring); only those are
//! sent. A direct slot rewritten while an earlier submission still runs is read by it with
//! its new word, as its descriptor is: the same rule as the heap itself.

use std::sync::Arc;
use std::time::Duration;

// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::d3d12::{buffer, wait_fence};

/// Lists and upload buffers used in turn.
pub const LISTS: usize = 4;

/// One list, its allocator and its upload buffer (persistently mapped).
struct Slot {
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    upload: Option<(ID3D12Resource, u64, *mut u8)>,
    /// The card's fence value after its last copy (0: none).
    done: u64,
}

/// Copies of bytes into buffers of the card on the card's queue (module documentation).
pub(crate) struct Uploader {
    device: ID3D12Device,
    slots: Vec<Slot>,
    next: usize,
}

impl Uploader {
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self, String> {
        let mut slots = Vec::with_capacity(LISTS);
        for _ in 0..LISTS {
            // SAFETY: plain object creation.
            let (alloc, list) = unsafe {
                let alloc: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| format!("CreateCommandAllocator(tables): {e}"))?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None::<&ID3D12PipelineState>)
                    .map_err(|e| format!("CreateCommandList(tables): {e}"))?;
                list.Close().map_err(|e| format!("Close(tables): {e}"))?;
                (alloc, list)
            };
            slots.push(Slot { alloc, list, upload: None, done: 0 });
        }
        Ok(Self { device: device.clone(), slots, next: 0 })
    }

    /// Copies each piece (byte offset in `dst`, bytes) into `dst` on `queue`, whose next
    /// signal of `fence` is `next`.
    pub(crate) fn send(
        &mut self,
        dst: &ID3D12Resource,
        pieces: &[(u64, &[u8])],
        queue: &ID3D12CommandQueue,
        fence: &ID3D12Fence,
        next: u64,
    ) -> Result<(), String> {
        let bytes: u64 = pieces.iter().map(|p| p.1.len() as u64).sum();
        if bytes == 0 {
            return Ok(());
        }
        let device = self.device.clone();
        let s = &mut self.slots[self.next];
        self.next = (self.next + 1) % LISTS;
        // The slot's last copy has run before its list and buffer are used again.
        if s.done > 0 && !wait_fence(fence, s.done, Duration::from_secs(10)).map_err(|e| e.to_string())? {
            return Err("an earlier upload of a host table did not finish in time".into());
        }
        if s.upload.as_ref().is_none_or(|u| u.1 < bytes) {
            let size = bytes.next_power_of_two().max(64 << 10);
            let up = buffer(&device, size, D3D12_HEAP_TYPE_UPLOAD).map_err(|e| e.to_string())?;
            let mut mapped = std::ptr::null_mut();
            // SAFETY: an upload buffer of ours, mapped for its life.
            unsafe { up.Map(0, None, Some(&raw mut mapped)) }.map_err(|e| format!("Map: {e}"))?;
            s.upload = Some((up, size, mapped.cast()));
        }
        let Some((up, _, mapped)) = &s.upload else { return Err("no upload buffer".into()) };
        // SAFETY: the mapping holds `bytes` at least; the list and its allocator are idle
        // (waited for above); buffers of ours.
        unsafe {
            let mut at = 0u64;
            s.alloc.Reset().map_err(|e| format!("Reset: {e}"))?;
            s.list.Reset(&s.alloc, None::<&ID3D12PipelineState>).map_err(|e| format!("Reset: {e}"))?;
            for &(off, data) in pieces {
                std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.add(at as usize), data.len());
                s.list.CopyBufferRegion(dst, off, up, at, data.len() as u64);
                at += data.len() as u64;
            }
            s.list.Close().map_err(|e| format!("Close: {e}"))?;
            queue.ExecuteCommandLists(&[s.list.cast::<ID3D12CommandList>().ok()]);
        }
        s.done = next;
        Ok(())
    }
}

/// Where the table of strides' changes come from: `desc`'s heap, which marks the slots it
/// writes (`vcs_desc::DescHeap::strides_mut`).
pub trait StrideSource: Send + Sync {
    /// The runs of slots changed since the last call: (first slot, their words).
    fn take_strides(&self) -> Vec<(u32, Vec<u32>)>;
}

/// Where the directory's pages closed to stores come from: `mem`'s attributes (the ranges
/// the title made GPU read-only), with `VCSTORE_DIRECTORY_STORES=1`.
pub trait ReadOnlySource: Send + Sync {
    /// The ranges the title made GPU read-only, if they changed since the last call.
    fn read_only(&self) -> Option<Vec<vcs_mem::Span>>;
}

/// The table of strides on the card (module documentation).
pub(crate) struct D3d12Strides {
    buffer: ID3D12Resource,
    source: Arc<dyn StrideSource>,
    up: Uploader,
}

impl D3d12Strides {
    pub(crate) fn new(device: &ID3D12Device, source: Arc<dyn StrideSource>) -> Result<Self, String> {
        let buffer = buffer(device, u64::from(vcs_desc::strides::STRIDE_SLOTS) * 4, D3D12_HEAP_TYPE_DEFAULT)
            .map_err(|e| format!("the table of strides: {e}"))?;
        Ok(Self { buffer, source, up: Uploader::new(device)? })
    }

    /// Its host address, for a root read-only view.
    pub(crate) fn address(&self) -> u64 {
        // SAFETY: a query of a buffer of ours.
        unsafe { self.buffer.GetGPUVirtualAddress() }
    }

    /// The changes since the last call (empty: nothing to send).
    pub(crate) fn changes(&self) -> Vec<(u32, Vec<u32>)> {
        self.source.take_strides()
    }

    /// Sends `changes` on `queue`, whose next signal of `fence` is `next`.
    pub(crate) fn send(&mut self, changes: &[(u32, Vec<u32>)], queue: &ID3D12CommandQueue, fence: &ID3D12Fence, next: u64) -> Result<(), String> {
        let pieces: Vec<(u64, &[u8])> = changes
            .iter()
            .map(|(first, words)| {
                // SAFETY: plain integers viewed as bytes.
                let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
                (u64::from(*first) * 4, bytes)
            })
            .collect();
        self.up.send(&self.buffer, &pieces, queue, fence, next)
    }
}

#[cfg(test)]
mod tests;
