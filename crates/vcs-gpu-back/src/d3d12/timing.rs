//! Timers for the bench (`bench probe-submit`), off unless the bench asks for them.
//!
//! - The time the submitting thread spends inside `ExecuteCommandLists` (and the
//!   signal that follows it), counted always: two relaxed atomic adds and a clock read
//!   per call.
//! - GPU timestamps around every direct and compute list [`Host::open`] gives out, once
//!   [`D3d12Host::time_lists`] is called: a timestamp at the list's start and one at its
//!   end, resolved by the list itself into a readback buffer. Copy lists are not timed
//!   (not every card times copy queues). Each list carries the tag set last with
//!   [`D3d12Host::set_time_tag`] (the bench's frame number), so the card's time can be
//!   cut per frame.
//!
//! [`Host::open`]: crate::Host::open

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;

use super::{D3d12Host, buffer, failed};
use crate::host::{HostError, HostKind, HostQueueId};
use crate::mem_bridge::lock;

/// One timed list: its tag, its kind, and its first and last timestamps (GPU ticks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListTime {
    pub tag: u32,
    pub kind: HostKind,
    pub begin: u64,
    pub end: u64,
}

struct Stamps {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    /// Query slots (two per list).
    capacity: u32,
    next: AtomicU32,
    /// Lists closed: their first slot, tag and kind.
    closed: Mutex<Vec<(u32, u32, HostKind)>>,
}

#[derive(Default)]
pub(super) struct Timers {
    ecl_calls: AtomicU64,
    ecl_ns: AtomicU64,
    stamps: OnceLock<Stamps>,
    tag: AtomicU32,
}

impl Timers {
    pub(super) fn executed(&self, since: Instant) {
        self.ecl_calls.fetch_add(1, Ordering::Relaxed);
        self.ecl_ns.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// The list's first timestamp, if lists are timed: its slot.
    pub(super) fn begin(&self, list: &ID3D12GraphicsCommandList, kind: HostKind) -> Option<u32> {
        let s = self.stamps.get()?;
        if kind == HostKind::Copy {
            return None;
        }
        let slot = s.next.fetch_add(2, Ordering::Relaxed);
        if slot + 2 > s.capacity {
            return None;
        }
        // SAFETY: an open list of ours; a slot of our heap no other list uses.
        unsafe { list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot) };
        Some(slot)
    }

    /// The list's last timestamp and the resolve of both.
    pub(super) fn end(&self, list: &ID3D12GraphicsCommandList, kind: HostKind, slot: Option<u32>) {
        let (Some(s), Some(slot)) = (self.stamps.get(), slot) else {
            return;
        };
        // SAFETY: an open list of ours; its own two slots, resolved into its own 16 bytes
        // of the readback buffer (which stays in the copy-destination state).
        unsafe {
            list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot + 1);
            list.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot, 2, &s.readback, u64::from(slot) * 8);
        }
        lock(&s.closed).push((slot, self.tag.load(Ordering::Relaxed), kind));
    }
}

impl D3d12Host {
    /// Times every direct and compute list opened from now on (module documentation),
    /// for up to `lists` lists. Once per host.
    pub fn time_lists(&self, lists: u32) -> Result<(), HostError> {
        let capacity = lists.saturating_mul(2);
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: capacity,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain object creation.
        unsafe { self.device().CreateQueryHeap(&raw const desc, &raw mut heap) }.map_err(failed("CreateQueryHeap"))?;
        let heap = heap.ok_or(HostError::Unsupported("a timestamp query heap"))?;
        let readback = buffer(self.device(), u64::from(capacity) * 8, D3D12_HEAP_TYPE_READBACK)?;
        let _ = self.timers.stamps.set(Stamps {
            heap,
            readback,
            capacity,
            next: AtomicU32::new(0),
            closed: Mutex::new(Vec::new()),
        });
        Ok(())
    }

    /// The tag lists opened from now on carry.
    pub fn set_time_tag(&self, tag: u32) {
        self.timers.tag.store(tag, Ordering::Relaxed);
    }

    /// Every timed list closed so far, read once the card has run them all.
    #[must_use]
    pub fn list_times(&self) -> Vec<ListTime> {
        let Some(s) = self.timers.stamps.get() else {
            return Vec::new();
        };
        let closed = lock(&s.closed).clone();
        let mut out = Vec::with_capacity(closed.len());
        let mut p = std::ptr::null_mut();
        // SAFETY: our readback buffer, mapped for this read only; its size is `capacity`
        // 64-bit values and every slot read is below it.
        unsafe {
            if s.readback.Map(0, None, Some(&raw mut p)).is_err() {
                return out;
            }
            let words = std::slice::from_raw_parts(p.cast::<u64>(), s.capacity as usize);
            for (slot, tag, kind) in closed {
                let (begin, end) = (words[slot as usize], words[slot as usize + 1]);
                out.push(ListTime { tag, kind, begin, end });
            }
            let none = D3D12_RANGE { Begin: 0, End: 0 };
            s.readback.Unmap(0, Some(&raw const none));
        }
        out
    }

    /// `ExecuteCommandLists` calls so far, and the nanoseconds spent in them.
    #[must_use]
    pub fn ecl_counters(&self) -> (u64, u64) {
        (self.timers.ecl_calls.load(Ordering::Relaxed), self.timers.ecl_ns.load(Ordering::Relaxed))
    }

    /// GPU ticks per second of a queue's timestamps.
    #[must_use]
    pub fn timestamp_frequency(&self, queue: HostQueueId) -> Option<u64> {
        // SAFETY: a queue of ours.
        unsafe { self.raw_queue(queue).GetTimestampFrequency() }.ok()
    }
}
