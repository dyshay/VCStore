// The object's interface ids and method places follow VIctory (GPL-3.0),
// crates/victory-gpu/src/query.rs at 3126bff1; the rest is new.
//! Query heaps, and the list calls that use them.
//!
//! A query heap holds `count` queries of one family: occlusion (counts or binary),
//! timestamps (the graphics queue's, the copy queue's, the DMA engine's, with or without
//! a sync), pipeline statistics or stream-out statistics. The title begins and ends
//! queries in a list, then resolves a run of them into a buffer: each result is
//! written there contiguously, 8 bytes for occlusion and timestamps, 88 for pipeline
//! statistics, 16 for stream-out statistics, at an offset that is a multiple of 8.
//!
//! **On the host** the results reach title memory as the list's own value writes, at
//! the resolve's place in the list, so the graph orders them and `mem` knows them as
//! named card writes (labels and fills), like every other write a list makes:
//!
//! - a timestamp is the GPU clock read as the queue passes the resolve;
//! - an occlusion count is "visible" (2^20 samples), a binary occlusion 1: nothing the
//!   title culls by them disappears;
//! - statistics are zeros.
//!
//! **Seam**: counting samples needs a host query heap with its begin and end recorded
//! in one host list, and timestamps at each end need a query read at the end's place;
//! both belong to the encoder, which does not carry queries yet. Until then begins and
//! ends record nothing, and resolves write the values above.

use std::sync::Once;

use vcs_gpu_front::events::{self, Event};
use vcs_gpu_front::stream::{self, Call};
use vcs_res::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUERY_HEAP, S_FALSE, Table, This, guid};

pub const QUERY_HEAP_IIDS: [Iid; 4] = [
    // ID3D12QueryHeap.
    guid(0x0d96_58ae, 0xed45, 0x469e, [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4]),
    vcs_res::format::PAGEABLE_IIDS[0],
    vcs_res::format::PAGEABLE_IIDS[1],
    vcs_res::format::PAGEABLE_IIDS[2],
];

/// `D3D12_QUERY_HEAP_DESC`: type, count, node mask.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryHeapDesc {
    pub kind: u32,
    pub count: u32,
    pub nodes: u32,
}

/// The heap families the console has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Occlusion,
    Timestamp,
    PipelineStatistics,
    StreamOutStatistics,
}

impl Family {
    /// The family of a heap type; `None` for a type the console does not have.
    #[must_use]
    pub const fn of_heap(kind: u32) -> Option<Self> {
        match kind {
            // Occlusion, and occlusion without a sync.
            0 | 9 => Some(Self::Occlusion),
            // Timestamps: graphics, copy queue, DMA engine; the last two without a sync.
            1 | 5 | 7 | 10 | 11 => Some(Self::Timestamp),
            2 => Some(Self::PipelineStatistics),
            3 => Some(Self::StreamOutStatistics),
            _ => None,
        }
    }

    /// The family of a query type and the bytes of its result.
    #[must_use]
    pub const fn of_query(kind: u32) -> Option<(Self, u64)> {
        match kind {
            0 | 1 => Some((Self::Occlusion, 8)),
            2 => Some((Self::Timestamp, 8)),
            3 => Some((Self::PipelineStatistics, 88)),
            4..=7 => Some((Self::StreamOutStatistics, 16)),
            _ => None,
        }
    }
}

/// `D3D12_QUERY_TYPE_BINARY_OCCLUSION`.
const BINARY_OCCLUSION: u32 = 1;

/// The count an occlusion query resolves to: as many samples as a large object passes.
pub const VISIBLE_SAMPLES: u64 = 1 << 20;

#[repr(C)]
pub struct QueryHeap {
    object: Object,
    pub desc: QueryHeapDesc,
    pub family: Family,
}

/// Device method `CreateQueryHeap(desc, iid, out)`. A null `out` asks whether the
/// description is valid (`S_FALSE`).
pub extern "system" fn create(_: This, desc: *const QueryHeapDesc, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(family) = Family::of_heap(desc.kind).filter(|_| desc.count > 0) else {
        tracing::warn!(?desc, "a query heap the console would refuse");
        return E_INVALIDARG;
    };
    if out.is_null() && object::is(iid, &QUERY_HEAP_IIDS) {
        return S_FALSE;
    }
    tracing::debug!(?desc, "query heap");
    let heap = Box::new(QueryHeap {
        object: Object::new(&FUNCTIONS),
        desc,
        family,
    });
    object::hand_out(QUERY_HEAP, heap, iid, &QUERY_HEAP_IIDS, out)
}

/// A heap the title passed, or `None` for null.
fn heap_of<'a>(this: This) -> Option<&'a QueryHeap> {
    // SAFETY: the title passes one of our query heaps, or null.
    unsafe { this.cast::<QueryHeap>().as_ref() }
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(QUERY_HEAP, iid, object::is(iid, &QUERY_HEAP_IIDS).then_some(this), out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<QueryHeap>(this)
}

/// `IUnknown` 3, object 4, device child 1.
static FUNCTIONS: Table<16> = {
    let mut f = object::d3d12_object(object::missing_table::<QUERY_HEAP, 16>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::QUERY_HEAP);

/// Whether queries `first..first + count` of type `kind` may be used in `heap`, as the
/// console's runtime checks them; the bytes of one result if so.
fn checked(heap: This, kind: u32, first: u32, count: u32) -> Option<u64> {
    let h = heap_of(heap)?;
    let (family, bytes) = Family::of_query(kind)?;
    let inside = first.checked_add(count).is_some_and(|end| end <= h.desc.count);
    (family == h.family && inside).then_some(bytes)
}

fn refused(what: &'static str, kind: u32, first: u32, count: u32) {
    static SAID: Once = Once::new();
    SAID.call_once(|| tracing::warn!(what, kind, first, count, "a query call the console would refuse: skipped (first of them)"));
}

/// `BeginQuery(heap, type, index)` and `EndQuery`: nothing reaches the host yet (the
/// module's seam); a call the console refuses is logged.
pub fn begin_or_end(heap: This, kind: u32, index: u32) {
    if checked(heap, kind, index, 1).is_none() {
        refused("begin or end", kind, index, 1);
    }
}

/// `EndQuery(heap, type, index)`: as [`begin_or_end`]; an ended timestamp query (the
/// title asks for a clock reading at that place) is counted for the GPU-event census
/// (`vcs_gpu_front::events`).
pub fn end(heap: This, kind: u32, index: u32) {
    begin_or_end(heap, kind, index);
    if matches!(Family::of_query(kind), Some((Family::Timestamp, _))) && checked(heap, kind, index, 1).is_some() {
        events::note(Event::TimestampEnded, 1);
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)` as the list's calls:
/// one value write per timestamp or occlusion query, a zero fill for statistics (the
/// module's documentation). `to` is the destination's address in title memory (the
/// buffer's address plus the offset); `None` for a null buffer.
#[must_use]
pub fn resolve(heap: This, kind: u32, first: u32, count: u32, to: Option<u64>, offset: u64) -> Vec<Call> {
    let (Some(bytes), Some(to)) = (checked(heap, kind, first, count), to) else {
        refused("resolve", kind, first, count);
        return Vec::new();
    };
    if !offset.is_multiple_of(8) {
        refused("resolve at an offset not a multiple of 8", kind, first, count);
        return Vec::new();
    }
    let to = to + offset;
    let label = |at: u64, value: u64, flags: u32| Call::WriteBottom {
        addr: at,
        value,
        wide: true,
        flush: 0,
        flags,
    };
    match Family::of_query(kind).map(|f| f.0) {
        Some(Family::Timestamp) => {
            events::note(Event::TimestampResolved, u64::from(count));
            (0..u64::from(count)).map(|i| label(to + i * 8, 0, stream::WRITE_GPU_TIMESTAMP)).collect()
        }
        Some(Family::Occlusion) => {
            let value = if kind == BINARY_OCCLUSION { 1 } else { VISIBLE_SAMPLES };
            (0..u64::from(count)).map(|i| label(to + i * 8, value, 0)).collect()
        }
        _ if count > 0 => vec![Call::FillMemory {
            dst: to,
            bytes: u64::from(count) * bytes,
            value: 0,
        }],
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make(kind: u32, count: u32) -> This {
        let mut out = std::ptr::null();
        let desc = QueryHeapDesc { kind, count, nodes: 1 };
        assert_eq!(create(std::ptr::null(), &desc, &QUERY_HEAP_IIDS[0], &mut out), object::S_OK);
        out
    }

    /// Every family the console has is made; an unknown type or no queries is refused;
    /// a null out pointer only checks the description.
    #[test]
    fn query_heaps_of_the_consoles_types_are_made() {
        for kind in [0, 1, 2, 3, 5, 7, 9, 10, 11] {
            let h = make(kind, 4);
            assert_eq!(heap_of(h).unwrap().desc.count, 4);
            assert_eq!(release(h), 0);
        }
        let mut out = std::ptr::null();
        for (kind, count) in [(4, 1), (6, 1), (12, 1), (0, 0)] {
            let desc = QueryHeapDesc { kind, count, nodes: 1 };
            assert_eq!(create(std::ptr::null(), &desc, &QUERY_HEAP_IIDS[0], &mut out), E_INVALIDARG, "{kind} {count}");
        }
        let desc = QueryHeapDesc { kind: 1, count: 1, nodes: 1 };
        assert_eq!(create(std::ptr::null(), &desc, &QUERY_HEAP_IIDS[0], std::ptr::null_mut()), S_FALSE);
    }

    /// Timestamps resolve to one GPU clock reading per query, 8 bytes apart from the
    /// buffer's address plus the offset.
    #[test]
    fn timestamps_resolve_to_clock_readings() {
        let h = make(1, 8);
        let calls = resolve(h, 2, 2, 3, Some(0x1000), 0x10);
        let at: Vec<u64> = calls
            .iter()
            .map(|c| match c {
                Call::WriteBottom { addr, wide: true, flags, .. } if *flags == stream::WRITE_GPU_TIMESTAMP => *addr,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(at, vec![0x1010, 0x1018, 0x1020]);
        assert_eq!(release(h), 0);
    }

    /// Ended and resolved timestamp queries reach the GPU-event census; other queries
    /// and ones the console refuses do not (other tests may add to it meanwhile, so only
    /// a lower bound is checked).
    #[test]
    fn timestamp_queries_are_counted() {
        let ts = make(1, 4);
        let occ = make(0, 4);
        let before = events::census();
        end(ts, 2, 0);
        end(ts, 2, 1);
        let _ = resolve(ts, 2, 0, 2, Some(0x1000), 0);
        let after = events::census();
        assert!(after.count(Event::TimestampEnded) >= before.count(Event::TimestampEnded) + 2);
        assert!(after.count(Event::TimestampResolved) >= before.count(Event::TimestampResolved) + 2);
        assert!(after.first_ms(Event::TimestampEnded).is_some());
        assert_eq!(release(ts), 0);
        assert_eq!(release(occ), 0);
    }

    /// Occlusion resolves to "visible": a large count, or 1 for binary queries.
    #[test]
    fn occlusion_resolves_to_visible() {
        let h = make(0, 2);
        assert!(matches!(resolve(h, 0, 0, 1, Some(0x2000), 0)[..], [Call::WriteBottom { addr: 0x2000, value: VISIBLE_SAMPLES, flags: 0, .. }]));
        assert!(matches!(resolve(h, 1, 1, 1, Some(0x2000), 8)[..], [Call::WriteBottom { addr: 0x2008, value: 1, .. }]));
        assert_eq!(release(h), 0);
    }

    /// Statistics resolve to zeros over every result.
    #[test]
    fn statistics_resolve_to_zeros() {
        let h = make(2, 4);
        assert_eq!(resolve(h, 3, 1, 2, Some(0x3000), 0), vec![Call::FillMemory { dst: 0x3000, bytes: 176, value: 0 }]);
        assert_eq!(release(h), 0);
        let h = make(3, 4);
        assert_eq!(resolve(h, 5, 0, 4, Some(0x3000), 0), vec![Call::FillMemory { dst: 0x3000, bytes: 64, value: 0 }]);
        assert_eq!(release(h), 0);
    }

    /// What the console refuses writes nothing: past the heap's end, a type of another
    /// family, a misaligned offset, a null buffer or heap.
    #[test]
    fn refused_resolves_write_nothing() {
        let h = make(1, 4);
        assert!(resolve(h, 2, 3, 2, Some(0x1000), 0).is_empty());
        assert!(resolve(h, 0, 0, 1, Some(0x1000), 0).is_empty());
        assert!(resolve(h, 2, 0, 1, Some(0x1000), 4).is_empty());
        assert!(resolve(h, 2, 0, 1, None, 0).is_empty());
        assert!(resolve(std::ptr::null(), 2, 0, 1, Some(0x1000), 0).is_empty());
        assert_eq!(release(h), 0);
    }
}
