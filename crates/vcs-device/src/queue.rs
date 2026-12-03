// The object layout and method places follow VIctory (GPL-3.0),
// crates/victory-gpu/src/queue.rs at 3126bff1; the rest is new.
//! Command queues: the title's submissions, fence calls and presents, handed to the
//! front ([`crate::front::StreamFront`]) in the order the title makes them.
//!
//! - `ExecuteCommandLists`: each list's stream is decoded by `gpu-front` into the work
//!   graph's commands (on the title's thread for now; The design moves it to the
//!   workers).
//! - `Signal`: the graph's signal, with the address of the fence's value, which the back
//!   end writes when the queue passes it.
//! - `Wait`: a memory wait on the fence's value (greater or equal) in a list of its own:
//!   a fence may be moved by the CPU or by another queue's signal or value write, and
//!   memory waits are met by any of them.
//! - `PresentX`: the planes, closing a frame.

use std::sync::{Arc, Mutex, PoisonError};

use vcs_gpu_front::events::{self, Event};
use vcs_gpu_front::stream::{self, Call as ListCall};
use vcs_graph::{
    Call, Front, Placement, Plane, PresentFlags, Queue, QueueDesc, QueueKind, QueuePriority, QueueSet, Rect, Scaling, Subresource,
    SyncFlags,
};
use vcs_res::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};

use crate::page_pool::{self, Batch, Range};
use crate::{fence, list, resource};

pub const QUEUE_IIDS: [Iid; 4] = [
    guid(0x0ec8_70a6, 0x5d7e, 0x4c22, [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed]),
    vcs_res::format::PAGEABLE_IIDS[0],
    vcs_res::format::PAGEABLE_IIDS[1],
    vcs_res::format::PAGEABLE_IIDS[2],
];

/// `D3D12_COMMAND_QUEUE_DESC`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueueDesc0 {
    pub kind: u32,
    pub priority: i32,
    pub flags: u32,
    pub nodes: u32,
}

/// The console's queue description: type, flags, then the hardware pipe (or DMA engine)
/// and the queue on it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QueueDescX {
    pub kind: u32,
    pub flags: u32,
    pub engine_or_pipe: u32,
    pub queue: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct CommandQueue {
    object: Object,
    kind: u32,
    desc: QueueDesc0,
    queue: Queue,
}
const _: () = assert!(std::mem::offset_of!(CommandQueue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a CommandQueue {
    // SAFETY: the title passes one of our queues.
    unsafe { &*this.cast::<CommandQueue>() }
}

/// The title's queues, checked as the console checks them; compute queues numbered in
/// creation order.
struct Queues {
    set: Option<QueueSet>,
    compute: u8,
}

static QUEUES: Mutex<Queues> = Mutex::new(Queues { set: None, compute: 0 });

/// The graph's queue for a new queue of type `kind` on `pipe` and `slot`, declared to the
/// front; `None` (and logged) where the console would refuse it.
fn place(kind: u32, pipe: u8, slot: u8, priority: QueuePriority) -> Option<Queue> {
    let mut qs = QUEUES.lock().unwrap_or_else(PoisonError::into_inner);
    let queue = match kind {
        0 => Queue::GRAPHICS,
        2 => Queue::new(QueueKind::Compute, qs.compute),
        3 => Queue::COPY,
        _ => return None,
    };
    let desc = QueueDesc {
        queue,
        pipe,
        slot,
        priority,
    };
    if let Err(e) = qs.set.get_or_insert_with(QueueSet::new).declare(desc) {
        tracing::error!(%e, kind, pipe, slot, "queue refused as the console refuses it");
        return None;
    }
    if kind == 2 {
        qs.compute += 1;
    }
    crate::layer().front.declare_queue(desc);
    Some(queue)
}

fn make(desc: QueueDesc0, pipe: u8, slot: u8, iid: *const Iid, out: *mut This) -> HRESULT {
    let Some(q) = place(desc.kind, pipe, slot, QueuePriority::from_flags(desc.flags)) else {
        return E_INVALIDARG;
    };
    tracing::info!(?desc, queue = ?q, pipe, slot, "command queue");
    let queue = Box::new(CommandQueue {
        object: Object::new(&FUNCTIONS),
        kind: desc.kind,
        desc,
        queue: q,
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// Device method `CreateCommandQueue(desc, iid, out)`: compute queues take the next slot
/// of pipe 0.
pub extern "system" fn create(_: This, desc: *const QueueDesc0, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&d) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let slot = if d.kind == 2 {
        QUEUES.lock().unwrap_or_else(PoisonError::into_inner).compute
    } else {
        0
    };
    make(d, 0, slot, iid, out)
}

/// Device method `CreateCommandQueueX(desc, iid, out)`: the queue on the console's pipe
/// and slot, its priority in flag bits 24-27.
pub extern "system" fn create_x(_: This, desc: *const QueueDescX, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&d) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let (pipe, slot) = if d.kind == 2 { (d.engine_or_pipe as u8, d.queue as u8) } else { (0, 0) };
    make(
        QueueDesc0 {
            kind: d.kind,
            flags: d.flags,
            ..QueueDesc0::default()
        },
        pipe,
        slot,
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(QUEUE, iid, object::is(iid, &QUEUE_IIDS).then_some(this), out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<CommandQueue>(this)
}

fn front() -> &'static Arc<crate::StreamFront> {
    &crate::layer().front
}

extern "system" fn execute(this: This, count: u32, lists: *const This) {
    let _timed = crate::timing::Timed::new("queue ExecuteCommandLists");
    if lists.is_null() || count == 0 {
        return;
    }
    // SAFETY: the title passes `count` lists.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    submit(queue(this).queue, lists, None);
}

/// Closed lists go as one submission; a list still open (executed before its close)
/// goes as an open list whose commands follow with its kickoffs and close.
fn submit(q: Queue, lists: &[This], token: Option<u64>) {
    let mut closed = Vec::new();
    for &l in lists {
        match list::submitted(l, q) {
            list::Submitted::Closed(built) => closed.push(built),
            list::Submitted::Open(calls) => {
                if !closed.is_empty() {
                    front().call(Call::Execute {
                        queue: q,
                        lists: std::mem::take(&mut closed),
                        token,
                    });
                }
                for c in calls {
                    front().call(c);
                }
            }
            list::Submitted::Nothing => {}
        }
    }
    if !closed.is_empty() {
        front().call(Call::Execute { queue: q, lists: closed, token });
    }
}

/// `ExecuteCommandLists2X(count, lists, token, flags)`: the token and flags (chaining,
/// switch-buffer insertion) change nothing for the host.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, token: u64, _flags: u32) {
    let _timed = crate::timing::Timed::new("queue ExecuteCommandLists2X");
    if lists.is_null() || count == 0 {
        return;
    }
    // SAFETY: the title passes `count` lists.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    let token = (token != 0 && queue(this).queue == Queue::GRAPHICS).then_some(token);
    submit(queue(this).queue, lists, token);
}

extern "system" fn signal(this: This, f: This, value: u64) -> HRESULT {
    let _timed = crate::timing::Timed::new("queue Signal");
    let Some(f) = fence::of(f) else {
        return E_INVALIDARG;
    };
    front().call(Call::Signal {
        queue: queue(this).queue,
        fence: f.id,
        value,
        addr: Some(f.value_at),
        sync: SyncFlags::NONE,
    });
    S_OK
}

extern "system" fn signal_x(this: This, f: This, value: u64, _flush: u32) -> HRESULT {
    signal(this, f, value)
}

extern "system" fn signal2_x(this: This, f: This, value: u64, _bottom: *const u8, _top: *const u8) -> HRESULT {
    signal(this, f, value)
}

/// D3D12's comparison "greater or equal".
const GREATER_EQUAL: u32 = 7;

extern "system" fn wait(this: This, f: This, value: u64) -> HRESULT {
    let _timed = crate::timing::Timed::new("queue Wait");
    let Some(f) = fence::of(f) else {
        return E_INVALIDARG;
    };
    if front().completes_at_once() {
        return S_OK;
    }
    let mut words = Vec::new();
    stream::put(
        &mut words,
        &ListCall::Wait64 {
            addr: f.value_at,
            compare: GREATER_EQUAL,
            reference: value,
            flags: 0,
        },
    );
    let built = vcs_gpu_front::build(&words, &*crate::layer().registry);
    front().call(Call::Execute {
        queue: queue(this).queue,
        lists: vec![built.list],
        token: None,
    });
    S_OK
}

extern "system" fn wait_x(this: This, f: This, value: u64, _top: *const u8) -> HRESULT {
    wait(this, f, value)
}

/// The host's performance counter stands for the GPU clock.
/// The queues' clock: the one GPU and system clock labels land
/// (`vcs_gpu_back::d3d12::clock_reading`), so the title's calibration and its labels agree.
fn counter() -> u64 {
    vcs_gpu_back::d3d12::clock_reading(vcs_graph::TimeSource::Gpu)
}

extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    let mut f = 0i64;
    // SAFETY: an out-parameter.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&raw mut f) };
    // SAFETY: the title passes room for the frequency (null is tolerated).
    match unsafe { out.as_mut() } {
        Some(o) => {
            *o = f as u64;
            S_OK
        }
        None => E_INVALIDARG,
    }
}

extern "system" fn clock_calibration(_: This, gpu: *mut u64, cpu: *mut u64) -> HRESULT {
    // SAFETY: the title passes room for both (null is tolerated).
    let (Some(g), Some(c)) = (unsafe { gpu.as_mut() }, unsafe { cpu.as_mut() }) else {
        return E_INVALIDARG;
    };
    let now = counter();
    (*g, *c) = (now, now);
    S_OK
}

extern "system" fn suspend_x(_: This, _flags: u32) -> HRESULT {
    S_OK
}

extern "system" fn resume_x(_: This) -> HRESULT {
    S_OK
}

extern "system" fn kickoff_x(_: This) {}

extern "system" fn desc(this: This, out: *mut QueueDesc0) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// `CopyPageMappingsX(destination, count, ranges, pool, pool pages, flags)`: pool pages
/// mapped at the destination ([`page_pool`]).
extern "system" fn copy_page_mappings(this: This, destination: u64, count: u32, ranges: *const Range, pool: u64, pool_pages: u32, flags: u32) -> HRESULT {
    events::note(Event::PageCopy, 1);
    let ranges = page_pool::ranges(ranges, count);
    page_pool::copy(queue(this).desc.kind, &[(destination, ranges)], pool, pool_pages, flags)
}

/// `ClearPageMappingsX(destination, pages, flags)`: a copy of one range of no pages.
extern "system" fn clear_page_mappings(this: This, destination: u64, pages: u32, flags: u32) -> HRESULT {
    events::note(Event::PageClear, 1);
    if pages == 0 {
        return E_INVALIDARG;
    }
    let null = [Range { kind: 2, start: 0, count: pages }];
    page_pool::copy(queue(this).desc.kind, &[(destination, &null)], 0, 0, flags)
}

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: the batches' copies
/// in order, checked as one ([`page_pool`]).
extern "system" fn copy_page_mappings_batch(this: This, count: u32, batches: *const Batch, pool: u64, pool_pages: u32, flags: u32) -> HRESULT {
    events::note(Event::PageBatch, 1);
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batches = if count == 0 {
        &[][..]
    } else {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    };
    let all: Vec<(u64, &[Range])> = batches.iter().map(|b| (b.destination, page_pool::ranges(b.ranges, b.count))).collect();
    page_pool::copy(queue(this).desc.kind, &all, pool, pool_pages, flags)
}

/// `UpdateTileMappings(resource, regions, …)`: a reserved resource's tile mappings
/// changed at the call's place on the queue. Not carried yet: counted for the GPU-event
/// census (`vcs_gpu_front::events`), nothing else, as when the slot was empty.
extern "system" fn update_tile_mappings(_: This, _resource: This, _regions: u32) {
    events::note(Event::TileUpdate, 1);
}

/// `CopyTileMappings(destination, …, source, …)`: not carried yet, counted
/// ([`update_tile_mappings`]).
extern "system" fn copy_tile_mappings(_: This, _destination: This) {
    events::note(Event::TileCopy, 1);
}

/// `D3D12XBOX_PRESENT_PLANE_PARAMETERS`.
#[repr(C)]
struct PlaneParams {
    token: u64,
    count: u32,
    resources: *const This,
    source_rects: *const [i32; 4],
    destination: *const [f32; 4],
    color_space: u32,
    filter: u32,
    extended_count: u32,
    extended: *const u8,
    flags: u32,
}
const _: () = assert!(size_of::<PlaneParams>() == 72);

/// A destination inside the screen, with an area; else the whole screen.
fn placement(d: [f32; 4]) -> Placement {
    let ok = d.iter().all(|v| (0.0..=1.0).contains(v)) && d[0] < d[2] && d[1] < d[3];
    if ok {
        Placement {
            left: d[0],
            top: d[1],
            right: d[2],
            bottom: d[3],
        }
    } else {
        Placement::FULL
    }
}

/// `D3D12XBOX_PRESENT_PARAMETERS`.
#[repr(C)]
struct PresentParams {
    immediate_threshold: f32,
    views: u32,
    extended_count: u32,
    extended: *const u8,
    flags: u32,
}

/// `DXGI_ERROR_WAS_STILL_DRAWING`.
const STILL_DRAWING: HRESULT = 0x887A_000A_u32 as i32;

/// `PresentX(count, planes, parameters)`: zero planes blank the display. The pacer
/// checks it first (tokens in order, "still drawing" for do-not-wait).
extern "system" fn present(this: This, count: u32, planes: *const PlaneParams, params: *const PresentParams) -> HRESULT {
    let _timed = crate::timing::Timed::new("queue PresentX");
    if count > 2 || (count > 0 && planes.is_null()) {
        return E_INVALIDARG;
    }
    let given = if count == 0 {
        &[][..]
    } else {
        // SAFETY: the title passes `count` planes.
        unsafe { std::slice::from_raw_parts(planes, count as usize) }
    };
    let mut out = Vec::new();
    for p in given {
        if p.count == 0 || p.resources.is_null() {
            continue;
        }
        // SAFETY: the title passes `count` resources; the first is shown.
        let r = unsafe { *p.resources };
        let Some((id, width, height)) = resource::shown(r) else {
            continue;
        };
        // SAFETY: the title passes a rectangle per resource when it passes any.
        let rect = (!p.source_rects.is_null()).then(|| unsafe { *p.source_rects });
        let source = match rect {
            Some([l, t, r, b]) if l >= 0 && t >= 0 && l < r && t < b && r as u32 <= width && b as u32 <= height => Rect {
                left: l as u32,
                top: t as u32,
                right: r as u32,
                bottom: b as u32,
            },
            _ => Rect {
                left: 0,
                top: 0,
                right: width,
                bottom: height,
            },
        };
        // SAFETY: as for the rectangles.
        let dest = (!p.destination.is_null()).then(|| unsafe { *p.destination });
        out.push(Plane {
            sub: Subresource::new(id.0, 0),
            source,
            placement: dest.map_or(Placement::FULL, placement),
            scaling: Scaling::Default,
            token: p.token,
        });
    }
    // SAFETY: the title passes its parameters or null.
    let flags = PresentFlags(unsafe { params.as_ref() }.map_or(0, |p| p.flags));
    // The console's cadence: a frame begun early waits for its origin, and presents
    // without a token flip at most once an interval.
    crate::frame::pace_present(&out, flags);
    if let Err(refusal) = crate::frame::admit_present(&out, flags) {
        // "Still drawing" is an answer a "do not wait" present expects; any other refusal
        // means the title's frame is not shown: said once, then at debug.
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let still = matches!(refusal, vcs_gpu_back::pacing::PresentRefusal::StillDrawing);
        if !still && !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(?refusal, "present refused by the pacer: the frame is not shown (first of them)");
        } else {
            tracing::debug!(?refusal, "present refused by the pacer");
        }
        return if matches!(refusal, vcs_gpu_back::pacing::PresentRefusal::StillDrawing) { STILL_DRAWING } else { E_INVALIDARG };
    }
    front().call(Call::Present {
        queue: queue(this).queue,
        planes: out,
        flags,
    });
    crate::frame::presented();
    S_OK
}

/// `IUnknown` 3, object 4, device child 1, then the queue's 30 (the console's among them).
static FUNCTIONS: Table<46> = {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 46>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = update_tile_mappings as *const (); // 0x40 UpdateTileMappings
    f[9] = copy_tile_mappings as *const (); // 0x48 CopyTileMappings
    f[10] = execute as *const (); // 0x50 ExecuteCommandLists
    f[16] = signal as *const (); // 0x80 Signal
    f[17] = wait as *const (); // 0x88 Wait
    f[18] = timestamp_frequency as *const (); // 0x90
    f[19] = clock_calibration as *const (); // 0x98
    f[23] = suspend_x as *const (); // 0xb8 SuspendX
    f[24] = resume_x as *const (); // 0xc0 ResumeX
    f[25] = signal_x as *const (); // 0xc8 SignalX
    f[27] = kickoff_x as *const (); // 0xd8 KickoffX
    f[28] = desc as *const (); // 0xe0 GetDesc
    f[29] = copy_page_mappings as *const (); // 0xe8 CopyPageMappingsX
    f[30] = clear_page_mappings as *const (); // 0xf0 ClearPageMappingsX
    f[31] = copy_page_mappings_batch as *const (); // 0xf8 CopyPageMappingsBatchX
    f[32] = present as *const (); // 0x100 PresentX
    f[34] = signal2_x as *const (); // 0x110 Signal2X
    f[35] = execute_x as *const (); // 0x118 ExecuteCommandLists2X
    f[37] = wait_x as *const (); // 0x128 WaitX
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::QUEUE);

#[cfg(test)]
mod tests {
    use super::*;

    /// The clock GPU and system clock labels land is the one the title is told about: a
    /// label's reading falls between two calibrations' GPU halves, which count at the
    /// queues' timestamp frequency (#175).
    #[test]
    fn clock_labels_land_on_the_clock_the_title_calibrates() {
        let (mut g0, mut c0, mut g1, mut c1, mut f) = (0u64, 0u64, 0u64, 0u64, 0u64);
        assert_eq!(timestamp_frequency(std::ptr::null(), &raw mut f), S_OK);
        assert_eq!(clock_calibration(std::ptr::null(), &raw mut g0, &raw mut c0), S_OK);
        let gpu = vcs_gpu_back::d3d12::clock_reading(vcs_graph::TimeSource::Gpu);
        let system = vcs_gpu_back::d3d12::clock_reading(vcs_graph::TimeSource::System);
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(clock_calibration(std::ptr::null(), &raw mut g1, &raw mut c1), S_OK);
        assert!((g0..=g1).contains(&gpu), "a GPU clock label {gpu} outside {g0}..={g1}");
        assert!((c0..=c1).contains(&system), "a system clock label {system} outside {c0}..={c1}");
        // 20 ms at the reported frequency, give or take the sleep's slack.
        let ms = (g1 - g0) * 1000 / f;
        assert!((15..2000).contains(&ms), "{ms} ms on the queues' clock for a 20 ms sleep");
    }

    #[test]
    fn queues_take_their_graph_queue_and_read_their_type() {
        let desc = QueueDesc0 {
            kind: 3,
            ..QueueDesc0::default()
        };
        let mut q = std::ptr::null();
        assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 3);
        assert_eq!(queue(q).queue, Queue::COPY);
        assert_eq!(release(q), 0);
        let bad = QueueDesc0 {
            kind: 9,
            ..QueueDesc0::default()
        };
        assert_eq!(create(std::ptr::null(), &bad, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    /// The page-mapping copies sit at the console's places: a batch on the copy queue
    /// from a registered pool reaches the mapper; a clear of no pages is refused.
    #[test]
    fn page_mapping_copies_sit_at_their_places() {
        // A copy queue of its own (the set takes one, which another test may hold).
        let desc = QueueDesc0 { kind: 3, ..QueueDesc0::default() };
        let held = Box::new(CommandQueue { object: Object::new(&FUNCTIONS), kind: 3, desc, queue: Queue::COPY });
        let q: This = std::ptr::from_ref(&*held).cast();
        let at = |offset: usize| FUNCTIONS.0[offset / 8];
        let mut h = 0usize;
        let pool = 0x60_0000_0000;
        assert_eq!(page_pool::register(std::ptr::null(), pool, 2, &mut h), S_OK);
        let before = events::census();
        let ranges = [Range { kind: 1, start: 1, count: 2 }];
        let batch = [Batch { destination: 0x70_0000_0000, count: 1, ranges: ranges.as_ptr() }];
        type CopyBatch = extern "system" fn(This, u32, *const Batch, u64, u32, u32) -> HRESULT;
        // SAFETY: the slot's signature.
        let copy: CopyBatch = unsafe { std::mem::transmute(at(0xf8)) };
        assert_eq!(copy(q, 1, batch.as_ptr(), pool, 2, 0), S_OK);
        let p = page_pool::PAGE;
        assert_eq!(page_pool::tests::mapped(), vec![(0x70_0000_0000, pool + p, p), (0x70_0000_0000 + p, pool + p, p)]);
        type Clear = extern "system" fn(This, u64, u32, u32) -> HRESULT;
        // SAFETY: the slot's signature.
        let clear: Clear = unsafe { std::mem::transmute(at(0xf0)) };
        assert_eq!(clear(q, 0x70_0000_0000, 0, 0), E_INVALIDARG);
        assert_eq!(clear(q, 0x70_0000_0000, 1, 0), S_OK);
        assert_eq!(page_pool::tests::mapped(), vec![(0x70_0000_0000, 0, p)]);
        assert_eq!(at(0xe8), copy_page_mappings as *const ());
        assert_eq!(page_pool::unregister(std::ptr::null(), h), S_OK);
        // The census counts them (other tests may add to it meanwhile).
        let after = events::census();
        let grew = |e: Event| after.count(e) - before.count(e);
        assert!(grew(Event::PageBatch) >= 1);
        assert!(grew(Event::PageClear) >= 2, "a refused clear is still a call");
        assert!(grew(Event::PageRange) >= 2, "the batch's range and the clear's");
        assert!(grew(Event::PageChanged) >= 3, "two pages copied, one cleared");
        assert!(after.first_ms(Event::PageBatch).is_some());
    }

    /// The tile-mapping slots are answered and counted, and change nothing.
    #[test]
    fn tile_mapping_calls_are_counted() {
        let at = |offset: usize| FUNCTIONS.0[offset / 8];
        assert_eq!(at(0x40), update_tile_mappings as *const ());
        assert_eq!(at(0x48), copy_tile_mappings as *const ());
        let before = events::census();
        update_tile_mappings(std::ptr::null(), std::ptr::null(), 1);
        copy_tile_mappings(std::ptr::null(), std::ptr::null());
        let after = events::census();
        assert!(after.count(Event::TileUpdate) > before.count(Event::TileUpdate));
        assert!(after.count(Event::TileCopy) > before.count(Event::TileCopy));
    }

    #[test]
    fn placements_outside_the_screen_show_it_whole() {
        assert!((placement([0.0, 0.0, 0.5, 1.0]).right - 0.5).abs() < f32::EPSILON);
        assert_eq!(placement([0.0, 0.0, 1.5, 1.0]), Placement::FULL);
        assert_eq!(placement([0.5, 0.0, 0.5, 1.0]), Placement::FULL);
    }
}
