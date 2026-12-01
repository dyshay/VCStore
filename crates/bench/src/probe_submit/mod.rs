//! `bench probe-submit`: how fast the submission path is, on synthetic frames shaped
//! like the title's, through the real parts:
//!
//! 1. **The title's thread** writes each call's constants into title memory, records
//!    console-style list calls into each list's stream (`vcs-gpu-front`'s `stream::put`,
//!    what the device layer's list methods do), and at each `ExecuteCommandLists`
//!    decodes the list's whole stream (`vcs_gpu_front::build`, which the device layer
//!    runs in that call) and hands the call to a front that behaves as
//!    `vcs-device`'s `StreamFront` (frames end at the title's present; the frame thread
//!    takes what is waiting when it asks).
//! 2. **The frame thread** runs `vcs-graph`'s runner as `vcstore run`'s frame thread
//!    does (push, pump 1 ms, flush): it is the submitting thread. Workers translate
//!    segments into Direct3D 12 lists (`vcs-gpu-back`'s `Recorder` with
//!    `vcs-gpu-front`'s encoder over `D3d12Commands`).
//! 3. **The back end** (`vcs-gpu-back`) runs them on a real device, with `mem`'s
//!    stagings copied before each segment and labels landed by its lander; memory waits
//!    go the CPU path (`vcstore run`'s `CpuWaits`).
//! 4. **`mem`** is "always copy" or `ClassMem` with the Windows guards, over real pages
//!    of this process, with the program's card side (its copy kept in RAM) and the
//!    back end's uploads to the card.
//!
//! Measured per frame, after a warm-up: busy time per thread (CPU cycles, so waiting is
//! not counted), time in the worker translations, in `ExecuteCommandLists`, in `mem`'s
//! staging and landing, the card's busy and idle time (timestamps around every list),
//! and counts. One variant per process (the fault handler takes one `mem`); `--all`
//! runs every preset with both `mem`s, each in a child process.

mod card;
mod rig;
pub mod threads;
pub mod timeline;
mod waits;
pub mod workload;

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use vcs_gpu_back::d3d12::D3d12Host;
use vcs_gpu_back::{Backend, BackendConfig, BackendCounters, MemBridge, MemUse, Recorder, ResKind};
use vcs_gpu_front::FrontEncoder;
use vcs_gpu_front::d3d12::D3d12Commands;
use vcs_graph::{
    Call, FenceId, Frame, Plane, Queue, QueueDesc, ResourceId, Runner, SegmentWork, State, SyncFlags,
    TimeSource, Translator, WriteLabel,
};
use vcs_mem::Class;

pub use rig::MemKind;
use threads::{Role, Threads};
use workload::{Layout, Plan, Shape, Step};

use crate::stats::percentile_sorted;

/// The probe's settings.
#[derive(Clone, Debug)]
pub struct Options {
    pub preset: String,
    pub shape: Shape,
    pub mem: MemKind,
    /// `mem`'s card side: the probe's lean one (default), or the program's in RAM.
    pub lean: bool,
    /// Spans merged per segment before `mem` (an experiment, bench only).
    pub coalesce: bool,
    pub frames: u32,
    pub warmup: u32,
    pub workers: usize,
    pub out: Option<PathBuf>,
    /// Every preset with both `mem`s, each in a child process.
    pub all: bool,
    /// The workload options given on the command line (`--draws`, `--target`, ...), as
    /// given: `--all` passes them to every child, on top of its preset.
    pub overrides: Vec<String>,
}

impl Options {
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut preset = "outdoor".to_owned();
        let mut mem = MemKind::Copy;
        let mut frames = 600;
        let mut warmup = 120;
        let mut workers = vcs_graph::Config::default().workers;
        let mut out = None;
        let mut all = false;
        let mut lean = true;
        let mut coalesce = false;
        let mut set: Vec<(String, u32)> = Vec::new();
        let mut overrides = Vec::new();
        let (mut preset_given, mut mem_given) = (false, false);
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
            let num = |v: String| v.parse::<u32>().map_err(|_| format!("{a}: not a number: {v}"));
            match a.as_str() {
                "--preset" => {
                    preset = val()?;
                    preset_given = true;
                }
                "--mem" => {
                    mem_given = true;
                    mem = match val()?.as_str() {
                        "copy" => MemKind::Copy,
                        "classes" => MemKind::Classes,
                        v => return Err(format!("--mem copy|classes, not {v}")),
                    }
                }
                "--frames" => frames = num(val()?)?,
                "--warmup" => warmup = num(val()?)?,
                "--workers" => workers = num(val()?)? as usize,
                "--out" => out = Some(PathBuf::from(val()?)),
                "--all" => all = true,
                "--coalesce" => coalesce = true,
                "--target" => {
                    let v = val()?;
                    let (w, h) = v.split_once('x').ok_or(format!("--target WxH, not {v}"))?;
                    set.push(("--width".into(), num(w.to_owned())?));
                    set.push(("--height".into(), num(h.to_owned())?));
                    overrides.extend([a.clone(), v]);
                }
                "--card" => {
                    lean = match val()?.as_str() {
                        "lean" => true,
                        "ram" => false,
                        v => return Err(format!("--card lean|ram, not {v}")),
                    }
                }
                "--draws" | "--dispatches" | "--lists" | "--compute-queues" | "--uploads" | "--in-flight" => {
                    let v = val()?;
                    set.push((a.clone(), num(v.clone())?));
                    overrides.extend([a.clone(), v]);
                }
                _ => return Err(format!("unknown option {a}")),
            }
        }
        if all && (preset_given || mem_given) {
            return Err("--all runs every preset with both mems: it cannot take --preset or --mem".to_owned());
        }
        let mut shape = Shape::preset(&preset).ok_or(format!("--preset light|town|outdoor, not {preset}"))?;
        for (k, v) in set {
            match k.as_str() {
                "--draws" => shape.draws = v,
                "--dispatches" => shape.dispatches = v,
                "--lists" => shape.lists = v.max(3),
                "--compute-queues" => shape.compute_queues = v.clamp(1, 6),
                "--uploads" => shape.uploads = v,
                "--width" => shape.width = v.max(16),
                "--height" => shape.height = v.max(16),
                _ => shape.in_flight = v.max(1),
            }
        }
        Ok(Self {
            preset,
            shape,
            mem,
            lean,
            coalesce,
            frames: frames.max(1),
            warmup,
            workers: workers.max(1),
            out,
            all,
            overrides,
        })
    }
}

// --- Timers around the real parts --------------------------------------------------------

const SLOTS: usize = 64;

/// The recorder, timed per worker thread.
struct TimedTranslator<T> {
    inner: T,
    ns: [AtomicU64; SLOTS],
    next: AtomicUsize,
    threads: Arc<Threads>,
}

thread_local! {
    static SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

impl<T: Translator> Translator for TimedTranslator<T> {
    type Buffer = T::Buffer;

    fn translate(&self, work: &SegmentWork<'_>) -> T::Buffer {
        let slot = SLOT.with(|s| {
            if s.get() == usize::MAX {
                s.set(self.next.fetch_add(1, Ordering::Relaxed) % SLOTS);
                self.threads.register(Role::Worker);
            }
            s.get()
        });
        let t = Instant::now();
        let out = self.inner.translate(work);
        self.ns[slot].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    fn compose(&self, queue: Queue, planes: &[Plane]) -> T::Buffer {
        self.inner.compose(queue, planes)
    }
}

/// `mem`'s bridge, timed: staging (on the submitting thread) and landing (on the lander).
struct TimedBridge<B> {
    inner: B,
    submit_ns: AtomicU64,
    passed_ns: AtomicU64,
    lander: AtomicBool,
    threads: Arc<Threads>,
    /// `--coalesce`: a segment's spans sorted and merged before `mem` sees them (an
    /// experiment: what one span per range instead of one per work saves).
    coalesce: bool,
    /// Spans handed to `mem` (reads, writes, unnamed), summed.
    spans: AtomicU64,
}

/// `spans` sorted, overlapping or touching ones merged.
fn merged(spans: &[vcs_mem::Span]) -> Vec<vcs_mem::Span> {
    let mut v = spans.to_vec();
    v.sort_unstable();
    let mut out: Vec<vcs_mem::Span> = Vec::with_capacity(v.len());
    for s in v {
        match out.last_mut() {
            Some(l) if s.start <= l.end => l.end = l.end.max(s.end),
            _ => out.push(s),
        }
    }
    out
}

impl<B: MemBridge> MemBridge for TimedBridge<B> {
    fn submit(&self, seq: u64, memory: &MemUse, labels: &[WriteLabel]) -> Vec<Arc<vcs_mem::Staging>> {
        let t = Instant::now();
        let coalesced;
        let memory = if self.coalesce {
            coalesced = MemUse {
                reads: merged(&memory.reads),
                writes: merged(&memory.writes),
                unnamed: merged(&memory.unnamed),
            };
            &coalesced
        } else {
            memory
        };
        let n = memory.reads.len() + memory.writes.len() + memory.unnamed.len();
        self.spans.fetch_add(n as u64, Ordering::Relaxed);
        let out = self.inner.submit(seq, memory, labels);
        self.submit_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        out
    }

    fn passed(&self, seq: u64, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64) {
        if !self.lander.swap(true, Ordering::Relaxed) {
            self.threads.register(Role::Lander);
        }
        let t = Instant::now();
        self.inner.passed(seq, labels, clock);
        self.passed_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

// --- The front between the title's thread and the frame thread ---------------------------

#[derive(Default)]
struct Pending {
    building: Frame,
    tag: u32,
    done: VecDeque<(Frame, u32)>,
    stop: bool,
}

/// As `vcs-device`'s `StreamFront`: calls appended in the title's order, a frame closed
/// at its end, and whatever waits taken when the frame thread asks.
#[derive(Default)]
struct MiniFront {
    pending: Mutex<Pending>,
    woken: Condvar,
}

impl MiniFront {
    fn lock(&self) -> std::sync::MutexGuard<'_, Pending> {
        self.pending.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn call(&self, call: Call, tag: u32) {
        let mut p = self.lock();
        p.tag = tag;
        p.building.calls.push(call);
        drop(p);
        self.woken.notify_one();
    }

    fn end_frame(&self) {
        let mut p = self.lock();
        let frame = std::mem::take(&mut p.building);
        let tag = p.tag;
        p.done.push_back((frame, tag));
        drop(p);
        self.woken.notify_one();
    }

    fn next_frame(&self, timeout: Duration) -> Option<(Frame, u32)> {
        let mut p = self.lock();
        if p.done.is_empty() && p.building.calls.is_empty() && !p.stop {
            p = self.woken.wait_timeout(p, timeout).unwrap_or_else(PoisonError::into_inner).0;
        }
        if let Some(f) = p.done.pop_front() {
            return Some(f);
        }
        if p.building.calls.is_empty() {
            return None;
        }
        let tag = p.tag;
        Some((std::mem::take(&mut p.building), tag))
    }

    fn stop(&self) {
        self.lock().stop = true;
        self.woken.notify_all();
    }
}

// --- What the frame thread publishes -----------------------------------------------------

/// The runner's counters, summed since the start.
#[derive(Clone, Copy, Debug, Default)]
struct GraphTotals {
    segments: u64,
    labels: u64,
    waits_cpu: u64,
    stitches: u64,
    stitch_barriers: u64,
    internal_barriers: u64,
    host_waits: u64,
    host_signals: u64,
    build_ns: u64,
    advance_ns: u64,
    blocked_ns: u64,
    pushes: u64,
}

#[derive(Default)]
struct Published {
    graph: GraphTotals,
    back: BackendCounters,
}

/// Cumulative values at one moment, on the title's thread.
#[derive(Clone, Debug, Default)]
struct Snap {
    at: Option<Instant>,
    threads: Vec<(Role, u64)>,
    translate: Vec<u64>,
    submit_ns: u64,
    passed_ns: u64,
    spans: u64,
    ecl: (u64, u64),
    graph: GraphTotals,
    back: BackendCounters,
    title: TitleTotals,
}

/// The title's own times, summed.
#[derive(Clone, Copy, Debug, Default)]
#[allow(clippy::struct_field_names)]
struct TitleTotals {
    record_ns: u64,
    build_ns: u64,
    wait_ns: u64,
    upload_ns: u64,
}

/// One measured frame.
#[derive(Clone, Debug, Default)]
pub struct FrameRow {
    pub frame: u32,
    pub frame_ms: f64,
    pub title_busy_ms: f64,
    pub title_record_ms: f64,
    pub title_build_ms: f64,
    pub title_upload_ms: f64,
    pub title_wait_ms: f64,
    pub submit_busy_ms: f64,
    pub graph_build_ms: f64,
    pub submit_advance_ms: f64,
    pub back_busy_ms: f64,
    pub ecl_ms: f64,
    pub ecl_calls: f64,
    pub workers_ms: f64,
    pub worker_max_ms: f64,
    pub workers_busy_ms: f64,
    pub mem_stage_ms: f64,
    pub mem_land_ms: f64,
    pub lander_busy_ms: f64,
    pub waits_busy_ms: f64,
    pub card_frame_ms: f64,
    pub card_busy_ms: f64,
    pub card_idle_ms: f64,
    pub card_queue_ms: f64,
    pub segments: f64,
    pub barriers: f64,
    pub lists: f64,
    pub stagings: f64,
    pub staged_mb: f64,
    pub labels: f64,
    pub waits_cpu: f64,
    pub mem_spans: f64,
}

/// What a variant's run gives.
pub struct Outcome {
    pub frames: Vec<FrameRow>,
    pub text: String,
    pub dir: PathBuf,
}

fn delta_ms(a: u64, b: u64) -> f64 {
    b.saturating_sub(a) as f64 / 1e6
}

#[allow(clippy::many_single_char_names)]
fn row(frame: u32, a: &Snap, b: &Snap, cpn: f64) -> FrameRow {
    let cyc = |role: Role| -> Vec<f64> {
        b.threads
            .iter()
            .enumerate()
            .filter(|(_, (r, _))| *r == role)
            .map(|(i, (_, c))| {
                let before = a.threads.get(i).map_or(0, |x| x.1);
                c.saturating_sub(before) as f64 / cpn / 1e6
            })
            .collect()
    };
    let sum = |v: Vec<f64>| v.iter().sum::<f64>();
    let tr: Vec<f64> = b
        .translate
        .iter()
        .zip(&a.translate)
        .map(|(x, y)| x.saturating_sub(*y) as f64 / 1e6)
        .collect();
    let (ga, gb) = (&a.graph, &b.graph);
    let (ba, bb) = (&a.back, &b.back);
    let n = |x: u64, y: u64| y.saturating_sub(x) as f64;
    FrameRow {
        frame,
        frame_ms: match (a.at, b.at) {
            (Some(x), Some(y)) => (y - x).as_secs_f64() * 1e3,
            _ => f64::NAN,
        },
        title_busy_ms: sum(cyc(Role::Title)),
        title_record_ms: delta_ms(a.title.record_ns, b.title.record_ns),
        title_build_ms: delta_ms(a.title.build_ns, b.title.build_ns),
        title_upload_ms: delta_ms(a.title.upload_ns, b.title.upload_ns),
        title_wait_ms: delta_ms(a.title.wait_ns, b.title.wait_ns),
        submit_busy_ms: sum(cyc(Role::Submit)),
        graph_build_ms: delta_ms(ga.build_ns, gb.build_ns),
        submit_advance_ms: delta_ms(ga.advance_ns, gb.advance_ns),
        back_busy_ms: delta_ms(ba.busy_ns, bb.busy_ns),
        ecl_ms: delta_ms(a.ecl.1, b.ecl.1),
        ecl_calls: n(a.ecl.0, b.ecl.0),
        workers_ms: tr.iter().sum(),
        worker_max_ms: tr.iter().copied().fold(0.0, f64::max),
        workers_busy_ms: sum(cyc(Role::Worker)),
        mem_stage_ms: delta_ms(a.submit_ns, b.submit_ns),
        mem_land_ms: delta_ms(a.passed_ns, b.passed_ns),
        lander_busy_ms: sum(cyc(Role::Lander)),
        waits_busy_ms: sum(cyc(Role::Waits)),
        segments: n(ga.segments, gb.segments),
        barriers: n(ga.stitch_barriers + ga.internal_barriers + ba.title_barriers, gb.stitch_barriers + gb.internal_barriers + bb.title_barriers),
        lists: n(ba.lists, bb.lists),
        stagings: n(ba.stagings, bb.stagings),
        staged_mb: n(ba.staged_bytes, bb.staged_bytes) / 1e6,
        labels: n(ga.labels, gb.labels),
        waits_cpu: n(ga.waits_cpu, gb.waits_cpu),
        mem_spans: n(a.spans, b.spans),
        ..FrameRow::default()
    }
}

// --- The run -----------------------------------------------------------------------------

type Encoder = FrontEncoder<D3d12Commands<rig::Objects>>;
type ProbeRunner = Runner<
    TimedTranslator<Recorder<D3d12Host, Encoder>>,
    Backend<D3d12Host, TimedBridge<rig::Bridge>>,
    waits::CpuWaits,
>;

fn read_u64(at: u64) -> u64 {
    // SAFETY: an aligned 8-byte value inside the probe's title memory (the fence's value,
    // which the lander writes); a guard of `mem`'s over it is answered by the handler, as
    // for the title.
    unsafe { (at as *const u64).read_volatile() }
}

/// Runs one variant in this process.
#[allow(clippy::too_many_lines)]
#[allow(clippy::many_single_char_names)]
pub fn run(o: &Options) -> Result<Outcome, String> {
    let shape = o.shape;
    let cpn = threads::cycles_per_ns();
    let threads = Arc::new(Threads::default());
    threads.register(Role::Title);

    // Title memory and `mem`.
    let probe = Layout::new(0, &shape);
    let base = rig::title_memory(probe.all().len())?;
    let layout = Layout::new(base, &shape);
    rig::fill(&layout);
    let (mem, taken) = rig::memory(o.mem, o.lean, &layout)?;
    let objects = layout.objects();

    // The device and the back end.
    let dev = rig::device(&layout, &shape)?;
    let host = Arc::clone(&dev.host);
    host.time_lists(1 << 18).map_err(|e| e.to_string())?;
    let bridge = Arc::new(TimedBridge {
        inner: rig::Bridge::new(mem.handle(), taken),
        submit_ns: AtomicU64::new(0),
        passed_ns: AtomicU64::new(0),
        lander: AtomicBool::new(false),
        threads: Arc::clone(&threads),
        coalesce: o.coalesce,
        spans: AtomicU64::new(0),
    });
    let mut backend = Backend::new(Arc::clone(&host), Arc::clone(&bridge), BackendConfig::default());
    let gq = backend.host_queue(Queue::GRAPHICS).map_err(|e| e.to_string())?;
    let ticks = host.timestamp_frequency(gq).ok_or("no timestamp frequency")?;
    let t = Arc::clone(&threads);
    let waits = waits::CpuWaits::spawn(waits::title_reader(), move || t.register(Role::Waits));
    let w = Arc::clone(&waits);
    backend.lander().on_landed(move |_| w.poke());
    let plan = Plan::new(&shape);
    for (i, q) in plan.compute_queues().into_iter().enumerate() {
        let desc = QueueDesc {
            slot: i as u8,
            ..QueueDesc::plain(q)
        };
        backend.declare_queue(desc).map_err(|e| e.to_string())?;
    }
    host.register(ResourceId(workload::RT), &dev.target, ResKind::Texture);
    let translator = Arc::new(TimedTranslator {
        inner: Recorder::new(Arc::clone(&host), FrontEncoder::new(D3d12Commands::new(dev.objects))),
        ns: std::array::from_fn(|_| AtomicU64::new(0)),
        next: AtomicUsize::new(0),
        threads: Arc::clone(&threads),
    });
    let config = vcs_graph::Config {
        workers: o.workers,
        ..vcs_graph::Config::default()
    };
    let mut runner: ProbeRunner = Runner::new(Arc::clone(&translator), backend, Arc::clone(&waits), config);
    runner.declare(ResourceId(workload::RT), 1, State::COMMON);

    // The frame thread.
    let front = Arc::new(MiniFront::default());
    let published = Arc::new(Mutex::new(Published::default()));
    let stop = Arc::new(AtomicBool::new(false));
    let (f2, p2, s2, h2, t2) = (Arc::clone(&front), Arc::clone(&published), Arc::clone(&stop), Arc::clone(&host), Arc::clone(&threads));
    let frame_thread = std::thread::Builder::new()
        .name("probe-frames".into())
        .spawn(move || -> (ProbeRunner, Option<String>) {
            t2.register(Role::Submit);
            let mut totals = GraphTotals::default();
            let mut refused = None;
            while !s2.load(Ordering::Acquire) {
                if let Some((frame, tag)) = f2.next_frame(Duration::from_millis(2)) {
                    h2.set_time_tag(tag);
                    match runner.push(&frame) {
                        Ok(_) => totals.pushes += 1,
                        Err(e) => refused = Some(e.to_string()),
                    }
                }
                runner.pump(Duration::from_millis(1));
                runner.queues_mut().flush_all();
                let c = runner.take_counters();
                totals.segments += u64::from(c.segments);
                totals.labels += u64::from(c.labels);
                totals.waits_cpu += u64::from(c.waits_cpu);
                totals.stitches += u64::from(c.stitches);
                totals.stitch_barriers += u64::from(c.stitch_barriers);
                totals.internal_barriers += u64::from(c.internal_barriers);
                totals.host_waits += u64::from(c.host_waits);
                totals.host_signals += u64::from(c.host_signals);
                totals.build_ns += c.build_ns;
                totals.advance_ns += c.submit_busy_ns;
                totals.blocked_ns += c.submit_blocked_ns;
                let back = runner.queues().counters();
                let mut p = p2.lock().unwrap_or_else(PoisonError::into_inner);
                p.graph = totals;
                p.back = back;
            }
            (runner, refused)
        })
        .map_err(|e| e.to_string())?;

    // The title's thread: this one.
    let total = o.warmup + o.frames;
    let mut title = TitleTotals::default();
    let mut snaps: Vec<Snap> = Vec::with_capacity(o.frames as usize + 1);
    let mut streams: Vec<Vec<u32>> = vec![Vec::new(); plan.lists.len()];
    let mut constants = vec![0u8; workload::SLICE as usize];
    let upload = vec![0x5Au8; workload::VIEW_BYTES as usize];
    let mut stuck = None;
    let snap = |title: &TitleTotals| -> Snap {
        let p = published.lock().unwrap_or_else(PoisonError::into_inner);
        Snap {
            at: Some(Instant::now()),
            threads: threads.snapshot(),
            translate: translator.ns.iter().map(|a| a.load(Ordering::Relaxed)).collect(),
            submit_ns: bridge.submit_ns.load(Ordering::Relaxed),
            passed_ns: bridge.passed_ns.load(Ordering::Relaxed),
            spans: bridge.spans.load(Ordering::Relaxed),
            ecl: host.ecl_counters(),
            graph: p.graph,
            back: p.back,
            title: *title,
        }
    };
    let mut mem_before = None;
    for f in 1..=u64::from(total) {
        // Frame `f` starts once frame `f - in_flight` has passed on the card.
        let t = Instant::now();
        let need = f.saturating_sub(u64::from(shape.in_flight));
        while read_u64(layout.fence()) < need {
            if t.elapsed() > Duration::from_secs(180) {
                stuck = Some(format!("frame {f}: the fence of frame {need} never landed"));
                break;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        title.wait_ns += t.elapsed().as_nanos() as u64;
        if stuck.is_some() {
            break;
        }
        if f > u64::from(o.warmup) {
            if mem_before.is_none() {
                mem_before = Some(mem.with(|m| m.counters()));
            }
            snaps.push(snap(&title));
        }
        let t = Instant::now();
        for u in 0..shape.uploads {
            let s = layout.upload(&shape, f, u);
            rig::store(s.start, &upload);
        }
        title.upload_ns += t.elapsed().as_nanos() as u64;
        for step in &plan.steps {
            match step {
                Step::Execute { queue, lists } => {
                    let mut built = Vec::with_capacity(lists.len());
                    for &i in lists {
                        let t = Instant::now();
                        let s = &mut streams[i];
                        s.clear();
                        workload::record(s, &shape, &layout, &plan, i, f, &mut |at, call| {
                            constants[..4].copy_from_slice(&call.to_le_bytes());
                            constants[4..8].copy_from_slice(&(f as u32).to_le_bytes());
                            rig::store(at, &constants);
                        });
                        title.record_ns += t.elapsed().as_nanos() as u64;
                        // `ExecuteCommandLists`: the device layer decodes the whole stream.
                        let t = Instant::now();
                        let words = s.clone();
                        let b = vcs_gpu_front::build(&words, &objects);
                        title.build_ns += t.elapsed().as_nanos() as u64;
                        built.push(b.list);
                    }
                    front.call(
                        Call::Execute {
                            queue: *queue,
                            lists: built,
                            token: None,
                        },
                        f as u32,
                    );
                }
                Step::Signal => front.call(
                    Call::Signal {
                        queue: Queue::GRAPHICS,
                        fence: FenceId(1),
                        value: f,
                        addr: Some(layout.fence()),
                        sync: SyncFlags::NONE,
                    },
                    f as u32,
                ),
            }
        }
        front.end_frame();
    }
    // The last frame's start, then everything done on the card.
    if stuck.is_none() {
        let t = Instant::now();
        while read_u64(layout.fence()) < u64::from(total) {
            if t.elapsed() > Duration::from_secs(180) {
                stuck = Some("the last frame's fence never landed".into());
                break;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }
    snaps.push(snap(&title));
    let mem_after = mem.with(|m| m.counters());
    stop.store(true, Ordering::Release);
    front.stop();
    let (mut runner, refused) = frame_thread.join().map_err(|_| "the frame thread panicked")?;
    runner.queues_mut().flush_all();
    let lander = runner.queues().lander();
    let _ = lander.wait_landed(lander.last(), Duration::from_secs(10));
    let back = runner.queues().counters();
    let last_error = runner.queues().last_error().map(str::to_owned);
    let mut diag = format!(
        "mem refusals {} (bridge) {} (front); landed {} of {}",
        bridge.inner.errors(),
        mem.counters().refused,
        lander.landed(),
        lander.last()
    );
    if stuck.is_some() {
        let _ = write!(diag, "\nheld: {}", runner.stuck());
        let mut queues = vec![Queue::GRAPHICS];
        queues.extend(plan.compute_queues());
        for q in queues {
            if let Ok(hq) = runner.queues_mut().host_queue(q) {
                let _ = write!(
                    diag,
                    "\n{q:?}: executed {}, completed {}",
                    vcs_gpu_back::Host::executed(&*host, hq),
                    host.queue_completed(hq)
                );
            }
        }
        let _ = write!(diag, "\nfence in title memory: {}", read_u64(layout.fence()));
        for i in 0..plan.lists.len() as u32 {
            let at = layout.label(i);
            // SAFETY: a label inside the probe's title memory.
            let v = unsafe { (at as *const u32).read_volatile() };
            let _ = write!(diag, "\nlabel {i}: {v}");
        }
    }
    waits.stop();

    // Rows, then the card's frames by tag.
    let mut rows: Vec<FrameRow> = snaps
        .windows(2)
        .enumerate()
        .map(|(k, w)| row(o.warmup + 1 + k as u32, &w[0], &w[1], cpn))
        .collect();
    let spans: Vec<timeline::Span> = host
        .list_times()
        .into_iter()
        .map(|l| timeline::Span {
            tag: l.tag,
            begin: l.begin,
            end: l.end,
        })
        .collect();
    let card = timeline::frames(&spans, ticks);
    for r in &mut rows {
        if let Some(c) = card.iter().find(|c| c.tag == r.frame) {
            r.card_frame_ms = c.frame_ms;
            r.card_busy_ms = c.busy_ms;
            r.card_idle_ms = c.idle_ms;
            r.card_queue_ms = c.queue_ms;
        } else {
            r.card_frame_ms = f64::NAN;
            r.card_busy_ms = f64::NAN;
            r.card_idle_ms = f64::NAN;
            r.card_queue_ms = f64::NAN;
        }
    }
    let mem_delta = mem_before.map(|b| mem_totals(&b, &mem_after, rows.len()));
    let mut text = report(o, &rows, back, mem_delta.as_ref(), cpn);
    let (met_now, met_later) = waits.met();
    let _ = writeln!(text, "memory waits met at once {met_now}, met later {met_later}; back-end errors {}", back.errors);
    let _ = writeln!(text, "{diag}");
    if let Some(e) = last_error {
        let _ = writeln!(text, "last back-end error: {e}");
    }
    if let Some(e) = refused {
        let _ = writeln!(text, "calls refused: {e}");
    }
    if let Some(s) = &stuck {
        let _ = writeln!(text, "STUCK: {s}");
    }
    let dir = match &o.out {
        Some(d) => d.clone(),
        None => default_dir(&format!("probe-submit-{}-{}", o.preset, o.mem.name()))?,
    };
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("summary.txt"), &text).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("frames.csv"), csv(&rows)).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("row.tsv"), tsv_row(o, &rows, mem_delta.as_ref())).map_err(|e| e.to_string())?;
    if stuck.is_some() {
        return Err(format!("{text}\nrun folder: {}", dir.display()));
    }
    Ok(Outcome { frames: rows, text, dir })
}

/// `mem`'s copies per frame over the measured frames: MB to the card and landed, ms
/// copying, faults.
#[derive(Clone, Debug, Default)]
pub struct MemTotals {
    pub in_mb: f64,
    pub out_mb: f64,
    pub copy_ms: f64,
    pub faults: f64,
    /// Per class: name, MB to the card, MB landed, faults (per frame).
    pub per_class: Vec<(String, f64, f64, f64)>,
}

#[allow(clippy::many_single_char_names)]
fn mem_totals(a: &vcs_mem::ClassCounters, b: &vcs_mem::ClassCounters, frames: usize) -> MemTotals {
    let mut t = MemTotals::default();
    let n = frames.max(1) as f64;
    for c in Class::ALL {
        let (x, y) = (a.get(c), b.get(c));
        t.in_mb += y.bytes_in.saturating_sub(x.bytes_in) as f64 / 1e6 / n;
        t.out_mb += y.bytes_out.saturating_sub(x.bytes_out) as f64 / 1e6 / n;
        t.copy_ms += y.nanos.saturating_sub(x.nanos) as f64 / 1e6 / n;
        t.faults += y.faults.saturating_sub(x.faults) as f64 / n;
        t.per_class.push((
            format!("{c:?}"),
            y.bytes_in.saturating_sub(x.bytes_in) as f64 / 1e6 / n,
            y.bytes_out.saturating_sub(x.bytes_out) as f64 / 1e6 / n,
            y.faults.saturating_sub(x.faults) as f64 / n,
        ));
    }
    t
}

fn default_dir(name: &str) -> Result<PathBuf, String> {
    let base = std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA is not set")?;
    // SAFETY: fills a structure of ours.
    let t = unsafe { windows::Win32::System::SystemInformation::GetLocalTime() };
    let stamp = format!("{:04}{:02}{:02}-{:02}{:02}{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
    Ok(Path::new(&base).join("vcstore").join("bench").join(format!("{name}-{stamp}")))
}

/// Median, p90 and p99 of a column.
fn q(rows: &[FrameRow], f: fn(&FrameRow) -> f64) -> (f64, f64, f64) {
    let mut v: Vec<f64> = rows.iter().map(f).filter(|x| !x.is_nan()).collect();
    v.sort_by(f64::total_cmp);
    (percentile_sorted(&v, 50.0), percentile_sorted(&v, 90.0), percentile_sorted(&v, 99.0))
}

type Column = (&'static str, fn(&FrameRow) -> f64);

const COLUMNS: [Column; 32] = [
    ("frame_ms", |r| r.frame_ms),
    ("title_busy_ms", |r| r.title_busy_ms),
    ("title_record_ms", |r| r.title_record_ms),
    ("title_build_ms", |r| r.title_build_ms),
    ("title_upload_ms", |r| r.title_upload_ms),
    ("title_wait_ms", |r| r.title_wait_ms),
    ("submit_busy_ms", |r| r.submit_busy_ms),
    ("graph_build_ms", |r| r.graph_build_ms),
    ("submit_advance_ms", |r| r.submit_advance_ms),
    ("back_busy_ms", |r| r.back_busy_ms),
    ("ecl_ms", |r| r.ecl_ms),
    ("ecl_calls", |r| r.ecl_calls),
    ("workers_ms", |r| r.workers_ms),
    ("worker_max_ms", |r| r.worker_max_ms),
    ("workers_busy_ms", |r| r.workers_busy_ms),
    ("mem_stage_ms", |r| r.mem_stage_ms),
    ("mem_land_ms", |r| r.mem_land_ms),
    ("lander_busy_ms", |r| r.lander_busy_ms),
    ("waits_busy_ms", |r| r.waits_busy_ms),
    ("card_frame_ms", |r| r.card_frame_ms),
    ("card_busy_ms", |r| r.card_busy_ms),
    ("card_idle_ms", |r| r.card_idle_ms),
    ("card_queue_ms", |r| r.card_queue_ms),
    ("segments", |r| r.segments),
    ("barriers", |r| r.barriers),
    ("lists", |r| r.lists),
    ("stagings", |r| r.stagings),
    ("staged_mb", |r| r.staged_mb),
    ("labels", |r| r.labels),
    ("waits_cpu", |r| r.waits_cpu),
    ("mem_spans", |r| r.mem_spans),
    ("frame", |r| f64::from(r.frame)),
];

fn report(o: &Options, rows: &[FrameRow], back: BackendCounters, mem: Option<&MemTotals>, cpn: f64) -> String {
    let s = &o.shape;
    let mut t = String::new();
    let _ = writeln!(
        t,
        "probe-submit: card side {}{}, preset {} ({} draws, {} dispatches, {} lists, {} compute queues, {} uploads of 256 KiB, target {}x{}, {} frames in flight), mem {}, {} workers; {} frames after {} warm-up; {:.3} cycles/ns",
        if o.lean { "lean" } else { "ram" }, if o.coalesce { ", spans merged per segment" } else { "" }, o.preset, s.draws, s.dispatches, s.lists, s.compute_queues, s.uploads, s.width, s.height, s.in_flight,
        o.mem.name(), o.workers, rows.len(), o.warmup, cpn
    );
    let _ = writeln!(t, "{:<20} {:>10} {:>10} {:>10}", "per frame", "median", "p90", "p99");
    for (name, f) in COLUMNS.iter().take(COLUMNS.len() - 1) {
        let (m, p90, p99) = q(rows, *f);
        let _ = writeln!(t, "{name:<20} {m:>10.3} {p90:>10.3} {p99:>10.3}");
    }
    if let Some(m) = mem {
        let _ = writeln!(
            t,
            "mem per frame (mean): {:.2} MB to the card, {:.2} MB landed, {:.3} ms copying, {:.1} faults",
            m.in_mb, m.out_mb, m.copy_ms, m.faults
        );
        for (c, i, o, f) in &m.per_class {
            let _ = writeln!(t, "  {c:<12} {i:>9.2} MB in {o:>9.2} MB landed {f:>8.1} faults");
        }
    }
    let _ = writeln!(
        t,
        "back end, whole run: {} ECL calls, {} lists, {} segments, {} stagings ({} MB), {} labels, {} stitch barriers, {} title barriers, {} lifts",
        back.executes, back.lists, back.segments, back.stagings, back.staged_bytes >> 20, back.labels, back.stitch_barriers,
        back.title_barriers, back.lifts
    );
    t
}

fn csv(rows: &[FrameRow]) -> String {
    let mut out = COLUMNS.iter().map(|c| c.0).collect::<Vec<_>>().join(",");
    out.push('\n');
    for r in rows {
        let line: Vec<String> = COLUMNS.iter().map(|c| format!("{:.4}", (c.1)(r))).collect();
        out.push_str(&line.join(","));
        out.push('\n');
    }
    out
}

/// One line per variant for `--all`'s table: preset, mem, then median/p90/p99 of each
/// column, then `mem`'s means.
fn tsv_row(o: &Options, rows: &[FrameRow], mem: Option<&MemTotals>) -> String {
    let mut v = vec![o.preset.clone(), o.mem.name().to_owned()];
    for (_, f) in COLUMNS.iter().take(COLUMNS.len() - 1) {
        let (m, p90, p99) = q(rows, *f);
        v.extend([format!("{m:.3}"), format!("{p90:.3}"), format!("{p99:.3}")]);
    }
    let m = mem.cloned().unwrap_or_default();
    v.extend([format!("{:.2}", m.in_mb), format!("{:.2}", m.out_mb), format!("{:.3}", m.copy_ms), format!("{:.1}", m.faults)]);
    v.join("\t") + "\n"
}

/// What one child of `--all` did.
#[derive(Clone, Debug)]
pub struct ChildRun {
    /// It exited with success.
    pub ok: bool,
    /// Its exit status, for the report.
    pub status: String,
    /// What it printed (stdout, then stderr).
    pub output: String,
}

/// The variants of `--all`, in order.
const SWEEP: [(&str, &str); 6] = [
    ("light", "copy"),
    ("light", "classes"),
    ("town", "copy"),
    ("town", "classes"),
    ("outdoor", "copy"),
    ("outdoor", "classes"),
];

/// The command line of `--all`'s child for one variant, writing to `sub`.
fn child_args(o: &Options, preset: &str, mem: &str, sub: &Path) -> Vec<OsString> {
    let mut a: Vec<OsString> = Vec::new();
    for s in [
        "probe-submit",
        "--preset",
        preset,
        "--mem",
        mem,
        "--frames",
        &o.frames.to_string(),
        "--warmup",
        &o.warmup.to_string(),
        "--workers",
        &o.workers.to_string(),
        "--card",
        if o.lean { "lean" } else { "ram" },
    ] {
        a.push(s.into());
    }
    if o.coalesce {
        a.push("--coalesce".into());
    }
    a.extend(o.overrides.iter().map(OsString::from));
    a.push("--out".into());
    a.push(sub.into());
    a
}

/// `--all`: every preset with both `mem`s, one child process each, one after the other;
/// the table of their medians, p90 and p99.
pub fn run_all(o: &Options) -> Result<String, String> {
    let dir = match &o.out {
        Some(d) => d.clone(),
        None => default_dir("probe-submit-all")?,
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    sweep(o, &dir, |args| {
        let out = std::process::Command::new(&exe).args(args).output().map_err(|e| e.to_string())?;
        let mut output = String::from_utf8_lossy(&out.stdout).into_owned();
        output.push_str(&String::from_utf8_lossy(&out.stderr));
        Ok(ChildRun { ok: out.status.success(), status: out.status.to_string(), output })
    })
}

/// Runs `--all`'s children through `child` and writes `all.tsv` (the rows of the
/// children that succeeded in this sweep) and `all.txt` (what every child printed).
/// Fails, after writing both, if any child failed or wrote no row.
fn sweep(
    o: &Options,
    dir: &Path,
    mut child: impl FnMut(&[OsString]) -> Result<ChildRun, String>,
) -> Result<String, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let mut table = String::new();
    let mut texts = String::new();
    let mut failed = Vec::new();
    for (preset, mem) in SWEEP {
        let sub = dir.join(format!("{preset}-{mem}"));
        // A row left by an earlier sweep into the same folder must not pass for this one's.
        let row = sub.join("row.tsv");
        match std::fs::remove_file(&row) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("removing {}: {e}", row.display())),
        }
        let run = child(&child_args(o, preset, mem, &sub)).unwrap_or_else(|e| ChildRun {
            ok: false,
            status: format!("not started: {e}"),
            output: String::new(),
        });
        let _ = writeln!(texts, "== {preset} / {mem} (exit {})", run.status);
        texts.push_str(&run.output);
        if !run.ok {
            failed.push(format!("{preset}/{mem} ({})", run.status));
            continue;
        }
        match std::fs::read_to_string(&row) {
            Ok(r) => table.push_str(&r),
            Err(e) => failed.push(format!("{preset}/{mem} (no row: {e})")),
        }
    }
    let mut header = vec!["preset".to_owned(), "mem".to_owned()];
    for (name, _) in COLUMNS.iter().take(COLUMNS.len() - 1) {
        header.extend([format!("{name}_p50"), format!("{name}_p90"), format!("{name}_p99")]);
    }
    header.extend(["mem_in_mb".into(), "mem_out_mb".into(), "mem_copy_ms".into(), "mem_faults".into()]);
    let table = header.join("\t") + "\n" + &table;
    std::fs::write(dir.join("all.tsv"), &table).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("all.txt"), &texts).map_err(|e| e.to_string())?;
    let report = format!("{texts}\nrun folder: {}", dir.display());
    if failed.is_empty() {
        Ok(report)
    } else {
        Err(format!("{report}\n{} of {} variants failed: {}", failed.len(), SWEEP.len(), failed.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vcstore-bench-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// The value after `flag` in a child's command line.
    fn arg(args: &[OsString], flag: &str) -> String {
        let i = args.iter().position(|a| a == flag).unwrap();
        args[i + 1].to_string_lossy().into_owned()
    }

    fn options() -> Options {
        Options::parse(&["--all".to_owned(), "--frames".to_owned(), "1".to_owned()]).unwrap()
    }

    /// A synthetic child: writes `<preset>\t<mem>\tfresh` as its row if `write`, and
    /// exits as `ok` says.
    #[allow(clippy::unnecessary_wraps, reason = "the shape `sweep` takes")]
    fn synthetic(args: &[OsString], write: bool, ok: bool) -> Result<ChildRun, String> {
        let sub = PathBuf::from(arg(args, "--out"));
        if write {
            std::fs::create_dir_all(&sub).unwrap();
            let row = format!("{}\t{}\tfresh\n", arg(args, "--preset"), arg(args, "--mem"));
            std::fs::write(sub.join("row.tsv"), row).unwrap();
        }
        let status = if ok { "exit code: 0" } else { "exit code: 1" };
        Ok(ChildRun { ok, status: status.to_owned(), output: format!("child said {}\n", arg(args, "--preset")) })
    }

    fn plant_stale_rows(dir: &Path) {
        for (preset, mem) in SWEEP {
            let sub = dir.join(format!("{preset}-{mem}"));
            std::fs::create_dir_all(&sub).unwrap();
            std::fs::write(sub.join("row.tsv"), "stale\n").unwrap();
        }
    }

    fn strings(args: &[OsString]) -> Vec<String> {
        args.iter().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    fn parse(args: &str) -> Result<Options, String> {
        Options::parse(&args.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
    }

    #[test]
    fn children_get_every_explicit_override_on_top_of_their_preset() {
        let o = parse(concat!(
            "--all --coalesce --draws 100 --lists 5 --compute-queues 2 --uploads 3 ",
            "--in-flight 3 --target 1280x720 --frames 1 --warmup 0 --workers 2 --card ram",
        ))
        .unwrap();
        let args = strings(&child_args(&o, "town", "classes", Path::new("sub")));
        assert_eq!(
            args.join(" "),
            concat!(
                "probe-submit --preset town --mem classes --frames 1 --warmup 0 --workers 2 --card ram --coalesce ",
                "--draws 100 --lists 5 --compute-queues 2 --uploads 3 --in-flight 3 --target 1280x720 --out sub",
            )
        );
        // What the child makes of them: the overrides, and the preset's own value for the
        // option not given (--dispatches).
        let child = Options::parse(&args[1..]).unwrap();
        assert!(child.coalesce && !child.lean);
        assert_eq!((child.preset.as_str(), child.mem.name()), ("town", "classes"));
        let want = Shape {
            draws: 100,
            lists: 5,
            compute_queues: 2,
            uploads: 3,
            in_flight: 3,
            width: 1280,
            height: 720,
            ..Shape::preset("town").unwrap()
        };
        assert_eq!(child.shape, want);
        assert_ne!(Shape::preset("town").unwrap().draws, 100, "the test overrides a real default");
    }

    #[test]
    fn children_keep_their_presets_without_overrides() {
        let o = parse("--all --frames 1").unwrap();
        for (preset, mem) in SWEEP {
            let args = strings(&child_args(&o, preset, mem, Path::new("sub")));
            let child = Options::parse(&args[1..]).unwrap();
            assert_eq!(child.shape, Shape::preset(preset).unwrap(), "{preset}");
            assert!(!child.coalesce);
        }
    }

    #[test]
    fn a_sweep_refuses_options_it_cannot_honour() {
        for bad in ["--all --preset town", "--mem classes --all"] {
            let e = parse(bad).unwrap_err();
            assert!(e.contains("cannot take --preset or --mem"), "{bad}: {e}");
        }
    }

    #[test]
    fn failed_children_fail_the_sweep_and_stale_rows_are_not_read() {
        let dir = temp_dir("all-fail");
        plant_stale_rows(&dir);
        let e = sweep(&options(), &dir, |a| synthetic(a, false, false)).unwrap_err();
        assert!(e.contains("6 of 6 variants failed"), "{e}");
        let table = std::fs::read_to_string(dir.join("all.tsv")).unwrap();
        assert_eq!(table.lines().count(), 1, "only the header: {table}");
        assert!(!table.contains("stale"));
        let texts = std::fs::read_to_string(dir.join("all.txt")).unwrap();
        assert!(texts.contains("== town / classes (exit exit code: 1)"), "{texts}");
        assert!(texts.contains("child said outdoor"), "{texts}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_rows_of_children_that_succeeded_are_kept() {
        let dir = temp_dir("some-fail");
        plant_stale_rows(&dir);
        // town/classes writes a row and fails; light/copy succeeds without writing one.
        let e = sweep(&options(), &dir, |a| match (arg(a, "--preset").as_str(), arg(a, "--mem").as_str()) {
            ("town", "classes") => synthetic(a, true, false),
            ("light", "copy") => synthetic(a, false, true),
            _ => synthetic(a, true, true),
        })
        .unwrap_err();
        assert!(e.contains("2 of 6 variants failed"), "{e}");
        assert!(e.contains("town/classes") && e.contains("light/copy"), "{e}");
        let table = std::fs::read_to_string(dir.join("all.tsv")).unwrap();
        assert_eq!(table.lines().count(), 1 + 4, "{table}");
        assert!(!table.contains("stale"), "{table}");
        assert!(!table.contains("town\tclasses") && !table.contains("light\tcopy"), "{table}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_clean_sweep_succeeds_with_every_row() {
        let dir = temp_dir("clean");
        let report = sweep(&options(), &dir, |a| synthetic(a, true, true)).unwrap();
        assert!(report.contains("run folder:"));
        let table = std::fs::read_to_string(dir.join("all.tsv")).unwrap();
        assert_eq!(table.lines().count(), 1 + 6, "{table}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
