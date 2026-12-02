//! Runs the graph: workers translate segments, the submitting thread only
//! puts them in order.
//!
//! The title's calls come a few at a time ([`Runner::push`]): one execute,
//! a kickoff of a list still being recorded, a signal. Each push builds a
//! graph of its calls and puts its nodes, per queue, in the order the queue
//! runs them; the submitting thread takes, queue by queue, the first node
//! whose predecessors are submitted, once its buffer is ready. Before a
//! segment it adds the host waits its cross-queue predecessors and its
//! resources need, and its stitch list.
//!
//! What holds a queue holds that queue alone, never the caller:
//!
//! - a memory wait the graph could not resolve stays unmet until `mem` says
//!   its value is there ([`MemoryWaits::notify_when`]); nothing ever lets it
//!   go as if met, since the work behind it would read data that is not
//!   ready. On the console such a wait hangs the GPU; here the watchdog
//!   ([`Config::watchdog`]) logs what holds each queue and dumps it
//!   ([`Stuck`]), again at each interval, and the work stays held;
//! - a list executed before it was closed holds the work queued behind it
//!   until its close arrives; its kicked-off commands run as they come.
//!
//! [`Runner::push`] returns once every node that can go has gone and no
//! translation is outstanding, so the title may wait on the CPU for a fence
//! it signalled earlier in the frame, or write the label a held queue waits
//! for. [`Runner::pump`] carries on when a value arrives;
//! [`Runner::run_frame`] is a push and a [`Runner::finish`].

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use crate::backend::{MemoryWaits, Queues, SegmentWork, Translator};
use crate::frame::{Call, Frame};
use crate::graph::{
    CallError, EdgeKind, Graph, KnownValues, Mark, NodeId, NodeKind, Slot, WaitResolution,
};
use crate::model::{Command, OpenId, Queue, ResourceId, State, WaitMemory, Width};
use crate::pool::Pool;
use crate::states::{SegmentStates, Tracker, summarize, summarize_reads};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Worker threads translating segments.
    pub workers: usize,
    /// How long nothing may move, with work held, before the watchdog logs
    /// what holds each queue (counted in [`Counters::watchdog_fires`]). It
    /// never lets a wait go.
    pub watchdog: Duration,
    /// How long [`Runner::run_frame`] waits for held work before it returns
    /// with that work still held, as the console's GPU would stay hung
    /// ([`Report::stuck`]). `None`: it waits as long as it takes.
    pub hang: Option<Duration>,
    /// Whether a memory wait the graph can follow write by write becomes an
    /// ordering edge from the label that meets it (or is met at build time)
    /// instead of going the CPU path. The design cuts this from
    /// milestone A, so it is measured behind a switch:
    /// `VCSTORE_LABEL_FENCE=1` turns it on; off by default. Off, every wait
    /// goes the CPU path and [`Counters::waits_evaluable`] counts those the
    /// graph could have followed (counted).
    pub label_fence: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            workers: 4,
            watchdog: Duration::from_secs(2),
            hang: None,
            label_fence: std::env::var_os("VCSTORE_LABEL_FENCE").is_some_and(|v| v == "1"),
        }
    }
}

/// Counters for the bench, since the last report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub nodes: u32,
    pub segments: u32,
    pub labels: u32,
    /// Memory waits met by what was known when the graph was built.
    pub waits_met: u32,
    /// Memory waits the graph could follow write by write (met, edge, or
    /// CPU path only because `VCSTORE_LABEL_FENCE` is off).
    pub waits_evaluable: u32,
    /// Memory waits that became an edge from a label of the graph.
    pub waits_edge: u32,
    /// Memory waits that went the CPU path.
    pub waits_cpu: u32,
    /// CPU-path waits still unmet when the report was made.
    pub held_waits: u32,
    /// Times the watchdog found nothing moving with work held.
    pub watchdog_fires: u32,
    /// Fence waits no signal of the graph meets.
    pub fence_waits_outside: u32,
    /// DMA operations the host has no path for (reported, not dropped).
    pub unsupported_dma: u32,
    /// Calls refused as the console would refuse them.
    pub refused_calls: u32,
    /// Stitch lists (non-empty) and the barriers in them.
    pub stitches: u32,
    pub stitch_barriers: u32,
    /// Transitions inside segments.
    pub internal_barriers: u32,
    /// Console barrier actions with no host equivalent.
    pub console_actions: u32,
    /// Host cross-queue waits and progress signals.
    pub host_waits: u32,
    pub host_signals: u32,
    pub executes: u32,
    /// Epochs begun ([`Queues::epoch`]): pushes, and CPU-path waits met.
    pub epochs: u32,
    /// Building the graph, on the calling thread.
    pub build_ns: u64,
    /// The submitting thread: working, and asleep waiting for a worker or
    /// for `mem`.
    pub submit_busy_ns: u64,
    pub submit_blocked_ns: u64,
}

/// What holds one queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    pub queue: Queue,
    /// What stands at the queue's head.
    pub what: String,
    /// The memory wait it is, if it is one, and the value `mem` shows there.
    pub wait: Option<WaitMemory>,
    pub value: Option<u64>,
    /// The open list it waits to be closed, if that is what holds it.
    pub open: Option<OpenId>,
    /// How long nothing has moved.
    pub still: Duration,
}

/// What holds every held queue: the watchdog's dump.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stuck {
    pub held: Vec<Held>,
}

impl fmt::Display for Stuck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for h in &self.held {
            write!(f, "{:?}: {} (still {:?})", h.queue, h.what, h.still)?;
            if let Some(w) = h.wait {
                write!(
                    f,
                    "; wait at {:#x} {:?} ({:?} & {:#x}) {:?} {:#x}, memory {}",
                    w.addr,
                    w.width,
                    w.compare,
                    w.mask,
                    w.engine,
                    w.reference,
                    h.value
                        .map_or_else(|| "unknown".to_owned(), |v| format!("{v:#x}"))
                )?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// What one push did, once it is reported.
pub struct Report {
    pub graph: Graph,
    /// Nodes in the order the submitting thread took them.
    pub order: Vec<NodeId>,
    pub counters: Counters,
    /// What held its queues when the report was made, if some of its work
    /// had not gone ([`Config::hang`]).
    pub stuck: Option<Stuck>,
    /// Why the calls were refused, if they were (nothing of them ran).
    pub refused: Option<CallError>,
}

enum Event<B> {
    Translated(u64, NodeId, B, SegmentStates),
    Met(u64, NodeId),
}

/// The graph of one push and how far its submission is.
struct Batch<B> {
    graph: Arc<Graph>,
    done: Vec<bool>,
    met: Vec<bool>,
    registered: Vec<bool>,
    ready: Vec<Option<(B, SegmentStates)>>,
    marks: Vec<Option<Mark>>,
    order: Vec<NodeId>,
    left: usize,
}

/// A place in a queue's run order, over every push not finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GSlot {
    Node(u64, NodeId),
    Open(OpenId),
}

pub struct Runner<T: Translator, Q: Queues<Buffer = T::Buffer>, M: MemoryWaits> {
    translator: Arc<T>,
    queues: Q,
    mem: Arc<M>,
    pool: Pool,
    config: Config,
    tracker: Tracker,
    /// Values the graph runner wrote and their writer, for the next frames.
    shadow: HashMap<(u64, Width), (u64, Option<Mark>)>,
    /// Places written by pushes not finished: unknown to new graphs.
    unwritten: HashMap<(u64, Width), u32>,
    /// Host operations put on each queue, and the last progress value
    /// signalled.
    pos: BTreeMap<Queue, u64>,
    signalled: BTreeMap<Queue, u64>,
    /// The highest progress of `.1` that `.0` already waits for.
    waited: HashMap<(Queue, Queue), u64>,
    submissions: u32,
    tx: Sender<Event<T::Buffer>>,
    rx: Receiver<Event<T::Buffer>>,
    batches: BTreeMap<u64, Batch<T::Buffer>>,
    finished: HashMap<u64, (Arc<Graph>, Vec<NodeId>)>,
    next_batch: u64,
    /// Translations dispatched and not back.
    outstanding: usize,
    fifo: BTreeMap<Queue, VecDeque<GSlot>>,
    open: Vec<(OpenId, Queue)>,
    counters: Counters,
    moved_at: Instant,
}

struct Known<'a, M> {
    mem: &'a M,
    shadow: &'a HashMap<(u64, Width), (u64, Option<Mark>)>,
    unwritten: &'a HashMap<(u64, Width), u32>,
}

impl<M: MemoryWaits> KnownValues for Known<'_, M> {
    fn known(&self, addr: u64, width: Width) -> Option<(u64, Option<Mark>)> {
        // A label of a push still held may write it: its value is not known.
        let pending = self
            .unwritten
            .keys()
            .any(|&(a, w)| a < addr + width.bytes() && addr < a + w.bytes());
        if pending {
            return None;
        }
        let now = self.mem.known_value(addr, width)?;
        Some(
            self.shadow
                .get(&(addr, width))
                .copied()
                .unwrap_or((now, None)),
        )
    }
}

impl<T: Translator, Q: Queues<Buffer = T::Buffer>, M: MemoryWaits> Runner<T, Q, M> {
    pub fn new(translator: Arc<T>, queues: Q, mem: Arc<M>, config: Config) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            translator,
            queues,
            mem,
            pool: Pool::new(config.workers),
            config,
            tracker: Tracker::new(),
            shadow: HashMap::new(),
            unwritten: HashMap::new(),
            pos: BTreeMap::new(),
            signalled: BTreeMap::new(),
            waited: HashMap::new(),
            submissions: 0,
            tx,
            rx,
            batches: BTreeMap::new(),
            finished: HashMap::new(),
            next_batch: 0,
            outstanding: 0,
            fifo: BTreeMap::new(),
            open: Vec::new(),
            counters: Counters::default(),
            moved_at: Instant::now(),
        }
    }

    /// A title resource and the state its sub-resources start in.
    pub fn declare(&mut self, resource: ResourceId, subresources: u32, state: State) {
        self.tracker.declare(resource, subresources, state);
    }

    #[must_use]
    pub fn translator(&self) -> &T {
        &self.translator
    }

    #[must_use]
    pub fn queues(&self) -> &Q {
        &self.queues
    }

    pub fn queues_mut(&mut self) -> &mut Q {
        &mut self.queues
    }

    #[must_use]
    pub fn tracker(&self) -> &Tracker {
        &self.tracker
    }

    /// Whether everything pushed has been submitted.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.batches.is_empty()
    }

    /// The lists executed open and not closed yet.
    #[must_use]
    pub fn open_lists(&self) -> &[(OpenId, Queue)] {
        &self.open
    }

    /// The counters since the last report or call.
    pub fn take_counters(&mut self) -> Counters {
        let mut c = std::mem::take(&mut self.counters);
        c.held_waits = self.held_waits();
        c
    }

    /// Takes the title's calls: builds their graph, hands their segments to
    /// the workers, and submits all that can go. Returns once nothing more
    /// can go without a value from `mem` or a kickoff or close of an open
    /// list, and no translation is outstanding. Refused (nothing of them
    /// runs) when the console would refuse a call.
    pub fn push(&mut self, frame: &Frame) -> Result<u64, CallError> {
        let started = Instant::now();
        let graph = Graph::try_build(
            frame,
            self.submissions,
            &Known {
                mem: &*self.mem,
                shadow: &self.shadow,
                unwritten: &self.unwritten,
            },
            self.config.label_fence,
            &self.open,
        );
        let graph = match graph {
            Ok(g) => Arc::new(g),
            Err(e) => {
                self.counters.refused_calls += 1;
                tracing::error!("calls refused: {e}");
                return Err(e);
            }
        };
        self.submissions = self.submissions.wrapping_add(frame_submissions(frame));
        self.counters.build_ns += started.elapsed().as_nanos() as u64;
        // The calls were made after the title's earlier writes: a new epoch.
        self.queues.epoch();
        self.counters.epochs += 1;
        let id = self.next_batch;
        self.next_batch += 1;
        self.place(id, &graph);
        self.open = graph.open_after().to_vec();
        for node in graph.nodes() {
            if let Some(l) = node.write() {
                *self.unwritten.entry((l.addr, l.width)).or_insert(0) += 1;
            }
        }
        count_nodes(&graph, &mut self.counters);
        let n = graph.len();
        let batch = Batch {
            graph: Arc::clone(&graph),
            done: vec![false; n],
            met: vec![false; n],
            registered: vec![false; n],
            ready: (0..n).map(|_| None).collect(),
            marks: vec![None; n],
            order: Vec::with_capacity(n),
            left: n,
        };
        if n == 0 {
            // Nothing to submit (an open list's empty kickoff or close, say); a close
            // still lets the work held behind its list go.
            self.complete(id, batch);
            self.settle();
            return Ok(id);
        }
        self.batches.insert(id, batch);
        self.dispatch(id, &graph);
        self.settle();
        Ok(id)
    }

    /// Carries on for at most `timeout`: submits what values from `mem`
    /// and finished translations let go. Whether everything pushed has
    /// been submitted.
    pub fn pump(&mut self, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        loop {
            self.drain();
            let moved = self.advance();
            if self.batches.is_empty() {
                return true;
            }
            if moved {
                continue;
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            self.sleep(left);
        }
    }

    /// Pumps until everything pushed has been submitted, or `limit`:
    /// whether it was.
    pub fn finish(&mut self, limit: Option<Duration>) -> bool {
        match limit {
            Some(t) => self.pump(t),
            None => loop {
                if self.pump(self.config.watchdog) {
                    return true;
                }
            },
        }
    }

    /// One frame: a push of its calls, then [`finish`](Self::finish) with
    /// [`Config::hang`].
    pub fn run_frame(&mut self, frame: &Frame) -> Report {
        let id = match self.push(frame) {
            Ok(id) => id,
            Err(e) => {
                return Report {
                    graph: Graph::default(),
                    order: Vec::new(),
                    counters: self.take_counters(),
                    stuck: None,
                    refused: Some(e),
                };
            }
        };
        self.finish(self.config.hang);
        self.report(id)
    }

    /// The report of push `id` (the number [`push`](Self::push) gave), with
    /// the counters since the last report. If some of its work is still
    /// held, its order is what went so far and [`Report::stuck`] says what
    /// holds it. A push is reported once; the last 64 finished are kept.
    pub fn report(&mut self, id: u64) -> Report {
        let (graph, order, stuck) = match self.finished.remove(&id) {
            Some((g, o)) => (g, o, None),
            None => match self.batches.get(&id) {
                Some(b) => (Arc::clone(&b.graph), b.order.clone(), Some(self.stuck())),
                None => (Arc::new(Graph::default()), Vec::new(), None),
            },
        };
        let graph = Arc::try_unwrap(graph).unwrap_or_else(|g| (*g).clone());
        Report {
            graph,
            order,
            counters: self.take_counters(),
            stuck,
            refused: None,
        }
    }

    /// What holds each held queue now.
    #[must_use]
    pub fn stuck(&self) -> Stuck {
        let still = self.moved_at.elapsed();
        let mut held = Vec::new();
        for (&queue, fifo) in &self.fifo {
            let Some(&head) = fifo.front() else { continue };
            let h = match head {
                GSlot::Open(l) => Held {
                    queue,
                    what: format!("waits for {l:?}, executed open, to be closed"),
                    wait: None,
                    value: None,
                    open: Some(l),
                    still,
                },
                GSlot::Node(b, n) => {
                    let batch = &self.batches[&b];
                    let node = batch.graph.node(n);
                    let behind: Vec<Queue> = batch
                        .graph
                        .preds(n)
                        .iter()
                        .filter(|(p, _)| !batch.done[p.index()])
                        .map(|(p, _)| batch.graph.node(*p).queue)
                        .collect();
                    let (what, wait) = match &node.kind {
                        NodeKind::WaitMemory {
                            wait,
                            resolution: WaitResolution::Cpu(r),
                        } => (
                            format!("memory wait not met (CPU path, {r:?})"),
                            Some(*wait),
                        ),
                        _ if !behind.is_empty() => (
                            format!("{} behind work of {behind:?}", kind_name(&node.kind)),
                            None,
                        ),
                        _ if node.translated() && batch.ready[n.index()].is_none() => (
                            format!("{} not translated yet", kind_name(&node.kind)),
                            None,
                        ),
                        k => (kind_name(k).to_owned(), None),
                    };
                    Held {
                        queue,
                        what,
                        wait,
                        value: wait.and_then(|w| self.mem.peek(w.addr, w.width)),
                        open: None,
                        still,
                    }
                }
            };
            held.push(h);
        }
        Stuck { held }
    }

    /// Puts a push's nodes in each queue's run order, over the open lists.
    fn place(&mut self, id: u64, graph: &Graph) {
        let before: Vec<OpenId> = self.open.iter().map(|(l, _)| *l).collect();
        for (&q, slots) in graph.lanes() {
            let fifo = self.fifo.entry(q).or_default();
            let mut run: Vec<GSlot> = Vec::new();
            for &slot in slots {
                match slot {
                    Slot::Node(n) => run.push(GSlot::Node(id, n)),
                    Slot::Open(l) | Slot::Closed(l) if before.contains(&l) => {
                        let at = fifo
                            .iter()
                            .position(|s| *s == GSlot::Open(l))
                            .unwrap_or(fifo.len());
                        for (k, s) in run.drain(..).enumerate() {
                            fifo.insert(at + k, s);
                        }
                        if matches!(slot, Slot::Closed(_))
                            && let Some(at) = fifo.iter().position(|s| *s == GSlot::Open(l))
                        {
                            fifo.remove(at);
                        }
                    }
                    Slot::Open(l) | Slot::Closed(l) => run.push(GSlot::Open(l)),
                }
            }
            fifo.extend(run);
        }
    }

    /// Hands every segment and composition of a push to the workers, in
    /// call order. Counts DMA operations the host has no path for.
    fn dispatch(&mut self, id: u64, graph: &Arc<Graph>) {
        for (i, node) in graph.nodes().iter().enumerate() {
            if let NodeKind::Segment { list, range, .. } = &node.kind {
                for c in &list[range.clone()] {
                    if let Command::Dma(op) = c
                        && !op.kind.host_path()
                    {
                        self.counters.unsupported_dma += 1;
                        tracing::error!(queue = ?node.queue, kind = ?op.kind, "a DMA operation the host has no path for");
                    }
                }
            }
            if !node.translated() {
                continue;
            }
            let n = NodeId(i as u32);
            let graph = Arc::clone(graph);
            let translator = Arc::clone(&self.translator);
            let tx = self.tx.clone();
            self.outstanding += 1;
            self.pool.run(move || {
                let node = graph.node(n);
                let (buffer, states) = match &node.kind {
                    NodeKind::Segment { id, list, range } => {
                        let commands = &list[range.clone()];
                        let states = summarize(commands);
                        let work = SegmentWork {
                            id: *id,
                            queue: node.queue,
                            commands,
                            states: &states,
                            token: graph.token(n),
                        };
                        (translator.translate(&work), states)
                    }
                    NodeKind::Present { planes, .. } => {
                        let subs: Vec<_> = planes.iter().map(|p| p.sub).collect();
                        (
                            translator.compose(node.queue, planes),
                            summarize_reads(&subs),
                        )
                    }
                    _ => unreachable!("only translated nodes are dispatched"),
                };
                let _ = tx.send(Event::Translated(id, n, buffer, states));
            });
        }
    }

    /// Submits until nothing more can go and no translation is out.
    fn settle(&mut self) {
        loop {
            self.drain();
            if self.advance() || self.drain() {
                continue;
            }
            if self.outstanding == 0 || self.batches.is_empty() {
                return;
            }
            self.sleep(self.config.watchdog);
        }
    }

    /// Sleeps until an event or `at_most`; fires the watchdog when nothing
    /// has moved for its interval.
    fn sleep(&mut self, at_most: Duration) {
        let to_watchdog = self
            .config
            .watchdog
            .saturating_sub(self.moved_at.elapsed())
            .max(Duration::from_millis(1));
        let asleep = Instant::now();
        let event = self.rx.recv_timeout(at_most.min(to_watchdog));
        self.counters.submit_blocked_ns += asleep.elapsed().as_nanos() as u64;
        match event {
            Ok(ev) => self.apply(ev),
            Err(RecvTimeoutError::Timeout) => {
                if self.moved_at.elapsed() >= self.config.watchdog && !self.batches.is_empty() {
                    self.counters.watchdog_fires += 1;
                    let stuck = self.stuck();
                    tracing::error!(
                        "work held for {:?}, never let go:\n{stuck}",
                        self.moved_at.elapsed()
                    );
                    self.moved_at = Instant::now();
                }
            }
            Err(RecvTimeoutError::Disconnected) => {}
        }
    }

    /// Applies the events waiting; whether there were any.
    fn drain(&mut self) -> bool {
        let mut any = false;
        while let Ok(ev) = self.rx.try_recv() {
            self.apply(ev);
            any = true;
        }
        any
    }

    fn apply(&mut self, ev: Event<T::Buffer>) {
        self.moved_at = Instant::now();
        match ev {
            Event::Translated(b, n, buf, st) => {
                self.outstanding = self.outstanding.saturating_sub(1);
                if let Some(batch) = self.batches.get_mut(&b) {
                    batch.ready[n.index()] = Some((buf, st));
                }
            }
            Event::Met(b, n) => {
                if let Some(batch) = self.batches.get_mut(&b) {
                    batch.met[n.index()] = true;
                }
            }
        }
    }

    /// Submits, queue by queue, every head that can go. Whether one did.
    fn advance(&mut self) -> bool {
        let started = Instant::now();
        let mut moved = false;
        let queues: Vec<Queue> = self.fifo.keys().copied().collect();
        for q in queues {
            while let Some(&GSlot::Node(b, n)) = self.fifo.get(&q).and_then(VecDeque::front) {
                let Some(mut batch) = self.batches.remove(&b) else {
                    break;
                };
                let went = self.try_node(b, &mut batch, q, n);
                if went {
                    batch.done[n.index()] = true;
                    batch.order.push(n);
                    batch.left -= 1;
                    if let Some(f) = self.fifo.get_mut(&q) {
                        f.pop_front();
                    }
                    moved = true;
                }
                if batch.left == 0 {
                    self.complete(b, batch);
                } else {
                    self.batches.insert(b, batch);
                }
                if !went {
                    break;
                }
            }
        }
        self.fifo.retain(|_, f| !f.is_empty());
        if moved {
            self.moved_at = Instant::now();
        }
        self.counters.submit_busy_ns += started.elapsed().as_nanos() as u64;
        moved
    }

    /// A push whose nodes are all submitted: its labels' values carry over.
    fn complete(&mut self, id: u64, batch: Batch<T::Buffer>) {
        let graph = &batch.graph;
        for node in graph.nodes() {
            if let Some(l) = node.write()
                && let Some(c) = self.unwritten.get_mut(&(l.addr, l.width))
            {
                *c -= 1;
                if *c == 0 {
                    self.unwritten.remove(&(l.addr, l.width));
                }
            }
        }
        for fv in graph.final_values() {
            match fv.value {
                Some((value, node)) => {
                    self.shadow
                        .insert((fv.addr, fv.width), (value, batch.marks[node.index()]));
                }
                None => {
                    self.shadow.remove(&(fv.addr, fv.width));
                }
            }
        }
        self.finished.insert(id, (Arc::clone(graph), batch.order));
        // Keep the reports of the last few pushes only.
        if self.finished.len() > 64
            && let Some(&oldest) = self.finished.keys().min()
        {
            self.finished.remove(&oldest);
        }
    }

    fn held_waits(&self) -> u32 {
        let mut n = 0;
        for b in self.batches.values() {
            for (i, node) in b.graph.nodes().iter().enumerate() {
                if matches!(
                    node.kind,
                    NodeKind::WaitMemory {
                        resolution: WaitResolution::Cpu(_),
                        ..
                    }
                ) && !b.done[i]
                {
                    n += 1;
                }
            }
        }
        n
    }

    /// Submits `node` if it can go now.
    fn try_node(&mut self, b: u64, s: &mut Batch<T::Buffer>, queue: Queue, node: NodeId) -> bool {
        let graph = Arc::clone(&s.graph);
        let preds = graph.preds(node);
        if preds.iter().any(|(p, _)| !s.done[p.index()]) {
            return false;
        }
        let i = node.index();
        let kind = &graph.node(node).kind;
        if graph.node(node).translated() && s.ready[i].is_none() {
            return false;
        }
        if let NodeKind::WaitMemory {
            wait,
            resolution: WaitResolution::Cpu(_),
        } = kind
        {
            if s.met[i] {
                // The title may have written what the work behind reads before the
                // value the wait saw: a new epoch.
                self.queues.epoch();
                self.counters.epochs += 1;
                s.marks[i] = Some(self.mark(queue));
                return true;
            }
            if !s.registered[i] {
                s.registered[i] = true;
                let tx = self.tx.clone();
                self.mem.notify_when(
                    *wait,
                    Box::new(move || {
                        let _ = tx.send(Event::Met(b, node));
                    }),
                );
            }
            // Unmet: the queue stays held. `mem` may have called back at
            // once; the event is taken on the next pass.
            return false;
        }
        // Cross-queue predecessors: wait for the host work before them.
        for &(p, k) in preds {
            if k != EdgeKind::Fence
                && let Some(m) = s.marks[p.index()]
            {
                self.wait_mark(queue, m);
            }
        }
        match kind {
            NodeKind::Segment { .. } | NodeKind::Present { .. } => {
                let Some((buffer, states)) = s.ready[i].take() else {
                    return false;
                };
                let entry = self.tracker.enter(queue, &states);
                for &m in &entry.waits {
                    self.wait_mark(queue, m);
                }
                if !entry.barriers.is_empty() {
                    self.counters.stitches += 1;
                    self.counters.stitch_barriers += entry.barriers.len() as u32;
                }
                self.counters.internal_barriers += states.internal.len() as u32;
                self.counters.console_actions += states.action_count;
                self.queues.execute(queue, &entry.barriers, buffer);
                self.counters.executes += 1;
                let mark = self.step(queue);
                self.tracker.leave(mark, &states);
                if let NodeKind::Present { planes, .. } = kind {
                    self.queues.present(queue, planes);
                }
                s.marks[i] = Some(mark);
            }
            NodeKind::Label(label) => {
                self.queues.write_label(queue, *label);
                s.marks[i] = Some(self.step(queue));
            }
            NodeKind::Signal {
                fence, value, addr, ..
            } => {
                self.queues.signal_fence(queue, *fence, *value, *addr);
                s.marks[i] = Some(self.step(queue));
            }
            NodeKind::WaitFence { fence, value, .. } => {
                self.queues.wait_fence(queue, *fence, *value);
                s.marks[i] = Some(self.mark(queue));
            }
            NodeKind::WaitMemory { resolution, .. } => {
                if let WaitResolution::Met { prior: Some(m) } = resolution {
                    self.wait_mark(queue, *m);
                }
                s.marks[i] = Some(self.mark(queue));
            }
        }
        true
    }

    fn mark(&self, queue: Queue) -> Mark {
        Mark {
            queue,
            pos: self.pos.get(&queue).copied().unwrap_or(0),
        }
    }

    /// One more host operation on `queue`; its mark.
    fn step(&mut self, queue: Queue) -> Mark {
        let pos = self.pos.entry(queue).or_insert(0);
        *pos += 1;
        Mark { queue, pos: *pos }
    }

    /// `queue` waits for `m` on another queue, signalling it if needed.
    fn wait_mark(&mut self, queue: Queue, m: Mark) {
        if m.queue == queue || m.pos == 0 {
            return;
        }
        let waited = self.waited.entry((queue, m.queue)).or_insert(0);
        if *waited >= m.pos {
            return;
        }
        *waited = m.pos;
        let signalled = self.signalled.entry(m.queue).or_insert(0);
        if *signalled < m.pos {
            let now = self.pos.get(&m.queue).copied().unwrap_or(0);
            *signalled = now;
            self.queues.signal_progress(m.queue, now);
            self.counters.host_signals += 1;
        }
        self.queues.wait_progress(queue, m.queue, m.pos);
        self.counters.host_waits += 1;
    }
}

const fn kind_name(k: &NodeKind) -> &'static str {
    match k {
        NodeKind::Segment { .. } => "segment",
        NodeKind::WaitMemory { .. } => "memory wait",
        NodeKind::Label(_) => "label",
        NodeKind::Signal { .. } => "fence signal",
        NodeKind::WaitFence { .. } => "fence wait",
        NodeKind::Present { .. } => "present",
    }
}

fn frame_submissions(frame: &Frame) -> u32 {
    frame
        .calls
        .iter()
        .filter(|c| {
            matches!(
                c,
                Call::Execute { .. } | Call::Kickoff { .. } | Call::Close { .. }
            )
        })
        .count() as u32
}

fn count_nodes(graph: &Graph, c: &mut Counters) {
    c.nodes += graph.len() as u32;
    for node in graph.nodes() {
        match &node.kind {
            NodeKind::Segment { .. } => c.segments += 1,
            NodeKind::Label(_) => c.labels += 1,
            NodeKind::WaitMemory { resolution, .. } => {
                c.waits_evaluable += u32::from(resolution.evaluable());
                match resolution {
                    WaitResolution::Met { .. } => c.waits_met += 1,
                    WaitResolution::Edge(_) => c.waits_edge += 1,
                    WaitResolution::Cpu(_) => c.waits_cpu += 1,
                }
            }
            NodeKind::WaitFence { signal: None, .. } => c.fence_waits_outside += 1,
            _ => {}
        }
    }
}
