//! Runs one frame's graph: workers translate segments, the submitting
//! thread only puts them in order (design part 2, 4.4).
//!
//! The submitting thread takes, queue by queue, the first node whose
//! predecessors are submitted, once its buffer is ready. Before a segment it
//! adds the host waits its cross-queue predecessors and its resources need,
//! and its stitch list. It never waits for all workers (no fork-join): it
//! sleeps only when no queue can move, until a worker finishes a buffer or
//! `mem` reports a value. A memory wait the graph could not resolve holds
//! its own queue alone.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use crate::backend::{MemoryWaits, Queues, SegmentWork, Translator};
use crate::frame::Frame;
use crate::graph::{EdgeKind, Graph, KnownValues, Mark, NodeId, NodeKind, WaitResolution};
use crate::model::{Queue, ResourceId, State, Width};
use crate::pool::Pool;
use crate::states::{SegmentStates, Tracker, summarize, summarize_reads};

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Worker threads translating segments.
    pub workers: usize,
    /// How long the submitting thread waits, with no queue able to move,
    /// before it lets the oldest CPU-path wait go as if met (counted in
    /// [`Counters::forced_waits`]).
    pub stall: Duration,
    /// Whether a memory wait the graph can follow write by write becomes an
    /// ordering edge from the label that meets it (or is met at build time)
    /// instead of going the CPU path. Design part 2, 4.5 cuts this from
    /// milestone A, so it is measured behind a switch:
    /// `VCSTORE_LABEL_FENCE=1` turns it on; off by default. Off, every wait
    /// goes the CPU path and [`Counters::waits_evaluable`] counts those the
    /// graph could have followed (open question 3).
    pub label_fence: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            workers: 4,
            stall: Duration::from_millis(500),
            label_fence: std::env::var_os("VCSTORE_LABEL_FENCE").is_some_and(|v| v == "1"),
        }
    }
}

/// Per-frame counters for the bench (design part 2, 4.7).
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
    /// CPU-path waits let go after [`Config::stall`] without their value.
    pub forced_waits: u32,
    /// Fence waits no signal of the graph meets.
    pub fence_waits_outside: u32,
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
    /// Building the graph, on the calling thread.
    pub build_ns: u64,
    /// The submitting thread: working, and asleep waiting for a worker or
    /// for `mem`.
    pub submit_busy_ns: u64,
    pub submit_blocked_ns: u64,
}

/// What a frame did.
pub struct Report {
    pub graph: Graph,
    /// Nodes in the order the submitting thread took them.
    pub order: Vec<NodeId>,
    pub counters: Counters,
}

enum Event<B> {
    Translated(NodeId, B, SegmentStates),
    Met(NodeId),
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
    /// Host operations put on each queue, and the last progress value
    /// signalled.
    pos: BTreeMap<Queue, u64>,
    signalled: BTreeMap<Queue, u64>,
    /// The highest progress of `.1` that `.0` already waits for.
    waited: HashMap<(Queue, Queue), u64>,
    submissions: u32,
}

struct Known<'a, M> {
    mem: &'a M,
    shadow: &'a HashMap<(u64, Width), (u64, Option<Mark>)>,
}

impl<M: MemoryWaits> KnownValues for Known<'_, M> {
    fn known(&self, addr: u64, width: Width) -> Option<(u64, Option<Mark>)> {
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
        Self {
            translator,
            queues,
            mem,
            pool: Pool::new(config.workers),
            config,
            tracker: Tracker::new(),
            shadow: HashMap::new(),
            pos: BTreeMap::new(),
            signalled: BTreeMap::new(),
            waited: HashMap::new(),
            submissions: 0,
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

    pub fn run_frame(&mut self, frame: &Frame) -> Report {
        let mut counters = Counters::default();
        let started = Instant::now();
        let graph = Arc::new(Graph::build(
            frame,
            self.submissions,
            &Known {
                mem: &*self.mem,
                shadow: &self.shadow,
            },
            self.config.label_fence,
        ));
        self.submissions = self.submissions.wrapping_add(frame_submissions(frame));
        counters.build_ns = started.elapsed().as_nanos() as u64;

        let (tx, rx) = mpsc::channel();
        self.dispatch(&graph, &tx);
        let order = self.submit(&graph, &tx, &rx, &mut counters);
        let marks = order.marks;

        for fv in graph.final_values() {
            match fv.value {
                Some((value, node)) => {
                    self.shadow
                        .insert((fv.addr, fv.width), (value, marks[node.index()]));
                }
                None => {
                    self.shadow.remove(&(fv.addr, fv.width));
                }
            }
        }
        count_nodes(&graph, &mut counters);
        let graph = Arc::try_unwrap(graph).unwrap_or_else(|g| (*g).clone());
        Report {
            graph,
            order: order.order,
            counters,
        }
    }

    /// Hands every segment and composition to the workers, in call order.
    fn dispatch(&self, graph: &Arc<Graph>, tx: &Sender<Event<T::Buffer>>) {
        for (i, node) in graph.nodes().iter().enumerate() {
            if !node.translated() {
                continue;
            }
            let n = NodeId(i as u32);
            let graph = Arc::clone(graph);
            let translator = Arc::clone(&self.translator);
            let tx = tx.clone();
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
                        };
                        (translator.translate(&work), states)
                    }
                    NodeKind::Present { planes } => {
                        let subs: Vec<_> = planes.iter().map(|p| p.sub).collect();
                        (
                            translator.compose(node.queue, planes),
                            summarize_reads(&subs),
                        )
                    }
                    _ => return,
                };
                let _ = tx.send(Event::Translated(n, buffer, states));
            });
        }
    }

    fn submit(
        &mut self,
        graph: &Graph,
        tx: &Sender<Event<T::Buffer>>,
        rx: &Receiver<Event<T::Buffer>>,
        counters: &mut Counters,
    ) -> Submitted {
        let started = Instant::now();
        let mut blocked = Duration::ZERO;
        let n = graph.len();
        let mut s = SubmitState {
            done: vec![false; n],
            met: vec![false; n],
            registered: vec![false; n],
            ready: (0..n).map(|_| None).collect(),
            marks: vec![None; n],
            order: Vec::with_capacity(n),
        };
        let chains: Vec<(Queue, &Vec<NodeId>)> =
            graph.queues().iter().map(|(q, c)| (*q, c)).collect();
        let mut heads = vec![0usize; chains.len()];
        loop {
            while let Ok(ev) = rx.try_recv() {
                s.apply(ev);
            }
            let mut moved = false;
            let mut left = false;
            for (k, (queue, chain)) in chains.iter().enumerate() {
                while let Some(&node) = chain.get(heads[k]) {
                    if !self.try_node(graph, *queue, node, &mut s, tx, counters) {
                        break;
                    }
                    s.done[node.index()] = true;
                    s.order.push(node);
                    heads[k] += 1;
                    moved = true;
                }
                left |= heads[k] < chain.len();
            }
            if !left {
                break;
            }
            if moved {
                continue;
            }
            let asleep = Instant::now();
            let event = rx.recv_timeout(self.config.stall);
            blocked += asleep.elapsed();
            match event {
                Ok(ev) => s.apply(ev),
                Err(RecvTimeoutError::Timeout) => {
                    // Nothing moved for a while: let the oldest CPU-path
                    // wait at a queue's head go.
                    let oldest = chains
                        .iter()
                        .enumerate()
                        .filter_map(|(k, (_, c))| c.get(heads[k]).copied())
                        .filter(|&h| s.registered[h.index()] && !s.met[h.index()])
                        .min();
                    if let Some(h) = oldest {
                        s.met[h.index()] = true;
                        counters.forced_waits += 1;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        let total = started.elapsed();
        counters.submit_blocked_ns = blocked.as_nanos() as u64;
        counters.submit_busy_ns = total.saturating_sub(blocked).as_nanos() as u64;
        Submitted {
            order: s.order,
            marks: s.marks,
        }
    }

    /// Submits `node` if it can go now.
    fn try_node(
        &mut self,
        graph: &Graph,
        queue: Queue,
        node: NodeId,
        s: &mut SubmitState<T::Buffer>,
        tx: &Sender<Event<T::Buffer>>,
        counters: &mut Counters,
    ) -> bool {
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
                s.marks[i] = Some(self.mark(queue));
                return true;
            }
            if !s.registered[i] {
                s.registered[i] = true;
                let tx = tx.clone();
                self.mem.notify_when(
                    *wait,
                    Box::new(move || {
                        let _ = tx.send(Event::Met(node));
                    }),
                );
                // `mem` may have called back at once.
                return false;
            }
            return false;
        }
        // Cross-queue predecessors: wait for the host work before them.
        for &(p, k) in preds {
            if k != EdgeKind::Fence
                && let Some(m) = s.marks[p.index()]
            {
                self.wait_mark(queue, m, counters);
            }
        }
        match kind {
            NodeKind::Segment { .. } | NodeKind::Present { .. } => {
                let Some((buffer, states)) = s.ready[i].take() else {
                    return false;
                };
                let entry = self.tracker.enter(queue, &states);
                for &m in &entry.waits {
                    self.wait_mark(queue, m, counters);
                }
                if !entry.barriers.is_empty() {
                    counters.stitches += 1;
                    counters.stitch_barriers += entry.barriers.len() as u32;
                }
                counters.internal_barriers += states.internal.len() as u32;
                counters.console_actions += states.action_count;
                self.queues.execute(queue, &entry.barriers, buffer);
                counters.executes += 1;
                let mark = self.step(queue);
                self.tracker.leave(mark, &states);
                if let NodeKind::Present { planes } = kind {
                    self.queues.present(queue, planes);
                }
                s.marks[i] = Some(mark);
            }
            NodeKind::Label(label) => {
                self.queues.write_label(queue, *label);
                s.marks[i] = Some(self.step(queue));
            }
            NodeKind::Signal { fence, value, addr } => {
                self.queues.signal_fence(queue, *fence, *value, *addr);
                s.marks[i] = Some(self.step(queue));
            }
            NodeKind::WaitFence { fence, value, .. } => {
                self.queues.wait_fence(queue, *fence, *value);
                s.marks[i] = Some(self.mark(queue));
            }
            NodeKind::WaitMemory { resolution, .. } => {
                if let WaitResolution::Met { prior: Some(m) } = resolution {
                    self.wait_mark(queue, *m, counters);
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
    fn wait_mark(&mut self, queue: Queue, m: Mark, counters: &mut Counters) {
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
            counters.host_signals += 1;
        }
        self.queues.wait_progress(queue, m.queue, m.pos);
        counters.host_waits += 1;
    }
}

struct SubmitState<B> {
    done: Vec<bool>,
    met: Vec<bool>,
    registered: Vec<bool>,
    ready: Vec<Option<(B, SegmentStates)>>,
    marks: Vec<Option<Mark>>,
    order: Vec<NodeId>,
}

impl<B> SubmitState<B> {
    fn apply(&mut self, ev: Event<B>) {
        match ev {
            Event::Translated(n, b, st) => self.ready[n.index()] = Some((b, st)),
            Event::Met(n) => self.met[n.index()] = true,
        }
    }
}

struct Submitted {
    order: Vec<NodeId>,
    marks: Vec<Option<Mark>>,
}

fn frame_submissions(frame: &Frame) -> u32 {
    frame
        .calls
        .iter()
        .filter(|c| matches!(c, crate::frame::Call::Execute { .. }))
        .count() as u32
}

fn count_nodes(graph: &Graph, c: &mut Counters) {
    c.nodes = graph.len() as u32;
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
