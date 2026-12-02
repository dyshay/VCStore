//! A fake backend for tests and the bench: a translator that records what
//! it was given, host queues that run on a simulated card, and a memory
//! that lands labels and wakes waits.
//!
//! The simulated card runs the queues' operations one at a time, picking
//! among the queues that can move with a seeded generator, so tests see
//! many interleavings. It checks every barrier's "before" state and every
//! segment's entry states against its own, and it detects races: two
//! queues touching a sub-resource, one of them writing, with no host wait
//! ordering them (vector clocks).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::backend::{MemoryWaits, Queues, SegmentWork, Translator, Wake};
use crate::graph::SegmentId;
use crate::model::{
    Access, FenceId, Plane, Queue, ResourceId, State, Subresource, WaitMemory, Width, WriteLabel,
};
use crate::states::{Barrier, SegmentStates, Target};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A translated buffer.
#[derive(Clone, Debug, PartialEq)]
pub enum FakeBuffer {
    Segment {
        id: SegmentId,
        states: SegmentStates,
    },
    Compose {
        planes: Vec<Subresource>,
    },
}

/// Records each translation and the thread that made it.
#[derive(Default)]
pub struct FakeTranslator {
    pub log: Mutex<Vec<(FakeBuffer, std::thread::ThreadId)>>,
    /// Time each translation takes, to show workers overlap.
    pub delay: std::time::Duration,
}

impl Translator for FakeTranslator {
    type Buffer = FakeBuffer;

    fn translate(&self, work: &SegmentWork<'_>) -> FakeBuffer {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let b = FakeBuffer::Segment {
            id: work.id,
            states: work.states.clone(),
        };
        lock(&self.log).push((b.clone(), std::thread::current().id()));
        b
    }

    fn compose(&self, _: Queue, planes: &[Plane]) -> FakeBuffer {
        let b = FakeBuffer::Compose {
            planes: planes.iter().map(|p| p.sub).collect(),
        };
        lock(&self.log).push((b.clone(), std::thread::current().id()));
        b
    }
}

/// Title memory as the graph sees it.
#[derive(Default)]
pub struct FakeMemory {
    inner: Mutex<MemoryInner>,
}

#[derive(Default)]
struct MemoryInner {
    values: HashMap<u64, u64>,
    cpu: HashSet<u64>,
    pending: Vec<(WaitMemory, Wake)>,
    notified: u32,
    /// The fake's clock, for timestamp labels.
    clock: u64,
}

impl FakeMemory {
    #[must_use]
    pub fn value(&self, addr: u64) -> u64 {
        lock(&self.inner).values.get(&addr).copied().unwrap_or(0)
    }

    /// A GPU write landed: values that depend on what is there are
    /// computed from it, at this point; timestamps read the fake's clock.
    pub fn land(&self, label: &WriteLabel) {
        let mut m = lock(&self.inner);
        let before = m.values.get(&label.addr).copied().unwrap_or(0);
        let after = if let Some(v) = label.apply(before) {
            v
        } else {
            m.clock += 1000;
            m.clock
        };
        m.values.insert(label.addr, after);
        Self::wake(m);
    }

    /// A CPU write: the address is no longer known to the graph.
    pub fn cpu_write(&self, addr: u64, value: u64) {
        let mut m = lock(&self.inner);
        m.values.insert(addr, value);
        m.cpu.insert(addr);
        Self::wake(m);
    }

    /// Waits registered and not met yet.
    #[must_use]
    pub fn pending(&self) -> usize {
        lock(&self.inner).pending.len()
    }

    /// Waits registered over the memory's life.
    #[must_use]
    pub fn notified(&self) -> u32 {
        lock(&self.inner).notified
    }

    fn wake(mut m: MutexGuard<'_, MemoryInner>) {
        let values = m.values.clone();
        let (met, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut m.pending)
            .into_iter()
            .partition(|(w, _)| w.holds_for(values.get(&w.addr).copied().unwrap_or(0)));
        m.pending = rest;
        drop(m);
        for (_, wake) in met {
            wake();
        }
    }
}

impl MemoryWaits for FakeMemory {
    fn known_value(&self, addr: u64, _: Width) -> Option<u64> {
        let m = lock(&self.inner);
        (!m.cpu.contains(&addr)).then(|| m.values.get(&addr).copied().unwrap_or(0))
    }

    fn peek(&self, addr: u64, _: Width) -> Option<u64> {
        Some(self.value(addr))
    }

    fn notify_when(&self, wait: WaitMemory, wake: Wake) {
        let mut m = lock(&self.inner);
        m.notified += 1;
        if wait.holds_for(m.values.get(&wait.addr).copied().unwrap_or(0)) {
            drop(m);
            wake();
        } else {
            m.pending.push((wait, wake));
        }
    }
}

/// One host queue call, as the fake saw it.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Execute {
        stitch: Vec<Barrier>,
        buffer: FakeBuffer,
    },
    SignalProgress(u64),
    WaitProgress(Queue, u64),
    SignalFence(FenceId, u64, Option<u64>),
    WaitFence(FenceId, u64),
    Label(WriteLabel),
    Present(Vec<Subresource>),
}

type Clock = BTreeMap<Queue, u64>;

#[derive(Default)]
struct Track {
    last_write: Option<(Queue, u64)>,
    reads: BTreeMap<Queue, u64>,
}

/// Host queues over a simulated card.
pub struct FakeQueues {
    /// Every call, in submission order.
    pub calls: Vec<(Queue, Op)>,
    /// Operations in the order the card ran them.
    pub ran: Vec<(Queue, Op)>,
    /// Barrier, entry-state and race errors found.
    pub errors: Vec<String>,
    /// Compositions in the order run: planes, back to front.
    pub composed: Vec<Vec<Subresource>>,
    /// Where each epoch began ([`Queues::epoch`]): the number of calls made before it.
    pub epochs: Vec<usize>,
    pending: BTreeMap<Queue, VecDeque<(Op, Clock)>>,
    progress: BTreeMap<Queue, Vec<(u64, Clock)>>,
    fences: BTreeMap<FenceId, (u64, Clock)>,
    clocks: BTreeMap<Queue, Clock>,
    /// Everything run so far, per queue (for submission-time knowledge).
    ran_count: Clock,
    states: HashMap<Subresource, State>,
    counts: HashMap<ResourceId, u32>,
    tracks: HashMap<Subresource, Track>,
    memory: Arc<FakeMemory>,
    seed: u64,
}

impl FakeQueues {
    #[must_use]
    pub fn new(memory: Arc<FakeMemory>, seed: u64) -> Self {
        Self {
            calls: Vec::new(),
            ran: Vec::new(),
            errors: Vec::new(),
            composed: Vec::new(),
            epochs: Vec::new(),
            pending: BTreeMap::new(),
            progress: BTreeMap::new(),
            fences: BTreeMap::new(),
            clocks: BTreeMap::new(),
            ran_count: Clock::new(),
            states: HashMap::new(),
            counts: HashMap::new(),
            tracks: HashMap::new(),
            memory,
            seed: seed | 1,
        }
    }

    /// The card's view of a resource: as [`crate::Runner::declare`].
    pub fn declare(&mut self, resource: ResourceId, subresources: u32, state: State) {
        self.counts.insert(resource, subresources);
        for index in 0..subresources {
            self.states.insert(Subresource { resource, index }, state);
        }
    }

    /// Whether every queue ran all it was given.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.pending.values().all(VecDeque::is_empty)
    }

    /// The operation each queue stands at, if any.
    #[must_use]
    pub fn heads(&self) -> Vec<(Queue, Op)> {
        self.pending
            .iter()
            .filter_map(|(q, p)| p.front().map(|(op, _)| (*q, op.clone())))
            .collect()
    }

    #[must_use]
    pub fn state(&self, sub: Subresource) -> State {
        self.states.get(&sub).copied().unwrap_or(State::COMMON)
    }

    fn push(&mut self, queue: Queue, op: Op) {
        self.calls.push((queue, op.clone()));
        // What already ran when the call is made comes before it.
        let known = self.ran_count.clone();
        self.pending
            .entry(queue)
            .or_default()
            .push_back((op, known));
        self.pump();
    }

    fn next(&mut self) -> u64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        self.seed
    }

    fn runnable(&self, queue: Queue) -> bool {
        let Some((op, _)) = self.pending.get(&queue).and_then(VecDeque::front) else {
            return false;
        };
        match op {
            Op::WaitProgress(on, v) => self
                .progress
                .get(on)
                .and_then(|p| p.last())
                .is_some_and(|(x, _)| x >= v),
            Op::WaitFence(f, v) => self.fences.get(f).is_some_and(|(x, _)| x >= v),
            _ => true,
        }
    }

    /// Runs what can run, in a seeded order among the queues.
    fn pump(&mut self) {
        loop {
            let ready: Vec<Queue> = self
                .pending
                .keys()
                .copied()
                .filter(|&q| self.runnable(q))
                .collect();
            if ready.is_empty() {
                return;
            }
            let q = ready[(self.next() % ready.len() as u64) as usize];
            let (op, known) = self
                .pending
                .get_mut(&q)
                .and_then(VecDeque::pop_front)
                .expect("ready");
            self.run(q, op, &known);
        }
    }

    fn join(into: &mut Clock, from: &Clock) {
        for (&q, &v) in from {
            let e = into.entry(q).or_insert(0);
            *e = (*e).max(v);
        }
    }

    fn run(&mut self, q: Queue, op: Op, known: &Clock) {
        let mut clock = self.clocks.remove(&q).unwrap_or_default();
        Self::join(&mut clock, known);
        let tick = clock.get(&q).copied().unwrap_or(0) + 1;
        clock.insert(q, tick);
        match &op {
            Op::Execute { stitch, buffer } => {
                for b in stitch {
                    self.barrier(q, &clock, b);
                }
                match buffer {
                    FakeBuffer::Segment { id, states } => self.segment(q, &clock, *id, states),
                    FakeBuffer::Compose { planes } => {
                        for &sub in planes {
                            self.access(
                                q,
                                &clock,
                                Access::new(sub, State::SHADER_RESOURCE),
                                false,
                                "compose",
                            );
                        }
                        self.composed.push(planes.clone());
                    }
                }
            }
            Op::SignalProgress(v) => self
                .progress
                .entry(q)
                .or_default()
                .push((*v, clock.clone())),
            Op::WaitProgress(on, v) => {
                if let Some((_, c)) = self
                    .progress
                    .get(on)
                    .and_then(|p| p.iter().find(|(x, _)| x >= v))
                {
                    let c = c.clone();
                    Self::join(&mut clock, &c);
                }
            }
            Op::SignalFence(f, v, addr) => {
                self.fences.insert(*f, (*v, clock.clone()));
                if let Some(addr) = addr {
                    self.memory.land(&WriteLabel::set(*addr, Width::W64, *v));
                }
            }
            Op::WaitFence(f, _) => {
                if let Some((_, c)) = self.fences.get(f) {
                    let c = c.clone();
                    Self::join(&mut clock, &c);
                }
            }
            Op::Label(label) => self.memory.land(label),
            Op::Present(_) => {}
        }
        self.ran_count.insert(q, tick);
        self.clocks.insert(q, clock);
        self.ran.push((q, op));
    }

    fn subs(&self, target: Target) -> Vec<Subresource> {
        match target {
            Target::Sub(s) => vec![s],
            Target::Whole(resource) => {
                let n = self.counts.get(&resource).copied().unwrap_or(1);
                (0..n)
                    .map(|index| Subresource { resource, index })
                    .collect()
            }
        }
    }

    fn barrier(&mut self, q: Queue, clock: &Clock, b: &Barrier) {
        for sub in self.subs(b.target) {
            let now = self.state(sub);
            if now != b.before {
                self.errors.push(format!(
                    "{q:?}: barrier on {sub:?} from {:?}, card has {now:?}",
                    b.before
                ));
            }
            self.access(q, clock, Access::new(sub, b.after), true, "barrier");
            self.states.insert(sub, b.after);
        }
    }

    fn segment(&mut self, q: Queue, clock: &Clock, id: SegmentId, states: &SegmentStates) {
        for a in &states.entry {
            let now = self.state(a.sub);
            if now != a.state {
                self.errors.push(format!(
                    "{q:?} {id:?}: {:?} needs {:?}, card has {now:?}",
                    a.sub, a.state
                ));
            }
            let writes = states.written.contains(&a.sub);
            self.access(q, clock, *a, writes, "segment");
        }
        for a in &states.exit {
            self.states.insert(a.sub, a.state);
        }
    }

    /// Race check: a write must come after every other queue's last access;
    /// a read after every other queue's last write.
    fn access(&mut self, q: Queue, clock: &Clock, a: Access, writes: bool, what: &str) {
        let tick = clock.get(&q).copied().unwrap_or(0);
        let track = self.tracks.entry(a.sub).or_default();
        let before = |(oq, ot): (Queue, u64)| oq == q || clock.get(&oq).copied().unwrap_or(0) >= ot;
        let mut race = track.last_write.is_some_and(|w| !before(w));
        if writes {
            race |= track.reads.iter().any(|(&oq, &ot)| !before((oq, ot)));
        }
        if race {
            self.errors.push(format!(
                "{q:?}: {what} on {:?} races with another queue",
                a.sub
            ));
        }
        if writes {
            track.last_write = Some((q, tick));
            track.reads.clear();
        } else {
            track.reads.insert(q, tick);
        }
    }
}

impl Queues for FakeQueues {
    type Buffer = FakeBuffer;

    fn execute(&mut self, queue: Queue, stitch: &[Barrier], buffer: FakeBuffer) {
        self.push(
            queue,
            Op::Execute {
                stitch: stitch.to_vec(),
                buffer,
            },
        );
    }

    fn signal_progress(&mut self, queue: Queue, value: u64) {
        self.push(queue, Op::SignalProgress(value));
    }

    fn wait_progress(&mut self, queue: Queue, on: Queue, value: u64) {
        self.push(queue, Op::WaitProgress(on, value));
    }

    fn signal_fence(&mut self, queue: Queue, fence: FenceId, value: u64, addr: Option<u64>) {
        self.push(queue, Op::SignalFence(fence, value, addr));
    }

    fn wait_fence(&mut self, queue: Queue, fence: FenceId, value: u64) {
        self.push(queue, Op::WaitFence(fence, value));
    }

    fn write_label(&mut self, queue: Queue, label: WriteLabel) {
        self.push(queue, Op::Label(label));
    }

    fn present(&mut self, queue: Queue, planes: &[Plane]) {
        self.push(queue, Op::Present(planes.iter().map(|p| p.sub).collect()));
    }

    fn epoch(&mut self) {
        self.epochs.push(self.calls.len());
    }
}
