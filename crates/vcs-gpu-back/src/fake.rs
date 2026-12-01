//! A host on the CPU, an encoder and a `mem` bridge for tests and the bench.
//!
//! [`FakeHost`] runs each queue's operations in order as soon as they can run (a wait
//! stands until its fence is reached), and checks what D3D12 would refuse or get wrong:
//!
//! - a list run on a queue of another kind;
//! - a barrier a queue of that kind cannot make;
//! - a barrier whose "before" is not the state (legacy) or layout (enhanced) the
//!   sub-resource is in;
//! - a command that uses a sub-resource in a state it is not in;
//! - two queues touching a sub-resource, one writing, with no fence ordering them
//!   (vector clocks over fences).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use vcs_graph::fake::FakeMemory;
use vcs_graph::{
    Access as GAccess, LabelOp, Plane, Queue, ResourceId, State, Subresource, TimeSource,
    WriteLabel,
};
use vcs_mem::{Span, Staging};

use crate::barrier::{BarrierModel, HostBarrier, Layout, Legacy, Sub, enhanced, legacy};
use crate::host::{Host, HostError, HostFenceId, HostKind, HostPriority, HostQueueId, ResKind};
use crate::mem_bridge::{MemBridge, MemUse, lock};
use crate::record::{EncodeWork, Encoder};

/// One recorded operation.
#[derive(Clone, Debug, PartialEq)]
pub enum FakeOp {
    Barriers(Vec<HostBarrier>),
    /// Bytes copied from a staging.
    Upload(u64),
    /// A command using sub-resources in states.
    Work(Vec<GAccess>),
}

/// An open list.
#[derive(Debug)]
pub struct FakeRec {
    pub kind: HostKind,
    pub ops: Vec<FakeOp>,
    /// Staged bytes this list copies ([`FakeHost::with_upload_ring`]).
    staged: u64,
}

/// A closed list.
#[derive(Debug)]
pub struct FakeList {
    pub kind: HostKind,
    pub ops: Vec<FakeOp>,
}

type Clock = BTreeMap<HostQueueId, u64>;

enum QOp {
    Execute(Vec<FakeList>, u64),
    Signal(HostFenceId, u64),
    Wait(HostFenceId, u64),
}

struct FQueue {
    kind: HostKind,
    priority: HostPriority,
    fence: HostFenceId,
    executed: u64,
    pending: VecDeque<QOp>,
    clock: Clock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostState {
    Legacy(Legacy),
    Layout(Layout),
    /// Enhanced buffers: no state.
    Any,
}

#[derive(Default)]
struct Track {
    last_write: Option<(HostQueueId, u64)>,
    reads: BTreeMap<HostQueueId, u64>,
}

#[derive(Default)]
struct Inner {
    queues: Vec<FQueue>,
    /// Each fence's value and the clocks it was set with, by value.
    fences: Vec<(u64, Vec<(u64, Clock)>)>,
    states: HashMap<Subresource, HostState>,
    counts: HashMap<ResourceId, u32>,
    kinds: HashMap<ResourceId, ResKind>,
    tracks: HashMap<Subresource, Track>,
    errors: Vec<String>,
    /// Operations run, per queue, in the order run.
    ran: Vec<(HostQueueId, String)>,
    uploaded: u64,
}

/// A host on the CPU.
pub struct FakeHost {
    model: BarrierModel,
    /// Staged bytes one list may copy (`None`: any): the D3D12 host's upload ring.
    ring: Option<u64>,
    inner: Mutex<Inner>,
    opened: AtomicU64,
    ticks: AtomicU64,
}

impl FakeHost {
    #[must_use]
    pub fn new(model: BarrierModel) -> Self {
        Self {
            model,
            ring: None,
            inner: Mutex::new(Inner::default()),
            opened: AtomicU64::new(0),
            ticks: AtomicU64::new(0),
        }
    }

    /// The host with room for `bytes` of staged copies per list, as the D3D12 host's
    /// upload ring holds a list's copies until it runs.
    #[must_use]
    pub const fn with_upload_ring(mut self, bytes: u64) -> Self {
        self.ring = Some(bytes);
        self
    }

    /// A title resource of `subresources` sub-resources in `state`: as
    /// `vcs_graph::Runner::declare`, with its host kind.
    pub fn declare(&self, resource: ResourceId, subresources: u32, state: State, kind: ResKind) {
        let mut i = lock(&self.inner);
        i.counts.insert(resource, subresources);
        i.kinds.insert(resource, kind);
        let st = host_state(self.model, state, kind);
        for index in 0..subresources {
            i.states.insert(Subresource { resource, index }, st);
        }
    }

    /// Errors found.
    #[must_use]
    pub fn errors(&self) -> Vec<String> {
        lock(&self.inner).errors.clone()
    }

    /// Operations run, in order.
    #[must_use]
    pub fn ran(&self) -> Vec<(HostQueueId, String)> {
        lock(&self.inner).ran.clone()
    }

    /// Whether every queue ran all it was given.
    #[must_use]
    pub fn idle(&self) -> bool {
        lock(&self.inner)
            .queues
            .iter()
            .all(|q| q.pending.is_empty())
    }

    /// Bytes uploaded.
    #[must_use]
    pub fn uploaded(&self) -> u64 {
        lock(&self.inner).uploaded
    }

    /// Lists opened.
    #[must_use]
    pub fn opened(&self) -> u64 {
        self.opened.load(Ordering::Relaxed)
    }

    fn push(&self, queue: HostQueueId, op: QOp) {
        let mut i = lock(&self.inner);
        i.queues[queue.0 as usize].pending.push_back(op);
        i.pump(self.model);
    }
}

fn host_state(model: BarrierModel, state: State, kind: ResKind) -> HostState {
    match (model, kind) {
        (BarrierModel::Legacy, _) => HostState::Legacy(legacy(state, kind)),
        (BarrierModel::Enhanced, ResKind::Texture) => HostState::Layout(enhanced(state, kind).0),
        (BarrierModel::Enhanced, ResKind::Buffer) => HostState::Any,
    }
}

impl Inner {
    fn runnable(&self, q: usize) -> bool {
        match self.queues[q].pending.front() {
            None => false,
            Some(QOp::Wait(f, v)) => self.fences[f.0 as usize].0 >= *v,
            Some(_) => true,
        }
    }

    fn pump(&mut self, model: BarrierModel) {
        loop {
            let Some(q) = (0..self.queues.len()).find(|&q| self.runnable(q)) else {
                return;
            };
            let op = self.queues[q].pending.pop_front().expect("runnable");
            self.run(model, q, op);
        }
    }

    fn join(into: &mut Clock, from: &Clock) {
        for (&q, &v) in from {
            let e = into.entry(q).or_insert(0);
            *e = (*e).max(v);
        }
    }

    fn set_fence(&mut self, f: HostFenceId, v: u64, clock: Clock) {
        let fence = &mut self.fences[f.0 as usize];
        fence.0 = fence.0.max(v);
        fence.1.push((v, clock));
    }

    fn run(&mut self, model: BarrierModel, q: usize, op: QOp) {
        let id = HostQueueId(q as u16);
        let mut clock = std::mem::take(&mut self.queues[q].clock);
        let tick = clock.get(&id).copied().unwrap_or(0) + 1;
        clock.insert(id, tick);
        match op {
            QOp::Execute(lists, value) => {
                let kind = self.queues[q].kind;
                for list in lists {
                    if list.kind != kind {
                        self.errors.push(format!(
                            "{id:?}: a {:?} list on a {kind:?} queue",
                            list.kind
                        ));
                    }
                    for op in &list.ops {
                        self.op(model, id, kind, &clock, op);
                    }
                }
                self.queues[q].executed = value;
                let f = self.queues[q].fence;
                self.set_fence(f, value, clock.clone());
                self.ran.push((id, format!("execute {value}")));
            }
            QOp::Signal(f, v) => {
                self.set_fence(f, v, clock.clone());
                self.ran.push((id, format!("signal {f:?} {v}")));
            }
            QOp::Wait(f, v) => {
                if let Some((_, c)) = self.fences[f.0 as usize].1.iter().find(|(x, _)| *x >= v) {
                    let c = c.clone();
                    Self::join(&mut clock, &c);
                }
                self.ran.push((id, format!("wait {f:?} {v}")));
            }
        }
        self.queues[q].clock = clock;
    }

    fn subs(&self, resource: ResourceId, sub: Sub) -> Vec<Subresource> {
        match sub {
            Sub::One(index) => vec![Subresource { resource, index }],
            Sub::All => (0..self.counts.get(&resource).copied().unwrap_or(1))
                .map(|index| Subresource { resource, index })
                .collect(),
        }
    }

    fn kind_of(&self, r: ResourceId) -> ResKind {
        self.kinds.get(&r).copied().unwrap_or(ResKind::Texture)
    }

    fn state(&self, sub: Subresource) -> HostState {
        self.states
            .get(&sub)
            .copied()
            .unwrap_or(HostState::Legacy(Legacy::COMMON))
    }

    fn op(
        &mut self,
        model: BarrierModel,
        q: HostQueueId,
        kind: HostKind,
        clock: &Clock,
        op: &FakeOp,
    ) {
        match op {
            FakeOp::Upload(n) => self.uploaded += n,
            FakeOp::Barriers(bs) => {
                for b in bs {
                    self.barrier(model, q, kind, clock, b);
                }
            }
            FakeOp::Work(accesses) => {
                for a in accesses {
                    let res = self.kind_of(a.sub.resource);
                    let want = host_state(model, a.state, res);
                    let now = self.normalized(model, a.sub);
                    if want != HostState::Any && now != want {
                        self.errors.push(format!(
                            "{q:?}: {:?} used as {:?}, host has {now:?}",
                            a.sub, a.state
                        ));
                    }
                    self.access(q, clock, a.sub, a.state.is_write());
                }
            }
        }
    }

    /// The state with the model's view of "never set" (common).
    fn normalized(&self, model: BarrierModel, sub: Subresource) -> HostState {
        match (model, self.state(sub)) {
            (BarrierModel::Enhanced, HostState::Legacy(_)) => match self.kind_of(sub.resource) {
                ResKind::Texture => HostState::Layout(Layout::Common),
                ResKind::Buffer => HostState::Any,
            },
            (_, s) => s,
        }
    }

    fn barrier(
        &mut self,
        model: BarrierModel,
        q: HostQueueId,
        kind: HostKind,
        clock: &Clock,
        b: &HostBarrier,
    ) {
        match *b {
            HostBarrier::Uav | HostBarrier::Global { .. } => {}
            HostBarrier::Transition {
                resource,
                sub,
                before,
                after,
            } => {
                let allowed = Legacy::allowed(kind);
                if (before.0 | after.0) & !allowed != 0 {
                    self.errors
                        .push(format!("{q:?}: {kind:?} queue cannot make {b:?}"));
                }
                for s in self.subs(resource, sub) {
                    let now = self.normalized(model, s);
                    if now != HostState::Legacy(before) {
                        self.errors
                            .push(format!("{q:?}: {s:?} from {before:?}, host has {now:?}"));
                    }
                    self.states.insert(s, HostState::Legacy(after));
                    self.access(q, clock, s, true);
                }
            }
            HostBarrier::Texture {
                resource,
                sub,
                layout_before,
                layout_after,
                access_after,
                ..
            } => {
                if !layout_before.allowed_on(kind)
                    || !layout_after.allowed_on(kind)
                    || !access_after.allowed_on(kind)
                {
                    self.errors
                        .push(format!("{q:?}: {kind:?} queue cannot make {b:?}"));
                }
                for s in self.subs(resource, sub) {
                    let now = self.normalized(model, s);
                    if now != HostState::Layout(layout_before) {
                        self.errors.push(format!(
                            "{q:?}: {s:?} from {layout_before:?}, host has {now:?}"
                        ));
                    }
                    self.states.insert(s, HostState::Layout(layout_after));
                    self.access(q, clock, s, true);
                }
            }
            HostBarrier::Buffer { access_after, .. } => {
                if !access_after.allowed_on(kind) {
                    self.errors
                        .push(format!("{q:?}: {kind:?} queue cannot make {b:?}"));
                }
            }
        }
    }

    /// A write must come after every other queue's last access; a read after every
    /// other queue's last write.
    fn access(&mut self, q: HostQueueId, clock: &Clock, sub: Subresource, writes: bool) {
        let tick = clock.get(&q).copied().unwrap_or(0);
        let track = self.tracks.entry(sub).or_default();
        let before =
            |(oq, ot): (HostQueueId, u64)| oq == q || clock.get(&oq).copied().unwrap_or(0) >= ot;
        let mut race = track.last_write.is_some_and(|w| !before(w));
        if writes {
            race |= track.reads.iter().any(|(&oq, &ot)| !before((oq, ot)));
        }
        if race {
            self.errors
                .push(format!("{q:?}: {sub:?} races with another queue"));
        }
        if writes {
            track.last_write = Some((q, tick));
            track.reads.clear();
        } else {
            track.reads.insert(q, tick);
        }
    }
}

impl Host for FakeHost {
    type Recording = FakeRec;
    type List = FakeList;

    fn model(&self) -> BarrierModel {
        self.model
    }

    fn create_queue(
        &self,
        kind: HostKind,
        priority: HostPriority,
    ) -> Result<HostQueueId, HostError> {
        let mut i = lock(&self.inner);
        let fence = HostFenceId(i.fences.len() as u32);
        i.fences.push((0, Vec::new()));
        let id = HostQueueId(i.queues.len() as u16);
        i.queues.push(FQueue {
            kind,
            priority,
            fence,
            executed: 0,
            pending: VecDeque::new(),
            clock: Clock::new(),
        });
        Ok(id)
    }

    fn queue_kind(&self, queue: HostQueueId) -> HostKind {
        lock(&self.inner).queues[queue.0 as usize].kind
    }

    fn queue_priority(&self, queue: HostQueueId) -> HostPriority {
        lock(&self.inner).queues[queue.0 as usize].priority
    }

    fn clock(&self, source: TimeSource) -> u64 {
        // A clock that only moves forward; the system clock is apart from the GPU's.
        let t = self.ticks.fetch_add(1, Ordering::Relaxed) + 1;
        match source {
            TimeSource::Gpu => t,
            TimeSource::System => t | (1 << 62),
        }
    }

    fn queue_fence(&self, queue: HostQueueId) -> HostFenceId {
        lock(&self.inner).queues[queue.0 as usize].fence
    }

    fn create_fence(&self, initial: u64) -> Result<HostFenceId, HostError> {
        let mut i = lock(&self.inner);
        let id = HostFenceId(i.fences.len() as u32);
        i.fences.push((initial, Vec::new()));
        Ok(id)
    }

    fn open(&self, kind: HostKind) -> Result<FakeRec, HostError> {
        self.opened.fetch_add(1, Ordering::Relaxed);
        Ok(FakeRec {
            kind,
            ops: Vec::new(),
            staged: 0,
        })
    }

    fn barriers(&self, rec: &mut FakeRec, barriers: &[HostBarrier]) {
        rec.ops.push(FakeOp::Barriers(barriers.to_vec()));
    }

    fn upload(&self, rec: &mut FakeRec, staging: &Arc<Staging>, from: u64) -> Result<Option<u64>, HostError> {
        let total = staging.len() as u64;
        let room = self.ring.map_or(u64::MAX, |r| r.saturating_sub(rec.staged));
        if room == 0 {
            return if rec.staged == 0 {
                Err(HostError::Unsupported("an upload ring of no bytes"))
            } else {
                Ok(Some(from))
            };
        }
        let n = (total - from.min(total)).min(room);
        rec.staged += n;
        rec.ops.push(FakeOp::Upload(n));
        Ok((from + n < total).then_some(from + n))
    }

    fn close(&self, rec: FakeRec) -> Result<FakeList, HostError> {
        Ok(FakeList {
            kind: rec.kind,
            ops: rec.ops,
        })
    }

    fn execute(&self, queue: HostQueueId, lists: Vec<FakeList>) -> Result<u64, HostError> {
        let value = {
            let mut i = lock(&self.inner);
            let q = &mut i.queues[queue.0 as usize];
            // The value the next call signals: one past the last one given.
            let given = q
                .pending
                .iter()
                .filter_map(|op| match op {
                    QOp::Execute(_, v) => Some(*v),
                    _ => None,
                })
                .max()
                .unwrap_or(q.executed);
            given + 1
        };
        self.push(queue, QOp::Execute(lists, value));
        Ok(value)
    }

    fn executed(&self, queue: HostQueueId) -> u64 {
        let i = lock(&self.inner);
        let q = &i.queues[queue.0 as usize];
        q.pending
            .iter()
            .filter_map(|op| match op {
                QOp::Execute(_, v) => Some(*v),
                _ => None,
            })
            .max()
            .unwrap_or(q.executed)
    }

    fn signal(&self, queue: HostQueueId, fence: HostFenceId, value: u64) -> Result<(), HostError> {
        self.push(queue, QOp::Signal(fence, value));
        Ok(())
    }

    fn wait(&self, queue: HostQueueId, fence: HostFenceId, value: u64) -> Result<(), HostError> {
        self.push(queue, QOp::Wait(fence, value));
        Ok(())
    }

    fn signal_cpu(&self, fence: HostFenceId, value: u64) -> Result<(), HostError> {
        let mut i = lock(&self.inner);
        i.set_fence(fence, value, Clock::new());
        i.pump(self.model);
        Ok(())
    }

    fn completed(&self, fence: HostFenceId) -> u64 {
        lock(&self.inner).fences[fence.0 as usize].0
    }

    fn wait_cpu(
        &self,
        targets: &[(HostFenceId, u64)],
        timeout: Duration,
    ) -> Result<bool, HostError> {
        if targets.iter().any(|&(f, v)| self.completed(f) >= v) {
            return Ok(true);
        }
        std::thread::sleep(timeout.min(Duration::from_millis(1)));
        Ok(targets.iter().any(|&(f, v)| self.completed(f) >= v))
    }

    fn resource_kind(&self, resource: ResourceId) -> ResKind {
        lock(&self.inner).kind_of(resource)
    }
}

/// An encoder that records each command's accesses, so [`FakeHost`] checks them.
///
/// Words `[1, addr_lo, addr_hi, len]` declare a read of title memory, `[2, ...]` a
/// write; anything else declares nothing.
#[derive(Default)]
pub struct FakeEncoder;

impl FakeEncoder {
    /// What a command's words declare.
    fn declared(words: &[u32]) -> MemUse {
        let mut memory = MemUse::default();
        if let [tag @ (1 | 2), lo, hi, len, ..] = *words {
            let addr = u64::from(lo) | (u64::from(hi) << 32);
            let span = Span::new(addr, addr + u64::from(len));
            if tag == 1 {
                memory.reads.push(span);
            } else {
                memory.writes.push(span);
            }
        }
        memory
    }
}

impl Encoder<FakeHost> for FakeEncoder {
    fn encode(&self, _: &FakeHost, rec: &mut FakeRec, work: &EncodeWork<'_>, memory: &mut MemUse) {
        rec.ops.push(FakeOp::Work(work.accesses.to_vec()));
        let d = Self::declared(work.words);
        memory.reads.extend(d.reads);
        memory.writes.extend(d.writes);
    }

    fn footprint(&self, work: &EncodeWork<'_>) -> Option<MemUse> {
        Some(Self::declared(work.words))
    }

    fn compose(&self, _: &FakeHost, rec: &mut FakeRec, _: Queue, planes: &[Plane], _: &mut MemUse) {
        rec.ops.push(FakeOp::Work(
            planes
                .iter()
                .map(|p| GAccess::new(p.sub, State::SHADER_RESOURCE))
                .collect(),
        ));
    }
}

/// A `mem` bridge over `vcs-graph`'s fake memory: labels land there (waking the graph's
/// CPU-path waits) when their submission passes, those that depend on memory computed
/// from what is there then and timestamps from the host's clock; submissions are
/// logged. `stage` bytes are handed back as one staging per submission that reads.
pub struct FakeBridge {
    pub memory: Arc<FakeMemory>,
    pub submitted: Mutex<Vec<(u64, MemUse, Vec<WriteLabel>)>>,
    /// Submissions passed, in the order they did.
    pub landed: Mutex<Vec<u64>>,
    pub stage: u64,
}

impl FakeBridge {
    #[must_use]
    pub fn new(memory: Arc<FakeMemory>) -> Self {
        Self {
            memory,
            submitted: Mutex::new(Vec::new()),
            landed: Mutex::new(Vec::new()),
            stage: 0,
        }
    }
}

impl MemBridge for FakeBridge {
    fn submit(&self, seq: u64, memory: &MemUse, labels: &[WriteLabel]) -> Vec<Arc<Staging>> {
        lock(&self.submitted).push((seq, memory.clone(), labels.to_vec()));
        if self.stage == 0 || memory.reads.is_empty() {
            return Vec::new();
        }
        let mut st = Staging::new(vcs_mem::Fence(seq));
        let to = vcs_mem::PhysSpan::new(vcs_mem::Backing::Section(1), Span::new(0, self.stage));
        st.push(to, &vec![0; self.stage as usize]);
        vec![Arc::new(st)]
    }

    fn passed(&self, seq: u64, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64) {
        for l in labels {
            match l.op {
                LabelOp::Timestamp(source) => {
                    self.memory
                        .land(&WriteLabel::set(l.addr, l.width, clock(source)));
                }
                _ => self.memory.land(l),
            }
        }
        lock(&self.landed).push(seq);
    }
}
