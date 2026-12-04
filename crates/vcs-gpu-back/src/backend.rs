//! `vcs_graph::Queues` on a [`Host`]: what the submitting thread does.
//!
//! It only puts things in order. Per title queue: a host queue, a
//! progress fence for the graph's cross-queue waits, and the host queue's own fence,
//! signalled after every `ExecuteCommandLists` (the fence per submission). For a segment:
//!
//! 1. the stitch barriers the segment's queue cannot make are **lifted** to the direct
//!    queue, after the same waits, and the segment's queue waits for them
//!    ([`crate::barrier`]);
//! 2. `mem` is told the segment goes now ([`MemBridge::submit`]); the stagings it returns
//!    are copied on the segment's own queue, in an `ExecuteCommandLists` before the
//!    segment's (the boundary makes the copies visible to it);
//! 3. the remaining stitch barriers and the segment's list run in one
//!    `ExecuteCommandLists`;
//! 4. the segment is placed on the timeline behind the queue fence's new value, for the
//!    [`Lander`].
//!
//! Labels, and title fences the title placed in memory, are submissions with no list:
//! they stand behind the last value of their queue's fence, so they land as soon as the
//! work before them **on that queue** has run, whatever other queues still do (queues
//! are ordered only by fences and labels). Labels that set bits, clear bits, add or read
//! a clock are performed then, on the value in memory ([`crate::labels`]).
//!
//! **Queues.** The console has one graphics queue: a second is refused. Compute queues
//! keep the place the title gave them ([`Backend::declare_queue`]); those the console
//! runs ahead (pipes 1 and 3, a priority above the default) get D3D12's high priority.
//!
//! **What D3D12 has no equivalent for** is carried in the model and changes nothing
//! here: the engine a wait stops (a host wait stops the whole queue, the strictest) and
//! the cache actions given with labels and signals (a host fence or barrier makes the
//! work's writes visible, and a label never lands before its work has finished). DMA
//! operations the encoder has no path for are counted and logged
//! ([`BackendCounters::unsupported_dma`]), not dropped silently.
//!
//! **Batching** (`VCSTORE_ECL_BATCH=1`, off by default; a performance path being
//! measured). NVIDIA: each `ExecuteCommandLists` costs the submitting thread a few
//! microseconds to tens of microseconds, and the graph cuts a frame into hundreds of
//! segments. With batching on, a queue's lists are held until a fence operation, a
//! present or the end of the frame, then run in one call; between two segments of one
//! call goes a barrier that finishes what the first wrote with no state change, as the
//! boundary would have.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use vcs_graph::{
    Barrier, FenceId, Plane, Queue, QueueDesc, QueueError, QueueSet, Queues, Width, WriteLabel,
};

use crate::barrier::{BarrierModel, between_segments, host_kind, plan_stitch};
use crate::host::{Host, HostError, HostFenceId, HostKind, HostPriority, HostQueueId};
use crate::lander::Lander;
use crate::mem_bridge::{MemBridge, MemUse, lock};
use crate::pacing::{DEFAULT_PERIOD, Frames, Pacing};
use crate::present::{PresentOutcome, Presenter};
use crate::record::Recorded;
use vcs_mem::Staging;

/// Settings of the backend.
#[derive(Clone, Copy, Debug)]
pub struct BackendConfig {
    /// `VCSTORE_ECL_BATCH=1`: a queue's lists run in one `ExecuteCommandLists` per fence
    /// operation instead of one per segment. Off by default; being measured.
    pub batch: bool,
    /// The title's frame period until it sets one (1-4 intervals from a frame's origin
    /// to its display; `period - 1` frames may be in flight ahead).
    pub period: u8,
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            batch: std::env::var_os("VCSTORE_ECL_BATCH").is_some_and(|v| v == "1"),
            period: DEFAULT_PERIOD,
        }
    }
}

/// What the submitting thread did, for the bench.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackendCounters {
    /// `ExecuteCommandLists` calls and the lists in them.
    pub executes: u64,
    pub lists: u64,
    pub segments: u64,
    pub compositions: u64,
    /// Stitch barriers made on the segment's queue, and lifted to the direct queue.
    pub stitch_barriers: u64,
    pub lifted_barriers: u64,
    pub lifts: u64,
    /// Barriers put between segments of one call (batching).
    pub between_barriers: u64,
    /// Internal transitions a segment's queue could not make.
    pub illegal_internal: u64,
    /// Stagings copied before segments, and their bytes.
    pub stagings: u64,
    pub staged_bytes: u64,
    /// Calls the stagings' copies ran in (more than one per segment when a staging is
    /// larger than the host's upload space).
    pub upload_calls: u64,
    pub labels: u64,
    /// Labels performed when they pass (set bits, clear bits, add, timestamps).
    pub late_labels: u64,
    /// Barriers inside segments between a write of title memory and a later access of
    /// those bytes ([`crate::barrier::title_memory_between`]).
    pub title_barriers: u64,
    /// DMA operations with no host path, reported.
    pub unsupported_dma: u64,
    pub title_signals: u64,
    pub title_waits: u64,
    pub progress_signals: u64,
    pub progress_waits: u64,
    pub presents: u64,
    /// Lists the host refused to record or run, and failed host calls.
    pub errors: u64,
    /// Time the submitting thread spent in these calls.
    pub busy_ns: u64,
}

struct QueueState<L> {
    host: HostQueueId,
    kind: HostKind,
    progress: HostFenceId,
    /// Lists held for one call (batching), and the submissions they carry.
    batch: Vec<L>,
    batch_seqs: Vec<u64>,
    /// Progress waits since the queue's last call: what a lifted barrier must wait for
    /// too. Only the graph's own waits (never a title fence, which the CPU may signal
    /// only after the direct queue has moved).
    waits: Vec<(HostFenceId, u64)>,
    /// The upload queue's fence value this queue last waited for on the card.
    uploads_waited: u64,
}

/// Lists the resource side runs (`vcs_res::seam::Submission`), put on the graphics queue
/// in order by the submitting thread.
pub struct Inbox<L> {
    state: Mutex<InboxState<L>>,
    cv: Condvar,
}

struct InboxState<L> {
    lists: Vec<L>,
    pushed: u64,
    /// Pushes run so far, and the fence value they run behind.
    drained: u64,
    at: Option<(HostFenceId, u64)>,
}

impl<L> Inbox<L> {
    fn new() -> Self {
        Self {
            state: Mutex::new(InboxState {
                lists: Vec::new(),
                pushed: 0,
                drained: 0,
                at: None,
            }),
            cv: Condvar::new(),
        }
    }

    /// Lists to run on the graphics queue before the next segment there; returns a
    /// ticket for [`wait_run`](Self::wait_run).
    pub fn push(&self, lists: impl IntoIterator<Item = L>) -> u64 {
        let mut s = lock(&self.state);
        s.lists.extend(lists);
        s.pushed += 1;
        s.pushed
    }

    /// Waits until push `ticket` was put on the queue (at most `timeout`); the fence
    /// value it runs behind.
    pub fn wait_run(&self, ticket: u64, timeout: Duration) -> Option<Option<(HostFenceId, u64)>> {
        let end = Instant::now() + timeout;
        let mut s = lock(&self.state);
        while s.drained < ticket {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            s = self
                .cv
                .wait_timeout(s, left)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
        Some(s.at)
    }

    fn take(&self) -> (Vec<L>, u64) {
        let mut s = lock(&self.state);
        (std::mem::take(&mut s.lists), s.pushed)
    }

    fn ran(&self, upto: u64, at: Option<(HostFenceId, u64)>) {
        let mut s = lock(&self.state);
        if upto > s.drained {
            s.drained = upto;
            s.at = at;
        }
        drop(s);
        self.cv.notify_all();
    }
}

/// The graph's host queues on `H`, telling `mem` through `B`.
pub struct Backend<H: Host, B: MemBridge> {
    host: Arc<H>,
    bridge: Arc<B>,
    model: BarrierModel,
    config: BackendConfig,
    queues: BTreeMap<Queue, QueueState<H::List>>,
    queue_set: QueueSet,
    title_fences: HashMap<FenceId, HostFenceId>,
    lander: Lander,
    pacing: Arc<Pacing<H>>,
    presenter: Option<Box<dyn Presenter<H>>>,
    inbox: Arc<Inbox<H::List>>,
    counters: BackendCounters,
    last_error: Option<String>,
    /// Told when an epoch begins ([`Queues::epoch`]).
    on_epoch: Option<Box<dyn Fn() + Send + Sync>>,
    /// The host queue every staging's copies run on (made on first use;
    /// [`upload`](Self::upload)), and its kind.
    uploads: Option<(HostQueueId, HostKind)>,
    /// The value the upload queue's fence reaches after the last copies run on it.
    uploads_last: Option<u64>,
}

impl<H: Host, B: MemBridge> Backend<H, B> {
    pub fn new(host: Arc<H>, bridge: Arc<B>, config: BackendConfig) -> Self {
        let model = host.model();
        let lander = Lander::spawn(Arc::clone(&host), Arc::clone(&bridge));
        let pacing = Arc::new(Pacing::new(Arc::clone(&host), Frames::new(), config.period));
        tracing::info!(?model, batch = config.batch, "gpu-back");
        Self {
            host,
            bridge,
            model,
            config,
            queues: BTreeMap::new(),
            queue_set: QueueSet::new(),
            title_fences: HashMap::new(),
            lander,
            pacing,
            presenter: None,
            inbox: Arc::new(Inbox::new()),
            counters: BackendCounters::default(),
            last_error: None,
            on_epoch: None,
            uploads: None,
            uploads_last: None,
        }
    }

    #[must_use]
    pub fn host(&self) -> &Arc<H> {
        &self.host
    }

    #[must_use]
    pub fn bridge(&self) -> &Arc<B> {
        &self.bridge
    }

    #[must_use]
    pub const fn model(&self) -> BarrierModel {
        self.model
    }

    #[must_use]
    pub const fn counters(&self) -> BackendCounters {
        self.counters
    }

    /// What the last error counted in [`BackendCounters::errors`] was.
    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    fn error(&mut self, what: String) {
        self.counters.errors += 1;
        tracing::error!("{what}");
        self.last_error = Some(what);
    }

    /// The counters since the last call.
    pub fn take_counters(&mut self) -> BackendCounters {
        std::mem::take(&mut self.counters)
    }

    #[must_use]
    pub fn lander(&self) -> &Lander {
        &self.lander
    }

    /// Frame pacing, to share with the HLE's frame events and `vcs-res`'s frame clock.
    #[must_use]
    pub fn pacing(&self) -> &Arc<Pacing<H>> {
        &self.pacing
    }

    /// The resource side's lists, run on the graphics queue in order.
    #[must_use]
    pub fn inbox(&self) -> &Arc<Inbox<H::List>> {
        &self.inbox
    }

    /// `f` is called when an epoch begins ([`Queues::epoch`]): the title may have
    /// written what the submissions from then on read.
    pub fn on_epoch(&mut self, f: impl Fn() + Send + Sync + 'static) {
        self.on_epoch = Some(Box::new(f));
    }

    pub fn set_presenter(&mut self, presenter: Box<dyn Presenter<H>>) {
        self.presenter = Some(presenter);
    }

    /// A title queue as the title placed it (the HLE's queue creation), before its first
    /// use; refused as the console refuses it (a second graphics queue, a compute slot
    /// that does not exist or is taken).
    pub fn declare_queue(&mut self, desc: QueueDesc) -> Result<(), QueueError> {
        self.queue_set.declare(desc)
    }

    /// The host queue a title queue runs on (made on first use).
    pub fn host_queue(&mut self, queue: Queue) -> Result<HostQueueId, HostError> {
        Ok(self.state(queue)?.host)
    }

    /// The host fence standing for a title fence (made on first use).
    pub fn title_fence(&mut self, fence: FenceId) -> Result<HostFenceId, HostError> {
        if let Some(&f) = self.title_fences.get(&fence) {
            return Ok(f);
        }
        let f = self.host.create_fence(0)?;
        self.title_fences.insert(fence, f);
        Ok(f)
    }

    /// The CPU signals a title fence (the HLE's `Signal` on a fence object).
    pub fn cpu_signal(&mut self, fence: FenceId, value: u64) {
        let r = self
            .title_fence(fence)
            .and_then(|f| self.host.signal_cpu(f, value));
        self.note(r);
    }

    /// Runs every list held (batching) and the resource side's lists. The driver calls
    /// it at the end of each frame.
    pub fn flush_all(&mut self) {
        let start = Instant::now();
        self.drain_inbox();
        let queues: Vec<Queue> = self.queues.keys().copied().collect();
        for q in queues {
            self.flush(q);
        }
        self.busy(start);
    }

    fn busy(&mut self, start: Instant) {
        self.counters.busy_ns += start.elapsed().as_nanos() as u64;
    }

    fn note<T>(&mut self, r: Result<T, HostError>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                self.error(format!("host call failed: {e}"));
                None
            }
        }
    }

    fn state(&mut self, queue: Queue) -> Result<&mut QueueState<H::List>, HostError> {
        if !self.queues.contains_key(&queue) {
            if !queue.possible() {
                return Err(HostError::Unsupported(
                    "a second graphics queue (the console has one)",
                ));
            }
            let kind = host_kind(self.model, queue.kind);
            let priority = if self.queue_set.get(queue).high_priority() {
                HostPriority::High
            } else {
                HostPriority::Normal
            };
            let host = self.host.create_queue(kind, priority)?;
            self.lander.name_fence(self.host.queue_fence(host), format!("{:?}{}", queue.kind, queue.index));
            let progress = self.host.create_fence(0)?;
            self.queues.insert(
                queue,
                QueueState {
                    host,
                    kind,
                    progress,
                    batch: Vec::new(),
                    batch_seqs: Vec::new(),
                    waits: Vec::new(),
                    uploads_waited: 0,
                },
            );
        }
        Ok(self.queues.get_mut(&queue).expect("just made"))
    }

    /// Runs `lists` on `queue` now; places `seqs` behind the call.
    fn run(&mut self, queue: Queue, lists: Vec<H::List>, seqs: &[u64]) {
        let Ok(s) = self.state(queue) else { return };
        let hq = s.host;
        s.waits.clear();
        let n = lists.len() as u64;
        let r = self.host.execute(hq, lists);
        let at = self.note(r).map(|v| (self.host.queue_fence(hq), v));
        self.counters.executes += 1;
        self.counters.lists += n;
        for &seq in seqs {
            self.lander.place(seq, at);
        }
    }

    /// Runs what `queue` holds (batching).
    fn flush(&mut self, queue: Queue) {
        let Some(s) = self.queues.get_mut(&queue) else {
            return;
        };
        if s.batch.is_empty() {
            for seq in std::mem::take(&mut s.batch_seqs) {
                self.lander.place(seq, None);
            }
            return;
        }
        let lists = std::mem::take(&mut s.batch);
        let seqs = std::mem::take(&mut s.batch_seqs);
        self.run(queue, lists, &seqs);
    }

    /// Where the last work put on `queue` ends: (its fence, the value), `None` if
    /// nothing was put there.
    fn after(&self, queue: Queue) -> Option<(HostFenceId, u64)> {
        let s = self.queues.get(&queue)?;
        let v = self.host.executed(s.host);
        (v > 0).then(|| (self.host.queue_fence(s.host), v))
    }

    fn drain_inbox(&mut self) {
        let (lists, upto) = self.inbox.take();
        if lists.is_empty() {
            return;
        }
        self.flush(Queue::GRAPHICS);
        self.run(Queue::GRAPHICS, lists, &[]);
        let at = self.after(Queue::GRAPHICS);
        self.inbox.ran(upto, at);
    }

    /// Stitch barriers the segment's queue cannot make, made by the direct queue (the
    /// graphics queue's host queue) after the waits the segment's queue was given.
    fn lift(&mut self, queue: Queue, lifted: &[crate::HostBarrier]) {
        self.flush(queue);
        self.flush(Queue::GRAPHICS);
        let Ok(direct) = self.host_queue(Queue::GRAPHICS) else {
            return;
        };
        let Some(s) = self.queues.get(&queue) else {
            return;
        };
        let (hq, waits) = (s.host, s.waits.clone());
        for (f, v) in waits {
            let r = self.host.wait(direct, f, v);
            self.note(r);
        }
        let Some(mut rec) = (match self.host.open(HostKind::Direct) {
            Ok(r) => Some(r),
            Err(e) => self.note(Err(e)),
        }) else {
            return;
        };
        self.host.barriers(&mut rec, lifted);
        let Some(list) = (match self.host.close(rec) {
            Ok(l) => Some(l),
            Err(e) => self.note(Err(e)),
        }) else {
            return;
        };
        self.run(Queue::GRAPHICS, vec![list], &[]);
        if let Some((f, v)) = self.after(Queue::GRAPHICS) {
            let r = self.host.wait(hq, f, v);
            self.note(r);
        }
        self.counters.lifts += 1;
        self.counters.lifted_barriers += lifted.len() as u64;
    }

    /// The queue every staging's copies run on: one, which waits for nothing of the
    /// title's (made on first use).
    fn upload_queue(&mut self) -> Result<(HostQueueId, HostKind), HostError> {
        if let Some(u) = self.uploads {
            return Ok(u);
        }
        let kind = host_kind(self.model, vcs_graph::QueueKind::Copy);
        let u = (self.host.create_queue(kind, HostPriority::Normal)?, kind);
        self.uploads = Some(u);
        Ok(u)
    }

    /// Copies `stagings` to the card for a submission on `queue`.
    ///
    /// **One upload stream.** Every staging's copies run on one host queue of their own,
    /// which takes no title wait, in the order `mem` staged them; `queue` then waits on
    /// the card for that queue's fence before it runs more. The copies are ordered among
    /// themselves, whatever queue needs them, so what `mem` holds fresh is on the card
    /// for every queue that runs after it: on the submission's own queue they ran behind
    /// that queue's waits, and another queue reading the same bytes (fresh, so not
    /// copied again) could run before them and read older bytes, or have newer ones
    /// overwritten by an older copy run late. The upload queue waits only for the card's
    /// mappings (as every queue does), which wait only for work before a queue's first
    /// unmet wait: no cycle.
    ///
    /// A staging larger than the host's upload space streams through it: each full list
    /// runs, the next one goes on where it stopped. What was recorded runs even if a
    /// later piece failed, so the upload space it holds is freed once it has run.
    fn upload(&mut self, queue: Queue, stagings: &[Arc<Staging>]) {
        let (u, kind) = match self.upload_queue() {
            Ok(u) => u,
            Err(e) => {
                self.note::<()>(Err(e));
                return;
            }
        };
        // The copies go into tiles mapped by now.
        self.host.card_map(u);
        let mut last = None;
        let Some(mut rec) = (match self.host.open(kind) {
            Ok(r) => Some(r),
            Err(e) => self.note(Err(e)),
        }) else {
            return;
        };
        for st in stagings {
            self.counters.stagings += 1;
            self.counters.staged_bytes += st.len() as u64;
            let mut from = 0;
            loop {
                match self.host.upload(&mut rec, st, from) {
                    Ok(None) => break,
                    Ok(Some(at)) => {
                        let list = self.host.close(rec);
                        if let Some(list) = self.note(list) {
                            last = self.run_uploads(u, list).or(last);
                        }
                        rec = match self.host.open(kind) {
                            Ok(r) => r,
                            Err(e) => {
                                self.note::<()>(Err(e));
                                self.wait_uploads(queue, u, last);
                                return;
                            }
                        };
                        from = at;
                    }
                    Err(e) => {
                        self.note::<()>(Err(e));
                        break;
                    }
                }
            }
        }
        let list = self.host.close(rec);
        if let Some(list) = self.note(list) {
            last = self.run_uploads(u, list).or(last);
        }
        self.wait_uploads(queue, u, last);
    }

    /// Runs one list of copies on the upload queue: the value its fence reaches after it.
    fn run_uploads(&mut self, u: HostQueueId, list: H::List) -> Option<u64> {
        self.counters.upload_calls += 1;
        self.counters.executes += 1;
        self.counters.lists += 1;
        let r = self.host.execute(u, vec![list]);
        let value = self.note(r);
        self.uploads_last = value.or(self.uploads_last);
        value
    }

    /// `queue` waits on the card for the upload queue's copies up to `value`.
    fn wait_uploads(&mut self, queue: Queue, u: HostQueueId, value: Option<u64>) {
        let Some(value) = value else { return };
        if self.queues.get(&queue).is_some_and(|s| s.uploads_waited >= value) {
            return;
        }
        self.flush(queue);
        let Ok(s) = self.state(queue) else { return };
        let hq = s.host;
        let r = self.host.wait(hq, self.host.queue_fence(u), value);
        self.note(r);
        if let Some(s) = self.queues.get_mut(&queue) {
            s.uploads_waited = value;
        }
    }

    /// `queue` waits on the card for every copy run on the upload queue so far, before a
    /// submission that staged nothing itself.
    ///
    /// `mem` stages nothing for bytes it holds fresh, and it holds them fresh from the
    /// moment an earlier submission staged them, on whatever queue. Their copies may not
    /// have run yet: a queue that did not wait would read the card's older bytes, and,
    /// when the submission's writes are copied out before and after it, a copy that runs
    /// between the two shows as bytes the card changed, which then land over what the
    /// title stored since they were staged.
    fn wait_all_uploads(&mut self, queue: Queue) {
        if let (Some((u, _)), Some(value)) = (self.uploads, self.uploads_last) {
            self.wait_uploads(queue, u, Some(value));
        }
    }

    /// A submission with no list: it stands behind the last work of `queue`.
    fn submit_label(&mut self, queue: Queue, label: WriteLabel) {
        self.flush(queue);
        let seq = self.lander.push(vec![label]);
        if label.performed_late() {
            self.counters.late_labels += 1;
        }
        let memory = MemUse { queue: Some(queue), ..MemUse::default() };
        let stagings = self.bridge.submit(seq, &memory, &[label]);
        if !stagings.is_empty() {
            tracing::warn!("mem staged bytes for a label; they are not copied");
        }
        let at = self.after(queue);
        if vcs_mem::traced::hits(label.addr, label.width.bytes()) {
            vcs_mem::traced::submitted(seq);
            tracing::info!(
                seq,
                ?queue,
                addr = format_args!("{:#x}", label.addr),
                bytes = label.width.bytes(),
                op = ?label.op,
                value = format_args!("{:#x}", label.value),
                timing = ?label.timing,
                behind = ?at,
                done = ?at.map(|(f, _)| self.host.completed(f)),
                "trace-addr submitted: a label (lands when its queue's fence reaches `behind`)"
            );
        }
        self.lander.place(seq, at);
        self.counters.labels += 1;
    }

    fn open_barriers(
        &mut self,
        kind: HostKind,
        barriers: &[crate::HostBarrier],
    ) -> Option<H::List> {
        let rec = self.host.open(kind);
        let mut rec = self.note(rec)?;
        self.host.barriers(&mut rec, barriers);
        let list = self.host.close(rec);
        self.note(list)
    }
}

impl<H: Host, B: MemBridge> Queues for Backend<H, B> {
    type Buffer = Recorded<H::List>;

    fn execute(&mut self, queue: Queue, stitch: &[Barrier], mut buffer: Recorded<H::List>) {
        let start = Instant::now();
        if queue == Queue::GRAPHICS {
            self.drain_inbox();
        }
        let s = match self.state(queue) {
            Ok(s) => s,
            Err(e) => {
                self.error(format!("no host queue for {queue:?}: {e}"));
                return;
            }
        };
        let kind = s.kind;
        if buffer.kind != kind {
            self.error(format!(
                "{queue:?}: a {:?} list on a {kind:?} queue",
                buffer.kind
            ));
        }
        let host = Arc::clone(&self.host);
        let plan = plan_stitch(self.model, stitch, kind, |r| host.resource_kind(r));
        if !plan.lifted.is_empty() {
            self.lift(queue, &plan.lifted);
        }

        // `mem` first: the segment goes to the card now.
        let seq = self.lander.push(Vec::new());
        if vcs_mem::traced::on()
            && (vcs_mem::traced::hits_any(&buffer.memory.writes)
                || vcs_mem::traced::hits_any(&buffer.memory.unnamed))
        {
            vcs_mem::traced::submitted(seq);
            tracing::info!(
                seq,
                ?queue,
                segment = ?buffer.segment,
                named = vcs_mem::traced::hits_any(&buffer.memory.writes),
                recorded = buffer.list.is_some(),
                "trace-addr submitted: a segment that writes it"
            );
        }
        buffer.memory.queue = Some(queue);
        let stagings = self.bridge.submit(seq, &buffer.memory, &[]);
        // Title memory the submission reaches is mapped on the card before its uploads.
        let hq = self.state(queue).map(|s| s.host).ok();
        if let Some(hq) = hq {
            self.host.card_map(hq);
            self.host.before_segment(hq);
        }
        let reads_back = self.host.card_reads_back(seq);
        if stagings.is_empty() {
            self.wait_all_uploads(queue);
        } else {
            self.upload(queue, &stagings);
        }
        // What the submission writes, as it is before it runs: a call of its own after
        // the uploads (the copies read what they wrote).
        if reads_back {
            let rec = self.host.open(kind);
            if let Some(mut rec) = self.note(rec) {
                self.host.card_before(&mut rec, seq);
                let list = self.host.close(rec);
                if let Some(list) = self.note(list) {
                    self.flush(queue);
                    self.run(queue, vec![list], &[]);
                }
            }
        }

        self.counters.stitch_barriers += plan.local.len() as u64;
        let mut local = plan.local;
        let batching =
            self.config.batch && self.queues.get(&queue).is_some_and(|s| !s.batch.is_empty());
        if batching {
            local.insert(0, between_segments(self.model, kind));
            self.counters.between_barriers += 1;
        }
        let mut lists = Vec::with_capacity(2);
        if !local.is_empty()
            && let Some(l) = self.open_barriers(kind, &local)
        {
            lists.push(l);
        }
        if let Some(l) = buffer.list {
            lists.push(l);
        } else {
            let why = buffer
                .error
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_default();
            self.error(format!("{:?} was not recorded: {why}", buffer.segment));
        }
        if buffer.segment.is_some() {
            self.counters.segments += 1;
        } else {
            self.counters.compositions += 1;
        }
        self.counters.illegal_internal += u64::from(buffer.illegal);
        self.counters.title_barriers += u64::from(buffer.title_barriers);
        if !buffer.unsupported.is_empty() {
            self.counters.unsupported_dma += buffer.unsupported.len() as u64;
            for op in &buffer.unsupported {
                tracing::error!(?queue, kind = ?op.kind, "a DMA operation with no host path");
            }
        }
        // What the submission wrote, copied out right after it; it passes after the copy.
        let after = if reads_back {
            let rec = self.host.open(kind);
            self.note(rec).and_then(|mut rec| {
                self.host.card_after(&mut rec, seq);
                let list = self.host.close(rec);
                self.note(list)
            })
        } else {
            None
        };
        if let Some(after) = after {
            // In a call of its own: its boundary makes the segment's writes visible to
            // the copy (batched, it joins the batch).
            if self.config.batch {
                let s = self.queues.get_mut(&queue).expect("made above");
                s.batch.extend(lists);
                s.batch.push(after);
                s.batch_seqs.push(seq);
            } else {
                if !lists.is_empty() {
                    self.run(queue, lists, &[]);
                }
                self.run(queue, vec![after], &[seq]);
            }
        } else if self.config.batch {
            let s = self.queues.get_mut(&queue).expect("made above");
            s.batch.extend(lists);
            s.batch_seqs.push(seq);
        } else if lists.is_empty() {
            let at = self.after(queue);
            self.lander.place(seq, at);
        } else {
            self.run(queue, lists, &[seq]);
        }
        self.busy(start);
    }

    fn signal_progress(&mut self, queue: Queue, value: u64) {
        let start = Instant::now();
        self.flush(queue);
        if let Ok(s) = self.state(queue) {
            let (hq, f) = (s.host, s.progress);
            let r = self.host.signal(hq, f, value);
            self.note(r);
            self.counters.progress_signals += 1;
        }
        self.busy(start);
    }

    fn wait_progress(&mut self, queue: Queue, on: Queue, value: u64) {
        let start = Instant::now();
        self.flush(queue);
        let Ok(f) = self.state(on).map(|s| s.progress) else {
            return;
        };
        if let Ok(s) = self.state(queue) {
            s.waits.push((f, value));
            let hq = s.host;
            let r = self.host.wait(hq, f, value);
            self.note(r);
            self.counters.progress_waits += 1;
        }
        self.busy(start);
    }

    fn signal_fence(&mut self, queue: Queue, fence: FenceId, value: u64, addr: Option<u64>) {
        let start = Instant::now();
        self.flush(queue);
        let f = self.title_fence(fence);
        if let (Some(f), Ok(hq)) = (self.note(f), self.host_queue(queue)) {
            let r = self.host.signal(hq, f, value);
            self.note(r);
            self.counters.title_signals += 1;
        }
        if let Some(addr) = addr {
            // A fence the title reads in memory: a label, landed early.
            self.submit_label(queue, WriteLabel::set(addr, Width::W64, value));
        }
        self.busy(start);
    }

    fn wait_fence(&mut self, queue: Queue, fence: FenceId, value: u64) {
        let start = Instant::now();
        self.flush(queue);
        let f = self.title_fence(fence);
        if let (Some(f), Ok(hq)) = (self.note(f), self.host_queue(queue)) {
            let r = self.host.wait(hq, f, value);
            self.note(r);
            self.counters.title_waits += 1;
        }
        self.busy(start);
    }

    fn write_label(&mut self, queue: Queue, label: WriteLabel) {
        let start = Instant::now();
        self.submit_label(queue, label);
        self.busy(start);
    }

    fn epoch(&mut self) {
        self.bridge.epoch();
        if let Some(f) = &self.on_epoch {
            f();
        }
    }

    fn present(&mut self, queue: Queue, planes: &[Plane]) {
        let start = Instant::now();
        self.host.presented();
        self.flush(queue);
        let Ok(hq) = self.host_queue(queue) else {
            return;
        };
        let outcome = match self.presenter.as_mut() {
            Some(p) => p.present(&self.host, hq, planes),
            None => PresentOutcome::Skipped,
        };
        if let PresentOutcome::Lost(hr) = outcome {
            tracing::error!(
                hr = format_args!("{hr:#010x}"),
                "present: device or output lost"
            );
        }
        let at = self.after(queue).unwrap_or((self.host.queue_fence(hq), 0));
        self.pacing
            .presented(at, &outcome, planes.iter().map(|p| p.sub).collect());
        self.counters.presents += 1;
        self.busy(start);
    }
}
