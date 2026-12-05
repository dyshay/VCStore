//! What the backend needs from `mem`, and an adapter over `vcs_mem::Mem`.
//!
//! The backend tells `mem` of each submission when it goes to the card, which is after
//! its waits are met (`vcs_mem::Submission`'s rule), and gets back the stagings to copy
//! to the card before it: `mem`'s C→G copies, which the backend runs on its one upload
//! queue, in the order `mem` staged them, and the segment's queue waits for on the card.
//! Once a submission's own queue has passed it ([`crate::timeline`]), the [`Lander`](crate::Lander) tells `mem`, which lands what it
//! wrote, data before labels, and performs its labels whose value depends on memory or a
//! clock ([`crate::labels`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use vcs_graph::{TimeSource, WriteLabel};
use vcs_mem::shared::holds::{BRIDGE, Split, Timed};
use vcs_mem::{
    CardMemory, CardSubmission, Fence, Label, Mem, MemError, PhysSpan, Span, Staging, Submission,
};

pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a segment's commands read and write in title memory, as its encoder found them.
///
/// `writes` are bytes the commands name; `unnamed` are ranges a shader may write at
/// addresses it computes (a read-write view from a root argument or a descriptor table),
/// which `mem`'s safety rule makes class S and lands in full.
///
/// `tables` is not title memory: the host descriptor tables made for the segment's works
/// while it was recorded (`vcs-desc`'s ring runs, held until the submission is known),
/// given their fence when it goes to the card. `is_empty` does not look at it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemUse {
    pub reads: Vec<Span>,
    pub writes: Vec<Span>,
    pub unnamed: Vec<Span>,
    pub tables: Vec<u64>,
    /// The title queue the submission runs on, for the log when `mem` refuses part of it.
    pub queue: Option<vcs_graph::Queue>,
    /// The buffer views of the whole view heap are in `reads` already (a work that picks
    /// buffers from the whole heap declared them): the segment's other such works add
    /// them no more.
    pub heap_read: bool,
}

impl MemUse {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reads.is_empty() && self.writes.is_empty() && self.unnamed.is_empty()
    }
}

/// `mem`, as the backend sees it. Called from the submitting thread (`submit`) and the
/// lander (`landed`); implementations keep their own lock.
pub trait MemBridge: Send + Sync + 'static {
    /// Submission `seq` goes to the card now: what it reads must be there. Returns what
    /// to copy to the card before it, in order.
    fn submit(&self, seq: u64, memory: &MemUse, labels: &[WriteLabel]) -> Vec<Arc<Staging>>;
    /// Submission `seq` finished on its own queue (earlier ones on other queues may not
    /// have); `labels` are its labels, in order. Those whose value depends on memory or a
    /// clock are performed now, reading the host's clock through `clock`.
    fn passed(&self, seq: u64, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64);
    /// An epoch of the work graph begins (`vcs_graph::Queues::epoch`), before the
    /// submissions it covers. The default does nothing.
    fn epoch(&self) {}
}

/// Stagings `mem` handed to its card, for the backend to record.
#[derive(Clone, Default)]
pub struct Taken(Arc<Mutex<Vec<Arc<Staging>>>>);

impl Taken {
    /// The stagings handed over since the last call.
    #[must_use]
    pub fn take(&self) -> Vec<Arc<Staging>> {
        std::mem::take(&mut *lock(&self.0))
    }
}

/// A `CardMemory` that keeps each staging `mem` uploads, for the backend to copy on the
/// queue of the segment that needs it, and passes every other call to `inner`.
///
/// With `forward` off, uploads are not given to `inner`: the backend's copies are the
/// card's uploads. Stagings go to the backend as they are, and single uploads (`mem`'s
/// "always copy" copies range by range) are gathered into one staging per submission,
/// handed over when the submission executes. With `forward` on, `inner` gets every upload
/// too (a fake card that must see the bytes).
pub struct Tap<C> {
    pub inner: C,
    taken: Taken,
    forward: bool,
    /// Single uploads since the last submission (`forward` off).
    gathered: Staging,
}

impl<C: CardMemory> Tap<C> {
    /// The tap, and the handle the bridge takes stagings from.
    pub fn new(inner: C, forward: bool) -> (Self, Taken) {
        let taken = Taken::default();
        (
            Self {
                inner,
                taken: taken.clone(),
                forward,
                gathered: Staging::new(Fence(0)),
            },
            taken,
        )
    }
}

impl<C: CardMemory> CardMemory for Tap<C> {
    fn shown(&mut self, views: &[(Span, PhysSpan)]) {
        self.inner.shown(views);
    }

    fn take_displaced(&mut self) -> Option<Vec<Span>> {
        self.inner.take_displaced()
    }

    fn forget(&mut self, phys: PhysSpan) {
        self.inner.forget(phys);
    }

    fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        if self.forward {
            self.inner.upload(to, bytes)
        } else {
            self.gathered.push(to, bytes);
            Ok(())
        }
    }

    fn upload_staged(&mut self, staging: &Arc<Staging>) -> Result<(), MemError> {
        lock(&self.taken.0).push(Arc::clone(staging));
        if self.forward {
            self.inner.upload_staged(staging)?;
        }
        Ok(())
    }

    fn execute(&mut self, submission: &CardSubmission) -> Result<(), MemError> {
        if !self.gathered.is_empty() {
            let mut st = std::mem::replace(&mut self.gathered, Staging::new(Fence(0)));
            st.fence = submission.fence;
            lock(&self.taken.0).push(Arc::new(st));
        }
        self.inner.execute(submission)
    }

    fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
        self.inner.wait(fence)
    }

    fn read_back(&mut self, fence: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.inner.read_back(fence, from, out)
    }

    fn changed(&mut self, fence: Fence, from: PhysSpan) -> Result<Vec<vcs_mem::Span>, MemError> {
        self.inner.changed(fence, from)
    }

    fn changes_known(&mut self, fence: Fence, from: PhysSpan) -> bool {
        self.inner.changes_known(fence, from)
    }

    fn read_back_is_whole(&self) -> bool {
        self.inner.read_back_is_whole()
    }

    fn read_back_whole_for(&self, fence: Fence) -> bool {
        self.inner.read_back_whole_for(fence)
    }

    fn same_as(&mut self, fence: Fence, from: PhysSpan, title: &[u8]) -> Option<Vec<vcs_mem::Span>> {
        self.inner.same_as(fence, from, title)
    }

    fn release(&mut self, fence: Fence) {
        self.inner.release(fence);
    }

    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.inner.read_now(from, out)
    }

    fn changed_parts(
        &mut self,
        fence: Fence,
        from: PhysSpan,
        each: &mut vcs_mem::PartVisitor<'_>,
    ) -> Option<Result<(), MemError>> {
        self.inner.changed_parts(fence, from, each)
    }
}

/// [`MemBridge`] over a `vcs_mem::Mem` whose card is a [`Tap`].
///
/// The backend's sequence numbers are `mem`'s fences, retired one by one as their queues
/// pass them. Labels that set a value become `mem` labels, landed after the data. Labels
/// that combine with the value there (bits, adds) and timestamps are not card writes:
/// they are performed in title memory when they pass ([`crate::labels`]), through `mem`
/// ([`Mem::update_label`]), on the value there then. A submission
/// with any of those has all its labels performed that way, in its order, so a set and an
/// add at one address keep theirs.
pub struct MemOver<M> {
    mem: Mutex<M>,
    taken: Taken,
    errors: AtomicU64,
    /// Ranges cut out of its submissions: where `mem` maps nothing, or the HLE holds.
    cuts: AtomicU64,
    /// The landing totals at the start of the current second, and when it began.
    second: Mutex<(std::time::Instant, vcs_mem::landing::Totals)>,
    /// Ranges `mem` does not map that were cut out of submissions, each said once.
    gaps_said: Mutex<std::collections::HashSet<(u64, u64)>>,
    /// One memory synchronisation per epoch (`vcs_mem::Config::epoch_sync`, which the
    /// caller sets on `mem` too): `mem` is told when an epoch begins, and title ranges
    /// found mapped and not held are not asked about again in the epoch.
    epoch_sync: bool,
    /// With `epoch_sync`: what the current epoch found ([`KnownMapped`]).
    known: Mutex<KnownMapped>,
    /// `VCSTORE_SPAN_MEMO` (spans; `vcs_mem::Config::span_memo`, which the caller sets on
    /// `mem` too): what was found mapped and not held is kept across epochs and changes of
    /// `mem`'s map generation, and only the ranges `mem` says changed
    /// ([`Mem::changed_since`]) are asked about again.
    span_memo: bool,
    /// `mem`'s shared front, if `mem` is a handle of one, taken once when the bridge is
    /// made (a handle's front never changes): a retire goes through it without this
    /// bridge's lock.
    front: Option<Arc<vcs_mem::SharedMem>>,
}

/// Title ranges a submission of the current epoch found mapped whole and not held by the
/// HLE, at `mem`'s [`Mem::map_generation`] `generation`: while that stays the same, later
/// submissions of the epoch give them to `mem` without asking again (`mem` still refuses a
/// range that changed in between, and the safety net below cuts it).
#[derive(Default)]
struct KnownMapped {
    generation: Option<u64>,
    /// With `span_memo`: the number of `mem`'s last change these answers are after.
    seq: u64,
    spans: vcs_mem::RangeMap<()>,
}

/// Ranges cut out of submissions where `mem` maps nothing, and their bytes, since the last
/// [`take_cuts`].
static CUTS: AtomicU64 = AtomicU64::new(0);
static CUT_BYTES: AtomicU64 = AtomicU64::new(0);
/// Of them, cut only after `mem` refused the submission (the safety net).
static NET_CUTS: AtomicU64 = AtomicU64::new(0);

/// Ranges cut out of submissions because the HLE held them ([`Mem::lock`], while it remaps
/// them), and their bytes, since the last [`take_held_cuts`]. Not in [`take_cuts`].
static HELD_CUTS: AtomicU64 = AtomicU64::new(0);
static HELD_BYTES: AtomicU64 = AtomicU64::new(0);
/// Labels left out of submissions because the HLE held their address.
static HELD_LABELS: AtomicU64 = AtomicU64::new(0);
/// The longest any cut range's lock had been held at the cut, in microseconds.
static HELD_MOST_US: AtomicU64 = AtomicU64::new(0);

/// What [`take_held_cuts`] gives: since the last call, for the run's 5-second line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeldCuts {
    /// Ranges cut out of submissions because the HLE held them.
    pub ranges: u64,
    /// Their bytes.
    pub bytes: u64,
    /// Labels left out because the HLE held their address (a queue waiting on one would
    /// show here).
    pub labels: u64,
    /// The longest a cut range's lock had been held when it was cut, in microseconds.
    pub most_held_us: u64,
}

/// For the run's 5-second line: ranges and labels cut out of submissions because the HLE
/// held them while it remapped them, since the last call.
#[must_use]
pub fn take_held_cuts() -> HeldCuts {
    HeldCuts {
        ranges: HELD_CUTS.swap(0, Ordering::Relaxed),
        bytes: HELD_BYTES.swap(0, Ordering::Relaxed),
        labels: HELD_LABELS.swap(0, Ordering::Relaxed),
        most_held_us: HELD_MOST_US.swap(0, Ordering::Relaxed),
    }
}

/// For the run's 5-second line: ranges cut out of submissions where `mem` maps nothing,
/// their bytes, and how many of those `mem` had to refuse first, since the last call.
#[must_use]
pub fn take_cuts() -> (u64, u64, u64) {
    (CUTS.swap(0, Ordering::Relaxed), CUT_BYTES.swap(0, Ordering::Relaxed), NET_CUTS.swap(0, Ordering::Relaxed))
}

/// Pieces a span not mapped whole is looked at in, before a submission goes to `mem`.
const PIECE: u64 = 64 << 10;
/// A span of more pieces is left to `mem` (and the safety net) whole.
const MOST_PIECES: u64 = 4096;

/// `spans` with what `mem` does not map left out: a span mapped whole is kept, one that is
/// not is kept by its mapped [`PIECE`]s; the spans cut (with the bytes left out of each).
/// A span past [`MOST_PIECES`] that is not mapped whole is kept whole for `mem` to refuse,
/// and put in `unsure`.
fn mapped_only(mem: &dyn Mem, spans: &mut Vec<Span>, unsure: &mut Vec<Span>) -> Vec<(Span, u64)> {
    let mut cut = Vec::new();
    if spans.iter().all(|&s| mem.maps(s) != Some(false)) {
        return cut;
    }
    let mut out = Vec::with_capacity(spans.len());
    for &s in spans.iter() {
        if mem.maps(s) != Some(false) {
            out.push(s);
            continue;
        }
        if s.len().div_ceil(PIECE) > MOST_PIECES {
            unsure.push(s);
            out.push(s);
            continue;
        }
        let mut kept = 0;
        let mut at = s.start;
        while at < s.end {
            let end = ((at / PIECE) + 1).saturating_mul(PIECE).min(s.end);
            let piece = Span::new(at, end);
            if mem.maps(piece) == Some(true) {
                kept += piece.len();
                match out.last_mut() {
                    Some(last) if last.end == piece.start => last.end = piece.end,
                    _ => out.push(piece),
                }
            }
            at = end;
        }
        cut.push((s, s.len() - kept));
    }
    *spans = out;
    cut
}

/// Takes `gap` out of `spans` (a span over it is cut in two); the bytes taken.
fn cut_out(spans: &mut Vec<Span>, gap: Span) -> u64 {
    let mut cut = 0;
    let mut out = Vec::with_capacity(spans.len());
    for &s in spans.iter() {
        let (from, to) = (s.start.max(gap.start), s.end.min(gap.end));
        if from >= to {
            out.push(s);
            continue;
        }
        cut += to - from;
        if s.start < from {
            out.push(Span::new(s.start, from));
        }
        if to < s.end {
            out.push(Span::new(to, s.end));
        }
    }
    *spans = out;
    cut
}

impl<M: Mem + Send + 'static> MemOver<M> {
    pub fn new(mem: M, taken: Taken) -> Self {
        let front = mem.front();
        Self {
            front,
            mem: Mutex::new(mem),
            taken,
            errors: AtomicU64::new(0),
            cuts: AtomicU64::new(0),
            second: Mutex::new((std::time::Instant::now(), vcs_mem::landing::Totals::default())),
            gaps_said: Mutex::new(std::collections::HashSet::new()),
            epoch_sync: false,
            known: Mutex::new(KnownMapped::default()),
            span_memo: false,
        }
    }

    /// What was found mapped and not held is kept across epochs; only the ranges `mem`
    /// says changed are asked again (`VCSTORE_SPAN_MEMO`; needs `epoch_sync`, and the
    /// caller gives `mem` the same setting in `vcs_mem::Config::span_memo`).
    #[must_use]
    pub fn with_span_memo(mut self, on: bool) -> Self {
        self.span_memo = on;
        self
    }

    /// One memory synchronisation per epoch (on in the run; the caller gives `mem` the
    /// same setting in `vcs_mem::Config::epoch_sync`).
    #[must_use]
    pub fn with_epoch_sync(mut self, on: bool) -> Self {
        self.epoch_sync = on;
        self
    }

    /// `mem`, for the HLE's calls and for tests. Each hold goes in the lock ledger
    /// (`vcs_mem::shared::holds::BRIDGE`) by the caller's place.
    #[track_caller]
    pub fn mem(&self) -> Timed<'_, M> {
        BRIDGE.lock(&self.mem)
    }

    /// Counts and says (once per range) a range cut out of submission `seq` because the
    /// HLE held it, `since` how long.
    fn held_cut(&self, seq: u64, memory: &MemUse, part: Span, bytes: u64, since: std::time::Duration) {
        HELD_CUTS.fetch_add(1, Ordering::Relaxed);
        HELD_BYTES.fetch_add(bytes, Ordering::Relaxed);
        HELD_MOST_US.fetch_max(u64::try_from(since.as_micros()).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.cuts.fetch_add(1, Ordering::Relaxed);
        if lock(&self.gaps_said).insert((part.start, part.end)) {
            tracing::warn!(
                seq,
                queue = ?memory.queue,
                range = format_args!("{:#x}..{:#x}", part.start, part.end),
                bytes,
                held_us = since.as_micros(),
                "a submission named title memory the HLE holds while it remaps it: that range is cut out (said once per range)"
            );
        }
    }

    /// Calls `mem` refused.
    #[must_use]
    pub fn errors(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }

    /// Ranges cut out of submissions where `mem` maps nothing.
    #[must_use]
    pub fn cuts(&self) -> u64 {
        self.cuts.load(Ordering::Relaxed)
    }

    fn refused(&self, what: &str, e: &MemError) {
        self.errors.fetch_add(1, Ordering::Relaxed);
        tracing::error!(error = %e, "mem refused {what}");
    }
}

/// Whether a submission's labels are all performed when it passes (any of them reads
/// memory or a clock), rather than landed by `mem` as values.
fn performed_on_pass(labels: &[WriteLabel]) -> bool {
    labels.iter().any(WriteLabel::performed_late)
}

impl<M: Mem + Send + 'static> MemOver<M> {
    /// [`MemBridge::submit`], with `memory`'s spans as `mem` takes them: merged (what the
    /// backend does) or as the encoder found them (tests compare the two).
    fn submit_spans(
        &self,
        seq: u64,
        memory: &MemUse,
        labels: &[WriteLabel],
        merge: bool,
    ) -> Vec<Arc<Staging>> {
        let started = std::time::Instant::now();
        let out = self.submit_timed(seq, memory, labels, merge);
        vcs_mem::sync_count::bridge(vcs_mem::sync_count::SubmitKind::of(!memory.is_empty()), started.elapsed());
        out
    }

    /// [`submit_spans`](Self::submit_spans), untimed.
    fn submit_timed(
        &self,
        seq: u64,
        memory: &MemUse,
        labels: &[WriteLabel],
        merge: bool,
    ) -> Vec<Arc<Staging>> {
        // An encoder finds a segment's memory one command at a time: one span per draw's
        // constants, its target once per draw (77,001 spans a frame in the outdoor probe).
        // `mem` does the same for the same bytes however they are cut, at a cost per span,
        // so it is given the fewest: sorted and merged, reads, writes and unnamed apart.
        let cut = |spans: &[Span]| {
            if merge {
                vcs_mem::span::merged(spans)
            } else {
                spans.to_vec()
            }
        };
        let unnamed = cut(&memory.unnamed);
        let mut sub = Submission {
            fence: Fence(seq),
            reads: cut(&memory.reads),
            writes: cut(&memory.writes),
            labels: Vec::new(),
        };
        // Labels that combine with the value there, and timestamps, are performed in title
        // memory when they pass, not by the card (and the set labels beside them too).
        let late = performed_on_pass(labels);
        for l in labels.iter().filter(|_| !late) {
            sub.labels.push(Label {
                at: l.addr,
                bytes: l.width.bytes() as u8,
                value: l.width.cut(l.value),
            });
        }
        // Unnamed writes go apart: `mem` makes their ranges class S and lands them in full.
        let mut unnamed = unnamed;
        let mut mem = self.mem();
        // With `epoch_sync`, ranges an earlier submission of the epoch found mapped and not
        // held are set apart and not asked about again; they go back after the cuts.
        let generation = if self.epoch_sync { mem.map_generation() } else { None };
        let mut known = lock(&self.known);
        let changed = if self.span_memo && generation.is_some() {
            let asked = std::time::Instant::now();
            let changed = mem.changed_since(known.seq);
            Split::BridgeMappedOnly.add(asked.elapsed());
            changed
        } else {
            None
        };
        if let Some(changed) = changed {
            // Only what changed is asked about again.
            if let Some(spans) = changed.spans {
                for s in spans {
                    known.spans.remove(s);
                }
            } else {
                known.spans = vcs_mem::RangeMap::new();
            }
            known.seq = changed.now;
            known.generation = generation;
        } else if generation.is_some() && known.generation != generation {
            *known = KnownMapped { generation, seq: 0, spans: vcs_mem::RangeMap::new() };
        }
        let mut apart: [Vec<Span>; 3] = std::array::from_fn(|_| Vec::new());
        let mut unsure = Vec::new();
        if generation.is_some() {
            let asked = std::time::Instant::now();
            for (list, apart) in [&mut sub.reads, &mut sub.writes, &mut unnamed].into_iter().zip(&mut apart) {
                list.retain(|&s| {
                    let set_apart = known.spans.covers(s);
                    if set_apart {
                        apart.push(s);
                    }
                    !set_apart
                });
            }
            Split::BridgeMappedOnly.add(asked.elapsed());
            vcs_mem::unchanged_count::set_apart(apart.iter().map(|a| a.len() as u64).sum());
        }
        // The census of unchanged spans (log only): of the spans asked about below, those
        // `mem` resolved before with no change over them since.
        let asking: Vec<Span> = [&sub.reads, &sub.writes, &unnamed].into_iter().flatten().copied().collect();
        if let Some(by) = mem.spans_seen(&asking) {
            vcs_mem::unchanged_count::spans(vcs_mem::unchanged_count::SpanUse::Cut, by);
        }
        // What `mem` does not map (a view the encoder could not size, at an address nothing
        // is placed at) is left out first, all of it at once.
        for list in [&mut sub.reads, &mut sub.writes, &mut unnamed] {
            let asked = std::time::Instant::now();
            let cut = mapped_only(&*mem, list, &mut unsure);
            Split::BridgeMappedOnly.add(asked.elapsed());
            for (span, bytes) in cut {
                CUTS.fetch_add(1, Ordering::Relaxed);
                CUT_BYTES.fetch_add(bytes, Ordering::Relaxed);
                self.cuts.fetch_add(1, Ordering::Relaxed);
                if lock(&self.gaps_said).insert((span.start, span.end)) {
                    tracing::warn!(
                        seq,
                        queue = ?memory.queue,
                        span = format_args!("{:#x}..{:#x}", span.start, span.end),
                        bytes,
                        "a submission named title memory mem does not map: left out (said once per span)"
                    );
                }
            }
        }
        // What the HLE holds while it remaps it ([`Mem::held`]) is left out too: its bytes
        // are being swapped, so nothing is read from it or landed in it, labels included.
        // Its remap marks what was seen there stale, so the next submission naming it reads
        // the new mapping.
        for list in [&mut sub.reads, &mut sub.writes, &mut unnamed] {
            let held: Vec<(Span, std::time::Duration)> =
                list.iter().flat_map(|&s| mem.held(s).unwrap_or_default()).collect();
            for (part, since) in held {
                let bytes = cut_out(list, part);
                if bytes > 0 {
                    self.held_cut(seq, memory, part, bytes, since);
                }
            }
        }
        // What is left was found mapped (but for `unsure`) and not held: known for the
        // rest of the epoch once `mem` takes the submission without a cut.
        let found: Vec<Span> = if generation.is_some() {
            [&sub.reads, &sub.writes, &unnamed]
                .into_iter()
                .flatten()
                .copied()
                .filter(|s| !unsure.contains(s))
                .collect()
        } else {
            Vec::new()
        };
        for (list, apart) in [&mut sub.reads, &mut sub.writes, &mut unnamed].into_iter().zip(apart) {
            if !apart.is_empty() {
                list.extend(apart);
                list.sort_unstable_by_key(|s| (s.start, s.end));
            }
        }
        let before = sub.labels.len();
        sub.labels.retain(|l| {
            let span = Span::new(l.at, l.at + u64::from(l.bytes));
            known.spans.covers(span) || mem.held(span).is_none_or(|h| h.is_empty())
        });
        let left_out = (before - sub.labels.len()) as u64;
        if left_out > 0 {
            HELD_LABELS.fetch_add(left_out, Ordering::Relaxed);
            tracing::warn!(seq, queue = ?memory.queue, left_out, "a submission's labels at title memory the HLE holds while it remaps it: left out");
        }
        let mut first_try = true;
        loop {
            let e = match mem.submit_unnamed_writes(&sub, &unnamed) {
                Ok(()) => {
                    if first_try && generation.is_some() {
                        for &s in &found {
                            known.spans.insert(s, ());
                        }
                        for l in &sub.labels {
                            known.spans.insert(Span::new(l.at, l.at + u64::from(l.bytes)), ());
                        }
                    }
                    break;
                }
                Err(e) => e,
            };
            first_try = false;
            // A range `mem` does not map (a view the encoder could not size, at an address
            // nothing is placed at), or one the HLE holds while it remaps it ([`Mem::lock`]):
            // cut out of the submission, which is given again. `mem` checks every range
            // before it changes anything, so the same fence is given again whole. (A held
            // range refused the whole submission, whose other writes then never landed.)
            let held = matches!(e, MemError::Locked(_));
            let why = if held {
                "a submission named title memory the HLE holds while it remaps it: that range is cut out (said once per range)"
            } else {
                "a submission named title memory mem does not map: that range is cut out (said once per range)"
            };
            if let MemError::Unmapped(gap) | MemError::Locked(gap) = e {
                // Every range is cut, however many: each try cuts bytes, so it ends. (A
                // span past `MOST_PIECES` is left whole to here; with a limit of tries a
                // span over several holes refused its whole submission, whose writes then
                // never landed.)
                // Cut from the merged spans (as the backend gives them), so a range cut out
                // of many found spans takes one try.
                if !merge {
                    sub.reads = vcs_mem::span::merged(&sub.reads);
                    sub.writes = vcs_mem::span::merged(&sub.writes);
                    unnamed = vcs_mem::span::merged(&unnamed);
                }
                let cut = cut_out(&mut sub.reads, gap) + cut_out(&mut sub.writes, gap) + cut_out(&mut unnamed, gap);
                if cut > 0 {
                    if held {
                        HELD_CUTS.fetch_add(1, Ordering::Relaxed);
                        HELD_BYTES.fetch_add(cut, Ordering::Relaxed);
                    } else {
                        CUTS.fetch_add(1, Ordering::Relaxed);
                        NET_CUTS.fetch_add(1, Ordering::Relaxed);
                        CUT_BYTES.fetch_add(cut, Ordering::Relaxed);
                    }
                    self.cuts.fetch_add(1, Ordering::Relaxed);
                    if lock(&self.gaps_said).insert((gap.start, gap.end)) {
                        let labels: Vec<String> = sub.labels.iter().map(|l| format!("{:#x}={:#x}", l.at, l.value)).collect();
                        tracing::warn!(
                            seq,
                            queue = ?memory.queue,
                            gap = format_args!("{:#x}..{:#x}", gap.start, gap.end),
                            cut,
                            ?labels,
                            "{why}"
                        );
                    }
                    continue;
                }
            }
            self.refused("a submission", &e);
            // `mem` still takes the number (a refused submission changes nothing): every
            // number the lander retires is one `mem` was told of. Its set labels are kept:
            // a queue may wait for them.
            let bare = Submission {
                fence: Fence(seq),
                labels: std::mem::take(&mut sub.labels),
                ..Submission::default()
            };
            if let Err(e) = mem.submit(&bare) {
                self.refused("a submission's fence and labels", &e);
                let fence = Submission {
                    fence: Fence(seq),
                    ..Submission::default()
                };
                if let Err(e) = mem.submit(&fence) {
                    self.refused("a submission's fence", &e);
                }
            }
            break;
        }
        drop(known);
        drop(mem);
        self.taken.take()
    }
}

impl<M: Mem + Send + 'static> MemBridge for MemOver<M> {
    fn submit(&self, seq: u64, memory: &MemUse, labels: &[WriteLabel]) -> Vec<Arc<Staging>> {
        self.submit_spans(seq, memory, labels, true)
    }

    fn epoch(&self) {
        // Told even with `epoch_sync` off: `mem` counts epochs for the run's line.
        self.mem().epoch();
        if self.epoch_sync && !self.span_memo {
            *lock(&self.known) = KnownMapped::default();
        }
    }

    fn passed(&self, seq: u64, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64) {
        let before = vcs_mem::landing::totals();
        vcs_mem::landing::begin_retire();
        let start = std::time::Instant::now();
        self.passed_inner(seq, labels, clock);
        self.note_landing(seq, &before, start.elapsed());
    }
}

impl<M: Mem + Send + 'static> MemOver<M> {
    /// The lander's log of landings (`vcs_mem::landing`): a retire over
    /// [`vcs_mem::landing::SLOW`] with what it landed, and each second in which landing
    /// took 100 ms or more, or went page by page for 1,000 pages or more.
    fn note_landing(&self, seq: u64, before: &vcs_mem::landing::Totals, took: std::time::Duration) {
        let now = vcs_mem::landing::totals();
        if took >= vcs_mem::landing::SLOW {
            let d = now.since(before);
            tracing::warn!(
                seq,
                ms = took.as_millis(),
                lands = d.lands,
                bytes = d.bytes,
                land_ms = d.ns / 1_000_000,
                runs = d.runs,
                pages = d.pages,
                syscalls = d.syscalls(),
                page_by_page = d.slow_pages,
                os_questions = d.slow_queries,
                opening_waits = d.opening_waits,
                opening_ms = d.opening_ns / 1_000_000,
                "a slow retire (mem's lock held throughout)"
            );
            // Which targets took the longest, their changed runs, and in which class they landed.
            for n in vcs_mem::landing::top_targets(6) {
                tracing::warn!(
                    seq,
                    fence = n.fence,
                    backing = ?n.phys.backing,
                    range = format_args!("{:#x}..{:#x}", n.phys.span.start, n.phys.span.end),
                    named = n.named,
                    runs = n.runs,
                    bytes = n.bytes,
                    landed = ?n.landed,
                    left_on_card = n.left,
                    ms = n.us / 1000,
                    sort_ms = n.sort_us / 1000,
                    land_ms = n.land_us / 1000,
                    window_runs = n.window_runs,
                    os_writes = n.os_writes,
                    fresh_inserts = n.fresh_inserts,
                    "a slow retire's target (changed runs the card left)"
                );
            }
        }
        let mut second = lock(&self.second);
        if second.0.elapsed() < std::time::Duration::from_secs(1) {
            return;
        }
        let d = now.since(&second.1);
        if d.ns >= 100_000_000 || d.slow_pages >= 1000 {
            tracing::info!(
                lands = d.lands,
                runs = d.runs,
                pages = d.pages,
                bytes = d.bytes,
                syscalls = d.syscalls(),
                land_ms = d.ns / 1_000_000,
                page_by_page = d.slow_pages,
                opening_waits = d.opening_waits,
                opening_ms = d.opening_ns / 1_000_000,
                over_ms = second.0.elapsed().as_millis(),
                "landing since the last such line"
            );
        }
        *second = (std::time::Instant::now(), now);
    }

    fn passed_inner(&self, seq: u64, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64) {
        // Through `mem`'s shared front the retire goes without this bridge's lock, which
        // the submitting thread would wait on for the whole retire; the front lets its own
        // lock go to waiting callers between parts of the landing. The labels follow the
        // retire's last part.
        //
        // The front is the one kept when the bridge was made: this bridge's lock is not
        // taken to ask for it. The lander held that lock for nothing (0.1 ms per 5 s) and
        // waited 435 to 475 ms per 5 s for it behind the submitting thread, which holds it
        // through each whole submit. The order with a submit is unchanged: a submission is
        // told to `mem` before it goes to the card, so before its queue can pass it, and
        // each call of both takes `mem`'s core in turn.
        if let Some(front) = &self.front {
            if let Err(e) = front.retire_handing_off(Fence(seq)) {
                self.refused("a retire", &e);
            }
            if performed_on_pass(labels) {
                self.perform(&mut front.handle(), labels, clock);
            }
            return;
        }
        let mut mem = self.mem();
        Split::RetireBridgeWait.add(mem.waited());
        if let Err(e) = mem.retire_one(Fence(seq)) {
            self.refused("a retire", &e);
        }
        if performed_on_pass(labels) {
            self.perform(&mut *mem, labels, clock);
        }
    }

    /// Performs a passed submission's labels in title memory, in order.
    fn perform(&self, mem: &mut dyn Mem, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64) {
        for l in labels {
            let r = mem.update_label(l.addr, l.width.bytes() as u8, &mut |v| {
                crate::labels::perform(l, v, clock)
            });
            if let Err(e) = r {
                self.refused("a label that reads memory", &e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::{LabelOp, TimeSource, Width};
    use vcs_mem::{
        Attrs, ClassMem, FakeCard, FakeOs, FakeTitle, GpuAccess, Protection, TitleMemory,
    };

    use super::*;

    #[test]
    fn stagings_reach_the_backend_and_labels_land_after_retire() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mut mem = ClassMem::new(
            FakeTitle::default(),
            tap,
            FakeOs::default(),
            vcs_mem::Config::default(),
        );
        let span = Span::new(0x10_0000, 0x11_0000);
        mem.reserve(span).unwrap();
        mem.section_created(1, 0x1_0000).unwrap();
        mem.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
        mem.set_attrs(
            span,
            Attrs {
                gpu: GpuAccess::ReadWrite,
                ..Attrs::default()
            },
        )
        .unwrap();
        let bridge = MemOver::new(mem, taken);
        let use_ = MemUse {
            reads: vec![Span::new(0x10_0000, 0x10_0100)],
            writes: Vec::new(),
            unnamed: Vec::new(),
            tables: Vec::new(),
            queue: None,
            heap_read: false,
        };
        let label = WriteLabel::set(0x10_8000, Width::W32, 0xABCD);
        let st = bridge.submit(1, &use_, &[]);
        assert!(!st.is_empty(), "what is read first is staged");
        assert_eq!(st[0].fence, Fence(1));
        let st = bridge.submit(2, &MemUse::default(), &[label]);
        assert!(st.is_empty());
        bridge.passed(2, &[label], &|_| 0);
        bridge.passed(1, &[], &|_| 0);
        assert_eq!(bridge.errors(), 0);
        // A write through a view picked from a heap: `mem` takes it as unnamed (class S,
        // landed in full), not as a named write.
        let unnamed = MemUse {
            reads: Vec::new(),
            writes: Vec::new(),
            unnamed: vec![Span::new(0x10_2000, 0x10_3000)],
            tables: Vec::new(),
            queue: None,
            heap_read: false,
        };
        let _ = bridge.submit(3, &unnamed, &[]);
        bridge.passed(3, &[], &|_| 0);
        assert_eq!(bridge.errors(), 0);
        assert_eq!(bridge.mem().stats().unnamed_bytes, 0x1000);
    }

    /// One upload stream (the backend runs every staging's copies on one queue, in order,
    /// and each submission's queue waits for its own): what one queue's submission copied
    /// is not copied again for another queue's, whether or not that copy has passed.
    #[test]
    fn a_read_on_another_queue_is_not_staged_again() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mut mem = ClassMem::new(
            FakeTitle::default(),
            tap,
            FakeOs::default(),
            vcs_mem::Config::default(),
        );
        let span = Span::new(0x10_0000, 0x11_0000);
        mem.reserve(span).unwrap();
        mem.section_created(1, 0x1_0000).unwrap();
        mem.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
        mem.set_attrs(
            span,
            Attrs {
                gpu: GpuAccess::Read,
                ..Attrs::default()
            },
        )
        .unwrap();
        let bridge = MemOver::new(mem, taken);
        let on = |queue| MemUse {
            reads: vec![Span::new(0x10_0000, 0x10_0100)],
            queue: Some(queue),
            ..MemUse::default()
        };
        let compute = vcs_graph::Queue {
            kind: vcs_graph::QueueKind::Compute,
            index: 0,
        };
        assert!(!bridge.submit(1, &on(vcs_graph::Queue::GRAPHICS), &[]).is_empty());
        assert!(bridge.submit(2, &on(vcs_graph::Queue::GRAPHICS), &[]).is_empty());
        assert!(bridge.submit(3, &on(compute), &[]).is_empty(), "graphics' copy is ahead of it");
        for seq in 1..=3 {
            bridge.passed(seq, &[], &|_| 0);
        }
        assert!(bridge.submit(4, &on(compute), &[]).is_empty());
        assert!(bridge.submit(5, &on(vcs_graph::Queue::GRAPHICS), &[]).is_empty());
        assert_eq!(bridge.errors(), 0);
    }

    /// With the device's card, "always copy"'s uploads (one range at a time) reach the
    /// backend as one staging per submission, owned by it, and the card sees none.
    #[test]
    fn single_uploads_reach_the_backend_as_one_staging_per_submission() {
        let (tap, taken) = Tap::new(FakeCard::default(), false);
        let mem = mapped(vcs_mem::AlwaysCopy::new(FakeTitle::default(), tap));
        let bridge = MemOver::new(mem, taken);
        let reads = MemUse {
            reads: vec![Span::new(BASE, BASE + 0x100), Span::new(BASE + 0x8000, BASE + 0x8010)],
            ..MemUse::default()
        };
        let st = bridge.submit(1, &reads, &[]);
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].fence, Fence(1));
        assert_eq!(st[0].len(), 0x110);
        assert_eq!(st[0].slices().count(), 2);
        assert_eq!(bridge.mem().card().inner.uploaded, 0, "the backend's copies are the card's uploads");
        assert!(bridge.submit(2, &MemUse::default(), &[]).is_empty());
    }

    /// The run's wiring: "always copy" behind the shared front, the bridge over a handle.
    /// Every number the lander retires is one `mem` was told of: lists with no memory,
    /// label-only submissions, and one `mem` refused.
    #[test]
    fn every_retire_names_a_submission_mem_was_told_of() {
        use vcs_mem::{AlwaysCopy, SharedMem};
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let shared = SharedMem::new(Box::new(AlwaysCopy::new(FakeTitle::default(), tap)));
        let mut h = shared.handle();
        let span = Span::new(0x10_0000, 0x11_0000);
        h.reserve(span).unwrap();
        h.section_created(1, 0x1_0000).unwrap();
        h.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
        let bridge = MemOver::new(h, taken);
        let label = WriteLabel::set(0x10_8000, Width::W64, 7);
        let _ = bridge.submit(1, &MemUse::default(), &[]);
        let _ = bridge.submit(2, &MemUse::default(), &[label]);
        // Reads an unmapped range: cut out, the rest taken.
        let bad = MemUse {
            reads: vec![Span::new(0x50_0000, 0x50_0100)],
            ..MemUse::default()
        };
        let _ = bridge.submit(3, &bad, &[]);
        assert_eq!((bridge.errors(), bridge.cuts()), (0, 1), "cut, not refused");
        // A label `mem` does not map: refused, but its number is still taken.
        let _ = bridge.submit(4, &MemUse::default(), &[WriteLabel::set(0x50_0000, Width::W64, 1)]);
        assert_eq!(bridge.errors(), 2, "the submission, then its fence and labels");
        bridge.passed(2, &[label], &|_| 0);
        bridge.passed(1, &[], &|_| 0);
        bridge.passed(3, &[], &|_| 0);
        bridge.passed(4, &[], &|_| 0);
        assert_eq!(bridge.errors(), 2, "no retire refused");
    }

    /// A retire completes while another thread holds the bridge's lock (as the
    /// submitting thread does through a submit).
    #[test]
    fn a_retire_completes_while_a_submit_holds_the_bridge() {
        use std::sync::mpsc;
        use std::time::Duration;

        use vcs_mem::{AlwaysCopy, SharedMem};
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let shared = SharedMem::new(Box::new(AlwaysCopy::new(FakeTitle::default(), tap)));
        let mut h = shared.handle();
        let span = Span::new(0x10_0000, 0x11_0000);
        h.reserve(span).unwrap();
        h.section_created(1, 0x1_0000).unwrap();
        h.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
        let bridge = Arc::new(MemOver::new(h, taken));
        let label = WriteLabel::set(0x10_8000, Width::W64, 7);
        let _ = bridge.submit(1, &MemUse::default(), &[label]);

        let held = bridge.mem();
        let (done, retired) = mpsc::channel();
        let lander = {
            let bridge = Arc::clone(&bridge);
            std::thread::spawn(move || {
                bridge.passed(1, &[label], &|_| 0);
                done.send(()).unwrap();
            })
        };
        let got = retired.recv_timeout(Duration::from_secs(10));
        drop(held);
        lander.join().unwrap();
        assert!(got.is_ok(), "the retire waited for the bridge's lock");
        assert_eq!(bridge.errors(), 0, "retired as `mem` was told of it");
    }

    /// A submission naming more unmapped ranges than the safety net retries (here six)
    /// goes to `mem` without them at the first try: nothing refused, its mapped part of a
    /// span half outside still staged, its label landed.
    #[test]
    fn every_unmapped_range_is_left_out_before_the_submission_goes_to_mem() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mem = mapped(ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), vcs_mem::Config::default()));
        let bridge = MemOver::new(mem, taken);
        let label = WriteLabel::set(BASE + 0x8000, Width::W64, 0x99);
        let far: Vec<Span> = (1..=6u64).map(|k| Span::new(BASE + k * 0x10_0000, BASE + k * 0x10_0000 + 0x400)).collect();
        let used = MemUse {
            // The last 0x100 bytes of the mapped range and 0x100 past it.
            reads: vec![Span::new(BASE + 0xff00, BASE + 0x1_0100)],
            unnamed: far,
            ..MemUse::default()
        };
        let staged = bridge.submit(1, &used, &[label]);
        assert_eq!(bridge.errors(), 0, "nothing refused");
        assert_eq!(bridge.cuts(), 7, "six ranges and the half outside");
        let places: Vec<PhysSpan> = staged.iter().flat_map(|s| s.slices().map(|x| x.0).collect::<Vec<_>>()).collect();
        assert!(places.iter().any(|p| p.span.end == 0x1_0000), "the mapped half staged: {places:?}");
        bridge.passed(1, &[label], &|_| 0);
        assert_eq!(bridge.mem().word(BASE + 0x8000), 0x99);
    }

    /// A span too long to be looked at piece by piece (past `MOST_PIECES`) over more
    /// holes than the safety net used to try (four): every hole is cut, nothing refused,
    /// the label beside it lands. Before, the submission was refused whole and its writes
    /// never landed.
    #[test]
    fn a_long_span_over_many_holes_is_cut_until_it_goes() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mut mem = mapped(ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), vcs_mem::Config::default()));
        for k in 1..=6u64 {
            let at = BASE + k * 0x10_0000;
            let span = Span::new(at, at + 0x1_0000);
            mem.reserve(span).unwrap();
            mem.section_created(1 + k, 0x1_0000).unwrap();
            mem.map_view(span, 1 + k, 0, Protection::READ_WRITE).unwrap();
        }
        let bridge = MemOver::new(mem, taken);
        let label = WriteLabel::set(BASE + 0x8000, Width::W64, 0x77);
        let long = Span::new(BASE, BASE + (MOST_PIECES + 1) * PIECE);
        let used = MemUse { reads: vec![long], ..MemUse::default() };
        let _ = bridge.submit(1, &used, &[label]);
        assert_eq!(bridge.errors(), 0, "nothing refused");
        assert!(bridge.cuts() >= 7, "every hole cut: {}", bridge.cuts());
        bridge.passed(1, &[label], &|_| 0);
        assert_eq!(bridge.mem().word(BASE + 0x8000), 0x77, "the label landed");
    }

    #[test]
    fn a_range_is_cut_out_of_the_spans_that_cover_it() {
        let mut spans = vec![Span::new(0, 0x100), Span::new(0x200, 0x400), Span::new(0x500, 0x600)];
        assert_eq!(cut_out(&mut spans, Span::new(0x80, 0x300)), 0x80 + 0x100);
        assert_eq!(spans, vec![Span::new(0, 0x80), Span::new(0x300, 0x400), Span::new(0x500, 0x600)]);
        assert_eq!(cut_out(&mut spans, Span::new(0x520, 0x540)), 0x20);
        assert_eq!(spans[2..], [Span::new(0x500, 0x520), Span::new(0x540, 0x600)]);
        assert_eq!(cut_out(&mut spans, Span::new(0x700, 0x800)), 0);
    }

    /// A submission that names memory `mem` does not map (a null view's guessed reach at
    /// address 0) loses only that range: its mapped reads are still staged, and the set
    /// label beside it lands when it passes. Before, `mem` refused it whole and only its
    /// fence was kept: the label never landed and a queue waiting for it waited for ever.
    #[test]
    fn an_unmapped_range_is_cut_and_the_rest_of_its_submission_kept() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mem = mapped(ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), vcs_mem::Config::default()));
        let bridge = MemOver::new(mem, taken);
        let label = WriteLabel::set(BASE + 0x8000, Width::W64, 0x4339);
        let used = MemUse {
            reads: vec![Span::new(BASE, BASE + 0x100)],
            unnamed: vec![Span::new(0, 0x1_0000)],
            ..MemUse::default()
        };
        let staged = bridge.submit(1, &used, &[label]);
        assert!(!staged.is_empty(), "its mapped reads are staged");
        assert_eq!(staged[0].fence, Fence(1));
        assert_eq!(bridge.errors(), 0);
        bridge.passed(1, &[label], &|_| 0);
        assert_eq!(bridge.mem().word(BASE + 0x8000), 0x4339, "the label landed");
        assert_eq!(bridge.errors(), 0);
    }

    /// A submission that names a range the HLE holds while it remaps it ([`Mem::lock`])
    /// loses only that range: its other reads are still staged, and the set label beside
    /// it lands when it passes. Before, `mem` refused it whole: nothing it read was staged
    /// and none of its other writes landed.
    #[test]
    fn a_held_range_is_cut_and_the_rest_of_its_submission_kept() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mem = mapped(ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), vcs_mem::Config::default()));
        let bridge = MemOver::new(mem, taken);
        let held = Span::new(BASE + 0xc000, BASE + 0xd000);
        let _lock = bridge.mem().lock(held).unwrap();
        let label = WriteLabel::set(BASE + 0x8000, Width::W64, 0x5150);
        let used = MemUse {
            reads: vec![Span::new(BASE, BASE + 0x100)],
            writes: vec![Span::new(BASE + 0xc800, BASE + 0xc900)],
            ..MemUse::default()
        };
        let staged = bridge.submit(1, &used, &[label]);
        assert!(!staged.is_empty(), "its other reads are staged");
        assert_eq!((bridge.errors(), bridge.cuts()), (0, 1), "cut, not refused");
        bridge.passed(1, &[label], &|_| 0);
        assert_eq!(bridge.mem().word(BASE + 0x8000), 0x5150, "the label landed");
        assert_eq!(bridge.errors(), 0);
    }

    /// A range cut while the HLE held it to remap it is read from the new mapping by the
    /// next submission that names it, after the lock ends: the cut leaves nothing of the
    /// old mapping standing for it.
    #[test]
    fn a_range_cut_while_held_is_read_from_its_new_mapping_after() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mem = mapped(ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), vcs_mem::Config::default()));
        let bridge = MemOver::new(mem, taken);
        let held = Span::new(BASE + 0xc000, BASE + 0xd000);
        let reads = MemUse { reads: vec![held], ..MemUse::default() };
        let places = |staged: &[Arc<Staging>]| -> Vec<PhysSpan> {
            staged.iter().flat_map(|s| s.slices().map(|x| x.0).collect::<Vec<_>>()).collect()
        };
        assert!(!bridge.submit(1, &reads, &[]).is_empty(), "read once before the lock");
        bridge.passed(1, &[], &|_| 0);
        let lock = bridge.mem().lock(held).unwrap();
        assert!(bridge.submit(2, &reads, &[]).is_empty(), "nothing of it staged while held");
        bridge.passed(2, &[], &|_| 0);
        {
            // The HLE's remap, under its lock: another section behind the same addresses.
            let mut mem = bridge.mem();
            mem.unmap(held).unwrap();
            mem.section_created(2, 0x1000).unwrap();
            mem.map_view(held, 2, 0, Protection::READ_WRITE).unwrap();
            mem.set_attrs(held, Attrs { gpu: GpuAccess::ReadWrite, ..Attrs::default() }).unwrap();
            mem.unlock(lock).unwrap();
        }
        let staged = bridge.submit(3, &reads, &[]);
        let new = PhysSpan::new(vcs_mem::Backing::Section(2), Span::new(0, 0x1000));
        assert!(places(&staged).contains(&new), "read from the new mapping: {:?}", places(&staged));
        assert_eq!(bridge.errors(), 0);
    }

    /// A label at an address the HLE holds is left out (it would land in the swapped
    /// mapping), and the rest of its submission still goes: its other label lands. Before,
    /// `mem` refused the whole submission.
    #[test]
    fn a_label_in_a_held_range_is_left_out_and_the_rest_kept() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mem = mapped(ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), vcs_mem::Config::default()));
        let bridge = MemOver::new(mem, taken);
        let _lock = bridge.mem().lock(Span::new(BASE + 0xc000, BASE + 0xd000)).unwrap();
        let inside = WriteLabel::set(BASE + 0xc008, Width::W64, 0x1111);
        let outside = WriteLabel::set(BASE + 0x8000, Width::W64, 0x2222);
        let used = MemUse { reads: vec![Span::new(BASE, BASE + 0x100)], ..MemUse::default() };
        let staged = bridge.submit(1, &used, &[inside, outside]);
        assert!(!staged.is_empty(), "its reads are staged");
        bridge.passed(1, &[inside, outside], &|_| 0);
        assert_eq!(bridge.errors(), 0, "not refused");
        assert_eq!(bridge.mem().word(BASE + 0x8000), 0x2222, "the other label landed");
        assert_eq!(bridge.mem().word(BASE + 0xc008), 0, "the held one did not");
    }

    /// `held` names the locked part of a span as title addresses, only while it is locked.
    #[test]
    fn held_names_the_locked_part_of_a_span_until_unlocked() {
        let (tap, _) = Tap::new(FakeCard::default(), true);
        let mut mem = mapped(ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), vcs_mem::Config::default()));
        let all = Span::new(BASE, BASE + 0x1_0000);
        assert_eq!(mem.held(all), Some(vec![]));
        let lock = mem.lock(Span::new(BASE + 0xc000, BASE + 0xd000)).unwrap();
        let parts: Vec<Span> = mem.held(all).unwrap().into_iter().map(|(s, _)| s).collect();
        assert_eq!(parts, vec![Span::new(BASE + 0xc000, BASE + 0xd000)]);
        let parts: Vec<Span> = mem.held(Span::new(BASE + 0xc800, BASE + 0xe000)).unwrap().into_iter().map(|(s, _)| s).collect();
        assert_eq!(parts, vec![Span::new(BASE + 0xc800, BASE + 0xd000)], "cut to the span asked");
        assert_eq!(mem.held(Span::new(BASE, BASE + 0x100)), Some(vec![]), "outside the lock");
        mem.unlock(lock).unwrap();
        assert_eq!(mem.held(all), Some(vec![]));
    }

    /// The fake title's bytes behind either `mem`.
    trait FakeWords: Mem + Send + 'static {
        fn title(&mut self) -> &mut FakeTitle;

        fn word(&mut self, at: u64) -> u64 {
            let phys = PhysSpan::new(
                vcs_mem::Backing::Section(1),
                Span::new(at - BASE, at - BASE + 8),
            );
            let mut b = [0u8; 8];
            self.title().read(at, phys, &mut b).unwrap();
            u64::from_le_bytes(b)
        }

        fn set_word(&mut self, at: u64, v: u64) {
            let phys = PhysSpan::new(
                vcs_mem::Backing::Section(1),
                Span::new(at - BASE, at - BASE + 8),
            );
            self.title().write(at, phys, &v.to_le_bytes()).unwrap();
        }
    }

    impl FakeWords for vcs_mem::AlwaysCopy<FakeTitle, Tap<FakeCard>> {
        fn title(&mut self) -> &mut FakeTitle {
            self.title_mut()
        }
    }

    impl FakeWords for ClassMem<FakeTitle, Tap<FakeCard>, FakeOs> {
        fn title(&mut self) -> &mut FakeTitle {
            self.title_mut()
        }
    }

    const BASE: u64 = 0x10_0000;

    fn mapped<M: Mem>(mut mem: M) -> M {
        let span = Span::new(BASE, BASE + 0x1_0000);
        mem.reserve(span).unwrap();
        mem.section_created(1, 0x1_0000).unwrap();
        mem.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
        mem.set_attrs(
            span,
            Attrs {
                gpu: GpuAccess::ReadWrite,
                ..Attrs::default()
            },
        )
        .unwrap();
        mem
    }

    /// Late labels read the value in title memory through `mem` when they pass, in every
    /// mode, in their submission's order, after what an earlier submission wrote there.
    fn late_labels_in<M: FakeWords>(mem: M, taken: Taken) {
        let bridge = MemOver::new(mapped(mem), taken);
        let flags = BASE + 0x8000;
        let stamp = BASE + 0x8008;
        let other = BASE + 0x8010;
        bridge.mem().set_word(flags, 0b001);
        let or = WriteLabel::with_op(flags, Width::W32, LabelOp::SetBits, 0b100);
        let clear = WriteLabel::with_op(flags, Width::W32, LabelOp::ClearBits, 0b001);
        let ts = WriteLabel::with_op(stamp, Width::W64, LabelOp::Timestamp(TimeSource::Gpu), 0);
        bridge.submit(1, &MemUse::default(), &[or]);
        bridge.submit(2, &MemUse::default(), &[clear, ts]);
        // Not performed at submission: the title's CPU store after it counts.
        bridge.mem().set_word(flags, 0b011);
        bridge.passed(1, &[or], &|_| 0);
        assert_eq!(bridge.mem().word(flags) & 0xFFFF_FFFF, 0b111);
        bridge.passed(2, &[clear, ts], &|_| 0xABC);
        assert_eq!(bridge.mem().word(flags) & 0xFFFF_FFFF, 0b110);
        assert_eq!(
            bridge.mem().word(stamp),
            0xABC,
            "the host's clock at the pass"
        );
        // A set then an add at one address, in one submission: in that order.
        let set = WriteLabel::set(other, Width::W64, 40);
        let add = WriteLabel::with_op(other, Width::W64, LabelOp::Add, 2);
        bridge.submit(3, &MemUse::default(), &[set, add]);
        bridge.passed(3, &[set, add], &|_| 0);
        assert_eq!(bridge.mem().word(other), 42);
        // A set label landed by `mem` (submission 4), then an add that passes before it
        // (another queue): the add does not wait for it, and the set, which finishes
        // later, lands over it.
        let set = WriteLabel::set(other, Width::W64, 100);
        bridge.submit(4, &MemUse::default(), &[set]);
        bridge.submit(5, &MemUse::default(), &[add]);
        bridge.passed(5, &[add], &|_| 0);
        assert_eq!(bridge.mem().word(other), 44);
        bridge.passed(4, &[set], &|_| 0);
        assert_eq!(bridge.mem().word(other), 100);
        assert_eq!(bridge.errors(), 0);
    }

    /// A fence the title reads in memory (a queue's signal): its value is there once the
    /// signalling queue passes it, every time, even where the CPU wrote between signals,
    /// and not before.
    fn fence_values_in<M: FakeWords>(mem: M, taken: Taken) {
        let bridge = MemOver::new(mapped(mem), taken);
        let fence = BASE + 0x9000;
        for (seq, value) in [(1, 1), (2, 2), (3, 2), (4, 7)] {
            let signal = WriteLabel::set(fence, Width::W64, value);
            bridge.submit(seq, &MemUse::default(), &[signal]);
            assert_ne!(bridge.mem().word(fence), value, "not before the queue passes it");
            bridge.passed(seq, &[signal], &|_| 0);
            assert_eq!(bridge.mem().word(fence), value);
            // The CPU's own signal between the GPU's.
            bridge.mem().set_word(fence, 0);
        }
        assert_eq!(bridge.errors(), 0);
    }

    #[test]
    fn fence_values_land_when_their_queue_passes_them() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        fence_values_in(vcs_mem::AlwaysCopy::new(FakeTitle::default(), tap), taken);
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        fence_values_in(
            ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), vcs_mem::Config::default()),
            taken,
        );
    }

    #[test]
    fn late_labels_are_performed_in_title_memory_when_they_pass() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        late_labels_in(vcs_mem::AlwaysCopy::new(FakeTitle::default(), tap), taken);
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        late_labels_in(
            ClassMem::new(
                FakeTitle::default(),
                tap,
                FakeOs::default(),
                vcs_mem::Config::default(),
            ),
            taken,
        );
    }

    // --- Merged spans: the same stagings and landings as the spans the encoder found ---

    impl<C: vcs_mem::FakeCardSide> vcs_mem::Contents for Tap<C> {
        fn runs(&self, phys: PhysSpan, out: &mut vcs_mem::Runs) {
            self.inner.runs(phys, out);
        }
    }

    impl<C: vcs_mem::FakeCardSide> vcs_mem::FakeCardSide for Tap<C> {
        fn digests(&self) -> &[(Fence, u64)] {
            self.inner.digests()
        }
    }

    type World = MemOver<ClassMem<FakeTitle, Tap<FakeCard>, FakeOs>>;

    /// Section 1 (4 pages) at `A` and again at `ALIAS`, section 2 (2 pages) right after
    /// it at `A + 4 pages`: spans that touch can cross a view, a backing, or name the same
    /// bytes through two addresses.
    const A: u64 = 0x100_0000;
    const ALIAS: u64 = 0x200_0000;
    const PG: u64 = vcs_mem::PAGE_64K;

    fn world(cfg: vcs_mem::Config, touch_stride: u64) -> World {
        let mut card = FakeCard::default();
        card.touch_stride = touch_stride;
        let (tap, taken) = Tap::new(card, true);
        let mut mem = ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), cfg);
        let rw = Attrs {
            gpu: GpuAccess::ReadWrite,
            ..Attrs::default()
        };
        mem.reserve(Span::new(A, A + 6 * PG)).unwrap();
        mem.reserve(Span::new(ALIAS, ALIAS + 4 * PG)).unwrap();
        mem.section_created(1, 4 * PG).unwrap();
        mem.section_created(2, 2 * PG).unwrap();
        mem.map_view(Span::new(A, A + 4 * PG), 1, 0, Protection::READ_WRITE)
            .unwrap();
        mem.map_view(Span::new(A + 4 * PG, A + 6 * PG), 2, 0, Protection::READ_WRITE)
            .unwrap();
        mem.map_view(Span::new(ALIAS, ALIAS + 4 * PG), 1, 0, Protection::READ_WRITE)
            .unwrap();
        mem.set_attrs(Span::new(A, A + 6 * PG), rw).unwrap();
        mem.set_attrs(Span::new(ALIAS, ALIAS + 4 * PG), rw).unwrap();
        MemOver::new(mem, taken)
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        /// A span as an encoder finds them: mostly small pieces packed in a few hot
        /// places, some repeated or following the last, some empty, some through the
        /// alias, now and then a large one or one that reaches unmapped memory.
        fn span(&mut self, last: Option<Span>) -> Span {
            if let Some(l) = last {
                match self.below(8) {
                    0 => return l,
                    1 => return Span::new(l.end, l.end + 0x40 * (1 + self.below(8))),
                    _ => {}
                }
            }
            let base = match self.below(10) {
                0..=4 => A,
                5..=7 => A + 3 * PG + PG / 2,
                8 => ALIAS,
                _ => A + 5 * PG + PG / 2,
            };
            let start = base + self.below(PG) / 0x40 * 0x40;
            let len = match self.below(40) {
                0 => 0,
                1 => PG + self.below(2 * PG),
                2 => 0x30_0000,
                _ => 0x40 * (1 + self.below(16)),
            };
            Span::new(start, start + len)
        }

        fn spans(&mut self, max: u64) -> Vec<Span> {
            let mut v: Vec<Span> = Vec::new();
            for _ in 0..self.below(max + 1) {
                let s = self.span(v.last().copied());
                v.push(s);
            }
            v
        }
    }

    /// What the stagings put where: their slices in order, with a slice that continues
    /// the one before it (same fence and backing, next byte) joined to it. Where a range
    /// is read through two views, `mem` may cut its copy where the view changes, which
    /// depends on which view a span named first; the bytes and their places do not.
    fn slices(st: &[Arc<Staging>]) -> Vec<(Fence, PhysSpan, Vec<u8>)> {
        let mut out: Vec<(Fence, PhysSpan, Vec<u8>)> = Vec::new();
        for (f, p, b) in st.iter().flat_map(|s| s.slices().map(|(p, b)| (s.fence, p, b))) {
            match out.last_mut() {
                Some((lf, lp, lb)) if *lf == f && lp.backing == p.backing && lp.span.end == p.span.start => {
                    lp.span.end = p.span.end;
                    lb.extend_from_slice(b);
                }
                _ => out.push((f, p, b.to_vec())),
            }
        }
        out
    }

    fn classes(w: &World) -> Vec<(PhysSpan, vcs_mem::Class)> {
        let mem = w.mem();
        let mut out: Vec<(PhysSpan, vcs_mem::Class)> = Vec::new();
        for b in [vcs_mem::Backing::Section(1), vcs_mem::Backing::Section(2)] {
            let all = PhysSpan::new(b, Span::new(0, 4 * PG));
            for (p, r) in mem.ranges().book().records(all) {
                match out.last_mut() {
                    Some((l, c))
                        if l.backing == p.backing && l.span.end == p.span.start && *c == r.class =>
                    {
                        l.span.end = p.span.end;
                    }
                    _ => out.push((p, r.class)),
                }
            }
        }
        out
    }

    fn card_bytes(w: &World) -> Vec<u8> {
        let mem = w.mem();
        let mut out = Vec::new();
        for (b, pages) in [(1, 4), (2, 2)] {
            let mut buf = vec![0u8; (pages * PG) as usize];
            let all = PhysSpan::new(vcs_mem::Backing::Section(b), Span::new(0, pages * PG));
            mem.card().inner.pages.read(all, &mut buf);
            out.extend(buf);
        }
        out
    }

    /// The same random frames into two `mem`s, one given the spans as the encoder found
    /// them, one given them merged: every submission stages the same bytes to the same
    /// places, and after every pass the title reads the same everywhere and the card
    /// holds the same bytes; in the end `mem` copied, landed and classed the same.
    fn merged_matches_found(seed: u64, cfg: vcs_mem::Config, touch_stride: u64) {
        use vcs_mem::Harness;
        let (found, merged) = (world(cfg, touch_stride), world(cfg, touch_stride));
        let mut rng = Rng(seed);
        let mut in_flight: Vec<(u64, Vec<WriteLabel>)> = Vec::new();
        let mut spans_found = 0;
        let mut spans_merged = 0;
        for seq in 1..=120u64 {
            for _ in 0..rng.below(3) {
                let s = rng.span(None);
                let s = Span::new(s.start, s.start + s.len().min(0x400));
                let r1 = found.mem().cpu_write(s, seq);
                let r2 = merged.mem().cpu_write(s, seq);
                assert_eq!(r1.is_ok(), r2.is_ok(), "cpu write {s:?}");
            }
            let use_ = MemUse {
                reads: rng.spans(24),
                writes: rng.spans(6),
                unnamed: if rng.below(4) == 0 {
                    rng.spans(3)
                } else {
                    Vec::new()
                },
                tables: Vec::new(),
                queue: None,
                heap_read: false,
            };
            let labels: Vec<WriteLabel> = if rng.below(3) == 0 {
                vec![WriteLabel::set(A + 5 * PG + 8 * rng.below(16), Width::W64, seq)]
            } else {
                Vec::new()
            };
            spans_found += use_.reads.len() + use_.writes.len() + use_.unnamed.len();
            spans_merged += vcs_mem::span::merged(&use_.reads).len()
                + vcs_mem::span::merged(&use_.writes).len()
                + vcs_mem::span::merged(&use_.unnamed).len();
            let a = found.submit_spans(seq, &use_, &labels, false);
            let b = merged.submit(seq, &use_, &labels);
            let places = |v: &[(Fence, PhysSpan, Vec<u8>)]| -> Vec<(Fence, PhysSpan)> {
                v.iter().map(|x| (x.0, x.1)).collect()
            };
            let (sa, sb) = (slices(&a), slices(&b));
            assert_eq!(places(&sa), places(&sb), "submission {seq} staged other places");
            assert!(sa == sb, "submission {seq} staged other bytes");
            assert_eq!(found.errors(), merged.errors(), "submission {seq}");
            in_flight.push((seq, labels));
            while !in_flight.is_empty() && rng.below(3) != 0 {
                let i = rng.below(in_flight.len() as u64) as usize;
                let (seq, labels) = in_flight.remove(i);
                found.passed(seq, &labels, &|_| 0);
                merged.passed(seq, &labels, &|_| 0);
                assert_eq!(found.errors(), merged.errors(), "pass of {seq}");
                assert_eq!(
                    found.mem().peek_all(),
                    merged.mem().peek_all(),
                    "title after {seq}"
                );
                assert!(card_bytes(&found) == card_bytes(&merged), "card after {seq}");
            }
        }
        for (seq, labels) in in_flight {
            found.passed(seq, &labels, &|_| 0);
            merged.passed(seq, &labels, &|_| 0);
        }
        assert_eq!(found.mem().peek_all(), merged.mem().peek_all());
        assert!(card_bytes(&found) == card_bytes(&merged), "card at the end");
        assert_eq!(classes(&found), classes(&merged));
        let (a, b) = (found.mem().stats(), merged.mem().stats());
        assert_eq!((a.bytes_in, a.bytes_out), (b.bytes_in, b.bytes_out));
        assert!(a.bytes_in > 0 && a.bytes_out > 0, "the frames copied and landed");
        assert!(found.cuts() > 0, "some submissions named unmapped ranges, cut out");
        assert!(spans_merged * 5 < spans_found * 4, "{spans_merged} of {spans_found}");
    }

    #[test]
    fn merged_spans_stage_and_land_what_the_found_spans_do() {
        // Which bytes a landing compares depends on the cutting (`fresh_by_compare`).
        let cut_free = |cfg: vcs_mem::Config| vcs_mem::Config {
            fresh_by_compare: false,
            ..cfg
        };
        for seed in [0x9e37_79b9_7f4a_7c15, 0x2545_f491_4f6c_dd1d, 1234] {
            merged_matches_found(seed, cut_free(vcs_mem::Config::default()), 0);
            merged_matches_found(seed, cut_free(vcs_mem::Config::quiet(2)), 0);
            merged_matches_found(seed, cut_free(vcs_mem::Config::quiet(1)), 0x180);
        }
    }

    /// With `epoch_sync` on both sides: the bridge tells `mem` of the epoch, the
    /// segments of one epoch stage their bytes once and bring each block up to date once,
    /// what was found mapped is not asked again, and a label alone does no
    /// synchronisation.
    #[test]
    fn with_epoch_sync_the_segments_of_an_epoch_reuse_its_answers() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let cfg = vcs_mem::Config { epoch_sync: true, ..vcs_mem::Config::default() };
        let mut mem = ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), cfg);
        let span = Span::new(0x10_0000, 0x12_0000);
        mem.allocate(span, Attrs { gpu: GpuAccess::Read, ..Attrs::default() }).unwrap();
        let bridge = MemOver::new(mem, taken).with_epoch_sync(true);
        let use_ = MemUse { reads: vec![span], ..MemUse::default() };
        bridge.epoch();
        assert!(!bridge.submit(1, &use_, &[]).is_empty(), "first use: staged");
        assert!(lock(&bridge.known).spans.covers(span), "found mapped and not held");
        assert!(bridge.submit(2, &use_, &[]).is_empty(), "staged once in the epoch");
        let label = WriteLabel::set(0x10_8000, Width::W32, 7);
        assert!(bridge.submit(3, &MemUse::default(), &[label]).is_empty());
        let st = bridge.mem().stats();
        assert_eq!((st.block_syncs, st.blocks_left_to_epoch), (2, 2));
        assert_eq!((st.label_only, st.epochs), (1, 1));
        assert_eq!(bridge.errors(), 0);
        // A new epoch forgets what the last one found.
        bridge.epoch();
        assert!(lock(&bridge.known).spans.is_empty());
        assert!(bridge.submit(4, &use_, &[]).is_empty(), "nothing written since");
        assert_eq!(bridge.mem().stats().block_syncs, 4);
    }

    /// With the span memo on both sides: what the bridge found mapped and not held is
    /// kept across epochs; a lock elsewhere forgets nothing, a lock over it is cut (asked
    /// again), and once let go it is found again.
    #[test]
    fn with_the_span_memo_what_was_found_mapped_is_kept_until_it_changes() {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let cfg = vcs_mem::Config { epoch_sync: true, span_memo: true, ..vcs_mem::Config::default() };
        let mut mem = ClassMem::new(FakeTitle::default(), tap, FakeOs::default(), cfg);
        let (span, other) = (Span::new(0x10_0000, 0x12_0000), Span::new(0x20_0000, 0x21_0000));
        for s in [span, other] {
            mem.allocate(s, Attrs { gpu: GpuAccess::Read, ..Attrs::default() }).unwrap();
        }
        let bridge = MemOver::new(mem, taken).with_epoch_sync(true).with_span_memo(true);
        let use_ = MemUse { reads: vec![span], ..MemUse::default() };
        let known = |b: &MemOver<_>| lock(&b.known).spans.covers(span);
        bridge.epoch();
        bridge.submit(1, &use_, &[]);
        assert!(known(&bridge), "found mapped and not held");
        bridge.epoch();
        assert!(known(&bridge), "kept across epochs");
        let held = bridge.mem().lock(other).unwrap();
        bridge.submit(2, &use_, &[]);
        assert!(known(&bridge), "a lock elsewhere forgets nothing");
        bridge.mem().unlock(held).unwrap();
        let held = bridge.mem().lock(span).unwrap();
        bridge.submit(3, &use_, &[]);
        assert!(!known(&bridge), "held: asked again and cut");
        assert_eq!(bridge.cuts(), 1);
        bridge.mem().unlock(held).unwrap();
        bridge.submit(4, &use_, &[]);
        assert!(known(&bridge), "let go: found again");
        assert_eq!(bridge.errors(), 0);
    }
}
