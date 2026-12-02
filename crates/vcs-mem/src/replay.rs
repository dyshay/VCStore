//! The replay driver: feeds a trace into a `mem` under test and into the "always copy"
//! oracle, both on fake sides, and reports where they differ: each class must pass the
//! replay against the oracle.
//!
//! The trace holds no bytes, so the replay makes them: a CPU write, a kernel write or a
//! GPU write puts [`pattern`](crate::card::pattern) bytes seeded by the record's place in
//! the trace (or the submission's fence), the same in both runs; on version sides
//! ([`crate::versions`]) the seed itself is what the bytes become. What is compared is
//! what each side would have seen:
//! - each submission's view of what it reads (the fake card's digest);
//! - what the CPU reads: at every `settle` and every observed CPU read, the digest of the
//!   range in title memory. A read that races a card write in flight (flagged in the
//!   trace, or with a write in flight over it in the oracle) is not compared: on the
//!   console too, what it read is not defined;
//! - whether each call was refused, and with which error;
//! - with [`Checks::at_retire`], every mapped byte as the title would read it, after
//!   each retire: the sync points where the card's writes have reached the title;
//! - with [`Checks::retired_writes`], only what the retired submissions wrote, as the
//!   title would read it there: the same sync points, at a cost a recorded run can pay.

use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::card::{Contents, FakeCardSide, FakeTitleSide, Runs};
use crate::copy::{AlwaysCopy, FakeAlwaysCopy};
use crate::iface::{Fence, KernelWrite, LockId, Mem, MemError, Submission};
use crate::range_map::{Piece, RangeMap};
use crate::span::{PhysSpan, Span};
use crate::trace::{Event, Record, TraceError};

/// A `mem` on fake sides that the replay can drive and look into.
pub trait Harness: Mem {
    /// The title's CPU writes `span` with bytes of `seed` (no `mem` call: the CPU writes
    /// its memory directly).
    fn cpu_write(&mut self, span: Span, seed: u64) -> Result<(), MemError>;
    /// Something outside the CPU (a `DirectStorage` queue) writes physical bytes with no
    /// address, with bytes of `seed`.
    fn phys_write(&mut self, phys: PhysSpan, seed: u64);
    /// Digest of what the title's CPU would read at `span` now.
    fn cpu_digest(&mut self, span: Span) -> Result<u64, MemError>;
    /// Per submission, the digest of what it read on the card.
    fn card_digests(&self) -> &[(Fence, u64)];
    /// The kernel writes `span` with bytes of `seed`: a file read between
    /// [`Mem::kernel_write_begin`] and its end, or `DirectStorage` writing through a view
    /// of its own before [`Mem::kernel_wrote`]. Not the title's CPU: it takes no fault.
    /// By default, a CPU write.
    fn kernel_fill(&mut self, span: Span, seed: u64) -> Result<(), MemError> {
        self.cpu_write(span, seed)
    }
    /// A submission with writes the graph cannot name (`unnamed`). By default they are
    /// declared writes, which is what a `mem` with no notion of them must take them as.
    fn submit_unnamed(&mut self, sub: &Submission, unnamed: &[Span]) -> Result<(), MemError> {
        let mut all = sub.clone();
        all.writes.extend_from_slice(unnamed);
        self.submit(&all)
    }
    /// The addresses of `span` a card write in flight covers (a CPU access there races
    /// the card), in order. By default, none.
    fn in_flight_parts(&self, span: Span) -> Vec<Span> {
        let _ = span;
        Vec::new()
    }
    /// Whether a card write in flight covers a byte of `span`.
    fn in_flight(&self, span: Span) -> bool {
        !self.in_flight_parts(span).is_empty()
    }
    /// Every mapped range, in address order, with the digest of what the title would read
    /// there, found **without changing anything** (no fault taken, nothing landed), so a
    /// comparison at a sync point does not hide what a lazy `mem` would have done. Bytes a
    /// GPU write in flight covers read as zero: a title read of them races the card (the
    /// oracle shows the bytes landed before; a `mem` that left them on the card shows the
    /// card's, which the write in flight is changing). By default, nothing (the check is
    /// skipped).
    fn peek_all(&mut self) -> Vec<(Span, u64)> {
        Vec::new()
    }
    /// What the title would read at `span`, as [`peek_all`](Self::peek_all) finds it, as
    /// one digest; `None` if part of it is not mapped or the check is not supported.
    fn peek(&mut self, span: Span) -> Option<u64> {
        let _ = span;
        None
    }
}

/// Where the title would find a part of a physical span.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Src {
    /// In its own memory.
    Title,
    /// On the card: bytes `mem` left there, which a fault lands.
    Card,
    /// Nowhere yet: a card write in flight is changing them (read as zero).
    InFlight,
}

impl Piece for Src {}

/// Appends to `out` what the title would read over `phys`: its own memory, the card's copy
/// where `on_card` holds the bytes, zero where a write is in flight.
pub(crate) fn look<T: Contents, C: Contents, F: Piece>(
    title: &T,
    card: &C,
    phys: PhysSpan,
    on_card: Option<&RangeMap<()>>,
    in_flight: Option<&RangeMap<F>>,
    out: &mut Runs,
) {
    let mut src: RangeMap<Src> = RangeMap::new();
    src.insert(phys.span, Src::Title);
    if let Some(m) = on_card {
        for (part, ()) in m.overlapping(phys.span) {
            src.insert(part, Src::Card);
        }
    }
    if let Some(m) = in_flight {
        for (part, _) in m.overlapping(phys.span) {
            src.insert(part, Src::InFlight);
        }
    }
    for (part, s) in src.pieces() {
        let piece = PhysSpan::new(phys.backing, part);
        match s {
            Src::Title => title.runs(piece, out),
            Src::Card => card.runs(piece, out),
            Src::InFlight => out.push(part.len(), 0),
        }
    }
}

/// The addresses of `span` that the in-flight maps cover.
pub(crate) fn in_flight_parts<'a>(
    space: &crate::space::AddressSpace,
    span: Span,
    map: impl Fn(crate::span::Backing) -> Option<&'a RangeMap<Fence>>,
) -> Vec<Span> {
    let mut out = Vec::new();
    for (va, phys) in space.mapped(span) {
        if let Some(m) = map(phys.backing) {
            for (part, _) in m.overlapping(phys.span) {
                let at = va.start + (part.start - phys.span.start);
                out.push(Span::new(at, at + part.len()));
            }
        }
    }
    out
}

/// Digests of every mapped range of `space`.
pub(crate) fn digests_of_space(
    space: &crate::space::AddressSpace,
    mut digest_of: impl FnMut(PhysSpan) -> u64,
) -> Vec<(Span, u64)> {
    space
        .mapped(Span::new(0, u64::MAX))
        .into_iter()
        .map(|(va, phys)| (va, digest_of(phys)))
        .collect()
}

impl<T: FakeTitleSide, C: FakeCardSide> Harness for AlwaysCopy<T, C> {
    fn cpu_write(&mut self, span: Span, seed: u64) -> Result<(), MemError> {
        for (_, phys) in self.space().resolve(span)? {
            self.title_mut().fill(phys, seed);
        }
        Ok(())
    }

    fn phys_write(&mut self, phys: PhysSpan, seed: u64) {
        self.title_mut().fill(phys, seed);
    }

    fn cpu_digest(&mut self, span: Span) -> Result<u64, MemError> {
        let mut runs = Runs::new();
        for (_, phys) in self.space().resolve(span)? {
            self.title().runs(phys, &mut runs);
        }
        Ok(runs.digest())
    }

    fn card_digests(&self) -> &[(Fence, u64)] {
        self.card().digests()
    }

    fn in_flight_parts(&self, span: Span) -> Vec<Span> {
        in_flight_parts(self.space(), span, |b| self.in_flight_map(b))
    }

    fn peek_all(&mut self) -> Vec<(Span, u64)> {
        digests_of_space(self.space(), |phys| {
            let mut runs = Runs::new();
            look(
                self.title(),
                self.card(),
                phys,
                None,
                self.in_flight_map(phys.backing),
                &mut runs,
            );
            runs.digest()
        })
    }

    fn peek(&mut self, span: Span) -> Option<u64> {
        let mut runs = Runs::new();
        for (_, phys) in self.space().resolve(span).ok()? {
            look(
                self.title(),
                self.card(),
                phys,
                None,
                self.in_flight_map(phys.backing),
                &mut runs,
            );
        }
        Some(runs.digest())
    }
}

/// What a replay compares besides each submission's reads and each CPU read.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Checks {
    /// After each retire, every mapped byte as the title would read it
    /// ([`Harness::peek_all`]). Costs a pass over all mapped memory per retire: for
    /// synthetic traces, not for a 10-minute recording.
    pub at_retire: bool,
    /// After each retire, what each retired submission wrote (its writes, unnamed writes
    /// and labels), as the title would read it there ([`Harness::peek`]).
    pub retired_writes: bool,
    /// Each submission's reads, writes and unnamed writes merged
    /// ([`crate::span::merged`]) before both sides take them, as the backend hands them
    /// to `mem`.
    pub merged_spans: bool,
}

/// One place the two runs differ.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Divergence {
    /// The record's place in the trace (from 0).
    pub record: usize,
    /// What differed.
    pub what: String,
}

/// What a replay found.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct ReplayReport {
    /// Records replayed.
    pub records: usize,
    /// Submissions among them.
    pub submissions: usize,
    /// Comparisons made (card reads, CPU reads, retired writes).
    pub compared: usize,
    /// CPU reads not compared because they raced a card write in flight.
    pub racing_reads: usize,
    /// CPU writes that overlapped a card write in flight.
    pub racing_writes: usize,
    /// Bytes of them under the card write, not replayed: the trace knows CPU writes by
    /// the page (write-watch), so the title most likely wrote other bytes of the page; had
    /// it written these, the console would not define which write wins either.
    pub racing_write_bytes: u64,
    /// Calls both sides refused alike.
    pub refused_alike: usize,
    /// Those refusals by kind of record and error (names only, no address).
    pub refused_kinds: BTreeMap<String, usize>,
    /// How many divergences there were in all.
    pub divergent: usize,
    /// The first divergences, up to [`KEEP`].
    pub divergences: Vec<Divergence>,
}

impl ReplayReport {
    /// Whether the two runs agreed everywhere.
    #[must_use]
    pub const fn agrees(&self) -> bool {
        self.divergent == 0
    }
}

/// How many divergences a report keeps (it counts them all).
pub const KEEP: usize = 64;

/// Tokens one side gave, by the number the trace recorded.
struct Side {
    kernel: HashMap<u64, KernelWrite>,
    locks: HashMap<u64, LockId>,
}

impl Side {
    fn new() -> Self {
        Self {
            kernel: HashMap::new(),
            locks: HashMap::new(),
        }
    }
}

/// Replays `trace` into `test` and `oracle` (both fresh) and compares them.
pub fn replay<I, A, B>(trace: I, test: &mut A, oracle: &mut B) -> Result<ReplayReport, TraceError>
where
    I: IntoIterator<Item = Result<Record, TraceError>>,
    A: Harness,
    B: Harness,
{
    replay_with(trace, test, oracle, Checks::default())
}

/// The VA ranges a submission writes, kept until it is retired.
fn written(sub: &Submission, unnamed: &[Span]) -> Vec<Span> {
    sub.writes
        .iter()
        .chain(unnamed)
        .copied()
        .chain(
            sub.labels
                .iter()
                .filter_map(|l| Span::at(l.at, u64::from(l.bytes))),
        )
        .collect()
}

/// Whether the title would read the same at `span` on both sides, outside the bytes a card
/// write in flight covers on either side. A `mem` may wait for the card earlier than the
/// oracle (a fault on bytes it left there waits for the writes in flight over them), so
/// at a retire one side may have landed a later submission the other still has in
/// flight; until the trace retires it too, the title reading those bytes would race the
/// card on the console, so neither value is the right one.
fn same_outside_flight<A: Harness, B: Harness>(test: &mut A, oracle: &mut B, span: Span) -> bool {
    let mut left: RangeMap<()> = RangeMap::new();
    left.insert(span, ());
    for part in test
        .in_flight_parts(span)
        .into_iter()
        .chain(oracle.in_flight_parts(span))
    {
        left.remove(part);
    }
    left.pieces()
        .map(|(p, ())| p)
        .collect::<Vec<_>>()
        .into_iter()
        .all(|p| test.peek(p) == oracle.peek(p))
}

/// A CPU write into both, less the parts a card write in flight covers in the oracle.
fn cpu_write<A: Harness, B: Harness>(
    test: &mut A,
    oracle: &mut B,
    span: Span,
    seed: u64,
    report: &mut ReplayReport,
) -> (Result<(), MemError>, Result<(), MemError>) {
    let racing = oracle.in_flight_parts(span);
    if racing.is_empty() {
        return (test.cpu_write(span, seed), oracle.cpu_write(span, seed));
    }
    report.racing_writes += 1;
    let mut left: RangeMap<()> = RangeMap::new();
    left.insert(span, ());
    for r in racing {
        report.racing_write_bytes += r.len();
        left.remove(r);
    }
    let (mut ra, mut rb) = (Ok(()), Ok(()));
    for (part, ()) in left.pieces() {
        ra = ra.and(test.cpu_write(part, seed));
        rb = rb.and(oracle.cpu_write(part, seed));
    }
    (ra, rb)
}

/// [`replay`], with more comparisons.
#[allow(clippy::too_many_lines)]
pub fn replay_with<I, A, B>(
    trace: I,
    test: &mut A,
    oracle: &mut B,
    checks: Checks,
) -> Result<ReplayReport, TraceError>
where
    I: IntoIterator<Item = Result<Record, TraceError>>,
    A: Harness,
    B: Harness,
{
    let mut report = ReplayReport::default();
    let (mut a_side, mut b_side) = (Side::new(), Side::new());
    // The spans of kernel writes begun, by the number the trace gave them.
    let mut kernel_spans: HashMap<u64, Span> = HashMap::new();
    // What submissions not retired yet write (for `retired_writes`).
    let mut unretired: VecDeque<(Fence, Vec<Span>)> = VecDeque::new();
    for (index, record) in trace.into_iter().enumerate() {
        let record = record?;
        report.records += 1;
        let seed = index as u64 + 1;
        let mut found: Vec<String> = Vec::new();
        // A CPU read, compared below unless it raced the card.
        let mut cpu_read: Option<(Span, bool)> = None;
        let (ra, rb) = match &record.event {
            Event::Reserve(s) => (test.reserve(*s), oracle.reserve(*s)),
            Event::Release(s) => (test.release(*s), oracle.release(*s)),
            Event::SectionCreated { section, bytes } => (
                test.section_created(*section, *bytes),
                oracle.section_created(*section, *bytes),
            ),
            Event::SectionGone(id) => (test.section_gone(*id), oracle.section_gone(*id)),
            Event::MapView {
                span,
                section,
                offset,
                prot,
            } => (
                test.map_view(*span, *section, *offset, *prot),
                oracle.map_view(*span, *section, *offset, *prot),
            ),
            Event::Unmap(s) => (test.unmap(*s), oracle.unmap(*s)),
            Event::Protect(s, p) => (test.protect(*s, *p), oracle.protect(*s, *p)),
            Event::Allocate(s, a) => (test.allocate(*s, *a), oracle.allocate(*s, *a)),
            Event::SetAttrs(s, a) => (test.set_attrs(*s, *a), oracle.set_attrs(*s, *a)),
            Event::Free(s) => (test.free(*s), oracle.free(*s)),
            Event::KernelWriteBegin { id, span } => {
                kernel_spans.insert(*id, *span);
                let ra = test.kernel_write_begin(*span).map(|w| {
                    a_side.kernel.insert(*id, w);
                });
                let rb = oracle.kernel_write_begin(*span).map(|w| {
                    b_side.kernel.insert(*id, w);
                });
                (ra, rb)
            }
            Event::KernelWriteEnd(id) => {
                // The kernel's bytes arrive while it writes; here, just before the end.
                if let Some(span) = kernel_spans.remove(id) {
                    let _ = test.kernel_fill(span, seed);
                    let _ = oracle.kernel_fill(span, seed);
                }
                let ra = a_side
                    .kernel
                    .remove(id)
                    .map_or(Err(MemError::UnknownToken(*id)), |w| {
                        test.kernel_write_end(w)
                    });
                let rb = b_side
                    .kernel
                    .remove(id)
                    .map_or(Err(MemError::UnknownToken(*id)), |w| {
                        oracle.kernel_write_end(w)
                    });
                (ra, rb)
            }
            Event::KernelWrote(s) => {
                let _ = test.kernel_fill(*s, seed);
                let _ = oracle.kernel_fill(*s, seed);
                (test.kernel_wrote(*s), oracle.kernel_wrote(*s))
            }
            Event::Lock { id, span } => {
                let ra = test.lock(*span).map(|l| {
                    a_side.locks.insert(*id, l);
                });
                let rb = oracle.lock(*span).map(|l| {
                    b_side.locks.insert(*id, l);
                });
                (ra, rb)
            }
            Event::Unlock(id) => {
                let ra = a_side
                    .locks
                    .remove(id)
                    .map_or(Err(MemError::UnknownToken(*id)), |l| test.unlock(l));
                let rb = b_side
                    .locks
                    .remove(id)
                    .map_or(Err(MemError::UnknownToken(*id)), |l| oracle.unlock(l));
                (ra, rb)
            }
            Event::Submit(sub) | Event::SubmitUnnamed { sub, .. } => {
                let unnamed: &[Span] = match &record.event {
                    Event::SubmitUnnamed { unnamed, .. } => unnamed,
                    _ => &[],
                };
                report.submissions += 1;
                // Label values were not kept: the fence stands in for them.
                let mut sub = sub.clone();
                for l in &mut sub.labels {
                    l.value = sub.fence.0;
                }
                let merged_unnamed;
                let unnamed = if checks.merged_spans {
                    sub.reads = crate::span::merged(&sub.reads);
                    sub.writes = crate::span::merged(&sub.writes);
                    merged_unnamed = crate::span::merged(unnamed);
                    &merged_unnamed[..]
                } else {
                    unnamed
                };
                let r = if unnamed.is_empty() {
                    (test.submit(&sub), oracle.submit(&sub))
                } else {
                    (
                        test.submit_unnamed(&sub, unnamed),
                        oracle.submit_unnamed(&sub, unnamed),
                    )
                };
                if r.0.is_ok() && r.1.is_ok() {
                    report.compared += 1;
                    let (da, db) = (
                        test.card_digests().last().copied(),
                        oracle.card_digests().last().copied(),
                    );
                    if da != db {
                        found.push(format!(
                            "submission {} read other bytes on the card",
                            sub.fence.0
                        ));
                    }
                    if checks.retired_writes {
                        unretired.push_back((sub.fence, written(&sub, unnamed)));
                    }
                }
                r
            }
            Event::Retire(f) => {
                let r = (test.retire(*f), oracle.retire(*f));
                if checks.at_retire && r.0.is_ok() && r.1.is_ok() {
                    report.compared += 1;
                    let (a, b) = (test.peek_all(), oracle.peek_all());
                    let at = if a.len() == b.len() {
                        a.iter()
                            .zip(&b)
                            .find(|(x, y)| {
                                x.0 != y.0
                                    || (x.1 != y.1 && !same_outside_flight(test, oracle, x.0))
                            })
                            .map(|(x, _)| format!("{:?}", x.0))
                    } else {
                        Some("the mapped ranges".to_owned())
                    };
                    if let Some(at) = at {
                        found.push(format!(
                            "after retiring {}, the title would read other bytes at {at}",
                            f.0
                        ));
                    }
                }
                if checks.retired_writes && r.0.is_ok() && r.1.is_ok() {
                    while unretired.front().is_some_and(|(fence, _)| fence <= f) {
                        let Some((fence, spans)) = unretired.pop_front() else {
                            break;
                        };
                        for span in spans {
                            if test.peek(span).is_none() && oracle.peek(span).is_none() {
                                continue;
                            }
                            report.compared += 1;
                            if !same_outside_flight(test, oracle, span) {
                                found.push(format!(
                                    "after retiring {}, the title would read other bytes \
                                     where submission {} wrote, at {span:?}",
                                    f.0, fence.0
                                ));
                            }
                        }
                    }
                }
                r
            }
            Event::RetireOne(f) => (test.retire_one(*f), oracle.retire_one(*f)),
            Event::Settle(s) => {
                let r = (test.settle(*s), oracle.settle(*s));
                if r.0.is_ok() && r.1.is_ok() {
                    report.compared += 1;
                    if test.cpu_digest(*s) != oracle.cpu_digest(*s) {
                        found.push(format!(
                            "the CPU would read other bytes at {s:?} after settle"
                        ));
                    }
                }
                r
            }
            Event::CpuWrite(s) => cpu_write(test, oracle, *s, seed, &mut report),
            Event::CpuRead(s) => {
                cpu_read = Some((*s, false));
                (Ok(()), Ok(()))
            }
            Event::CpuAccess(a) => {
                let touched = a.touched();
                if a.write {
                    cpu_write(test, oracle, touched, seed, &mut report)
                } else {
                    cpu_read = Some((touched, a.racing));
                    (Ok(()), Ok(()))
                }
            }
            Event::MapPages { at, pages, prot } => (
                test.map_pages(*at, pages, *prot),
                oracle.map_pages(*at, pages, *prot),
            ),
            Event::PagesFreed(pages) => (test.pages_freed(pages), oracle.pages_freed(pages)),
            Event::KernelWrotePhys(p) => {
                test.phys_write(*p, seed);
                oracle.phys_write(*p, seed);
                (test.kernel_wrote_phys(*p), oracle.kernel_wrote_phys(*p))
            }
        };
        let (ra, rb) = match cpu_read {
            Some((s, flagged)) if flagged || oracle.in_flight(s) => {
                // The title raced the card: what it read is not defined.
                report.racing_reads += 1;
                (test.cpu_digest(s).map(drop), oracle.cpu_digest(s).map(drop))
            }
            Some((s, _)) => {
                report.compared += 1;
                let (da, db) = (test.cpu_digest(s), oracle.cpu_digest(s));
                if da.is_ok() && db.is_ok() && da != db {
                    found.push(format!("the CPU read other bytes at {s:?}"));
                }
                (da.map(drop), db.map(drop))
            }
            None => (ra, rb),
        };
        match (ra, rb) {
            (Ok(()), Ok(())) => {}
            (Err(a), Err(b)) if a == b => {
                report.refused_alike += 1;
                let error = format!("{a:?}");
                let error = error.split('(').next().unwrap_or_default();
                *report
                    .refused_kinds
                    .entry(format!("{} {error}", record.event.kind()))
                    .or_default() += 1;
            }
            (a, b) => found.push(format!(
                "{}: test gave {a:?}, oracle gave {b:?}",
                record.event
            )),
        }
        for what in found {
            report.divergent += 1;
            if report.divergences.len() < KEEP {
                report.divergences.push(Divergence {
                    record: index,
                    what,
                });
            }
        }
    }
    Ok(report)
}

/// Replays `trace` into a fresh "always copy" under test and a fresh oracle.
pub fn replay_against_oracle<I>(trace: I) -> Result<ReplayReport, TraceError>
where
    I: IntoIterator<Item = Result<Record, TraceError>>,
{
    replay(
        trace,
        &mut FakeAlwaysCopy::fake(),
        &mut FakeAlwaysCopy::fake(),
    )
}
