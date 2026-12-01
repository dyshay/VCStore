//! The replay driver: feeds a trace into a `mem` under test and into the "always copy"
//! oracle, both on fake sides, and reports where they differ (part 1, step 3; milestone A
//! weeks 3-4: each class "passes the replay against the oracle").
//!
//! The trace holds no bytes, so the replay makes them: a CPU write, a kernel write or a
//! GPU write puts [`pattern`](crate::card::pattern) bytes seeded by the record's place in
//! the trace (or the submission's fence), the same in both runs. What is compared is what
//! each side would have seen:
//! - each submission's view of what it reads (the fake card's digest);
//! - what the CPU reads: at every `settle` and every observed CPU read, the digest of the
//!   range in title memory;
//! - whether each call was refused, and with which error;
//! - with [`Checks::at_retire`], every mapped byte as the title would read it, after
//!   each retire: the sync points where the card's writes have reached the title.

use std::collections::HashMap;

use crate::card::{DIGEST_START, digest};
use crate::copy::FakeAlwaysCopy;
use crate::iface::{Fence, KernelWrite, LockId, Mem, MemError};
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
}

/// Digests of every mapped range of `space`, read from `pages` (title memory kept by
/// physical address).
pub(crate) fn digests_of_space(
    space: &crate::space::AddressSpace,
    mut read: impl FnMut(PhysSpan, &mut [u8]),
) -> Vec<(Span, u64)> {
    space
        .mapped(Span::new(0, u64::MAX))
        .into_iter()
        .map(|(va, phys)| {
            let mut buf = vec![0; phys.span.len() as usize];
            read(phys, &mut buf);
            (va, digest(DIGEST_START, &buf))
        })
        .collect()
}

impl Harness for FakeAlwaysCopy {
    fn cpu_write(&mut self, span: Span, seed: u64) -> Result<(), MemError> {
        for (_, phys) in self.space().resolve(span)? {
            self.title_mut().pages.fill(phys, seed);
        }
        Ok(())
    }

    fn phys_write(&mut self, phys: PhysSpan, seed: u64) {
        self.title_mut().pages.fill(phys, seed);
    }

    fn cpu_digest(&mut self, span: Span) -> Result<u64, MemError> {
        let mut d = DIGEST_START;
        for (_, phys) in self.space().resolve(span)? {
            let mut buf = vec![0; phys.span.len() as usize];
            self.title().pages.read(phys, &mut buf);
            d = digest(d, &buf);
        }
        Ok(d)
    }

    fn card_digests(&self) -> &[(Fence, u64)] {
        self.card().digests()
    }

    fn peek_all(&mut self) -> Vec<(Span, u64)> {
        let pages = &self.title().pages;
        digests_of_space(self.space(), |phys, out| {
            pages.read(phys, out);
            for part in self.in_flight_parts(phys) {
                let at = (part.start - phys.span.start) as usize;
                out[at..at + part.len() as usize].fill(0);
            }
        })
    }
}

/// What a replay compares besides each submission's reads and each CPU read.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Checks {
    /// After each retire, every mapped byte as the title would read it
    /// ([`Harness::peek_all`]). Costs a pass over all mapped memory per retire: for
    /// synthetic traces, not for a 10-minute recording.
    pub at_retire: bool,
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
    /// Comparisons made (card reads and CPU reads).
    pub compared: usize,
    /// Calls both sides refused alike.
    pub refused_alike: usize,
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

/// [`replay`], with more comparisons.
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
    for (index, record) in trace.into_iter().enumerate() {
        let record = record?;
        report.records += 1;
        let seed = index as u64 + 1;
        let mut found: Vec<String> = Vec::new();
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
            Event::Submit(sub) => {
                report.submissions += 1;
                // Label values were not kept: the fence stands in for them.
                let mut sub = sub.clone();
                for l in &mut sub.labels {
                    l.value = sub.fence.0;
                }
                let r = (test.submit(&sub), oracle.submit(&sub));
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
                }
                r
            }
            Event::Retire(f) => {
                let r = (test.retire(*f), oracle.retire(*f));
                if checks.at_retire && r.0.is_ok() && r.1.is_ok() {
                    report.compared += 1;
                    let (a, b) = (test.peek_all(), oracle.peek_all());
                    if a != b {
                        let at = a.iter().zip(&b).find(|(x, y)| x != y).map_or_else(
                            || "the mapped ranges".to_owned(),
                            |(x, _)| format!("{:?}", x.0),
                        );
                        found.push(format!(
                            "after retiring {}, the title would read other bytes at {at}",
                            f.0
                        ));
                    }
                }
                r
            }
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
            Event::CpuWrite(s) => (test.cpu_write(*s, seed), oracle.cpu_write(*s, seed)),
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
            Event::CpuRead(s) => {
                report.compared += 1;
                let (da, db) = (test.cpu_digest(*s), oracle.cpu_digest(*s));
                if da != db {
                    found.push(format!("the CPU read other bytes at {s:?}"));
                }
                (da.map(drop), db.map(drop))
            }
        };
        match (ra, rb) {
            (Ok(()), Ok(())) => {}
            (Err(a), Err(b)) if a == b => report.refused_alike += 1,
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
