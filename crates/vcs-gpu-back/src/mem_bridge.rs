//! What the backend needs from `mem`, and an adapter over `vcs_mem::Mem`.
//!
//! The backend tells `mem` of each submission when it goes to the card, which is after
//! its waits are met (`vcs_mem::Submission`'s rule), and gets back the stagings to copy
//! to the card before it: `mem`'s C→G copies, which the backend records on the
//! segment's own queue ahead of the segment. Once a submission's own queue has passed it
//! ([`crate::timeline`]), the [`Lander`](crate::Lander) tells `mem`, which lands what it
//! wrote, data before labels, and performs its labels whose value depends on memory or a
//! clock ([`crate::labels`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use vcs_graph::{LabelOp, TimeSource, WriteLabel};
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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemUse {
    pub reads: Vec<Span>,
    pub writes: Vec<Span>,
    pub unnamed: Vec<Span>,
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
/// queue of the segment that needs it, and passes every call to `inner`.
///
/// With `forward` off, stagings are not given to `inner` (the backend's copies are the
/// card's uploads); on, they are too (a fake card that must see the bytes).
pub struct Tap<C> {
    pub inner: C,
    taken: Taken,
    forward: bool,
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
            },
            taken,
        )
    }
}

impl<C: CardMemory> CardMemory for Tap<C> {
    fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        self.inner.upload(to, bytes)
    }

    fn upload_staged(&mut self, staging: &Arc<Staging>) -> Result<(), MemError> {
        lock(&self.taken.0).push(Arc::clone(staging));
        if self.forward {
            self.inner.upload_staged(staging)?;
        }
        Ok(())
    }

    fn execute(&mut self, submission: &CardSubmission) -> Result<(), MemError> {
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

    fn release(&mut self, fence: Fence) {
        self.inner.release(fence);
    }

    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.inner.read_now(from, out)
    }
}

/// [`MemBridge`] over a `vcs_mem::Mem` whose card is a [`Tap`].
///
/// The backend's sequence numbers are `mem`'s fences, retired one by one as their queues
/// pass them. Labels that set a value become `mem` labels; labels that combine with the
/// value there (bits, adds) and timestamps are not card writes: they are performed in
/// title memory when they pass ([`crate::labels`]), through [`MemOver::with_title`], and
/// `mem` is told the bytes changed.
pub struct MemOver<M> {
    mem: Mutex<M>,
    taken: Taken,
    errors: AtomicU64,
    title: Option<Arc<dyn crate::labels::TitleValues>>,
}

impl<M: Mem + Send + 'static> MemOver<M> {
    pub fn new(mem: M, taken: Taken) -> Self {
        Self {
            mem: Mutex::new(mem),
            taken,
            errors: AtomicU64::new(0),
            title: None,
        }
    }

    /// Where late labels are performed. Without it they are refused (counted in
    /// [`errors`](Self::errors)), never landed as stale bytes.
    #[must_use]
    pub fn with_title(mut self, title: Arc<dyn crate::labels::TitleValues>) -> Self {
        self.title = Some(title);
        self
    }

    /// `mem`, for the HLE's calls and for tests.
    pub fn mem(&self) -> MutexGuard<'_, M> {
        lock(&self.mem)
    }

    /// Calls `mem` refused.
    #[must_use]
    pub fn errors(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }

    fn refused(&self, what: &str, e: &MemError) {
        self.errors.fetch_add(1, Ordering::Relaxed);
        tracing::error!(error = %e, "mem refused {what}");
    }
}

impl<M: Mem + Send + 'static> MemBridge for MemOver<M> {
    fn submit(&self, seq: u64, memory: &MemUse, labels: &[WriteLabel]) -> Vec<Arc<Staging>> {
        let mut sub = Submission {
            fence: Fence(seq),
            reads: memory.reads.clone(),
            writes: memory.writes.clone(),
            labels: Vec::new(),
        };
        // Labels that combine with the value there, and timestamps, are performed in title
        // memory when they pass, not by the card.
        for l in labels.iter().filter(|l| l.op == LabelOp::Set) {
            sub.labels.push(Label {
                at: l.addr,
                bytes: l.width.bytes() as u8,
                value: l.width.cut(l.value),
            });
        }
        // Unnamed writes go apart: `mem` makes their ranges class S and lands them in full.
        let mut mem = self.mem();
        if let Err(e) = mem.submit_unnamed_writes(&sub, &memory.unnamed) {
            self.refused("a submission", &e);
            // `mem` still takes the number (a refused submission changes nothing): every
            // number the lander retires is one `mem` was told of.
            let bare = Submission {
                fence: Fence(seq),
                ..Submission::default()
            };
            if let Err(e) = mem.submit(&bare) {
                self.refused("a submission's fence", &e);
            }
        }
        drop(mem);
        self.taken.take()
    }

    fn passed(&self, seq: u64, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64) {
        let mut mem = self.mem();
        if let Err(e) = mem.retire_one(Fence(seq)) {
            self.refused("a retire", &e);
        }
        for l in labels.iter().filter(|l| l.op != LabelOp::Set) {
            let Some(title) = &self.title else {
                self.refused(
                    "a label that reads memory",
                    &vcs_mem::MemError::Card("no title access"),
                );
                continue;
            };
            let done = title.update(l.addr, l.width, &mut |v| {
                crate::labels::perform(l, v, clock)
            });
            if done.is_none() {
                self.refused(
                    "a label that reads memory",
                    &vcs_mem::MemError::BadLabel(l.addr),
                );
                continue;
            }
            // The bytes changed outside the card: `mem` copies them again before a
            // submission reads them.
            if let Err(e) = mem.kernel_wrote(Span::new(l.addr, l.addr + l.width.bytes())) {
                self.refused("a label's bytes", &e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::{LabelOp, TimeSource, Width};
    use vcs_mem::{Attrs, ClassMem, FakeCard, FakeOs, FakeTitle, GpuAccess, Protection};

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
        };
        let _ = bridge.submit(3, &unnamed, &[]);
        bridge.passed(3, &[], &|_| 0);
        assert_eq!(bridge.errors(), 0);
        assert_eq!(bridge.mem().stats().unnamed_bytes, 0x1000);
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
        // Reads an unmapped range: refused, but its number is still taken.
        let bad = MemUse {
            reads: vec![Span::new(0x50_0000, 0x50_0100)],
            ..MemUse::default()
        };
        let _ = bridge.submit(3, &bad, &[]);
        assert_eq!(bridge.errors(), 1);
        bridge.passed(2, &[label], &|_| 0);
        bridge.passed(1, &[], &|_| 0);
        bridge.passed(3, &[], &|_| 0);
        assert_eq!(bridge.errors(), 1, "no retire refused");
    }

    /// A title memory of words, for late labels.
    #[derive(Default)]
    struct Words(Mutex<std::collections::HashMap<u64, u64>>);

    impl crate::labels::TitleValues for Words {
        fn update(&self, addr: u64, width: Width, f: &mut dyn FnMut(u64) -> u64) -> Option<u64> {
            let mut m = lock(&self.0);
            let v = width.cut(f(m.get(&addr).copied().unwrap_or(0)));
            m.insert(addr, v);
            Some(v)
        }
    }

    #[test]
    fn late_labels_are_performed_in_title_memory_when_they_pass() {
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
        let words = Arc::new(Words::default());
        let flags = 0x10_8000;
        let stamp = 0x10_8008;
        lock(&words.0).insert(flags, 0b001);
        let bridge = MemOver::new(mem, taken).with_title(words.clone());
        let or = WriteLabel::with_op(flags, Width::W32, LabelOp::SetBits, 0b100);
        let clear = WriteLabel::with_op(flags, Width::W32, LabelOp::ClearBits, 0b001);
        let ts = WriteLabel::with_op(stamp, Width::W64, LabelOp::Timestamp(TimeSource::Gpu), 0);
        bridge.submit(1, &MemUse::default(), &[or]);
        bridge.submit(2, &MemUse::default(), &[clear, ts]);
        // Not performed at submission: the title's CPU store after it counts.
        lock(&words.0).insert(flags, 0b011);
        bridge.passed(1, &[or], &|_| 0);
        assert_eq!(lock(&words.0)[&flags], 0b111);
        bridge.passed(2, &[clear, ts], &|_| 0xABC);
        assert_eq!(lock(&words.0)[&flags], 0b110);
        assert_eq!(
            lock(&words.0)[&stamp],
            0xABC,
            "the host's clock at the pass"
        );
        assert_eq!(bridge.errors(), 0);

        // Without title access they are refused, not landed stale.
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        let mem = ClassMem::new(
            FakeTitle::default(),
            tap,
            FakeOs::default(),
            vcs_mem::Config::default(),
        );
        let bridge = MemOver::new(mem, taken);
        bridge.passed(1, &[or], &|_| 0);
        assert!(bridge.errors() >= 1);
    }
}
