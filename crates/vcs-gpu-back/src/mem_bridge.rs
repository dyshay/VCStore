//! What the backend needs from `mem`, and an adapter over `vcs_mem::Mem`.
//!
//! The backend tells `mem` of each submission when it goes to the card, which is after
//! its waits are met (`vcs_mem::Submission`'s rule), and gets back the stagings to copy
//! to the card before it: `mem`'s C→G copies, which the backend records on the
//! segment's own queue ahead of the segment. Once a prefix of the timeline has passed
//! ([`crate::timeline`]), the [`Lander`](crate::Lander) tells `mem`, which lands what
//! those submissions wrote, data before labels.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use vcs_graph::{LabelOp, WriteLabel};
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
/// which `mem`'s safety rule makes class S and lands in full (design part 1, item 3).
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
    /// Every submission up to `upto` has finished; `labels` are those of the submissions
    /// landed by this call, in order.
    fn landed(&self, upto: u64, labels: &[WriteLabel]);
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
/// The backend's sequence numbers are `mem`'s fences. Labels that set a value become
/// `mem` labels; labels that combine with the value there (bits, adds, timestamps) are
/// declared as writes of their bytes, which `mem` lands from the card.
pub struct MemOver<M> {
    mem: Mutex<M>,
    taken: Taken,
    errors: AtomicU64,
}

impl<M: Mem + Send + 'static> MemOver<M> {
    pub fn new(mem: M, taken: Taken) -> Self {
        Self {
            mem: Mutex::new(mem),
            taken,
            errors: AtomicU64::new(0),
        }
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
        for l in labels {
            let bytes = l.width.bytes();
            match l.op {
                LabelOp::Set => sub.labels.push(Label {
                    at: l.addr,
                    bytes: bytes as u8,
                    value: l.width.cut(l.value),
                }),
                _ => sub.writes.push(Span::new(l.addr, l.addr + bytes)),
            }
        }
        // Unnamed writes go apart: `mem` makes their ranges class S and lands them in full.
        if let Err(e) = self.mem().submit_unnamed_writes(&sub, &memory.unnamed) {
            self.refused("a submission", &e);
        }
        self.taken.take()
    }

    fn landed(&self, upto: u64, _labels: &[WriteLabel]) {
        if let Err(e) = self.mem().retire(Fence(upto)) {
            self.refused("a retire", &e);
        }
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Width;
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
        bridge.landed(2, &[label]);
        assert_eq!(bridge.errors(), 0);
        // A write through a view picked from a heap: `mem` takes it as unnamed (class S,
        // landed in full), not as a named write.
        let unnamed = MemUse {
            reads: Vec::new(),
            writes: Vec::new(),
            unnamed: vec![Span::new(0x10_2000, 0x10_3000)],
        };
        let _ = bridge.submit(3, &unnamed, &[]);
        bridge.landed(3, &[]);
        assert_eq!(bridge.errors(), 0);
        assert_eq!(bridge.mem().stats().unnamed_bytes, 0x1000);
    }
}
