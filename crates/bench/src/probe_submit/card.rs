//! `mem`'s card side for the probe.
//!
//! `vcstore run` gives `mem` a card side kept in RAM (`vcs_mem::FakeCard`) until the
//! Direct3D 12 one exists. That fake checks more than a card would: it fills every
//! declared write with a pattern byte by byte, snapshots every target and hashes every
//! byte read, per submission. With the probe's frames that is seconds per frame
//! (`--card ram` measures it), so it says nothing about the submission path.
//!
//! [`LeanCard`] is what the Direct3D 12 card side will at least have to do, and no more:
//!
//! - every copy `mem` makes to the card becomes a staging the back end copies on the
//!   segment's queue (always copy's direct uploads included, which the RAM card keeps
//!   to itself: with it, always copy never reaches the device);
//! - labels are read back with the value the submission gave them (the card writes them
//!   at its end);
//! - nothing else is read back: a card write lands nothing. The real side must read back
//!   and compare what the card wrote (G→C), which this probe does not cost: its numbers
//!   are a lower bound for landing.

use std::collections::HashMap;
use std::sync::Arc;

use vcs_mem::{CardMemory, CardSubmission, Fence, MemError, PhysSpan, Span, Staging};

/// A card side that keeps nothing.
#[derive(Default)]
pub struct NullCard;

impl CardMemory for NullCard {
    fn upload(&mut self, _: PhysSpan, _: &[u8]) -> Result<(), MemError> {
        Ok(())
    }
    fn execute(&mut self, _: &CardSubmission) -> Result<(), MemError> {
        Ok(())
    }
    fn wait(&mut self, _: Fence) -> Result<(), MemError> {
        Ok(())
    }
    fn read_back(&mut self, _: Fence, _: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        out.fill(0);
        Ok(())
    }
    fn changed(&mut self, _: Fence, _: PhysSpan) -> Result<Vec<Span>, MemError> {
        Ok(Vec::new())
    }
    fn release(&mut self, _: Fence) {}
    fn read_now(&mut self, _: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        out.fill(0);
        Ok(())
    }
}

/// The lean card side (module documentation), over the back end's tap `C`.
pub struct LeanCard<C> {
    inner: C,
    pending: Staging,
    labels: HashMap<Fence, Vec<(PhysSpan, u64)>>,
}

impl<C: CardMemory> LeanCard<C> {
    pub fn new(inner: C) -> Self {
        Self {
            inner,
            pending: Staging::new(Fence(0)),
            labels: HashMap::new(),
        }
    }
}

impl<C: CardMemory> CardMemory for LeanCard<C> {
    fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        self.pending.push(to, bytes);
        Ok(())
    }

    fn upload_staged(&mut self, staging: &Arc<Staging>) -> Result<(), MemError> {
        self.inner.upload_staged(staging)
    }

    fn execute(&mut self, sub: &CardSubmission) -> Result<(), MemError> {
        if !self.pending.is_empty() {
            let mut st = std::mem::replace(&mut self.pending, Staging::new(Fence(0)));
            st.fence = sub.fence;
            self.inner.upload_staged(&Arc::new(st))?;
        }
        if !sub.labels.is_empty() {
            self.labels.insert(sub.fence, sub.labels.clone());
        }
        self.inner.execute(sub)
    }

    fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
        self.inner.wait(fence)
    }

    fn read_back(&mut self, fence: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        out.fill(0);
        if let Some(l) = self.labels.get(&fence) {
            for &(at, value) in l {
                if at.backing == from.backing && at.span.overlaps(from.span) {
                    let bytes = value.to_le_bytes();
                    for (i, o) in out.iter_mut().enumerate() {
                        let a = from.span.start + i as u64;
                        if at.span.start <= a && a < at.span.end {
                            *o = bytes[(a - at.span.start) as usize];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn changes_known(&mut self, _: Fence, _: PhysSpan) -> bool {
        // Writes are not brought back here: only the labels are named.
        false
    }

    fn changed(&mut self, fence: Fence, from: PhysSpan) -> Result<Vec<Span>, MemError> {
        Ok(self
            .labels
            .get(&fence)
            .into_iter()
            .flatten()
            .filter(|(at, _)| at.backing == from.backing)
            .filter_map(|(at, _)| at.span.intersect(from.span))
            .collect())
    }

    fn release(&mut self, fence: Fence) {
        self.labels.remove(&fence);
        self.inner.release(fence);
    }

    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.inner.read_now(from, out)
    }
}

#[cfg(test)]
mod tests {
    use vcs_gpu_back::Tap;
    use vcs_mem::{AlwaysCopy, Attrs, FakeTitle, GpuAccess, Label, Mem, Protection, Submission};

    use super::*;

    /// Always copy's uploads reach the back end as stagings, and labels land.
    #[test]
    fn always_copy_stages_through_the_lean_card_and_labels_land() {
        let (tap, taken) = Tap::new(NullCard, false);
        let mut m = AlwaysCopy::new(FakeTitle::default(), LeanCard::new(tap));
        let span = Span::new(0x10_0000, 0x11_0000);
        m.reserve(span).unwrap();
        m.section_created(1, span.len()).unwrap();
        m.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
        m.set_attrs(span, Attrs { gpu: GpuAccess::ReadWrite, ..Attrs::default() }).unwrap();
        let sub = Submission {
            fence: Fence(1),
            reads: vec![Span::new(0x10_0000, 0x10_1000)],
            writes: Vec::new(),
            labels: vec![Label { at: 0x10_8000, bytes: 4, value: 9 }],
        };
        m.submit(&sub).unwrap();
        let st = taken.take();
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].fence, Fence(1));
        assert_eq!(st[0].len(), 0x1000);
        m.retire_one(Fence(1)).unwrap();
    }
}
