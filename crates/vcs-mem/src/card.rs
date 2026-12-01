//! The two sides `mem` moves bytes between, behind small traits, and fakes of both in RAM.
//!
//! [`TitleMemory`] is the title's side (in the game: the process's pages, read and written
//! by a copy that fails instead of faulting). [`CardMemory`] is the card's side (in the
//! game: buffers in video memory, copies on a queue, readback after a fence). The fakes
//! let the "always copy" oracle and the trace replay run on the CPU alone, in tests.
//!
//! The fakes hold no title data: their bytes are what tests and the replay put there,
//! patterns made from a seed ([`pattern`]).

use std::collections::HashMap;
use std::sync::Arc;

use crate::iface::{Fence, MemError};
use crate::span::{Addr, Backing, PhysSpan};

/// What one submission does on the card, in physical terms.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct CardSubmission {
    /// Its fence.
    pub fence: Fence,
    /// What it reads, in the order declared.
    pub reads: Vec<PhysSpan>,
    /// What it writes.
    pub writes: Vec<PhysSpan>,
    /// Values it writes at its end, after the writes.
    pub labels: Vec<(PhysSpan, u64)>,
}

/// The bytes copied to the card for one submission, owned by it.
///
/// `mem` snapshots what a submission needs into a staging of its own and keeps it until
/// that submission's fence passes: the card's copy runs on the queue, later than the
/// snapshot, so the next submission can be prepared (and the CPU can write the same
/// ranges again) while this one is in flight. There is no CPU-side buffer per card copy
/// that two submissions share: a new staging is made per submission and never written
/// once handed over (it is behind an [`Arc`]).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Staging {
    /// The submission that owns it.
    pub fence: Fence,
    slices: Vec<(PhysSpan, usize)>,
    bytes: Vec<u8>,
}

impl Staging {
    /// An empty staging for submission `fence`.
    #[must_use]
    pub const fn new(fence: Fence) -> Self {
        Self {
            fence,
            slices: Vec::new(),
            bytes: Vec::new(),
        }
    }

    /// Adds `bytes`, to go to `to` on the card.
    pub fn push(&mut self, to: PhysSpan, bytes: &[u8]) {
        self.slices.push((to, self.bytes.len()));
        self.bytes.extend_from_slice(bytes);
    }

    /// Each slice and its bytes, in the order pushed.
    pub fn slices(&self) -> impl Iterator<Item = (PhysSpan, &[u8])> + '_ {
        self.slices.iter().map(|&(to, at)| {
            let len = to.span.len() as usize;
            (to, &self.bytes[at..at + len])
        })
    }

    /// Bytes held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether it holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// The card's copy of title memory.
///
/// The card keeps one copy per physical range, so two views of one page are one copy
/// there too (the console's GPU sees physical memory through its own mappings).
pub trait CardMemory {
    /// Puts `bytes` at `to` on the card, ordered before the next [`execute`](Self::execute).
    fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError>;
    /// Copies a submission's staging to the card, ordered before the next
    /// [`execute`](Self::execute). The card may read the staging until that submission's
    /// fence passes (in the game: a copy recorded on the queue, from an upload buffer the
    /// staging owns). By default, one [`upload`](Self::upload) per slice.
    fn upload_staged(&mut self, staging: &Arc<Staging>) -> Result<(), MemError> {
        for (to, bytes) in staging.slices() {
            self.upload(to, bytes)?;
        }
        Ok(())
    }
    /// Runs a submission. What it writes and its labels must be readable afterwards with
    /// [`read_back`](Self::read_back) as they were at its end (in the game: a copy to a
    /// readback buffer recorded right after it), because a later upload may change the
    /// card's copy before `mem` lands them.
    fn execute(&mut self, submission: &CardSubmission) -> Result<(), MemError>;
    /// Blocks until the card has passed `fence`.
    fn wait(&mut self, fence: Fence) -> Result<(), MemError>;
    /// Bytes of `from` as submission `fence` left them; `from` is within one of its
    /// writes or labels, and the fence has passed.
    fn read_back(&mut self, fence: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError>;
    /// `mem` has landed what submission `fence` wrote; its readback space may be reused.
    fn release(&mut self, fence: Fence);
    /// The card's current bytes at `from`; every submission that wrote them has passed.
    /// For ranges `mem` left on the card instead of landing them (in the game: a copy to
    /// a readback buffer made when they are needed, not after every submission).
    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError>;
}

/// The title's side.
///
/// Both the address and where it lives are given: the game's implementation copies
/// through `at` (one of the views that shows `phys`); a fake can keep bytes by `phys`
/// and so shows aliasing as the console's memory does.
pub trait TitleMemory {
    /// Reads `out.len()` bytes at `at`.
    fn read(&mut self, at: Addr, phys: PhysSpan, out: &mut [u8]) -> Result<(), MemError>;
    /// Writes `bytes` at `at`.
    fn write(&mut self, at: Addr, phys: PhysSpan, bytes: &[u8]) -> Result<(), MemError>;
}

const PAGE: u64 = 4096;

/// Sparse bytes by physical address; what was never written reads as zero.
#[derive(Clone, Debug, Default)]
pub struct Pages {
    pages: HashMap<(Backing, u64), Box<[u8]>>,
}

impl Pages {
    /// Reads `out.len()` bytes from `from`'s start.
    pub fn read(&self, from: PhysSpan, out: &mut [u8]) {
        let mut at = from.span.start;
        let mut done = 0;
        while done < out.len() {
            let (page, within) = (at / PAGE, (at % PAGE) as usize);
            let n = (PAGE as usize - within).min(out.len() - done);
            match self.pages.get(&(from.backing, page)) {
                Some(p) => out[done..done + n].copy_from_slice(&p[within..within + n]),
                None => out[done..done + n].fill(0),
            }
            done += n;
            at += n as u64;
        }
    }

    /// Writes `bytes` from `to`'s start.
    pub fn write(&mut self, to: PhysSpan, bytes: &[u8]) {
        let mut at = to.span.start;
        let mut done = 0;
        while done < bytes.len() {
            let (page, within) = (at / PAGE, (at % PAGE) as usize);
            let n = (PAGE as usize - within).min(bytes.len() - done);
            let p = self
                .pages
                .entry((to.backing, page))
                .or_insert_with(|| vec![0; PAGE as usize].into_boxed_slice());
            p[within..within + n].copy_from_slice(&bytes[done..done + n]);
            done += n;
            at += n as u64;
        }
    }

    /// Fills `to` with [`pattern`] bytes of `seed`.
    pub fn fill(&mut self, to: PhysSpan, seed: u64) {
        let bytes: Vec<u8> = (to.span.start..to.span.end)
            .map(|o| pattern(seed, to.backing, o))
            .collect();
        self.write(to, &bytes);
    }

    /// Digest of `from`'s bytes.
    #[must_use]
    pub fn digest(&self, from: PhysSpan) -> u64 {
        let mut buf = vec![0; from.span.len() as usize];
        self.read(from, &mut buf);
        digest(DIGEST_START, &buf)
    }
}

/// splitmix64.
const fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The byte a synthetic write of `seed` puts at `offset` of `backing`. Depends only on
/// where the byte lives, so a write through one view reads back the same through another.
#[must_use]
pub const fn pattern(seed: u64, backing: Backing, offset: u64) -> u8 {
    let key = match backing {
        Backing::Pages => u64::MAX,
        Backing::Section(n) => n << 1,
        Backing::Private(n) => (n << 1) | 1,
    };
    let word = mix(seed ^ mix(key ^ mix(offset >> 3)));
    (word >> ((offset & 7) * 8)) as u8
}

/// Where a [`digest`] starts.
pub const DIGEST_START: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a over `bytes`, continuing from `state`. Used to compare what two runs saw
/// without keeping the bytes.
#[must_use]
pub fn digest(mut state: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        state = (state ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    state
}

/// The title's memory in RAM, kept by physical address.
#[derive(Clone, Debug, Default)]
pub struct FakeTitle {
    /// Its bytes.
    pub pages: Pages,
}

impl TitleMemory for FakeTitle {
    fn read(&mut self, _at: Addr, phys: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.pages.read(phys, out);
        Ok(())
    }

    fn write(&mut self, _at: Addr, phys: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        self.pages.write(phys, bytes);
        Ok(())
    }
}

/// A card in RAM. A submission runs at once when executed: it records a digest of what
/// it read, writes [`pattern`] bytes seeded by its fence over its writes, then its labels.
/// Its fence passes only when waited for, so code that lands before waiting is caught.
#[derive(Clone, Debug, Default)]
pub struct FakeCard {
    /// The card's copy.
    pub pages: Pages,
    snapshots: HashMap<Fence, Vec<(PhysSpan, Vec<u8>)>>,
    digests: Vec<(Fence, u64)>,
    executed: Fence,
    passed: Fence,
    /// Bytes uploaded since the start.
    pub uploaded: u64,
}

impl FakeCard {
    /// Per submission, the digest of the bytes it read, in its declared order.
    #[must_use]
    pub fn digests(&self) -> &[(Fence, u64)] {
        &self.digests
    }

    /// The last fence passed.
    #[must_use]
    pub const fn passed(&self) -> Fence {
        self.passed
    }

    /// How many submissions still hold readback space.
    #[must_use]
    pub fn held(&self) -> usize {
        self.snapshots.len()
    }
}

impl CardMemory for FakeCard {
    fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        self.pages.write(to, bytes);
        self.uploaded += bytes.len() as u64;
        Ok(())
    }

    fn execute(&mut self, sub: &CardSubmission) -> Result<(), MemError> {
        if sub.fence <= self.executed {
            return Err(MemError::FenceOrder {
                last: self.executed,
                got: sub.fence,
            });
        }
        let mut d = DIGEST_START;
        for &r in &sub.reads {
            let mut buf = vec![0; r.span.len() as usize];
            self.pages.read(r, &mut buf);
            d = digest(d, &buf);
        }
        self.digests.push((sub.fence, d));
        for &w in &sub.writes {
            self.pages.fill(w, sub.fence.0);
        }
        for &(at, value) in &sub.labels {
            let bytes = value.to_le_bytes();
            self.pages.write(at, &bytes[..at.span.len() as usize]);
        }
        let mut snap = Vec::new();
        for target in sub
            .writes
            .iter()
            .copied()
            .chain(sub.labels.iter().map(|l| l.0))
        {
            let mut buf = vec![0; target.span.len() as usize];
            self.pages.read(target, &mut buf);
            snap.push((target, buf));
        }
        self.snapshots.insert(sub.fence, snap);
        self.executed = sub.fence;
        Ok(())
    }

    fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
        if fence > self.executed {
            return Err(MemError::FenceNotSubmitted(fence));
        }
        self.passed = self.passed.max(fence);
        Ok(())
    }

    fn read_back(&mut self, fence: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        if fence > self.passed {
            return Err(MemError::Card("read back before its fence passed"));
        }
        // The last snapshot entry holding `from` is the one written last (labels after
        // writes).
        let snap = self
            .snapshots
            .get(&fence)
            .ok_or(MemError::Card("no readback for this fence"))?;
        let (target, bytes) = snap
            .iter()
            .rev()
            .find(|(t, _)| t.backing == from.backing && t.span.contains(from.span))
            .ok_or(MemError::Card("not written by this submission"))?;
        let at = (from.span.start - target.span.start) as usize;
        out.copy_from_slice(&bytes[at..at + out.len()]);
        Ok(())
    }

    fn release(&mut self, fence: Fence) {
        self.snapshots.remove(&fence);
    }

    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.pages.read(from, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::Span;

    fn p(a: u64, b: u64) -> PhysSpan {
        PhysSpan::new(Backing::Section(1), Span::new(a, b))
    }

    #[test]
    fn pages_cross_page_edges() {
        let mut pages = Pages::default();
        let bytes: Vec<u8> = (0..=255).collect();
        pages.write(p(4000, 4256), &bytes);
        let mut back = vec![0; 256];
        pages.read(p(4000, 4256), &mut back);
        assert_eq!(back, bytes);
        let mut zero = vec![1; 8];
        pages.read(p(100_000, 100_008), &mut zero);
        assert_eq!(zero, vec![0; 8], "unwritten bytes read as zero");
    }

    #[test]
    fn card_lands_only_after_wait() {
        let mut card = FakeCard::default();
        let sub = CardSubmission {
            fence: Fence(1),
            writes: vec![p(0, 16)],
            ..CardSubmission::default()
        };
        card.execute(&sub).unwrap();
        let mut out = [0; 16];
        assert!(card.read_back(Fence(1), p(0, 16), &mut out).is_err());
        card.wait(Fence(1)).unwrap();
        card.read_back(Fence(1), p(4, 12), &mut out[..8]).unwrap();
        assert_eq!(out[0], pattern(1, Backing::Section(1), 4));
        assert_eq!(
            card.wait(Fence(2)),
            Err(MemError::FenceNotSubmitted(Fence(2)))
        );
    }
}
