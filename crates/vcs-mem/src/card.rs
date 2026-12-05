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
use crate::span::{Addr, Backing, PhysSpan, Span};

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
    /// Where each slice goes, where its bytes start and how many there are (none when the
    /// sides keep versions, [`TitleMemory::carries_bytes`]).
    slices: Vec<(PhysSpan, usize, usize)>,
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

    /// An empty staging for submission `fence` whose bytes go into `bytes` (a buffer kept
    /// from an earlier staging, [`Buffers`]: its pages stay resident, so filling it takes
    /// no page fault and no growth while it is large enough).
    #[must_use]
    pub fn reusing(fence: Fence, mut bytes: Vec<u8>) -> Self {
        bytes.clear();
        Self {
            fence,
            slices: Vec::new(),
            bytes,
        }
    }

    /// Adds `len` bytes to go to `to`, written in place by `fill` (no buffer between);
    /// nothing is added if `fill` fails.
    ///
    /// # Errors
    /// What `fill` returns.
    pub fn push_with<E>(&mut self, to: PhysSpan, len: usize, fill: impl FnOnce(&mut [u8]) -> Result<(), E>) -> Result<(), E> {
        let at = self.bytes.len();
        self.bytes.resize(at + len, 0);
        match fill(&mut self.bytes[at..]) {
            Ok(()) => {
                self.slices.push((to, at, len));
                Ok(())
            }
            Err(e) => {
                self.bytes.truncate(at);
                Err(e)
            }
        }
    }

    /// Its byte buffer, to be kept for a later staging.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Adds `bytes`, to go to `to` on the card.
    pub fn push(&mut self, to: PhysSpan, bytes: &[u8]) {
        self.slices.push((to, self.bytes.len(), bytes.len()));
        self.bytes.extend_from_slice(bytes);
    }

    /// Each slice and its bytes, in the order pushed.
    pub fn slices(&self) -> impl Iterator<Item = (PhysSpan, &[u8])> + '_ {
        self.slices
            .iter()
            .map(|&(to, at, len)| (to, &self.bytes[at..at + len]))
    }

    /// Bytes held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether it holds no slice.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }
}

/// Byte buffers kept between stagings and landings, so their pages stay resident: a
/// buffer allocated for each staging and each landing, and freed after, was a fresh
/// allocation of the system's every time (a page fault for each 4 KiB written, about a
/// million and a half every 5 s while a world loaded, and a reallocation for each growth).
/// At most [`Buffers::KEPT_BYTES`] in all and [`Buffers::KEPT`] buffers are kept; a buffer
/// given back past that is freed.
#[derive(Default, Debug)]
pub struct Buffers {
    spare: Vec<Vec<u8>>,
    kept: u64,
    /// Buffers taken from those kept, and those allocated anew.
    pub reused: u64,
    pub fresh: u64,
}

/// Buffers taken from those kept and allocated anew, by every [`Buffers`] of the process
/// (for the run's line).
static REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRESH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Buffers taken from those kept and allocated anew since the start, process-wide.
#[must_use]
pub fn buffer_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (REUSED.load(Relaxed), FRESH.load(Relaxed))
}

impl Buffers {
    /// Bytes kept at most.
    pub const KEPT_BYTES: u64 = 1 << 30;
    /// Buffers kept at most.
    pub const KEPT: usize = 16;

    /// A buffer of `len` zero bytes: the smallest kept one that holds them, else the
    /// largest kept one (grown), else a new one.
    pub fn take(&mut self, len: usize) -> Vec<u8> {
        let pick = self
            .spare
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= len)
            .min_by_key(|(_, b)| b.capacity())
            .or_else(|| self.spare.iter().enumerate().max_by_key(|(_, b)| b.capacity()))
            .map(|(i, _)| i);
        let mut b = if let Some(i) = pick {
            let b = self.spare.swap_remove(i);
            self.kept -= b.capacity() as u64;
            self.reused += 1;
            REUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            b
        } else {
            self.fresh += 1;
            FRESH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        };
        b.clear();
        b.resize(len, 0);
        b
    }

    /// `b` is no longer used: kept if there is room, else freed.
    pub fn give(&mut self, b: Vec<u8>) {
        let cap = b.capacity() as u64;
        if cap == 0 || self.spare.len() >= Self::KEPT || self.kept + cap > Self::KEPT_BYTES {
            return;
        }
        self.kept += cap;
        self.spare.push(b);
    }

    /// Frees every buffer kept (memory is short).
    pub fn trim(&mut self) {
        self.spare.clear();
        self.kept = 0;
    }

    /// Bytes kept now.
    #[must_use]
    pub const fn kept(&self) -> u64 {
        self.kept
    }
}

/// What [`CardMemory::changed_parts`] calls for each part of a span: its offset, its bytes
/// before the submission (`None`: all of the part changed) and its bytes after.
pub type PartVisitor<'a> = dyn FnMut(u64, Option<&[u8]>, &[u8]) + 'a;

/// The card's copy of title memory.
///
/// The card keeps one copy per physical range, so two views of one page are one copy
/// there too (the console's GPU sees physical memory through its own mappings).
pub trait CardMemory {
    /// The title addresses the next submission reaches its physical ranges at, each
    /// address range with the physical range it shows, as `mem` resolved them (called
    /// before that submission's uploads and its [`execute`](Self::execute)). A card that
    /// mirrors the title's GPU addresses (in the game: one reserved buffer over the
    /// title's graphics window, its 64 KiB tiles mapped onto the card's copy of each
    /// physical page) maps them from here; one that keeps physical ranges only, as the
    /// fakes do, has nothing to do.
    fn shown(&mut self, views: &[(Span, PhysSpan)]) {
        let _ = views;
    }
    /// The title address ranges whose mapping on the card changed, or that could not be
    /// shown, since the last call (a card that mirrors the title's addresses: one tile
    /// showing other memory now, or none); `None`: too many to name, take them all as
    /// changed. A `mem` that remembers what it showed ([`crate::Config::span_memo`]) shows
    /// them again. By default none.
    fn take_displaced(&mut self) -> Option<Vec<Span>> {
        Some(Vec::new())
    }
    /// These physical bytes are gone (a section closed, private memory freed, physical
    /// pages given back): the card may drop its copy of them. A span reaching
    /// `u64::MAX` names the whole backing.
    fn forget(&mut self, phys: PhysSpan) {
        let _ = phys;
    }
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
    /// The parts of `from` (within one of submission `fence`'s writes, the fence passed)
    /// whose bytes the submission changed, in order. A declared write names what the card
    /// **may** write (a whole buffer bound for writing); the console's card writes only
    /// the bytes it touches, so the title's stores to the others, made while the
    /// submission was in flight, must survive the landing. In the game: the readback
    /// compared with a copy of the target taken right before the submission. Bytes the
    /// card rewrote with the value they had are not told apart (a CPU store there raced
    /// the card; the console does not define which one wins).
    fn changed(&mut self, fence: Fence, from: PhysSpan) -> Result<Vec<Span>, MemError>;
    /// Whether [`changed`](Self::changed) names every byte submission `fence` changed in
    /// `from` (within one of its writes, the fence passed): the default. A card that could
    /// not bring a write back (too large, no memory for it) names nothing of it though the
    /// submission may have changed any byte, and says no here: `mem` then holds none of
    /// `from` for fresh on the card (`ClassMem::card_changed`).
    fn changes_known(&mut self, fence: Fence, from: PhysSpan) -> bool {
        let _ = (fence, from);
        true
    }
    /// Whether [`read_back`](Self::read_back) of a write gives every byte as the
    /// submission left it (the default), or only those [`changed`](Self::changed) names
    /// (the card found the changes itself and brought back only those): then `mem` reads
    /// nothing else of the buffer it is given.
    fn read_back_is_whole(&self) -> bool {
        true
    }
    /// [`read_back_is_whole`](Self::read_back_is_whole) for submission `fence`'s writes,
    /// for a card that finds the changes itself for some submissions only (the large
    /// ones). By default, the same for all.
    fn read_back_whole_for(&self, fence: Fence) -> bool {
        let _ = fence;
        self.read_back_is_whole()
    }
    /// For a card whose read-back is not whole: the parts of `from` (within one of
    /// submission `fence`'s writes, the fence passed) where its bytes as the submission
    /// left them are known to equal `title` (the title's bytes of `from` now), sorted. A
    /// part left out may or may not differ. `None`: the card cannot tell (`mem` then
    /// compares with what [`read_back`](Self::read_back) gives, if it is whole).
    fn same_as(&mut self, fence: Fence, from: PhysSpan, title: &[u8]) -> Option<Vec<Span>> {
        let _ = (fence, from, title);
        None
    }
    /// `mem` has landed what submission `fence` wrote; its readback space may be reused.
    fn release(&mut self, fence: Fence);
    /// The card's current bytes at `from`; every submission that wrote them has passed.
    /// For ranges `mem` left on the card instead of landing them (in the game: a copy to
    /// a readback buffer made when they are needed, not after every submission).
    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError>;
    /// For a landing by 64 KiB piece (the default; `crate::Config::land_by_runs`): calls `each(at,
    /// before, after)` for parts of `from` (within one of submission `fence`'s writes, not
    /// a label, the fence passed), in order, where `at` is the part's first physical
    /// offset and `before`/`after` its bytes before and after the submission (`before`
    /// `None`: all of the part changed). The bytes the submission changed in `from` are
    /// exactly those where a part's two copies differ (all of a part without `before`),
    /// which is what [`changed`](Self::changed) names; bytes in no part did not change.
    /// `None`: this card cannot (the caller lands by runs instead). By default, `None`.
    fn changed_parts(
        &mut self,
        fence: Fence,
        from: PhysSpan,
        each: &mut PartVisitor<'_>,
    ) -> Option<Result<(), MemError>> {
        let _ = (fence, from, each);
        None
    }
}

/// A card behind a box (the core picks the device's card or one in RAM at run time).
impl<C: CardMemory + ?Sized> CardMemory for Box<C> {
    fn shown(&mut self, views: &[(Span, PhysSpan)]) {
        (**self).shown(views);
    }
    fn take_displaced(&mut self) -> Option<Vec<Span>> {
        (**self).take_displaced()
    }
    fn forget(&mut self, phys: PhysSpan) {
        (**self).forget(phys);
    }
    fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        (**self).upload(to, bytes)
    }
    fn upload_staged(&mut self, staging: &Arc<Staging>) -> Result<(), MemError> {
        (**self).upload_staged(staging)
    }
    fn execute(&mut self, submission: &CardSubmission) -> Result<(), MemError> {
        (**self).execute(submission)
    }
    fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
        (**self).wait(fence)
    }
    fn read_back(&mut self, fence: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        (**self).read_back(fence, from, out)
    }
    fn changed(&mut self, fence: Fence, from: PhysSpan) -> Result<Vec<Span>, MemError> {
        (**self).changed(fence, from)
    }
    fn changes_known(&mut self, fence: Fence, from: PhysSpan) -> bool {
        (**self).changes_known(fence, from)
    }
    fn read_back_is_whole(&self) -> bool {
        (**self).read_back_is_whole()
    }
    fn read_back_whole_for(&self, fence: Fence) -> bool {
        (**self).read_back_whole_for(fence)
    }
    fn same_as(&mut self, fence: Fence, from: PhysSpan, title: &[u8]) -> Option<Vec<Span>> {
        (**self).same_as(fence, from, title)
    }
    fn release(&mut self, fence: Fence) {
        (**self).release(fence);
    }
    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        (**self).read_now(from, out)
    }
    fn changed_parts(
        &mut self,
        fence: Fence,
        from: PhysSpan,
        each: &mut PartVisitor<'_>,
    ) -> Option<Result<(), MemError>> {
        (**self).changed_parts(fence, from, each)
    }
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
    /// Writes each run (`at`, its physical span, its bytes), sorted by `at`: one landing's
    /// changed runs. Every run is tried; the first error is returned. By default one
    /// [`write`](Self::write) each; the process's own pages open each page once
    /// (`crate::win::ProcessTitle`).
    fn write_runs(&mut self, runs: &[(Addr, PhysSpan, &[u8])]) -> Result<(), MemError> {
        let mut first = Ok(());
        for &(at, phys, bytes) in runs {
            if let Err(e) = self.write(at, phys, bytes)
                && first.is_ok()
            {
                first = Err(e);
            }
        }
        first
    }
    /// Writes, of `after` (the bytes of `phys` as a submission left them, shown at `at`),
    /// those that differ from `before` (all of them when `None`): only the changed bytes,
    /// so the title's stores to the others stay; the bytes written. By default their runs
    /// go to [`write_runs`](Self::write_runs); the process's own pages store them into a
    /// window of the section where there is one (`crate::win::ProcessTitle`).
    fn write_changed(&mut self, at: Addr, phys: PhysSpan, before: Option<&[u8]>, after: &[u8]) -> Result<u64, MemError> {
        write_changed_by_runs(self, at, phys, before, after)
    }
    /// Whether the two sides move bytes. Sides that keep versions instead
    /// ([`crate::versions`], for replaying a recorded run whose copies add up to terabytes)
    /// say no: `mem` then hands them empty buffers, and they move what they keep between
    /// themselves, by physical span.
    fn carries_bytes(&self) -> bool {
        true
    }
    /// Replaces the little-endian value of `bytes` (4 or 8) bytes at `at` with `f` of it,
    /// and returns the new value: a label whose value depends on the one there. Sides
    /// that can, do it as one atomic read-modify-write against the title's own atomics;
    /// by default it is a read then a write.
    fn update(
        &mut self,
        at: Addr,
        phys: PhysSpan,
        bytes: u8,
        f: &mut dyn FnMut(u64) -> u64,
    ) -> Result<u64, MemError> {
        let n = usize::from(bytes);
        if !self.carries_bytes() || !matches!(n, 4 | 8) {
            return Err(MemError::BadLabel(at));
        }
        let mut buf = [0u8; 8];
        self.read(at, phys, &mut buf[..n])?;
        let new = f(u64::from_le_bytes(buf)) & width_mask(bytes);
        self.write(at, phys, &new.to_le_bytes()[..n])?;
        Ok(new)
    }
}

/// [`TitleMemory::write_changed`] by runs: the changed bytes' runs, then
/// [`TitleMemory::write_runs`].
pub fn write_changed_by_runs<T: TitleMemory + ?Sized>(
    title: &mut T,
    at: Addr,
    phys: PhysSpan,
    before: Option<&[u8]>,
    after: &[u8],
) -> Result<u64, MemError> {
    let mut runs: Vec<(Addr, PhysSpan, &[u8])> = Vec::new();
    let mut bytes = 0u64;
    crate::merge::for_each_landed(before, after, |a, b| {
        let (a64, b64) = (a as u64, b as u64);
        runs.push((at + a64, PhysSpan::new(phys.backing, Span::new(phys.span.start + a64, phys.span.start + b64)), &after[a..b]));
        bytes += b64 - a64;
    });
    title.write_runs(&runs)?;
    Ok(bytes)
}

/// The bits of a value `bytes` wide (4 or 8).
#[must_use]
pub const fn width_mask(bytes: u8) -> u64 {
    if bytes >= 8 {
        u64::MAX
    } else {
        (1u64 << (bytes as u32 * 8)) - 1
    }
}

/// The length of a buffer for `len` bytes: none when the sides keep versions.
pub(crate) fn buffer_len<T: TitleMemory>(title: &T, len: u64) -> usize {
    if title.carries_bytes() {
        len as usize
    } else {
        0
    }
}

/// `len` bytes of `buf` from `from`, or nothing when the sides keep versions (`buf` empty).
pub(crate) fn part_of(buf: &[u8], from: usize, len: u64) -> &[u8] {
    if buf.is_empty() {
        &[]
    } else {
        &buf[from..from + len as usize]
    }
}

/// What a fake side holds over a range, as runs of equal values (a byte, or a version):
/// what the replay compares, without keeping the bytes. Equal contents give equal runs,
/// however they were split.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Runs {
    runs: Vec<(u64, u64)>,
}

impl Runs {
    /// No run.
    #[must_use]
    pub const fn new() -> Self {
        Self { runs: Vec::new() }
    }

    /// Appends `len` units of `value`, joined to the last run if it has the same value.
    pub fn push(&mut self, len: u64, value: u64) {
        if len == 0 {
            return;
        }
        match self.runs.last_mut() {
            Some((n, v)) if *v == value => *n += len,
            _ => self.runs.push((len, value)),
        }
    }

    /// The runs, in order: (length, value).
    #[must_use]
    pub fn runs(&self) -> &[(u64, u64)] {
        &self.runs
    }

    /// A digest of the runs.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut d = DIGEST_START;
        for &(n, v) in &self.runs {
            d = digest(d, &n.to_le_bytes());
            d = digest(d, &v.to_le_bytes());
        }
        d
    }
}

/// A fake side the replay can look into.
pub trait Contents {
    /// Appends what the side holds over `phys` to `out`; what was never written is 0.
    fn runs(&self, phys: PhysSpan, out: &mut Runs);
}

/// A fake title side the replay can write ([`crate::replay::Harness`]).
pub trait FakeTitleSide: TitleMemory + Contents {
    /// Writes [`pattern`] bytes of `seed` over `phys` (or its version).
    fn fill(&mut self, phys: PhysSpan, seed: u64);
}

/// A fake card side the replay can look into.
pub trait FakeCardSide: CardMemory + Contents {
    /// Per submission, the digest of what it read on the card, in its declared order.
    fn digests(&self) -> &[(Fence, u64)];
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

impl Pages {
    /// The bytes of `phys` as runs.
    fn runs(&self, phys: PhysSpan, out: &mut Runs) {
        let mut buf = vec![0; phys.span.len() as usize];
        self.read(phys, &mut buf);
        for b in buf {
            out.push(1, u64::from(b));
        }
    }
}

impl Contents for FakeTitle {
    fn runs(&self, phys: PhysSpan, out: &mut Runs) {
        self.pages.runs(phys, out);
    }
}

impl FakeTitleSide for FakeTitle {
    fn fill(&mut self, phys: PhysSpan, seed: u64) {
        self.pages.fill(phys, seed);
    }
}

impl Contents for FakeCard {
    fn runs(&self, phys: PhysSpan, out: &mut Runs) {
        self.pages.runs(phys, out);
    }
}

impl FakeCardSide for FakeCard {
    fn digests(&self) -> &[(Fence, u64)] {
        &self.digests
    }
}

impl FakeCard {
    /// Whether submission `fence`'s read-back holds only the bytes it changed
    /// (`changed_only`, or `changed_only_from` and one of its writes that large).
    fn in_part(&self, fence: Fence) -> bool {
        self.changed_only
            || self.changed_only_from > 0
                && self.snapshots.get(&fence).is_some_and(|s| s.iter().any(|(t, _, _)| t.span.len() >= self.changed_only_from))
    }
}

/// One target of a submission, the parts of it written, and its bytes afterwards.
type Snapshot = (PhysSpan, Vec<Span>, Vec<u8>);

/// A card in RAM. A submission runs at once when executed: it records a digest of what
/// it read, writes [`pattern`] bytes seeded by its fence over its writes, then its labels.
/// Its fence passes only when waited for, so code that lands before waiting is caught.
#[derive(Clone, Debug, Default)]
pub struct FakeCard {
    /// The card's copy.
    pub pages: Pages,
    /// When not 0, a submission touches only every other run of this many bytes of each
    /// write (those whose number, counted by physical offset, is even), as a shader
    /// writing part of a buffer bound whole does.
    pub touch_stride: u64,
    /// `read_back` gives only the bytes `changed` names (zeros elsewhere), as a card that
    /// finds the changes itself does ([`CardMemory::read_back_is_whole`]).
    pub changed_only: bool,
    /// When not 0: as `changed_only`, for the submissions with a write of at least this
    /// many bytes only (a card that finds the changes itself for large writes:
    /// [`CardMemory::read_back_whole_for`]).
    pub changed_only_from: u64,
    /// Per submission: each target, the parts of it the submission wrote, and its bytes
    /// after the submission.
    snapshots: HashMap<Fence, Vec<Snapshot>>,
    digests: Vec<(Fence, u64)>,
    executed: Fence,
    passed: Fence,
    /// Bytes uploaded since the start.
    pub uploaded: u64,
    /// For tests: what [`CardMemory::take_displaced`] gives next (`displaced_lost`: `None`).
    pub displaced: Vec<Span>,
    pub displaced_lost: bool,
    /// Views [`CardMemory::shown`] was given since the start.
    pub views_shown: u64,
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
    fn shown(&mut self, views: &[(Span, PhysSpan)]) {
        self.views_shown += views.len() as u64;
    }

    fn take_displaced(&mut self) -> Option<Vec<Span>> {
        let spans = std::mem::take(&mut self.displaced);
        (!std::mem::take(&mut self.displaced_lost)).then_some(spans)
    }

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
        let targets: Vec<PhysSpan> = sub
            .writes
            .iter()
            .copied()
            .chain(sub.labels.iter().map(|l| l.0))
            .collect();
        // What each write touches (the fake knows it exactly; the game compares the
        // readback with the target as it was before).
        let mut touched: Vec<Vec<Span>> = Vec::new();
        for &w in &sub.writes {
            let mut parts = Vec::new();
            if self.touch_stride == 0 {
                parts.push(w.span);
            } else {
                let n = self.touch_stride;
                let mut at = w.span.start;
                while at < w.span.end {
                    let end = ((at / n + 1) * n).min(w.span.end);
                    if (at / n).is_multiple_of(2) {
                        parts.push(Span::new(at, end));
                    }
                    at = end;
                }
            }
            for &p in &parts {
                self.pages.fill(PhysSpan::new(w.backing, p), sub.fence.0);
            }
            touched.push(parts);
        }
        // A label writes all its bytes.
        touched.extend(sub.labels.iter().map(|l| vec![l.0.span]));
        for &(at, value) in &sub.labels {
            let bytes = value.to_le_bytes();
            self.pages.write(at, &bytes[..at.span.len() as usize]);
        }
        let mut snap = Vec::new();
        for (target, parts) in targets.into_iter().zip(touched) {
            let mut buf = vec![0; target.span.len() as usize];
            self.pages.read(target, &mut buf);
            snap.push((target, parts, buf));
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
        let (target, parts, bytes) = snap
            .iter()
            .rev()
            .find(|(t, _, _)| t.backing == from.backing && t.span.contains(from.span))
            .ok_or(MemError::Card("not written by this submission"))?;
        let at = (from.span.start - target.span.start) as usize;
        out.copy_from_slice(&bytes[at..at + out.len()]);
        if self.in_part(fence) {
            let mut kept = vec![0; out.len()];
            for p in parts.iter().filter_map(|p| p.intersect(from.span)) {
                let r = (p.start - from.span.start) as usize..(p.end - from.span.start) as usize;
                kept[r.clone()].copy_from_slice(&out[r]);
            }
            out.copy_from_slice(&kept);
        }
        Ok(())
    }

    fn read_back_is_whole(&self) -> bool {
        !self.changed_only
    }

    fn read_back_whole_for(&self, fence: Fence) -> bool {
        !self.in_part(fence)
    }

    fn same_as(&mut self, fence: Fence, from: PhysSpan, title: &[u8]) -> Option<Vec<Span>> {
        if !self.in_part(fence) || fence > self.passed {
            return None;
        }
        let (target, _, bytes) = self
            .snapshots
            .get(&fence)?
            .iter()
            .rev()
            .find(|(t, _, _)| t.backing == from.backing && t.span.contains(from.span))?;
        let at = (from.span.start - target.span.start) as usize;
        let card = &bytes[at..at + title.len()];
        let mut out: Vec<Span> = Vec::new();
        for (i, _) in card.iter().zip(title).enumerate().filter(|(_, (c, t))| c == t) {
            let x = from.span.start + i as u64;
            match out.last_mut() {
                Some(s) if s.end == x => s.end = x + 1,
                _ => out.push(Span::new(x, x + 1)),
            }
        }
        Some(out)
    }

    fn changed(&mut self, fence: Fence, from: PhysSpan) -> Result<Vec<Span>, MemError> {
        if fence > self.passed {
            return Err(MemError::Card("read back before its fence passed"));
        }
        let snap = self
            .snapshots
            .get(&fence)
            .ok_or(MemError::Card("no readback for this fence"))?;
        let (_, parts, _) = snap
            .iter()
            .rev()
            .find(|(t, _, _)| t.backing == from.backing && t.span.contains(from.span))
            .ok_or(MemError::Card("not written by this submission"))?;
        Ok(parts
            .iter()
            .filter_map(|p| p.intersect(from.span))
            .collect())
    }

    fn release(&mut self, fence: Fence) {
        self.snapshots.remove(&fence);
    }

    fn changed_parts(
        &mut self,
        fence: Fence,
        from: PhysSpan,
        each: &mut PartVisitor<'_>,
    ) -> Option<Result<(), MemError>> {
        if fence > self.passed {
            return Some(Err(MemError::Card("read back before its fence passed")));
        }
        let Some(snap) = self.snapshots.get(&fence) else {
            return Some(Err(MemError::Card("no readback for this fence")));
        };
        let Some((target, parts, bytes)) =
            snap.iter().rev().find(|(t, _, _)| t.backing == from.backing && t.span.contains(from.span))
        else {
            return Some(Err(MemError::Card("not written by this submission")));
        };
        // What the fake touched is what it changed (`changed`): no copy before.
        for p in parts.iter().filter_map(|p| p.intersect(from.span)) {
            let at = (p.start - target.span.start) as usize;
            each(p.start, None, &bytes[at..at + p.len() as usize]);
        }
        Some(Ok(()))
    }

    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.pages.read(from, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn runs_join_equal_values_however_split() {
        let mut a = Runs::new();
        a.push(3, 7);
        a.push(2, 7);
        a.push(0, 9);
        a.push(1, 8);
        let mut b = Runs::new();
        b.push(5, 7);
        b.push(1, 8);
        assert_eq!(a, b);
        assert_eq!(a.digest(), b.digest());
        assert_eq!(a.runs(), &[(5, 7), (1, 8)]);
        let mut st = Staging::new(Fence(1));
        st.push(p(0, 16), &[]);
        assert!(
            !st.is_empty(),
            "a slice with no bytes (versions) is still a slice"
        );
        assert_eq!(st.slices().next().map(|(_, b)| b.len()), Some(0));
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

#[cfg(test)]
mod buffer_tests {
    use super::*;

    /// A buffer given back is taken again (zeroed, at the length asked), the smallest that
    /// holds the bytes first; past the bound, buffers are freed.
    #[test]
    fn buffers_are_kept_and_taken_again() {
        let mut b = Buffers::default();
        let mut x = b.take(1 << 20);
        x[5] = 9;
        let y = b.take(4 << 20);
        assert_eq!(b.fresh, 2);
        let (xp, yp) = (x.as_ptr(), y.as_ptr());
        b.give(x);
        b.give(y);
        let again = b.take(1000);
        assert_eq!(again.as_ptr(), xp, "the smallest that holds it");
        assert_eq!(again.len(), 1000);
        assert!(again.iter().all(|&v| v == 0), "zeroed");
        let big = b.take(8 << 20);
        assert!(big.as_ptr() == yp || big.capacity() >= 8 << 20);
        assert_eq!(b.reused, 2);
        assert_eq!(b.kept(), 0);
        b.give(vec![0u8; (Buffers::KEPT_BYTES + 1) as usize]);
        assert_eq!(b.kept(), 0, "larger than the bound: freed");
        b.give(again);
        b.trim();
        assert_eq!(b.kept(), 0);
    }

    /// A staging filled in place from a kept buffer holds what was pushed; a failed fill
    /// adds nothing; its buffer comes back.
    #[test]
    fn a_staging_reuses_a_buffer_and_fills_in_place() {
        use crate::span::{Backing, Span};
        let to = |a: u64, n: u64| PhysSpan::new(Backing::Pages, Span::new(a, a + n));
        let mut st = Staging::reusing(Fence(3), vec![7u8; 64]);
        assert!(st.is_empty());
        st.push_with(to(0, 4), 4, |out: &mut [u8]| -> Result<(), ()> {
            out.copy_from_slice(&[1, 2, 3, 4]);
            Ok(())
        })
        .unwrap();
        assert!(st.push_with(to(8, 4), 4, |_: &mut [u8]| Err(())).is_err());
        st.push(to(16, 2), &[5, 6]);
        let got: Vec<(PhysSpan, Vec<u8>)> = st.slices().map(|(p, b)| (p, b.to_vec())).collect();
        assert_eq!(got, vec![(to(0, 4), vec![1, 2, 3, 4]), (to(16, 2), vec![5, 6])]);
        assert!(st.into_bytes().capacity() >= 64);
    }
}
