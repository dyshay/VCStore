//! Short holds of `mem`'s lock (`VCSTORE_MEM_SHORT_HOLDS`, read in [`crate::shared`]):
//! the two long holders, a landing and a submission, split so the copies of bytes happen
//! with the lock released and only the decisions and the bookkeeping hold it.
//!
//! # A landing (the lander thread, [`crate::Mem::land_begin`] / [`crate::Mem::land_end`])
//!
//! 1. **Begin, locked.** What `retire_one` did before its landing: wait for the fence
//!    (passed already when the lander asks), note it passed on its own queue, drop its
//!    staging. Then a snapshot of what to read: for every pending submission
//!    `land_passed` would land now, in its order, each of its writes' spans the
//!    submission still holds in flight, with the card's [`LandSource`] for it.
//! 2. **Fetch, unlocked** ([`LandOut::fetch`]): for each span, the runs the card changed
//!    ([`LandSource::changed`]) and one read-back over them ([`LandSource::read_back`]),
//!    except for spans the begin expects left on the card whole (class G, lazy S), and
//!    past [`FETCH_MOST`] bytes a landing.
//! 3. **End, locked.** `land_passed` runs as it always did, deciding everything again on
//!    the state now; only its questions to the card are answered from the fetch when it
//!    holds the span asked about (else the card is asked, under the lock, as before).
//!
//! Invariants, and why they hold:
//!
//! - **Card bytes are fixed per fence.** What a passed submission left (its read-back and
//!   what it changed) never changes until `release(fence)`, which only `land_passed`
//!   calls, under the lock, once that submission is landed. A fetch kept for a
//!   submission still pending at the end is therefore exactly what the card would answer
//!   then. A fetch for one landed meanwhile (by another holder: a settle, an unlock, a
//!   remap's `land_unshown`) is never used: that submission is no longer pending. The
//!   fence is the validity key; fences are never reused.
//! - **Nothing of the title side is decided outside the lock.** Which spans are still the
//!   submission's (`in_flight`: a later submission writing them, a kernel write or a
//!   free dropping them), which views show them (unmapped, remapped), what is left on the
//!   card, the classes, the guards, what is fresh: all read at the end, under the lock.
//!   A span changed between begin and end is re-evaluated; it is never landed from the
//!   snapshot's view of it. A span the end asks about that the fetch does not hold (cut
//!   differently since) goes to the card under the lock.
//! - **Order.** Landings happen in `land_passed` alone, in fence order as before; labels
//!   after their submission's writes, and a label taken over by a later submission still
//!   in flight before that submission's bytes.
//! - **Title stores during flight survive**: only the runs the card changed are written,
//!   as before; the compare that finds them is the card's own (before against after),
//!   which does not read title memory.
//! - **What stays locked**: the writes into title memory (they go through the views,
//!   which must not change under them) and the compare of title memory with the card
//!   that marks bytes fresh (a CPU write it races is learnt through a fault or
//!   write-watch, and must be applied after it, not before).
//!
//! # A submission (the submitting thread, [`crate::Mem::submit_begin`] / [`crate::Mem::submit_end`])
//!
//! 1. **Begin, locked.** Every check and decision of a submission: its fence after the
//!    last one, its spans resolved, locks, the blocks' writes learnt, and which pieces to
//!    copy (neither fresh, nor under a card write in flight, nor left on the card); those
//!    are marked fresh now, as the copy did before (fresh for its queue,
//!    [`crate::Mem::submit_on`]: the queue is kept to the end, where its staging is
//!    recorded under it). Nothing is published: no fence, no
//!    write in flight, no pending landing. One submission is begun at a time.
//! 2. **Copy, unlocked** ([`CopyOut::run`]): the pieces' title bytes into the
//!    submission's own staging, through the title side's [`TitleRead`].
//! 3. **End, locked.** If the address space changed at all since the begin (any mapping,
//!    unmapping, free, allocation, pages freed or section gone: a generation counter), or
//!    a read failed, the begun submission is undone (the pieces marked fresh are made
//!    stale again, the staging dropped) and the whole submission is made again under the
//!    lock, as before; its blocks are not counted as used twice. Even spans that resolve
//!    to the same pieces again are made again: the address may have shown other pages
//!    while it was read, and the card must be shown the views again. If only a lock was
//!    taken (a second counter), the submission is refused as one over a locked range is.
//!    Else the fence is checked to be after the last one submitted, the staging is handed
//!    to the card, then the submission executes and is published (writes in flight,
//!    pending landing, its fence the last submitted). Every failure there makes the
//!    decision's fresh pieces stale again.
//!
//! Invariants:
//!
//! - **A fresh byte's card copy is at least as new as the title's last write `mem`
//!   knows of.** A CPU write between the decision and the copy is either read by the copy
//!   (newer bytes on the card) or learnt later (a fault drained by the next holder, a
//!   write-watch answer, a kernel write) and made stale after the decision's marking:
//!   both as before, with a longer window.
//! - **No wait on an unpublished fence.** Waits come from writes in flight, and this
//!   submission's are published only at the end, after which the backend gets it: no
//!   holder of the lock can wait for a submission the submitting thread has not finished
//!   (which would wait for the lock).
//! - **The staging is complete before the card sees it**: it is handed over at the end,
//!   and the backend records its copy after `submit` returns.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use crate::card::{LandSource, Staging, TitleRead};
use crate::iface::{Fence, MemError};
use crate::span::{Addr, Backing, PhysSpan, Span};

/// One span of a pending submission's write to read back outside the lock.
pub(crate) struct LandJob {
    pub fence: Fence,
    pub piece: PhysSpan,
    /// Its bytes are wanted too (false: the begin expects all of it left on the card).
    pub read: bool,
    pub source: Arc<dyn LandSource>,
}

/// Bytes one landing reads back outside the lock at most; past them, the end reads under
/// the lock as before (a retire can land many passed submissions at once).
pub const FETCH_MOST: u64 = 64 << 20;

/// What the card answered for one [`LandJob`].
#[derive(Debug)]
pub(crate) struct Fetched {
    pub piece: PhysSpan,
    /// [`LandSource::changed`] over `piece`.
    pub changed: Vec<Span>,
    /// The read-back over the changed runs' hull, when there are any.
    pub bytes: Option<(Span, Vec<u8>)>,
}

/// A landing begun under the lock, to fetch outside it ([`crate::Mem::land_begin`]).
pub struct LandOut {
    pub(crate) jobs: Vec<LandJob>,
    /// Buffers lent by `mem` for the read-backs.
    pub(crate) spare: Vec<Vec<u8>>,
    pub(crate) fetched: Vec<(Fence, Fetched)>,
    /// Bytes read back.
    pub(crate) bytes: u64,
}

impl LandOut {
    /// Asks the card, with `mem`'s lock released. A span whose question fails is left
    /// out (the end asks the card again, under the lock).
    pub fn fetch(&mut self) {
        for job in std::mem::take(&mut self.jobs) {
            let Ok(changed) = job.source.changed(job.piece) else {
                continue;
            };
            let bytes = match (changed.first(), changed.last()) {
                (Some(first), Some(last))
                    if job.read && self.bytes + (last.end - first.start) <= FETCH_MOST =>
                {
                    let hull = Span::new(first.start, last.end);
                    let mut buf = self.buffer(hull.len() as usize);
                    if job
                        .source
                        .read_back(PhysSpan::new(job.piece.backing, hull), &mut buf)
                        .is_ok()
                    {
                        self.bytes += hull.len();
                        Some((hull, buf))
                    } else {
                        self.spare.push(buf);
                        None
                    }
                }
                _ => None,
            };
            self.fetched.push((
                job.fence,
                Fetched {
                    piece: job.piece,
                    changed,
                    bytes,
                },
            ));
        }
    }

    /// A buffer of `len` zero bytes: a lent one that holds them, else a new one.
    fn buffer(&mut self, len: usize) -> Vec<u8> {
        let pick = self
            .spare
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= len)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i);
        let mut b = pick.map_or_else(Vec::new, |i| self.spare.swap_remove(i));
        b.clear();
        b.resize(len, 0);
        b
    }

    /// Spans to fetch.
    #[must_use]
    pub fn jobs(&self) -> usize {
        self.jobs.len()
    }
}

/// The fetched answers, by submission and backing, while `land_passed` runs.
#[derive(Default, Debug)]
pub(crate) struct FetchedMap {
    by: HashMap<(Fence, Backing), Vec<Fetched>>,
}

impl FetchedMap {
    pub fn new(fetched: Vec<(Fence, Fetched)>) -> Self {
        let mut by: HashMap<(Fence, Backing), Vec<Fetched>> = HashMap::new();
        for (fence, f) in fetched {
            by.entry((fence, f.piece.backing)).or_default().push(f);
        }
        Self { by }
    }

    pub fn is_empty(&self) -> bool {
        self.by.is_empty()
    }

    /// What the card changed in `from`, if a fetch holds all of it.
    pub fn changed(&self, fence: Fence, from: PhysSpan) -> Option<Vec<Span>> {
        let f = self
            .by
            .get(&(fence, from.backing))?
            .iter()
            .find(|f| f.piece.span.contains(from.span))?;
        Some(f.changed.iter().filter_map(|s| s.intersect(from.span)).collect())
    }

    /// The read-back buffer holding `from` and where `from` starts in it, taken out (give
    /// it back with [`put`](Self::put)).
    pub fn take_bytes(&mut self, fence: Fence, from: PhysSpan) -> Option<(usize, Vec<u8>, usize)> {
        let list = self.by.get_mut(&(fence, from.backing))?;
        let (i, f) = list.iter_mut().enumerate().find(|(_, f)| {
            f.bytes
                .as_ref()
                .is_some_and(|(hull, _)| hull.contains(from.span))
        })?;
        let (hull, bytes) = f.bytes.take()?;
        f.bytes = Some((hull, Vec::new()));
        Some((i, bytes, (from.span.start - hull.start) as usize))
    }

    /// Gives back a buffer [`take_bytes`](Self::take_bytes) took.
    pub fn put(&mut self, fence: Fence, backing: Backing, i: usize, bytes: Vec<u8>) {
        if let Some(f) = self.by.get_mut(&(fence, backing)).and_then(|l| l.get_mut(i))
            && let Some((_, b)) = &mut f.bytes
        {
            *b = bytes;
        }
    }

    /// Every buffer held, to keep for later.
    pub fn into_buffers(self) -> impl Iterator<Item = Vec<u8>> {
        self.by
            .into_values()
            .flatten()
            .filter_map(|f| f.bytes.map(|(_, b)| b))
    }
}

/// A submission begun under the lock, whose copies are read outside it
/// ([`crate::Mem::submit_begin`]).
pub struct CopyOut {
    pub(crate) fence: Fence,
    /// Each piece to copy, and the address it is read at.
    pub(crate) copies: Vec<(Addr, PhysSpan)>,
    pub(crate) staging: Staging,
    pub(crate) reader: Arc<dyn TitleRead>,
    /// Nanoseconds each copy took.
    pub(crate) took: Vec<u64>,
    pub(crate) failed: Option<MemError>,
}

impl CopyOut {
    /// Reads the pieces into the staging, with `mem`'s lock released; stops at the first
    /// that fails (the end then makes the submission again under the lock).
    pub fn run(&mut self) {
        let Self {
            copies,
            staging,
            reader,
            took,
            failed,
            ..
        } = self;
        for &(at, piece) in copies.iter() {
            let t = Instant::now();
            let len = piece.span.len() as usize;
            if let Err(e) = staging.push_with(piece, len, |out| reader.read(at, piece, out)) {
                *failed = Some(e);
                return;
            }
            took.push(t.elapsed().as_nanos() as u64);
        }
    }

    /// The submission's fence.
    #[must_use]
    pub const fn fence(&self) -> Fence {
        self.fence
    }
}
