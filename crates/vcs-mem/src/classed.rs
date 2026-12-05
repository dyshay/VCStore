//! `ClassMem`: the `mem` whose classes have mechanisms, each
//! replayed against the "always copy" oracle ([`crate::copy`]).
//!
//! It keeps, for every physical byte, whether the card's copy is known to equal the
//! title's (**fresh**). A submission copies to the card only what it reads or writes that
//! is not fresh; everything else is about keeping "fresh" true:
//!
//! - a byte stops being fresh when a CPU write to it may have happened: a fault on a
//!   guard, a page write-watch reports, a kernel write, or a block with no way to tell;
//! - a byte becomes fresh when it is copied in, or landed from the card.
//!
//! What tells `mem` about writes is per 64 KiB physical block ([`Block`]), chosen from the
//! classes of the bytes in it:
//!
//! | Block | How writes are learnt |
//! |---|---|
//! | **C→G cold** | Open (write-watch where the OS gives it, else a guard set at each use), then, after [`Config::quiet_epochs`] with no write, **armed** (protected), **asked once more**, and **cold**: protected read-only, never asked. The first write faults, reopens it and reclassifies it. |
//! | **C→G hot** | Never guarded. With write-watch, the pages written since the last use; without, all that is used. Quiet for [`Config::quiet_epochs`]: armed and cold like the above. |
//! | **S** | The same machine as C→G cold: write-watch where the OS gives it, else a guard set at each use (a fault opens the block until its next use). Written at [`HOT_STREAK`] uses in a row: C→G hot. Quiet: C→G cold. |
//! | **Interpreted** | The same machine as C→G cold ([`Config::interpreted_changed_only`]): only what a write was seen on since the last use is copied. `desc` asks the same bookkeeping which addresses were written since it last asked ([`ClassMem::interpreted_written`]) and reads them without a fault ([`ClassMem::read_unfaulting`]). |
//! | **G→C** | Copied at every use (fences the CPU resets often are never guarded, part 1 item 4). |
//!
//! **Safety rule**: a card write the graph cannot name
//! ([`ClassMem::submit_with_unnamed`]) makes its range S, and lands after its fence in
//! full, never left on the card.
//!
//! **S after a named card write** ([`Config::lazy_s`]): what the card wrote is left there
//! as G's is (below), in blocks of the cold machine; the first CPU access lands it. The
//! console makes card writes visible to the CPU only at a sync point the title waits for
//! (a fence or label, with a cache write-back asked for); a title touching those bytes
//! later gets the newest card bytes from the fault, which is what the console guarantees
//! at the earliest, never older ones.
//!
//! **G→C**: after a fence, only bytes the graph named as written by the card land, to
//! every view at once (they are kept by physical address). Bytes of class G (card only)
//! do not land: they are **left on the card**, and every view of their block becomes
//! no-access. The first title access faults, lands every byte the card holds in that
//! block and reclassifies it (G → G→C on a read, G → S on a write): a rare reader costs one
//! fault, never stale bytes. Labels always land. Our own code reads the card's copy
//! ([`ClassMem::read_current`]), never a landed one.
//!
//! What a submission copies goes into a [`Staging`] it owns until its fence passes, so the
//! next one is prepared, and the CPU writes the same ranges again, while it is in flight.
//!
//! Faults and protections go through [`Guards`], so all of it runs on [`FakeOs`] in tests.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use crate::card::{
    CardMemory, CardSubmission, FakeCard, FakeCardSide, FakeTitle, FakeTitleSide, Runs, Staging,
    TitleMemory, buffer_len, part_of,
};
use crate::class::{Class, ClassCounters, Epoch};
use crate::guard::{FakeOs, Guard, Guards};
use crate::iface::{
    Attrs, ChangedSince, CpuCaching, Fence, GpuAccess, KernelWrite, LockId, Mem, MemError, Protection, SectionId,
    Submission, Watcher,
};
use crate::range_map::{Piece, RangeMap};
use crate::ranges::{HOT_STREAK, Ranges, Seen};
use crate::replay::Harness;
use crate::shared::holds::Split;
use crate::space::{AddressSpace, physical_page};
use crate::span::{Addr, Backing, PAGE_64K, PhysSpan, Span};
use crate::copy_in_count::{InCopyIn, Unasked, hash_part};
use crate::sync_count::{BlockLook, SubmitKind};
use crate::unchanged_count::{Change, LookReason, SpanSeen, SpanUse};

/// Bytes of a page of the host's protections (a guard covers whole pages).
const OS_PAGE_BYTES: u64 = 0x1000;

/// Settings of the mechanisms.
///
/// The three switches below were measured on the replay of a recorded run
/// (`docs/replay-2026-12-01.md`, "Follow-up"); [`Config::BEFORE`] turns them all off, to
/// measure against what came before them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(clippy::struct_excessive_bools, reason = "each is a mechanism of its own, measured on or off")]
pub struct Config {
    /// Epochs (submissions) a block must go without a write before it is armed cold.
    pub quiet_epochs: u64,
    /// Interpreted ranges (descriptors, indirect arguments) are copied only where a
    /// write was seen since their last use (write-watch, or a guard where the OS gives
    /// none), instead of whole at every use.
    pub interpreted_changed_only: bool,
    /// S bytes a **named** card write left are kept on the card, like G's, behind a
    /// no-access guard, and land on the first CPU access (or when our code needs them).
    /// Only in blocks of the cold machine (a hot block is written by the CPU at every
    /// use: it would fault every time). Unnamed card writes still land in full.
    pub lazy_s: bool,
    /// A named card write into a C→G hot range while the CPU is still writing it keeps
    /// it hot instead of making it S (which the next writes made hot again).
    pub keep_hot: bool,
    /// A diagnostic, 0 (off) by default: every this many submissions (then the first
    /// from there that names title memory), the bytes it reads or writes that `mem` did
    /// not stage because it holds the card's copy fresh are read back from the card and
    /// compared with the title's ([`MechStats::checks`]): up to 128 MiB a check, from
    /// where the last one stopped, so a few checks cover a frame's reads. The first
    /// ranges that differ are logged with their class and block. Slow (reads of the
    /// card): for finding a missed write, not for measuring.
    pub check_every: u64,
    /// A landing of many runs holds fresh, besides its runs, the bytes between them on
    /// which the title and the card agree (one compare over the landed range), in a few
    /// inserts instead of one per run. Off: one per run. Which bytes are compared
    /// depends on how the card's writes were cut, so tests that compare two cuttings
    /// turn it off.
    pub fresh_by_compare: bool,
    /// [`Config::fresh_by_compare`] reads the title's bytes back through write-combined and
    /// uncached views too (#139). Off: such a landing takes one insert per run, unread (a
    /// CPU read of such memory goes to memory at every access). On by default until
    /// measured (`VCSTORE_MEM_SKIP_UNCACHED_COMPARE`).
    pub compare_uncached: bool,
    /// One memory synchronisation per epoch ([`Mem::epoch`]) instead of one per
    /// submission. On in the run: the back end tells `mem` of each epoch (`vcstore` sets
    /// it). Off by default here, because a `mem` that no caller tells of epochs (the
    /// fakes, the replays, tests) must look at every submission; tests turn it on to
    /// compare the two. Measured on an RTX 4090 in one scene, over landing by piece (two
    /// pairs): 0.89 to 0.98 and 0.73 to 0.97 frames a second. The card is
    /// told of a view and a 64 KiB block is brought up to date (write-watch asked, guard
    /// set, or made stale whole) once per epoch, at the first submission of the epoch
    /// that names it; later submissions of the epoch take what that one found, and still
    /// copy in what is not fresh and book their own writes in flight. A submission with
    /// labels alone books its labels in flight and nothing else (the classes' clock does
    /// not move for it).
    ///
    /// What it gives up: a CPU write between two submissions of one epoch that only
    /// write-watch would tell (no fault of ours, no kernel write) is seen at the next
    /// epoch. The graph begins an epoch at each push of the title's calls and at each
    /// memory wait the CPU path meets, which are the points where the title can have
    /// written what the following work reads (`vcs_graph::Queues::epoch`). A change of
    /// mapping, protection or attributes, a lock, or memory forgotten ends what the epoch
    /// found at once.
    pub epoch_sync: bool,
    /// A retire lands its writes by runs, as before landing by piece: for tests that
    /// compare the two. Off by default.
    ///
    /// By default a retire lands a write by 64 KiB piece ([`ClassMem::land_piece_whole`]):
    /// the card's two copies of the piece, before and after the submission, are compared in
    /// one pass that stores the changed bytes into title memory
    /// ([`TitleMemory::write_changed`]; through the section's window where there is one),
    /// with no list of runs and no books per run. A piece goes by runs where the card
    /// cannot give its copies ([`CardMemory::changed_parts`]), where bytes of it stay on
    /// the card (class G, lazy S, bytes left there), where another submission in flight
    /// writes it too or an earlier landing's bytes are kept over it (`LandedLately`), or
    /// where no view shows all of it. Freshness is not booked per run: a landed piece's
    /// bytes keep the freshness they had (what the card changed and was fresh is still
    /// the title's copy, once landed); those that were stale stay stale and are staged
    /// again at their next use. Measured on an RTX 4090 in one scene (two pairs): 0.79 to
    /// 0.87 and 0.68 to 0.96 frames a second.
    pub land_by_runs: bool,
    /// On in the run (`vcstore`'s core), off in `mem` alone and its tests unless asked (the
    /// oracle suite replays both ways): a block that
    /// is steady (cold, guarded read-only, last seen with a cold class, no write, fault,
    /// landing or class change since its last look) is not looked at again: that look
    /// would change nothing. A CPU write to it faults ([`ClassMem::fault`]), a kernel
    /// write opens it, a landing or a change of its class marks it; each makes it looked
    /// at as now. Blocks the OS watches by write-watch and open blocks are looked at as
    /// now.
    pub block_stamps: bool,
    /// On in the run (`vcstore`'s core, with the bridge's memo), off in `mem` alone and
    /// its tests unless asked (the oracle suite replays both ways): what the
    /// card was told of a view is remembered across epochs, not only within one: a title
    /// range shown is not shown again until a change of mapping over it
    /// ([`Mem::map_pages`], [`Mem::map_view`], [`Mem::unmap`], [`Mem::allocate`],
    /// [`Mem::free`], [`Mem::release`]) or the card says its tile shows other memory now
    /// ([`CardMemory::take_displaced`]). And `mem` keeps a log of the title ranges whose
    /// answers to [`Mem::maps`] and [`Mem::held`] may have changed (a change of mapping,
    /// or a lock: every view of the memory it locks), for the bridge to forget only those
    /// ([`Mem::changed_since`]); a lock let go and a change of protection or attributes
    /// change neither answer, so they are not in it.
    pub span_memo: bool,
}

impl Config {
    /// The settings used unless a caller asks otherwise.
    pub const DEFAULT: Self = Self {
        quiet_epochs: 64,
        interpreted_changed_only: true,
        lazy_s: true,
        keep_hot: true,
        check_every: 0,
        fresh_by_compare: true,
        compare_uncached: true,
        epoch_sync: false,
        land_by_runs: false,
        block_stamps: false,
        span_memo: false,
    };

    /// [`Config::DEFAULT`] landing by runs ([`Config::land_by_runs`]), for tests.
    pub const BY_RUNS: Self = Self {
        land_by_runs: true,
        ..Self::DEFAULT
    };

    /// The mechanisms as they were before the three switches (for measuring).
    pub const BEFORE: Self = Self {
        interpreted_changed_only: false,
        lazy_s: false,
        keep_hot: false,
        ..Self::DEFAULT
    };

    /// [`Config::DEFAULT`] with `quiet_epochs`.
    #[must_use]
    pub const fn quiet(quiet_epochs: u64) -> Self {
        Self {
            quiet_epochs,
            ..Self::DEFAULT
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Where a block is in the cold state machine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// Writable. Writes are learnt by write-watch if the block has it; without it, the
    /// next use guards the block and counts it all as written.
    Open,
    /// Guarded read-only to learn of writes (blocks without write-watch); not cold yet.
    Guarded,
    /// Protected; write-watch still to be asked once more (writes made between the last
    /// ask and the protection did not fault).
    Armed,
    /// Protected read-only and never asked: a write faults.
    Cold,
}

/// The mechanism state of one 64 KiB physical block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Block {
    /// The OS watches writes to its view.
    pub watch: bool,
    /// Its phase.
    pub phase: Phase,
    /// The guard set on its views now.
    pub guard: Guard,
    /// The last epoch a CPU write to it was seen.
    pub last_write: Epoch,
    /// Uses by the card in a row that found it written.
    pub streak: u32,
    /// A write was seen since the last use.
    written: bool,
    /// What else happened to it since its last look ([`SINCE_FAULTED`], [`SINCE_LANDED`]),
    /// for the census of looks ([`crate::unchanged_count`]).
    since: u8,
    /// Its class was cold (C→G cold, S, G, interpreted) at its last look.
    cold_kind: bool,
}

/// [`Block::since`]: one of our guards on it faulted.
const SINCE_FAULTED: u8 = 1;
/// [`Block::since`]: something landed in it.
const SINCE_LANDED: u8 = 2;
/// [`Block::since`]: the class of some of its bytes changed ([`Config::block_stamps`]).
const SINCE_CLASS: u8 = 4;
/// [`Config::span_memo`]: the changes the log keeps for [`Mem::changed_since`]; a caller
/// further behind forgets all it knew.
#[cfg(not(test))]
const CHANGES_KEPT: usize = 1 << 16;
/// Few in tests, to reach the end of the log.
#[cfg(test)]
const CHANGES_KEPT: usize = 4;

/// How a block's writes are learnt, from the classes in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// Copied at every use: G→C ranges (fences the CPU resets), which the CPU writes
    /// often and which must not be guarded; interpreted ranges too without
    /// [`Config::interpreted_changed_only`].
    Copied,
    /// C→G hot: never guarded (it is written at every use). With write-watch, only the
    /// pages written since the last use are copied; without, all it uses.
    Hot,
    /// The cold machine: C→G cold, S, G, and interpreted with
    /// [`Config::interpreted_changed_only`].
    Cold,
}

type Key = (Backing, u64);

const fn block_phys(key: Key) -> PhysSpan {
    PhysSpan::new(key.0, Span::new(key.1 * PAGE_64K, (key.1 + 1) * PAGE_64K))
}

fn keys_of(phys: PhysSpan) -> impl Iterator<Item = Key> {
    let first = phys.span.start / PAGE_64K;
    let last = phys.span.end.div_ceil(PAGE_64K);
    (first..last).map(move |i| (phys.backing, i))
}

/// A landing of several runs compares the title's bytes between them with the card's
/// ([`ClassMem::same_as_card`]) only when those are at most this many times the runs'.
const COMPARE_GAPS: u64 = 4;

/// Parts of a range to copy in that lie within this many bytes are read from title memory
/// with one read ([`ClassMem::copy_in`]): a read of title memory is a system call, and a
/// range whose stale bytes are thousands of runs of a few bytes (what a card's sparse
/// stores leave once only changed bytes go stale) took one each.
const READ_TOGETHER: u64 = PAGE_64K;

/// Runs left on the card that lie within this many bytes are landed with one read of the
/// card ([`ClassMem::land_on_card_together`]); farther apart, one read each.
const ONE_READ: u64 = 1 << 20;

/// Each view of `views` (as [`AddressSpace::views_of`] gives them), with the parts of
/// its physical piece no view before it shows: a byte shown through several views
/// (aliases) is written once, through the first. Views that show disjoint pieces (a
/// section mapped in 64 KiB views, one after another) are taken whole, with no map; only
/// overlapping ones are cut, by piece, never by run.
fn shown_once(views: &[(Span, PhysSpan)]) -> Vec<(Span, PhysSpan, Vec<Span>)> {
    let mut by_start: Vec<Span> = views.iter().map(|(_, p)| p.span).collect();
    by_start.sort_unstable_by_key(|s| s.start);
    let overlap = by_start.windows(2).any(|w| w[1].start < w[0].end);
    if !overlap {
        return views.iter().map(|&(va, p)| (va, p, vec![p.span])).collect();
    }
    let mut seen: RangeMap<()> = RangeMap::new();
    views
        .iter()
        .map(|&(va, p)| {
            let shown = seen.gaps(p.span);
            seen.insert(p.span, ());
            #[cfg(test)]
            ALIAS_MAP_OPS.set(ALIAS_MAP_OPS.get() + 1);
            (va, p, shown)
        })
        .collect()
}

#[cfg(test)]
thread_local! {
    /// [`shown_once`]'s map operations on this thread (tests count their own).
    static ALIAS_MAP_OPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// [`ClassMem::land_parts`] calls on this thread: a landing in parts
    /// ([`LandSteps`]) makes one a part.
    static LAND_PARTS_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The blocks the runs `parts` (sorted, disjoint) of `backing` touch, each once, in order:
/// the runs' blocks come in order, so a block repeats only right after itself.
fn keys_in_order(backing: Backing, parts: &[Span]) -> Vec<Key> {
    let mut keys: Vec<Key> = Vec::new();
    for &p in parts {
        for key in keys_of(PhysSpan::new(backing, p)) {
            if keys.last() != Some(&key) {
                keys.push(key);
            }
        }
    }
    keys
}

/// A landing made while other submissions were in flight over its bytes. The card's
/// stores it brought to title memory may lie between those submissions' copies out
/// (before and after them), where they show as bytes *they* changed: landed again at
/// their retire, later, they would go over what the title stored since it was told of
/// this one. So their landings leave out the bytes that are still what landed here.
#[derive(Debug)]
struct LandedLately {
    /// The submission that landed.
    by: Fence,
    /// The last submission taken when it landed: those up to it may hold its stores
    /// between their copies.
    upto: Fence,
    /// The range its runs lie in, the runs (sorted), and the range's bytes as landed.
    over: PhysSpan,
    parts: Vec<Span>,
    bytes: Vec<u8>,
}

/// Bytes [`LandedLately`] entries may hold in all; past it, landings are not kept (their
/// bytes may then land twice, as before).
const LATELY_BYTES: u64 = 64 << 20;

/// Over the run ([`landing_fixes`]).
static OWN_UNDER_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NOT_TWICE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LATELY_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Over the run: bytes a submission landed at its own retire under a later one that had
/// taken them over; bytes a landing left out because an earlier submission's landing had
/// brought them already; landings not kept for that (over [`LATELY_BYTES`]).
#[must_use]
pub fn landing_fixes() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    [OWN_UNDER_LATER.load(Relaxed), NOT_TWICE.load(Relaxed), LATELY_FULL.load(Relaxed)]
}

/// Why a piece went by runs ([`take_land_pieces`]).
#[derive(Clone, Copy)]
enum PieceWhy {
    Whole,
    Lately,
    OnCard,
    Shared,
    Stays,
    Unshown,
    Card,
}

static LAND_PIECES: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Since the last call: pieces landed whole, and pieces
/// that went by runs because an earlier landing's bytes were kept over them, bytes were
/// left on the card there, another submission in flight writes them, bytes of them stay
/// on the card by class, a view did not show all of them, or the card could not give its
/// copies; in that order.
#[must_use]
pub fn take_land_pieces() -> [u64; 7] {
    LAND_PIECES.each_ref().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Over the run, in nanoseconds: a landing's reads of what came back from the card, and
/// its writes into title memory. A retire adds what it spent of each to the lock ledger
/// ([`Split::RetireReadBack`], [`Split::RetireWrite`]), as it does for the asking.
static LAND_READ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAND_WRITE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Adds the time since `from` to `counter` ([`LAND_READ_NS`], [`LAND_WRITE_NS`]).
fn count_since(counter: &std::sync::atomic::AtomicU64, from: Instant) {
    counter.fetch_add(from.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// The landing parts' totals so far: (asking the card, reading back, writing).
fn land_totals() -> (std::time::Duration, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (Split::RetireAsk.total(), LAND_READ_NS.load(Relaxed), LAND_WRITE_NS.load(Relaxed))
}

/// What a retire's landing took since `before` ([`land_totals`]), `took` in all: the
/// asking apart, the reading back and the writing inside the landing.
fn add_land_parts(before: (std::time::Duration, u64, u64), took: std::time::Duration) {
    use std::time::Duration;
    let (asked, read, written) = land_totals();
    Split::RetireLand.add(took.saturating_sub(asked.saturating_sub(before.0)));
    Split::RetireReadBack.add(Duration::from_nanos(read.saturating_sub(before.1)));
    Split::RetireWrite.add(Duration::from_nanos(written.saturating_sub(before.2)));
}

/// Since the last [`take_watch_counts`]: write-watch questions `mem` asked the OS, and the
/// 64 KiB blocks they covered.
static WATCH_QUERIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCH_BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Write-watch questions `mem` asked the OS and the 64 KiB blocks they covered, since the
/// last call (the run's 5-second line). [`ClassMem::written_for`] asks once per run of
/// adjacent blocks of a view, so blocks exceed questions there.
#[must_use]
pub fn take_watch_counts() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [WATCH_QUERIES.swap(0, Relaxed), WATCH_BLOCKS.swap(0, Relaxed)]
}

fn count_watch(queries: u64, blocks: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    WATCH_QUERIES.fetch_add(queries, Relaxed);
    WATCH_BLOCKS.fetch_add(blocks, Relaxed);
}

/// Since the last [`take_stage_counts`].
static STAGE: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Since the last call (the run's 5-second line): bytes staged for the card; bytes of
/// retired card writes held fresh because the card did not change them
/// ([`ClassMem::card_changed`]); bytes of card
/// writes made stale whole there (what the card changed was not known, or an earlier
/// write was still in flight over them); and bytes made stale block by block at a use
/// with no look at what was written: in blocks copied at every use, and in blocks with
/// neither write-watch nor a guard. Then, with [`Config::check_every`] too: the bytes
/// kept fresh that were compared with the card's copy at their retire, and those that
/// differed ([`ClassMem::check_kept`]).
#[must_use]
pub fn take_stage_counts() -> [u64; 7] {
    std::array::from_fn(|i| STAGE[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

fn count_stage(which: usize, bytes: u64) {
    STAGE[which].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Stale parts read from the title together ([`READ_TOGETHER`]) that lie no farther apart
/// than this go to the card as one piece, with the fresh bytes between them (which the
/// card holds already: fresh bytes are the same on both sides). The host makes one copy
/// on the card, and takes one place in its upload ring, for each staged piece, and a
/// range whose stale bytes are millions of runs of a few bytes took millions of copies of
/// a few bytes: one each, a boot ran a third fewer submissions (0.33 against 0.58 frames
/// a second). Not done where something between the parts is in flight or left on the
/// card. In a run, the parts read together were 15 bytes long and 5 bytes apart on
/// average: this joins nearly all of them, and no gap of more than a cache line is sent.
const STAGE_GAP: u64 = 64;

/// Since the last [`take_copy_in_counts`].
static COPY_IN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last call (the run's 5-second line), of what submissions copied to the card
/// ([`ClassMem::copy_in`]): the stale parts staged, the reads of title memory they took
/// ([`READ_TOGETHER`]), and the bytes those reads brought (the parts, and the fresh bytes
/// between parts read together); then the pieces staged for them (one copy on the card
/// each) and the fresh bytes staged between parts joined in one piece ([`STAGE_GAP`]).
#[must_use]
pub fn take_copy_in_counts() -> [u64; 5] {
    std::array::from_fn(|i| COPY_IN[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

fn count_copy_in(which: usize, n: u64) {
    COPY_IN[which].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Up to this many changed runs of a card write are taken out of the fresh bytes one by
/// one ([`ClassMem::card_changed`]); past it, runs that lie within [`STALE_TOGETHER`] bytes
/// go as one (a submission can leave a million runs of two bytes in a buffer: the bytes
/// between them are then staged again).
const STALE_EXACT_RUNS: usize = 4096;
/// Bytes [`ClassMem::check_kept`] compares per retire at most (all its calls together:
/// one per piece landed whole, one per span landed by runs).
const KEPT_CHECK_BYTES: u64 = 32 << 20;
/// Ranges that differ [`ClassMem::check_kept`] logs per retire at most.
const KEPT_CHECK_SAID: u32 = 8;
const STALE_TOGETHER: u64 = OS_PAGE_BYTES;

/// Over the run ([`gpu_protection_clips`]).
static GPU_BARRED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NOT_COMPARED_UNCACHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Over the run (#139): bytes of card writes left out because the title maps them so the
/// GPU cannot write them (read-only, or not GPU-visible); landings whose title bytes were
/// not read back to compare because the view is write-combined or uncached
/// ([`Config::compare_uncached`] off).
#[must_use]
pub fn gpu_protection_clips() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [GPU_BARRED_BYTES.load(Relaxed), NOT_COMPARED_UNCACHED.load(Relaxed)]
}

/// #139: the parts of a card write through view `va` (showing `phys`) that the GPU may
/// write there, and the bytes left out: all of it but where the title gave the view a GPU
/// protection without write (read-only, or not GPU-visible). On the console a GPU write
/// there faults, so those bytes are never the card's: not declared written, never landed
/// over what the title keeps there. Where the title said nothing of the GPU it may write.
pub(crate) fn gpu_writable(attrs: &RangeMap<Attrs>, va: Span, phys: PhysSpan) -> (Vec<(Span, PhysSpan)>, u64) {
    let mut barred: Vec<Span> = attrs
        .overlapping(va)
        .into_iter()
        .filter(|(_, a)| a.gpu != GpuAccess::ReadWrite)
        .map(|(s, _)| s)
        .collect();
    if barred.is_empty() {
        return (vec![(va, phys)], 0);
    }
    let cut = barred.iter().map(|s| s.len()).sum();
    let parts = crate::span::uncovered(va, &mut barred)
        .into_iter()
        .map(|s| {
            let at = phys.span.start + (s.start - va.start);
            (s, PhysSpan::new(phys.backing, Span::new(at, at + s.len())))
        })
        .collect();
    (parts, cut)
}

/// Runs longer than `most` bytes cut in pieces of `most` (the same bytes, in order).
fn cut_long_runs(runs: &mut Vec<Span>, most: u64) {
    if runs.iter().all(|r| r.len() <= most) {
        return;
    }
    let mut out = Vec::with_capacity(runs.len());
    for &r in runs.iter() {
        let mut at = r.start;
        while at < r.end {
            let end = r.end.min(at.saturating_add(most));
            out.push(Span::new(at, end));
            at = end;
        }
    }
    *runs = out;
}

/// The bytes of `runs` that lie in `within` (both sorted, disjoint), in order.
fn intersect_runs(runs: &[Span], within: &[Span]) -> Vec<Span> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < runs.len() && j < within.len() {
        if let Some(both) = runs[i].intersect(within[j]) {
            out.push(both);
        }
        if runs[i].end <= within[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// `changed` (sorted runs) without the parts that lie in `landed` (sorted runs) and for
/// which `same` holds: the bytes there are still what an earlier landing brought.
fn not_landed_already(changed: &[Span], landed: &[Span], mut same: impl FnMut(Span) -> bool) -> Vec<Span> {
    let mut out = Vec::with_capacity(changed.len());
    let mut j = 0;
    for &c in changed {
        while j < landed.len() && landed[j].end <= c.start {
            j += 1;
        }
        let mut at = c.start;
        let mut k = j;
        while k < landed.len() && landed[k].start < c.end {
            if let Some(x) = landed[k].intersect(c)
                && same(x)
            {
                if x.start > at {
                    out.push(Span::new(at, x.start));
                }
                at = at.max(x.end);
            }
            k += 1;
        }
        if at < c.end {
            out.push(Span::new(at, c.end));
        }
    }
    out
}

/// A submission whose writes are not landed yet.
#[derive(Clone, Debug)]
struct Pending {
    fence: Fence,
    /// Its writes, then its labels: the order they land in.
    targets: Vec<PhysSpan>,
    /// How many of `targets` are writes (the rest are labels, which always land).
    writes: usize,
    /// How many of the writes the graph named (the rest are unnamed: they land in full).
    named: usize,
    /// The earlier submissions still in flight whose write bytes this one took over when
    /// it was submitted (it became their last writer), with the bytes: those land only
    /// through this one's copies out, when it retires ([`census`]).
    took: Vec<(Fence, u64)>,
}

/// Bytes of runs one part of a landing lands at most (a longer run is cut).
pub const LAND_CHUNK_BYTES: u64 = 4 << 20;

/// How a retire's landing goes in parts. It lands in parts, and lets `mem`'s lock go to
/// the callers waiting for it between them ([`crate::shared::SharedMem`] does the letting
/// go; `ClassMem` says where it may): between two write targets, between two pieces of a
/// target, and every [`LandSteps::runs`] runs (at most [`LAND_CHUNK_BYTES`]) of a piece.
/// What lands, and its order within a target, are those of a landing in one go; the
/// retire returns, and its fence and labels reach the title, after its last part.
/// Measured on the card: the title's waits for the lock fell from 6.7 to 2.3 s in 5 s,
/// the longest hold of a retire from 676 to 86 ms (`docs/progress.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LandSteps {
    /// Runs of a piece landed in one part.
    pub runs: usize,
    /// Tests: every retire stops at every point and goes on at once (every way back in).
    pub every_point: bool,
}

impl LandSteps {
    /// Parts of 4,096 runs.
    pub const DEFAULT: Self = Self { runs: 4096, every_point: false };
    /// Tests: as few parts as the byte limit allows (what one go lands, to compare with).
    pub const ONE_GO: Self = Self { runs: usize::MAX, every_point: false };
}

/// A landing that stopped with parts left ([`LandSteps`]): its submission, out of
/// `pending`, and where to go on.
///
/// Where it stops, `mem` is whole, and what is still to land is in flight as before the
/// retire: targets not begun are in `in_flight` under the submission's fence as they
/// were; of a piece under way, the bytes from its next run to its end are put back there
/// when it stops. So every other call sees bytes it still has to land as a write in
/// flight: a submission does not copy them in (the card's copy is the newer) and may take
/// them over (they still land, as under a later write at a retire); a kernel write after
/// the fact, a free or a forgotten backing drops them (they do not land); a call that
/// needs them (a retire, a settle, a kernel write begun, an unmapping, a lock or a label
/// over them) finishes the landing first, and sees what one hold would have left.
#[derive(Debug)]
struct Landing {
    sub: Pending,
    /// Bytes this landing brought or looked at already: never landed again under a later
    /// write that took them over while the lock was let go (a byte lands at most once).
    done: Vec<PhysSpan>,
    /// The target to go on with (its pieces still in flight; its step under later writes
    /// is taken again, which leaves out `done`).
    target: usize,
    /// A piece's runs under way.
    runs: Option<LandRuns>,
}

/// The runs of one piece to land, sorted by [`ClassMem::sort_runs`] (what stays on the
/// card is left there already), and how far they landed.
#[derive(Debug)]
struct LandRuns {
    fence: Fence,
    piece: PhysSpan,
    land: Vec<Span>,
    /// The next run to land.
    next: usize,
    /// The bytes from `land[next]` to the piece's end are in `in_flight` (put back when
    /// the landing stopped): each part takes its bytes out before it lands.
    held: bool,
    note: crate::landing::TargetNote,
}

/// A census of write bytes changing hands between submissions in flight, over the run
/// ([`census`]): `mem` lands a submission's write only where it is still the bytes'
/// last writer when it retires. Bytes a later submission declared meanwhile are left to
/// that one, which lands what its own copies out, before and after it, show changed:
/// the earlier one's stores there land late (at the later one's retire, if they ran
/// between its copies) or never (if they ran before).
static TAKEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// Lines the census logs over a run.
const CENSUS_LINES: u64 = 2000;
static CENSUS_SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Over the run: write bytes a later submission took over from one still in flight;
/// write bytes a retiring submission left to a later one (not landed at its retire);
/// retirements that left some; landings by a submission that had taken bytes over.
#[must_use]
pub fn census() -> [u64; 4] {
    std::array::from_fn(|i| TAKEN[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// What the mechanisms did.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct MechStats {
    /// Submissions taken.
    pub submissions: u64,
    /// Bytes copied to the card.
    pub bytes_in: u64,
    /// Reads of title memory those copies took ([`READ_TOGETHER`]).
    pub title_reads: u64,
    /// Bytes landed from the card.
    pub bytes_out: u64,
    /// Bytes not copied in because a GPU write was in flight over them.
    pub kept_on_card: u64,
    /// Bytes a GPU write left that no view showed when they were to land.
    pub unlandable: u64,
    /// Pieces landed whole, in one pass ([`ClassMem::land_piece_whole`]).
    pub pieces_whole: u64,
    /// Kernel writes announced (begun, or reported after).
    pub kernel_writes: u64,
    /// Bytes of GPU writes in flight that a kernel write made moot.
    pub dropped_by_kernel: u64,
    /// Faults taken on our guards.
    pub faults: u64,
    /// Write-watch questions asked.
    pub watch_asks: u64,
    /// Bytes write-watch was asked about.
    pub watch_asked_bytes: u64,
    /// 64 KiB blocks write-watch was asked about (one question covers several where
    /// [`ClassMem::written_for`] asks for a run of them).
    pub watch_blocks: u64,
    /// Bytes a guard was put on (each time; a guard kept costs nothing more).
    pub guarded_bytes: u64,
    /// Blocks armed.
    pub armed: u64,
    /// Armed blocks the last ask found written (back to open).
    pub armed_caught: u64,
    /// Cold blocks a write reopened.
    pub reopened: u64,
    /// Kernel writes into blocks our guards would have refused (must stay 0: kernel
    /// writes open the blocks first).
    pub kernel_refused: u64,
    /// Bytes of card writes the graph could not name (each made S and landed in full).
    pub unnamed_bytes: u64,
    /// Bytes the card wrote that were left there instead of landing.
    pub left_on_card: u64,
    /// Of those, bytes of class S ([`Config::lazy_s`]).
    pub left_on_card_s: u64,
    /// Bytes of card writes the card did not change (not landed: the title keeps its own).
    pub unchanged: u64,
    /// Bytes landed by a fault (a title access to bytes left on the card).
    pub landed_on_fault: u64,
    /// Reads of the card's current copy that landing bytes left on it took.
    pub card_reads_now: u64,
    /// Bytes our own code read from the card's copy.
    pub card_reads: u64,
    /// Bytes in stagings of submissions still in flight.
    pub staged_live: u64,
    /// The most bytes staged at once.
    pub staged_peak: u64,
    /// The most submissions holding a staging at once.
    pub staged_peak_subs: u64,
    /// Submissions checked against the card ([`Config::check_every`]).
    pub checks: u64,
    /// Bytes compared there: read, not staged, held fresh on the card.
    pub checked_bytes: u64,
    /// Of those, bytes whose card copy differed from the title's.
    pub check_differing_bytes: u64,
    /// Ranges (pieces of a submission's reads) with differing bytes.
    pub check_differing_ranges: u64,
    /// Inserts landings made into the fresh map: one per run merged where runs touch,
    /// or one per part where the title's bytes equal the card's over the landed range.
    pub fresh_inserts: u64,
    /// Landings of several runs whose fresh bytes were found by comparing the title's
    /// with the card's ([`Config::fresh_by_compare`]).
    pub fresh_by_compare: u64,
    /// Bytes of retired card writes held fresh because the card did not change them
    /// ([`ClassMem::card_changed`]).
    pub kept_fresh: u64,
    /// Bytes of card writes made stale whole when they retired: what the card changed was
    /// not known, or another
    /// submission's write was in flight over them out of order.
    pub stale_whole: u64,
    /// With [`Config::check_every`]: bytes kept fresh at a
    /// retire that were compared with the card's copy then
    /// ([`ClassMem::check_kept`]).
    pub kept_checked: u64,
    /// Of those, bytes where the card still held what the submission left (so what was
    /// there before it: it did not change them) and the title held other bytes: the
    /// title's side changed and `mem` did not learn it, or they were not fresh before.
    pub kept_differing_title: u64,
    /// Of those, bytes where the card no longer held what the submission left: something
    /// changed the card's copy after the submission's copy out.
    pub kept_differing_card: u64,
    /// 64 KiB blocks brought up to date before a submission (write-watch asked, guard
    /// set, or made stale whole).
    pub block_syncs: u64,
    /// Blocks a submission touched that its epoch had brought up to date already, not
    /// looked at again ([`Config::epoch_sync`]).
    pub blocks_left_to_epoch: u64,
    /// Submissions that named no title memory (labels alone).
    pub label_only: u64,
    /// Epochs begun ([`Mem::epoch`]).
    pub epochs: u64,
    /// Blocks looked at, by [`LookReason`] ([`crate::unchanged_count`]).
    pub looks_by_reason: [u64; LookReason::COUNT],
    /// Spans by [`SpanUse`] (resolved, shown; the bridge's cut is counted by the bridge),
    /// then [`SpanSeen`].
    pub spans_seen: [[u64; SpanSeen::COUNT]; SpanUse::COUNT],
    /// Steady blocks not looked at again ([`Config::block_stamps`]).
    pub blocks_skipped_steady: u64,
    /// Blocks made stale at a use unasked, by [`Unasked`]: made stale, compared with what
    /// was staged from them at their last such use, and of those the same
    /// ([`crate::copy_in_count`]).
    pub unasked: [[u64; 3]; Unasked::COUNT],
}

impl MechStats {
    /// Bytes watched: asked of write-watch, or guarded.
    #[must_use]
    pub const fn watched(&self) -> u64 {
        self.watch_asked_bytes + self.guarded_bytes
    }
}

/// The `mem` with class mechanisms.
#[derive(Debug)]
pub struct ClassMem<T, C, O> {
    cfg: Config,
    space: AddressSpace,
    ranges: Ranges,
    attrs: RangeMap<Attrs>,
    title: T,
    card: C,
    os: O,
    /// For each physical range a GPU write in flight covers, the fence of its last writer.
    in_flight: HashMap<Backing, RangeMap<Fence>>,
    pending: VecDeque<Pending>,
    submitted: Fence,
    passed: Fence,
    /// Submissions past `passed` that finished on their own queue
    /// ([`Mem::retire_one`]).
    passed_alone: BTreeSet<Fence>,
    /// Ranges the HLE holds, by lock, with when each was taken.
    locks: HashMap<u64, (std::time::Instant, Vec<PhysSpan>)>,
    next_lock: u64,
    kernel: HashMap<u64, Span>,
    next_kernel: u64,
    /// Physical bytes whose card copy equals the title's.
    fresh: HashMap<Backing, RangeMap<()>>,
    blocks: BTreeMap<Key, Block>,
    /// Bytes the card wrote and `mem` left there: the card's copy is newer.
    on_card: HashMap<Backing, RangeMap<()>>,
    /// What landed while other submissions were in flight over the same bytes
    /// ([`LandedLately`]), for their own landings to leave out.
    landed_lately: Vec<LandedLately>,
    /// Stagings of submissions in flight, in fence order.
    staged: VecDeque<Arc<Staging>>,
    /// Private backings the OS watches.
    watched: HashSet<Backing>,
    /// For the check's findings: the submissions taken when a view of each section was
    /// last mapped.
    mapped_at: HashMap<Backing, u64>,
    /// Addresses each [`Watcher`] was given by [`written_for`](Self::written_for) and that
    /// no write (CPU, kernel, card) nor a change of mapping touched since.
    seen: [RangeMap<()>; Watcher::COUNT],
    stats: MechStats,
    /// Buffers kept between stagings and landings ([`crate::card::Buffers`]).
    buffers: crate::card::Buffers,
    /// A piece's parts from the card ([`ClassMem::land_piece_whole`]), kept between
    /// pieces: (first byte, length, whether a copy before is known), the bytes before and
    /// the bytes after, one after the other.
    piece_parts: Vec<(u64, usize, bool)>,
    piece_before: Vec<u8>,
    piece_after: Vec<u8>,
    /// With [`Config::check_every`]: the bytes [`ClassMem::card_changed`] kept fresh, with
    /// the submission at whose retire they last were (for the check's findings).
    kept_by: HashMap<Backing, RangeMap<Fence>>,
    /// [`ClassMem::check_kept`]'s budget for the retire under way: its fence, the bytes it
    /// may still compare and the ranges it has logged. Per retire, not per call, so a
    /// landing by piece (a call per 64 KiB) and one by runs (a call per span) are checked
    /// and logged alike.
    kept_check: (Fence, u64, u32),
    /// A check of the card's copy is due ([`Config::check_every`]).
    check_due: bool,
    /// Where the next check starts in its submission's bytes to compare (each compares a
    /// window of them, the next window the next time).
    check_cursor: u64,
    /// What the current epoch found ([`Config::epoch_sync`]).
    epoch_found: EpochFound,
    /// Title ranges resolved and shown, for the census of unchanged spans
    /// ([`crate::unchanged_count`]).
    span_memo: SpanMemo,
    /// [`Config::block_stamps`]: the class transitions already marked on their blocks.
    class_seen: usize,
    /// [`Config::span_memo`]: title ranges the card was told of, unchanged since.
    shown_memo: RangeMap<()>,
    /// [`Config::span_memo`]: the last [`CHANGES_KEPT`] title ranges whose mapped or held
    /// answers may have changed, numbered, and the number of the last
    /// ([`Mem::changed_since`]).
    changes: VecDeque<(u64, Span)>,
    change_seq: u64,
    /// Changes of mapping, protection, attributes or locks, and memory forgotten
    /// ([`Mem::map_generation`]).
    generation: u64,
    /// How landings go in parts.
    steps: LandSteps,
    /// A landing that stopped with parts left ([`Landing`]).
    landing: Option<Landing>,
    /// For the census of copies ([`crate::copy_in_count`], log only): the blocks the
    /// submission under way made stale unasked, and why; and per block, a hash of what
    /// was staged from it at its last such use.
    unasked_now: Vec<(Key, Unasked)>,
    unasked_last: HashMap<Key, u64>,
    /// Tests only: arm without asking once more (to show the replay catches it).
    #[cfg(test)]
    skip_once_more: bool,
    /// Tests only: [`written_for`](Self::written_for) asks block by block, as before it
    /// asked once per run of blocks (the reference the batched questions are held to).
    #[cfg(test)]
    per_block_asks: bool,
}

/// The address a physical piece was reached through (for the copy in).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Via(Addr);

impl Piece for Via {
    fn skip(&self, by: u64) -> Self {
        Self(self.0 + by)
    }
}

/// What the submissions of the current epoch found ([`Config::epoch_sync`]): title ranges
/// the card was told of, and physical blocks brought up to date. Emptied when an epoch
/// begins, and when a change of mapping, protection, attributes or locks, or memory
/// forgotten, could make it wrong.
#[derive(Debug, Default)]
struct EpochFound {
    shown: RangeMap<()>,
    synced: HashMap<Backing, RangeMap<()>>,
}

/// For the census of unchanged spans ([`crate::unchanged_count`], log only): title ranges
/// resolved and shown with no change of mapping, protection, attributes or lock over them
/// since, and every range ever resolved and ever shown (apart: a span resolved by a
/// submission is shown by the same one, and must still count as shown the first time).
#[derive(Debug, Default)]
struct SpanMemo {
    resolved: RangeMap<()>,
    shown: RangeMap<()>,
    ever_resolved: RangeMap<()>,
    ever_shown: RangeMap<()>,
}

impl SpanMemo {
    /// Whether `span` was in `memo` whole (unchanged), seen in part or before a change, or
    /// never.
    fn seen(memo: &RangeMap<()>, ever: &RangeMap<()>, span: Span) -> SpanSeen {
        if memo.covers(span) {
            SpanSeen::Unchanged
        } else if ever.overlaps(span) {
            SpanSeen::Changed
        } else {
            SpanSeen::First
        }
    }

    /// Counts `span` for `work` in `by`, and remembers it.
    fn note(&mut self, work: SpanUse, span: Span, by: &mut [u64; SpanSeen::COUNT]) {
        if span.is_empty() {
            return;
        }
        let (memo, ever) = match work {
            SpanUse::Shown => (&mut self.shown, &mut self.ever_shown),
            SpanUse::Resolved | SpanUse::Cut => (&mut self.resolved, &mut self.ever_resolved),
        };
        by[Self::seen(memo, ever, span) as usize] += 1;
        memo.insert(span, ());
        ever.insert(span, ());
    }

    /// A change over `span`: nothing in it stays unchanged.
    fn changed(&mut self, span: Span) {
        self.resolved.remove(span);
        self.shown.remove(span);
    }
}

impl EpochFound {
    fn clear(&mut self) {
        if !self.shown.is_empty() || !self.synced.is_empty() {
            *self = Self::default();
        }
    }
}

impl<T: TitleMemory, C: CardMemory, O: Guards> ClassMem<T, C, O> {
    /// A `mem` over these sides, with an empty address space.
    pub fn new(title: T, card: C, os: O, cfg: Config) -> Self {
        let mut ranges = Ranges::new();
        ranges.set_keep_hot(cfg.keep_hot);
        Self {
            cfg,
            space: AddressSpace::new(),
            ranges,
            attrs: RangeMap::new(),
            title,
            card,
            os,
            in_flight: HashMap::new(),
            pending: VecDeque::new(),
            submitted: Fence(0),
            passed: Fence(0),
            passed_alone: BTreeSet::new(),
            locks: HashMap::new(),
            next_lock: 0,
            kernel: HashMap::new(),
            next_kernel: 0,
            fresh: HashMap::new(),
            blocks: BTreeMap::new(),
            on_card: HashMap::new(),
            landed_lately: Vec::new(),
            staged: VecDeque::new(),
            watched: HashSet::new(),
            mapped_at: HashMap::new(),
            seen: std::array::from_fn(|_| RangeMap::new()),
            stats: MechStats::default(),
            buffers: crate::card::Buffers::default(),
            piece_parts: Vec::new(),
            piece_before: Vec::new(),
            piece_after: Vec::new(),
            kept_by: HashMap::new(),
            kept_check: (Fence(0), KEPT_CHECK_BYTES, 0),
            check_due: false,
            check_cursor: 0,
            epoch_found: EpochFound::default(),
            span_memo: SpanMemo::default(),
            class_seen: 0,
            shown_memo: RangeMap::new(),
            changes: VecDeque::new(),
            change_seq: 0,
            generation: 0,
            steps: LandSteps::DEFAULT,
            landing: None,
            unasked_now: Vec::new(),
            unasked_last: HashMap::new(),
            #[cfg(test)]
            skip_once_more: false,
            #[cfg(test)]
            per_block_asks: false,
        }
    }

    /// The address space.
    pub const fn space(&self) -> &AddressSpace {
        &self.space
    }

    /// Classes over time.
    pub const fn ranges(&self) -> &Ranges {
        &self.ranges
    }

    /// What the mechanisms did.
    pub const fn stats(&self) -> MechStats {
        self.stats
    }

    /// The title's side.
    pub const fn title(&self) -> &T {
        &self.title
    }

    /// The title's side, to change.
    pub const fn title_mut(&mut self) -> &mut T {
        &mut self.title
    }

    /// The card's side.
    pub const fn card(&self) -> &C {
        &self.card
    }

    /// The card's side, to change (tests: how the fake card writes).
    pub const fn card_mut(&mut self) -> &mut C {
        &mut self.card
    }

    /// The OS side.
    pub const fn os(&self) -> &O {
        &self.os
    }

    /// The OS side, to change.
    pub const fn os_mut(&mut self) -> &mut O {
        &mut self.os
    }

    /// How landings go in parts (tests: [`LandSteps::ONE_GO`], small parts, every point).
    /// A landing under way is finished first.
    pub fn set_land_steps(&mut self, steps: LandSteps) -> Result<(), MemError> {
        self.finish_landing()?;
        self.steps = steps;
        Ok(())
    }

    /// The block holding the byte at `at`, if `mem` has state for it.
    pub fn block_at(&self, at: Addr) -> Option<Block> {
        let (va, m) = self.space.mapping_at(at)?;
        let off = m.offset + (at - va.start);
        self.blocks.get(&(m.backing, off / PAGE_64K)).copied()
    }

    /// Whether every byte of `phys` is fresh on the card.
    pub fn is_fresh(&self, phys: PhysSpan) -> bool {
        self.fresh
            .get(&phys.backing)
            .is_some_and(|m| m.covers(phys.span))
    }

    fn now(&self) -> Epoch {
        self.ranges.epoch()
    }

    fn writers(&self, phys: PhysSpan) -> Vec<Fence> {
        self.in_flight
            .get(&phys.backing)
            .map_or_else(Vec::new, |m| {
                m.overlapping(phys.span)
                    .into_iter()
                    .map(|(_, f)| f)
                    .collect()
            })
    }

    fn last_writer(&self, phys: PhysSpan) -> Option<Fence> {
        self.in_flight
            .get(&phys.backing)?
            .overlapping(phys.span)
            .into_iter()
            .map(|(_, f)| f)
            .max()
    }

    fn in_flight_over(&self, phys: PhysSpan) -> bool {
        self.last_writer(phys).is_some()
    }

    fn locked(&self, phys: PhysSpan) -> bool {
        self.locks.values().flat_map(|(_, l)| l).any(|l| l.overlaps(phys))
    }

    // --- Fresh bytes --------------------------------------------------------------------

    fn stale(&mut self, phys: PhysSpan) {
        if let Some(m) = self.fresh.get_mut(&phys.backing) {
            m.remove(phys.span);
        }
        self.unseen(phys);
    }

    /// What the watchers were given in `phys` is out of date, through every view.
    fn unseen(&mut self, phys: PhysSpan) {
        if self.seen.iter().any(|s| !s.is_empty()) {
            for (va, _) in self.space.views_of(phys) {
                for s in &mut self.seen {
                    s.remove(va);
                }
            }
        }
    }

    /// Bytes of `phys` held fresh.
    fn fresh_bytes(&self, phys: PhysSpan) -> u64 {
        self.fresh.get(&phys.backing).map_or(0, |m| m.overlapping(phys.span).into_iter().map(|(s, ())| s.len()).sum())
    }

    /// **A card write makes stale only the bytes the card changed, when it lands**, not all
    /// it declares when it is submitted (#140). A declared write names what the card
    /// **may** write (often a whole buffer); made stale whole, the next submission that
    /// used it staged all of it again, though neither the card nor the title had changed
    /// most of it. A byte of a declared write that was fresh when the write was submitted
    /// stays fresh unless the card changed it ([`CardMemory::changed`]) or a CPU write to
    /// it was seen, as for any other byte.
    ///
    /// Submission `fence` retired and its card changed the runs
    /// `changed` (sorted) of its write over `piece`: those stop being fresh (what lands of
    /// them is fresh again once landed); the others stay as they were. `own`: the bytes
    /// are still this submission's (no later one took them over; else that one is still
    /// in flight and says what it changed in its turn).
    ///
    /// All of `piece` stops being fresh if the card cannot tell what it changed. So do,
    /// of its own bytes, those an earlier submission still to land declared written too
    /// (it runs on another queue: its stores may reach the card before this one's copy
    /// before or after its copy out, where this one's copies do not show them, and they
    /// land late or never).
    fn card_changed(&mut self, fence: Fence, piece: PhysSpan, changed: &[Span], own: bool) {
        let mut whole: Vec<Span> = Vec::new();
        if !self.card.changes_known(fence, piece) {
            whole.push(piece.span);
        } else if own {
            for p in self.pending.iter().take_while(|p| p.fence < fence) {
                whole.extend(p.targets[..p.writes].iter().filter(|t| t.backing == piece.backing).filter_map(|t| t.span.intersect(piece.span)));
            }
        }
        for w in whole {
            let n = self.fresh_bytes(PhysSpan::new(piece.backing, w));
            self.stats.stale_whole += n;
            count_stage(2, n);
            if let Some(m) = self.fresh.get_mut(&piece.backing) {
                m.remove(w);
            }
        }
        if let Some(m) = self.fresh.get_mut(&piece.backing) {
            // Run by run; past `STALE_EXACT_RUNS`, runs that lie close go as one.
            let together = if changed.len() > STALE_EXACT_RUNS { STALE_TOGETHER } else { 0 };
            let mut run: Option<Span> = None;
            for &c in changed {
                match &mut run {
                    Some(r) if c.start < r.end.saturating_add(together.max(1)) => r.end = r.end.max(c.end),
                    _ => {
                        if let Some(r) = run.replace(c) {
                            m.remove(r);
                        }
                    }
                }
            }
            if let Some(r) = run {
                m.remove(r);
            }
        }
        if own {
            let n = self.fresh_bytes(piece);
            self.stats.kept_fresh += n;
            count_stage(1, n);
            if self.cfg.check_every > 0 {
                self.check_kept(fence, piece);
            }
        }
    }

    /// [`Config::check_every`], a diagnostic: the bytes of
    /// `piece` kept fresh at submission `fence`'s retire are compared, now, three ways:
    /// the title's, the card's current copy, and the card's copy as the submission left
    /// it. Where the title's differ from the card's, either the card still holds what the
    /// submission left (which is what was there before it: `changed` did not name these
    /// bytes), so the title's side is not what was staged
    /// ([`MechStats::kept_differing_title`]); or it does not, and something wrote the
    /// card's copy after the submission's copy out ([`MechStats::kept_differing_card`]).
    /// The first ranges of each kind are logged. Left out: bytes a write in flight covers,
    /// bytes left on the card, bytes a staging in flight holds (its copy may not have
    /// run), and everything past [`KEPT_CHECK_BYTES`] per retire. Compared at the retires
    /// of submissions whose fence is a multiple of [`Config::check_every`] only. A card whose read-back
    /// is not whole cannot tell the two kinds apart: all count as the title's.
    fn check_kept(&mut self, fence: Fence, piece: PhysSpan) {
        let Some(m) = self.fresh.get(&piece.backing) else { return };
        let mut skip: RangeMap<()> = RangeMap::new();
        if let Some(f) = self.in_flight.get(&piece.backing) {
            for (s, _) in f.overlapping(piece.span) {
                skip.insert(s, ());
            }
        }
        for s in self.on_card_parts(piece) {
            skip.insert(s, ());
        }
        for st in &self.staged {
            for (to, _) in st.slices() {
                if to.backing == piece.backing
                    && let Some(s) = to.span.intersect(piece.span)
                {
                    skip.insert(s, ());
                }
            }
        }
        let kept: Vec<Span> = m.overlapping(piece.span).into_iter().flat_map(|(s, ())| skip.gaps(s)).collect();
        let by = self.kept_by.entry(piece.backing).or_default();
        for &k in &kept {
            by.insert(k, fence);
        }
        // A read of the card's copy now waits for the card: at one retire in
        // `check_every`, as the periodic check, so a checked run still reaches its scene.
        if !self.title.carries_bytes() || !fence.0.is_multiple_of(self.cfg.check_every) {
            return;
        }
        let views = self.space.views_of(piece);
        let whole = self.card.read_back_is_whole();
        if self.kept_check.0 != fence {
            self.kept_check = (fence, KEPT_CHECK_BYTES, 0);
        }
        let (_, mut left, mut said) = self.kept_check;
        let (mut title, mut now, mut after) = (Vec::new(), Vec::new(), Vec::new());
        for k in kept {
            // Through the first view that shows the run's start, as far as it shows it.
            let mut at = k.start;
            while at < k.end && left > 0 {
                let Some((va, shown)) = views.iter().find(|(_, p)| p.span.start <= at && at < p.span.end) else { break };
                let part = Span::new(at, k.end.min(shown.span.end).min(at + left));
                at = part.end;
                left -= part.len();
                let phys = PhysSpan::new(piece.backing, part);
                let addr = va.start + (part.start - shown.span.start);
                let n = part.len() as usize;
                for b in [&mut title, &mut now, &mut after] {
                    b.clear();
                    b.resize(n, 0);
                }
                if self.title.read(addr, phys, &mut title).is_err() || self.card.read_now(phys, &mut now).is_err() {
                    continue;
                }
                self.stats.kept_checked += part.len();
                count_stage(5, part.len());
                if title == now {
                    continue;
                }
                let left_so = whole && self.card.read_back(fence, phys, &mut after).is_ok();
                let (mut of_title, mut of_card, mut first) = (0u64, 0u64, None);
                for i in (0..n).filter(|&i| title[i] != now[i]) {
                    first.get_or_insert(i);
                    if left_so && after[i] != now[i] {
                        of_card += 1;
                    } else {
                        of_title += 1;
                    }
                }
                self.stats.kept_differing_title += of_title;
                self.stats.kept_differing_card += of_card;
                count_stage(6, of_title + of_card);
                said += 1;
                if said <= KEPT_CHECK_SAID {
                    let off = part.start + first.unwrap_or(0) as u64;
                    let key = (piece.backing, off / PAGE_64K);
                    tracing::warn!(
                        fence = fence.0,
                        at = format_args!("{:#x}", addr + first.unwrap_or(0) as u64),
                        range = format_args!("{:#x}+{:#x}", addr, part.len()),
                        backing = ?piece.backing,
                        offset = format_args!("{off:#x}"),
                        title_side = of_title,
                        card_side = of_card,
                        compared_three_ways = left_so,
                        card_zero = now.iter().all(|&b| b == 0),
                        title_zero = title.iter().all(|&b| b == 0),
                        class = ?self.ranges.class_at(PhysSpan::new(piece.backing, Span::new(off, off + 1))),
                        kind = ?self.kind(key),
                        block = ?self.blocks.get(&key),
                        "mem check: bytes kept fresh at a retire differ from the card's (title_side: the card holds what the submission left; card_side: the card changed since)"
                    );
                }
            }
        }
        self.kept_check = (fence, left, said);
    }

    /// The addresses of `span` show other bytes now (mapped, unmapped, freed).
    fn remapped(&mut self, span: Span, cause: Change) {
        for s in &mut self.seen {
            s.remove(span);
        }
        if self.cfg.span_memo {
            self.shown_memo.remove(span);
            self.log_change(span);
        }
        self.span_memo.changed(span);
        self.epoch_undone(cause);
    }

    /// [`Config::span_memo`]: what [`Mem::maps`] or [`Mem::held`] answers over `span` may
    /// have changed.
    fn log_change(&mut self, span: Span) {
        self.change_seq += 1;
        if self.changes.len() >= CHANGES_KEPT {
            self.changes.pop_front();
        }
        self.changes.push_back((self.change_seq, span));
    }

    /// A mapping, a protection, attributes or a lock changed, or memory was forgotten:
    /// what the epoch found may be wrong now ([`Config::epoch_sync`]), and the bridge's
    /// answers about mapped and held ranges too ([`Mem::map_generation`]).
    fn epoch_undone(&mut self, cause: Change) {
        let found = !self.epoch_found.shown.is_empty() || !self.epoch_found.synced.is_empty();
        crate::unchanged_count::change(cause, found);
        self.epoch_found.clear();
        self.generation += 1;
    }

    fn make_fresh(&mut self, phys: PhysSpan) {
        self.fresh
            .entry(phys.backing)
            .or_default()
            .insert(phys.span, ());
    }

    // --- Blocks -------------------------------------------------------------------------

    fn kind(&self, key: Key) -> Kind {
        let records = self.ranges.book().records(block_phys(key));
        if records.is_empty() {
            return Kind::Copied;
        }
        let has = |c: &[Class]| records.iter().any(|(_, r)| c.contains(&r.class));
        if has(&[Class::GtoC]) || (!self.cfg.interpreted_changed_only && has(&[Class::Interpreted]))
        {
            Kind::Copied
        } else if has(&[Class::HotCtoG]) {
            Kind::Hot
        } else {
            Kind::Cold
        }
    }

    fn block(&mut self, key: Key) -> &mut Block {
        let watch = self.watched.contains(&key.0);
        let now = self.now();
        self.blocks.entry(key).or_insert(Block {
            watch,
            phase: Phase::Open,
            guard: Guard::Open,
            last_write: now,
            streak: 0,
            written: false,
            since: 0,
            cold_kind: false,
        })
    }

    /// The guard a block should have now.
    fn wanted_guard(&self, key: Key, b: &Block) -> Guard {
        if !self.on_card_parts(block_phys(key)).is_empty() {
            return Guard::NoAccess;
        }
        // The kernel is writing there (a file read into title memory): it cannot take our
        // faults, and a read that finds its buffer read-only fails. No guard until the
        // write ends, whatever the block's phase becomes meanwhile (a submission that
        // uses the block would guard it again).
        if self.under_kernel_write(key) {
            return Guard::Open;
        }
        match b.phase {
            Phase::Open => Guard::Open,
            Phase::Guarded | Phase::Armed | Phase::Cold => Guard::ReadOnly,
        }
    }

    /// Whether a kernel write begun and not ended ([`Mem::kernel_write_begin`]) covers
    /// bytes of the block, through any view of it.
    fn under_kernel_write(&self, key: Key) -> bool {
        !self.kernel.is_empty()
            && self
                .space
                .views_of(block_phys(key))
                .iter()
                .any(|(va, _)| self.kernel.values().any(|k| k.overlaps(*va)))
    }

    /// The parts of `phys` left on the card.
    fn on_card_parts(&self, phys: PhysSpan) -> Vec<Span> {
        self.on_card.get(&phys.backing).map_or_else(Vec::new, |m| {
            m.overlapping(phys.span)
                .into_iter()
                .map(|(s, ())| s)
                .collect()
        })
    }

    /// Lands the bytes left on the card in `phys` (from the card's current copy) and
    /// reclassifies them for the access that needed them (`None`: our own call).
    fn land_on_card(&mut self, phys: PhysSpan, access: Option<bool>) -> Result<(), MemError> {
        let parts = self.on_card_parts(phys);
        if parts.is_empty() {
            return Ok(());
        }
        // A later write in flight over them changes the card's copy: wait for it first.
        let need = parts
            .iter()
            .filter_map(|&s| self.last_writer(PhysSpan::new(phys.backing, s)))
            .max();
        if let Some(fence) = need {
            self.retire(fence)?;
        }
        let parts = self.on_card_parts(phys);
        if let (true, Some(first), Some(last)) = (parts.len() > 1, parts.first(), parts.last())
            && last.end - first.start <= ONE_READ
        {
            return self.land_on_card_together(phys, &parts, access);
        }
        for part in parts {
            let piece = PhysSpan::new(phys.backing, part);
            let t = Instant::now();
            let mut buf = vec![0; buffer_len(&self.title, part.len())];
            self.card.read_now(piece, &mut buf)?;
            self.stats.card_reads_now += 1;
            if let Some(m) = self.on_card.get_mut(&phys.backing) {
                m.remove(part);
            }
            self.write_title(piece, &buf)?;
            self.ranges
                .book_mut()
                .note_copy_out(piece, t.elapsed().as_nanos() as u64);
            self.stats.landed_on_fault += part.len();
            match access {
                Some(false) => {
                    self.ranges.observe(piece, Seen::CpuRead);
                }
                Some(true) => {
                    self.ranges.observe(piece, Seen::CpuWrote { streak: 1 });
                }
                None => {}
            }
        }
        for key in keys_of(phys) {
            self.apply_guard(key);
        }
        Ok(())
    }

    /// [`land_on_card`](Self::land_on_card) of the runs `parts` (sorted, disjoint, within
    /// [`ONE_READ`]) of `phys`'s backing: one read of the card's copy over all of them,
    /// then the runs written together ([`write_title_parts`](Self::write_title_parts)).
    /// Each read of the card now waits for the card: a fault on a block the card left in
    /// hundreds of small runs read them one by one, a frame's time each, under `mem`'s
    /// lock (a video stalled while a world started loading).
    fn land_on_card_together(&mut self, phys: PhysSpan, parts: &[Span], access: Option<bool>) -> Result<(), MemError> {
        let (Some(first), Some(last)) = (parts.first(), parts.last()) else {
            return Ok(());
        };
        let t = Instant::now();
        let over = PhysSpan::new(phys.backing, Span::new(first.start, last.end));
        let mut buf = self.buffers.take(buffer_len(&self.title, over.span.len()));
        if let Err(e) = self.card.read_now(over, &mut buf) {
            self.buffers.give(buf);
            return Err(e);
        }
        self.stats.card_reads_now += 1;
        if let Some(m) = self.on_card.get_mut(&phys.backing) {
            for &p in parts {
                m.remove(p);
            }
        }
        // `buf` is the card's whole copy now.
        let written = self.write_title_parts(None, over, &buf, parts);
        self.buffers.give(buf);
        written?;
        self.ranges.book_mut().note_copy_out_parts(phys.backing, parts, t.elapsed().as_nanos() as u64);
        for &part in parts {
            let piece = PhysSpan::new(phys.backing, part);
            self.stats.landed_on_fault += part.len();
            match access {
                Some(false) => {
                    self.ranges.observe(piece, Seen::CpuRead);
                }
                Some(true) => {
                    self.ranges.observe(piece, Seen::CpuWrote { streak: 1 });
                }
                None => {}
            }
        }
        for key in keys_of(phys) {
            self.apply_guard(key);
        }
        Ok(())
    }

    /// Forgets bytes left on the card over `phys`: newer bytes are in title memory.
    fn drop_on_card(&mut self, phys: PhysSpan) {
        if let Some(m) = self.on_card.get_mut(&phys.backing) {
            m.remove(phys.span);
        }
        for key in keys_of(phys) {
            self.apply_guard(key);
        }
    }

    /// Our own code reads `span` (descriptors, indirect arguments, a capture): the newest
    /// bytes, from the card's copy where the card holds them. Nothing lands, no fault is
    /// taken, no class changes.
    pub fn read_current(&mut self, span: Span, out: &mut [u8]) -> Result<(), MemError> {
        let pieces = self.space.resolve(span)?;
        if out.len() as u64 != span.len() {
            return Err(MemError::Unmapped(span));
        }
        let need = pieces
            .iter()
            .filter_map(|&(_, p)| self.last_writer(p))
            .max();
        if let Some(fence) = need {
            // Waits for the card; what it wrote may land or stay there, as its class says.
            self.retire(fence)?;
        }
        for (va, phys) in pieces {
            let at = (va.start - span.start) as usize;
            let dst = &mut out[at..at + phys.span.len() as usize];
            self.title.read(va.start, phys, dst)?;
            for part in self.on_card_parts(phys) {
                let from = (part.start - phys.span.start) as usize;
                self.card.read_now(
                    PhysSpan::new(phys.backing, part),
                    &mut dst[from..from + part.len() as usize],
                )?;
                self.stats.card_reads += part.len();
            }
        }
        Ok(())
    }

    /// For `desc`: the parts of `within` written since the last call that covered them
    /// (by the CPU, the kernel or the card, or whose mapping changed), in address order;
    /// they are forgotten once given. Parts not mapped are given as written (a read there
    /// fails). The first call gives all of `within`.
    ///
    /// Writes are learnt the way the copies to the card learn them: write-watch is asked
    /// for the blocks under `within`; a guarded block's writes faulted already; a block
    /// with neither is given whole. Granularity: the OS page with write-watch, the 64 KiB
    /// block without.
    pub fn interpreted_written(&mut self, within: Span) -> Vec<Span> {
        self.written_for(Watcher::Desc, within)
    }

    /// [`interpreted_written`](Self::interpreted_written) for any [`Watcher`]: each is
    /// given the writes since its own last call, apart from the others.
    pub fn written_for(&mut self, who: Watcher, within: Span) -> Vec<Span> {
        if within.is_empty() {
            return Vec::new();
        }
        let mut keys: Vec<Key> = self
            .space
            .mapped(within)
            .into_iter()
            .flat_map(|(_, phys)| keys_of(phys))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        #[cfg(test)]
        if self.per_block_asks {
            for key in keys {
                self.learn_writes(key);
            }
            let seen = &mut self.seen[who as usize];
            let out = seen.gaps(within);
            seen.insert(within, ());
            return out;
        }
        // Write-watch is asked once per run of adjacent watched blocks of a backing (one
        // question per view piece of the run), not once per block and view: the same
        // pages are taken and reset, and each block learns what was written in it, in the
        // same order as block by block.
        let mut i = 0;
        while i < keys.len() {
            let key = keys[i];
            if !self.block(key).watch {
                self.learn_writes(key);
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < keys.len()
                && keys[j].0 == key.0
                && keys[j].1 == keys[j - 1].1 + 1
                && self.block(keys[j]).watch
            {
                j += 1;
            }
            self.learn_watched_run(&keys[i..j]);
            i = j;
        }
        let seen = &mut self.seen[who as usize];
        let out = seen.gaps(within);
        seen.insert(within, ());
        out
    }

    /// Learns the CPU writes to a block that are not known yet, outside a use by the card
    /// (what [`sync_block`](Self::sync_block) does first, without its count of uses).
    fn learn_writes(&mut self, key: Key) {
        let b = *self.block(key);
        if b.watch {
            if self.ask(key) {
                self.saw_write(key, block_phys(key), false);
            }
        } else if !b.guard.blocks(true) {
            // Writable and unwatched: anything may have been written. A block of the cold
            // machine is guarded from now on (as its next use would), so the writes after
            // this call fault instead of being guessed again.
            self.stale(block_phys(key));
            if b.phase == Phase::Open && self.kind(key) == Kind::Cold {
                self.block(key).phase = Phase::Guarded;
                self.apply_guard(key);
            }
        }
    }

    /// For `desc`: reads title memory at `at` as the title would read it now (the card's
    /// copy where bytes were left there), with no fault and no change of class; false if
    /// a byte is not mapped. It waits for card writes in flight over the bytes.
    pub fn read_unfaulting(&mut self, at: Addr, out: &mut [u8]) -> bool {
        let Some(span) = Span::at(at, out.len() as u64) else {
            return false;
        };
        self.read_current(span, out).is_ok()
    }

    /// Puts the block's guard on every view of it, if it changed.
    fn apply_guard(&mut self, key: Key) {
        let Some(b) = self.blocks.get(&key) else {
            return;
        };
        let want = self.wanted_guard(key, b);
        if want == b.guard {
            return;
        }
        for (va, phys) in self.space.views_of(block_phys(key)) {
            self.os.set_guard(va, want);
            if want != Guard::Open {
                self.stats.guarded_bytes += va.len();
                self.ranges.book_mut().note_watched(phys);
            }
        }
        if let Some(b) = self.blocks.get_mut(&key) {
            b.guard = want;
        }
    }

    /// Puts the guards of the blocks under `va` (a view just mapped, or whose protection
    /// the title just changed) on that view.
    fn guard_new_view(&mut self, va: Span, phys: PhysSpan) {
        for key in keys_of(phys) {
            let Some(b) = self.blocks.get(&key) else {
                continue;
            };
            if b.guard == Guard::Open {
                continue;
            }
            let guard = b.guard;
            if let Some(part) = block_phys(key).span.intersect(phys.span) {
                let at = va.start + (part.start - phys.span.start);
                self.os.set_guard(Span::new(at, at + part.len()), guard);
                self.stats.guarded_bytes += part.len();
                self.ranges
                    .book_mut()
                    .note_watched(PhysSpan::new(phys.backing, part));
            }
        }
    }

    /// [`learn_writes`](Self::learn_writes) for `run`, adjacent watched blocks of one
    /// backing in order: write-watch is asked once per view piece of the whole run (pieces
    /// that touch, in address and in the backing, are asked as one: a watched backing is
    /// one private allocation), then each block, in order, marks stale what was written in
    /// it and is seen written if anything was, as [`ask`](Self::ask) would per block.
    fn learn_watched_run(&mut self, run: &[Key]) {
        let (Some(&first), Some(&last)) = (run.first(), run.last()) else {
            return;
        };
        let whole = PhysSpan::new(
            first.0,
            Span::new(first.1 * PAGE_64K, (last.1 + 1) * PAGE_64K),
        );
        let mut pieces: Vec<(Span, PhysSpan)> = Vec::new();
        for (va, phys) in self.space.views_of(whole) {
            match pieces.last_mut() {
                Some((lva, lphys))
                    if lva.end == va.start
                        && lphys.backing == phys.backing
                        && lphys.span.end == phys.span.start =>
                {
                    lva.end = va.end;
                    lphys.span.end = phys.span.end;
                }
                _ => pieces.push((va, phys)),
            }
        }
        let asked: Vec<(Span, PhysSpan, Vec<Span>)> = pieces
            .into_iter()
            .map(|(va, phys)| (va, phys, self.os.take_written(va)))
            .collect();
        self.stats.watch_asks += asked.len() as u64;
        self.stats.watch_blocks += run.len() as u64;
        count_watch(asked.len() as u64, run.len() as u64);
        for &key in run {
            let block = block_phys(key);
            let mut any = false;
            for (va, phys, written) in &asked {
                let Some(part) = phys.span.intersect(block.span) else {
                    continue;
                };
                let at = va.start + (part.start - phys.span.start);
                let bva = Span::new(at, at + part.len());
                self.stats.watch_asked_bytes += bva.len();
                self.ranges
                    .book_mut()
                    .note_watched(PhysSpan::new(phys.backing, part));
                for w in written {
                    let Some(w) = w.intersect(bva) else { continue };
                    let start = phys.span.start + (w.start - va.start);
                    self.stale(PhysSpan::new(
                        phys.backing,
                        Span::new(start, start + w.len()),
                    ));
                    any = true;
                }
            }
            if any {
                self.saw_write(key, block, false);
            }
        }
    }

    /// Asks write-watch about the block; marks what was written stale. Whether anything
    /// was.
    fn ask(&mut self, key: Key) -> bool {
        let mut any = false;
        let views = self.space.views_of(block_phys(key));
        self.stats.watch_blocks += 1;
        count_watch(views.len() as u64, 1);
        for (va, phys) in views {
            self.stats.watch_asks += 1;
            self.stats.watch_asked_bytes += va.len();
            self.ranges.book_mut().note_watched(phys);
            for w in self.os.take_written(va) {
                let start = phys.span.start + (w.start - va.start);
                self.stale(PhysSpan::new(
                    phys.backing,
                    Span::new(start, start + w.len()),
                ));
                any = true;
            }
        }
        any
    }

    /// A CPU write to the block was seen (`phys`: what is known written).
    fn saw_write(&mut self, key: Key, phys: PhysSpan, reclassify: bool) {
        let now = self.now();
        let b = self.block(key);
        b.last_write = now;
        b.written = true;
        let streak = b.streak + 1;
        if reclassify || streak >= HOT_STREAK {
            self.ranges.observe(phys, Seen::CpuWrote { streak });
        }
    }

    /// Protects a quiet block, asks write-watch once more, and makes it cold unless that
    /// last ask found a write.
    fn arm(&mut self, key: Key) {
        self.stats.armed += 1;
        self.block(key).phase = Phase::Armed;
        self.apply_guard(key);
        let watch = self.blocks.get(&key).is_some_and(|b| b.watch);
        #[cfg(test)]
        let watch = watch && !self.skip_once_more;
        if watch && self.ask(key) {
            // Written between the last ask and the protection: not quiet after all.
            self.stats.armed_caught += 1;
            self.saw_write(key, block_phys(key), false);
            self.block(key).phase = Phase::Open;
            self.apply_guard(key);
            return;
        }
        self.block(key).phase = Phase::Cold;
        self.ranges.observe(block_phys(key), Seen::Quiet);
    }

    /// Brings what `mem` knows of a block's writes up to date before the card uses it.
    fn sync_block(&mut self, key: Key) {
        let started = Instant::now();
        let existed = self.blocks.get(&key).copied();
        let now = self.now();
        let kind = self.kind(key);
        let quiet = self.cfg.quiet_epochs;
        let b = *self.block(key);
        let caught = self.stats.armed_caught;
        let mut look = BlockLook::Clean;
        match kind {
            Kind::Copied => {
                count_stage(3, PAGE_64K);
                let why = if self.ranges.book().records(block_phys(key)).is_empty() {
                    Unasked::CopiedNoClass
                } else {
                    Unasked::CopiedByClass
                };
                self.unasked_now.push((key, why));
                self.stale(block_phys(key));
                self.block(key).phase = Phase::Open;
                look = BlockLook::StaleUnread;
            }
            Kind::Hot => {
                if b.phase != Phase::Open {
                    // Writes were faulting while it was guarded; from now on write-watch
                    // (or nothing) tells.
                    self.block(key).phase = Phase::Open;
                }
                if !b.watch {
                    count_stage(4, PAGE_64K);
                    let why = match key.0 {
                        Backing::Private(_) => Unasked::HotUnwatchedPrivate,
                        Backing::Pages | Backing::Section(_) => Unasked::HotUnwatchedShared,
                    };
                    self.unasked_now.push((key, why));
                    self.stale(block_phys(key));
                    look = BlockLook::StaleUnread;
                } else if now.0 - b.last_write.0 >= quiet {
                    self.arm(key);
                } else if self.ask(key) {
                    self.saw_write(key, block_phys(key), false);
                    look = BlockLook::Written;
                }
            }
            Kind::Cold => match b.phase {
                Phase::Open if b.watch => {
                    if now.0 - b.last_write.0 >= quiet {
                        self.arm(key);
                    } else if self.ask(key) {
                        self.saw_write(key, block_phys(key), false);
                        look = BlockLook::Written;
                    }
                }
                Phase::Open => {
                    // No write-watch: guard it from now on; what was written while it was
                    // open is not known, so all of it is stale.
                    count_stage(4, PAGE_64K);
                    self.unasked_now.push((key, Unasked::ColdFirstGuard));
                    self.stale(block_phys(key));
                    self.block(key).phase = Phase::Guarded;
                    look = BlockLook::StaleUnread;
                }
                Phase::Guarded => {
                    if now.0 - b.last_write.0 >= quiet {
                        self.block(key).phase = Phase::Cold;
                        self.ranges.observe(block_phys(key), Seen::Quiet);
                    }
                }
                Phase::Armed | Phase::Cold => {}
            },
        }
        if self.stats.armed_caught > caught {
            // Arming asked once more and found a write.
            look = BlockLook::Written;
        }
        self.stats.block_syncs += 1;
        crate::sync_count::block(look);
        self.apply_guard(key);
        let b = self.block(key);
        b.streak = if b.written { b.streak + 1 } else { 0 };
        b.written = false;
        b.cold_kind = kind == Kind::Cold;
        let after = *b;
        b.since = 0;
        let reason = Self::look_reason(existed, &after, look);
        self.stats.looks_by_reason[reason as usize] += 1;
        crate::unchanged_count::look(reason, started.elapsed());
    }

    /// Why a block sync was needed: the first reason that holds, from the block `before`
    /// it (`None`: its first look), `after` it, and what it found
    /// ([`crate::unchanged_count`]).
    fn look_reason(before: Option<Block>, after: &Block, look: BlockLook) -> LookReason {
        let Some(before) = before else {
            return LookReason::First;
        };
        if look == BlockLook::StaleUnread {
            LookReason::Unwatched
        } else if look == BlockLook::Written || before.written {
            LookReason::Written
        } else if before.since & SINCE_FAULTED != 0 {
            LookReason::Faulted
        } else if before.since & SINCE_LANDED != 0 {
            LookReason::LandedIn
        } else if before.phase != after.phase || before.guard != after.guard || before.streak != after.streak {
            LookReason::PhaseDue
        } else {
            LookReason::Nothing
        }
    }

    /// Whether a look at `b` would change nothing ([`Config::block_stamps`]): cold and
    /// guarded read-only, its class cold at its last look and unchanged since, no write,
    /// fault or landing since. Such a look finds the class cold, the phase cold (nothing
    /// to do), the guard it has, and no write to count.
    const fn steady(b: &Block) -> bool {
        matches!(b.phase, Phase::Cold)
            && matches!(b.guard, Guard::ReadOnly)
            && b.cold_kind
            && !b.written
            && b.streak == 0
            && b.since == 0
    }

    /// Marks the blocks whose class changed since the last call ([`SINCE_CLASS`]): every
    /// change of class is a transition in the book.
    fn mark_class_changes(&mut self) {
        let all = self.ranges.transitions();
        let seen = all.len();
        for t in all.get(self.class_seen..).unwrap_or_default() {
            let first = t.phys.span.start / PAGE_64K;
            let end = t.phys.span.end.div_ceil(PAGE_64K);
            for (_, b) in self.blocks.range_mut((t.phys.backing, first)..(t.phys.backing, end)) {
                b.since |= SINCE_CLASS;
            }
        }
        self.class_seen = seen;
    }

    /// Something landed in `phys` (our own write into title memory): noted on its blocks
    /// for the census of looks.
    fn count_landed_blocks(&mut self, phys: PhysSpan) {
        for key in keys_of(phys) {
            if let Some(b) = self.blocks.get_mut(&key) {
                b.since |= SINCE_LANDED;
            }
        }
    }

    /// [`count_landed_blocks`](Self::count_landed_blocks) for sorted runs of one backing, once per block.
    fn count_landed_runs(&mut self, backing: Backing, runs: &[Span]) {
        let mut last = None;
        for r in runs.iter().filter(|r| !r.is_empty()) {
            let (first, end) = (r.start / PAGE_64K, (r.end - 1) / PAGE_64K);
            for i in first.max(last.map_or(0, |l: u64| l + 1))..=end {
                if let Some(b) = self.blocks.get_mut(&(backing, i)) {
                    b.since |= SINCE_LANDED;
                }
            }
            last = Some(last.map_or(end, |l: u64| l.max(end)));
        }
    }

    /// The fault handler's entry: the title's CPU faulted at `at` (`write`: on a write).
    /// Returns whether the fault was ours (then the access is retried); an access our
    /// guards do not refuse is the title's own fault.
    pub fn fault(&mut self, at: Addr, write: bool) -> Result<bool, MemError> {
        let Some((va, m)) = self.space.mapping_at(at) else {
            // An address no view maps, on a page a view of a guarded block shares (an
            // allocation smaller than a page, beside the bytes it leaves out): the guard is
            // the page's, so the fault is the blocks' on that page, answered as theirs.
            // Passed on, the title died on its own bytes.
            let page = at & !(OS_PAGE_BYTES - 1);
            let mut answered = false;
            for (va, _) in self.space.mapped(Span::new(page, page + OS_PAGE_BYTES)) {
                if self.space.mapping_at(va.start).is_some() && self.fault(va.start, write)? {
                    answered = true;
                }
            }
            return Ok(answered);
        };
        let off = m.offset + (at - va.start);
        let key = (m.backing, off / PAGE_64K);
        let Some(b) = self.blocks.get(&key).copied() else {
            return Ok(false);
        };
        if !b.guard.blocks(write) {
            return Ok(false);
        }
        self.stats.faults += 1;
        self.block(key).since |= SINCE_FAULTED;
        self.ranges.book_mut().note_fault(block_phys(key));
        // Bytes left on the card land in full: every run of them this block touches.
        let runs: Vec<Span> = self.on_card.get(&key.0).map_or_else(Vec::new, |m| {
            m.overlapping(block_phys(key).span)
                .into_iter()
                .filter_map(|(part, ())| m.get(part.start).map(|(run, ())| run))
                .collect()
        });
        // All of them in one landing (one read of the card where they lie close).
        if let (Some(first), Some(last)) = (runs.first(), runs.last()) {
            self.land_on_card(PhysSpan::new(key.0, Span::new(first.start, last.end)), Some(write))?;
        }
        if write && b.phase != Phase::Open {
            let cold = b.phase == Phase::Cold;
            if cold {
                self.stats.reopened += 1;
            }
            self.block(key).phase = Phase::Open;
            if !b.watch {
                // Unguarded until its next use: whatever is written meanwhile is unseen.
                self.stale(block_phys(key));
            }
            self.saw_write(key, block_phys(key), cold);
        }
        self.apply_guard(key);
        Ok(true)
    }

    /// A write by the kernel or a `DirectStorage` queue into `phys`: stale, and seen as a
    /// CPU write (it reclassifies a cold block).
    fn kernel_touched(&mut self, phys: PhysSpan) {
        self.stale(phys);
        for key in keys_of(phys) {
            let cold = self
                .blocks
                .get(&key)
                .is_some_and(|b| b.phase == Phase::Cold);
            if self.blocks.contains_key(&key) {
                let part = block_phys(key)
                    .span
                    .intersect(phys.span)
                    .map_or(phys, |s| PhysSpan::new(phys.backing, s));
                self.saw_write(key, part, cold);
            }
        }
    }

    /// Opens the guarded blocks under `phys` (the kernel is about to write there).
    fn open_for_kernel(&mut self, phys: PhysSpan) {
        for key in keys_of(phys) {
            if let Some(b) = self.blocks.get(&key)
                && b.phase != Phase::Open
            {
                self.block(key).phase = Phase::Open;
                if !self.blocks[&key].watch {
                    self.stale(block_phys(key));
                }
                self.apply_guard(key);
            }
        }
    }

    fn forget_blocks(&mut self, phys: PhysSpan) {
        self.epoch_undone(Change::Forget);
        let keys: Vec<Key> = keys_of(phys).collect();
        for key in keys {
            self.blocks.remove(&key);
            self.unasked_last.remove(&key);
        }
        self.stale(phys);
    }

    fn forget_backing(&mut self, backing: Backing) {
        self.epoch_undone(Change::Forget);
        self.ranges
            .forget(PhysSpan::new(backing, Span::new(0, u64::MAX)));
        self.card
            .forget(PhysSpan::new(backing, Span::new(0, u64::MAX)));
        self.in_flight.remove(&backing);
        self.landed_lately.retain(|l| l.over.backing != backing);
        self.fresh.remove(&backing);
        self.kept_by.remove(&backing);
        self.on_card.remove(&backing);
        self.blocks.retain(|k, _| k.0 != backing);
        self.unasked_last.retain(|k, _| k.0 != backing);
        self.watched.remove(&backing);
        self.mapped_at.remove(&backing);
    }

    // --- Copies -------------------------------------------------------------------------

    /// Copies the parts of `phys` (reached at `va`) that are neither fresh nor covered by
    /// a GPU write in flight.
    fn copy_in(&mut self, va: Addr, phys: PhysSpan, staging: &mut Staging) -> Result<(), MemError> {
        let _reads = InCopyIn::enter();
        // What not to copy: in flight, kept on the card, fresh. Its gaps by one sorted
        // sweep (`uncovered`), not a map built piece by piece: the pieces are thousands
        // for a range a whole heap's works read.
        let mut skip: Vec<Span> = Vec::new();
        let mut in_flight = 0;
        if let Some(m) = self.in_flight.get(&phys.backing) {
            for (s, _) in m.overlapping(phys.span) {
                in_flight += s.len();
                skip.push(s);
            }
        }
        self.stats.kept_on_card += in_flight;
        skip.extend(self.on_card_parts(phys));
        // What is skipped though it is not fresh (in flight, left on the card).
        let held = skip.clone();
        // Fresh is on the card for every queue: the backend runs every staging's copies on
        // one upload queue, in the order they are staged, and a submission's queue waits for
        // its copies there.
        if let Some(m) = self.fresh.get(&phys.backing) {
            skip.extend(m.overlapping(phys.span).into_iter().map(|(s, ())| s));
        }
        let parts = crate::span::uncovered(phys.span, &mut skip);
        let mut i = 0;
        while i < parts.len() {
            // The parts that lie within `READ_TOGETHER` of this one: read from the title
            // in one go, and each copied out of that read. The same bytes are staged (not
            // the fresh ones between them, nor what is in flight or left on the card).
            let mut j = i + 1;
            while j < parts.len() && parts[j].end - parts[i].start <= READ_TOGETHER {
                j += 1;
            }
            let group = &parts[i..j];
            i = j;
            let over = Span::new(group[0].start, group[group.len() - 1].end);
            let t = Instant::now();
            let mut together: Option<Vec<u8>> = None;
            if group.len() > 1 && self.title.carries_bytes() {
                let mut buf = self.buffers.take(over.len() as usize);
                let at = va + (over.start - phys.span.start);
                // A page between the parts may not be readable (left on the card: no
                // access): then each part is read alone.
                if self.title.read(at, PhysSpan::new(phys.backing, over), &mut buf).is_ok() {
                    self.stats.title_reads += 1;
                    count_copy_in(1, 1);
                    count_copy_in(2, over.len());
                    together = Some(buf);
                } else {
                    self.buffers.give(buf);
                }
            }
            if let Some(buf) = together {
                // Read together: the bookkeeping once for the group too (a part each, it
                // took more of a submission than the reads once those were one).
                let mut bytes = 0;
                let between_held = held.iter().any(|h| h.start < over.end && over.start < h.end);
                let join = !between_held;
                // The piece being put together: parts no farther apart than `STAGE_GAP`.
                let mut piece: Option<Span> = None;
                let put = |staging: &mut Staging, s: Span| {
                    let from = (s.start - over.start) as usize;
                    staging.push(PhysSpan::new(phys.backing, s), &buf[from..from + s.len() as usize]);
                    count_copy_in(3, 1);
                };
                for &part in group {
                    bytes += part.len();
                    match &mut piece {
                        Some(p) if join && part.start - p.end <= STAGE_GAP => {
                            count_copy_in(4, part.start - p.end);
                            p.end = part.end;
                        }
                        _ => {
                            if let Some(p) = piece.replace(part) {
                                put(staging, p);
                            }
                        }
                    }
                }
                if let Some(p) = piece {
                    put(staging, p);
                }
                self.buffers.give(buf);
                self.ranges.book_mut().note_copy_in_parts(phys.backing, group, t.elapsed().as_nanos() as u64);
                self.stats.bytes_in += bytes;
                count_stage(0, bytes);
                count_copy_in(0, group.len() as u64);
                // Between the parts lies only what was skipped: where all of that is
                // fresh, the parts and it are one fresh run (one insert, and the map
                // keeps one piece where it held one a part); where some of it is in
                // flight or left on the card, each part alone.
                if between_held {
                    for &part in group {
                        self.make_fresh(PhysSpan::new(phys.backing, part));
                    }
                } else {
                    self.make_fresh(PhysSpan::new(phys.backing, over));
                }
                continue;
            }
            for &part in group {
                let piece = PhysSpan::new(phys.backing, part);
                let at = va + (part.start - phys.span.start);
                let t = Instant::now();
                // Read straight into the staging (a kept buffer: `Buffers`).
                let title = &mut self.title;
                let read = staging.push_with(piece, buffer_len(title, part.len()), |out| title.read(at, piece, out));
                self.stats.title_reads += 1;
                count_copy_in(1, 1);
                count_copy_in(2, part.len());
                read?;
                self.ranges
                    .book_mut()
                    .note_copy_in(piece, t.elapsed().as_nanos() as u64);
                self.stats.bytes_in += part.len();
                count_stage(0, part.len());
                count_copy_in(0, 1);
                count_copy_in(3, 1);
                self.make_fresh(piece);
            }
        }
        Ok(())
    }

    /// For the census of copies ([`crate::copy_in_count`], log only): each block this
    /// submission made stale unasked is compared with what was staged from it at its last
    /// such use, by a hash of the bytes staged from it (summed over its parts). A block
    /// with nothing staged (all of it in flight or left on the card) is not compared, and
    /// keeps its last hash.
    fn compare_unasked(&mut self, staging: &Staging) {
        if self.unasked_now.is_empty() {
            return;
        }
        let started = Instant::now();
        let mut sums: HashMap<Key, (Unasked, u64, bool)> =
            self.unasked_now.drain(..).map(|(key, why)| (key, (why, 0, false))).collect();
        for (to, bytes) in staging.slices() {
            // A staging with no bytes (the sides keep versions) has nothing to compare.
            if bytes.len() as u64 != to.span.len() {
                continue;
            }
            for key in keys_of(to) {
                let Some((_, sum, any)) = sums.get_mut(&key) else {
                    continue;
                };
                let Some(part) = block_phys(key).span.intersect(to.span) else {
                    continue;
                };
                let from = (part.start - to.span.start) as usize;
                *sum = sum.wrapping_add(hash_part(part.start, &bytes[from..from + part.len() as usize]));
                *any = true;
            }
        }
        let mut by = [[0u64; 3]; Unasked::COUNT];
        for (key, (why, sum, any)) in sums {
            let row = &mut by[why as usize];
            row[0] += 1;
            if !any {
                continue;
            }
            if let Some(last) = self.unasked_last.insert(key, sum) {
                row[1] += 1;
                row[2] += u64::from(last == sum);
            }
        }
        for (total, counts) in self.stats.unasked.iter_mut().zip(by) {
            for (t, n) in total.iter_mut().zip(counts) {
                *t += n;
            }
        }
        crate::copy_in_count::unasked(&by, started.elapsed());
    }

    /// Lands `phys` as submission `fence` left it.
    fn land(&mut self, fence: Fence, phys: PhysSpan) -> Result<(), MemError> {
        let t = Instant::now();
        let before = crate::landing::totals();
        let mut buf = self.buffers.take(buffer_len(&self.title, phys.span.len()));
        let read = Instant::now();
        self.card.read_back(fence, phys, &mut buf)?;
        count_since(&LAND_READ_NS, read);
        let written = self.write_title(phys, &buf);
        self.buffers.give(buf);
        written?;
        // Newer than anything left on the card there.
        self.drop_on_card(phys);
        self.ranges
            .book_mut()
            .note_copy_out(phys, t.elapsed().as_nanos() as u64);
        crate::landing::landed(fence, phys, phys.span.len(), &before, t.elapsed());
        Ok(())
    }

    /// Writes card bytes into title memory, once per physical byte, through the views
    /// that show it (our own write: it takes no guard and is no title write).
    fn write_title(&mut self, phys: PhysSpan, buf: &[u8]) -> Result<(), MemError> {
        let mut done: RangeMap<()> = RangeMap::new();
        for (va, piece) in self.space.views_of(phys) {
            for part in done.gaps(piece.span) {
                let from = (part.start - phys.span.start) as usize;
                let at = va.start + (part.start - piece.span.start);
                let bytes = part_of(buf, from, part.len());
                let writing = Instant::now();
                let w = self.title.write(at, PhysSpan::new(phys.backing, part), bytes);
                count_since(&LAND_WRITE_NS, writing);
                w?;
                done.insert(part, ());
            }
        }
        let landed: u64 = done.pieces().map(|(s, ())| s.len()).sum();
        for (s, ()) in done.pieces() {
            self.make_fresh(PhysSpan::new(phys.backing, s));
            self.count_landed_blocks(PhysSpan::new(phys.backing, s));
        }
        self.stats.bytes_out += landed;
        self.stats.unlandable += phys.span.len() - landed;
        Ok(())
    }

    /// The bytes of label `target` (submission `fence`) that a later submission, still in
    /// flight, took over: landed now from the label's value.
    fn land_label_under_later(&mut self, fence: Fence, target: PhysSpan) -> Result<(), MemError> {
        let later: Vec<Span> = self
            .in_flight
            .get(&target.backing)
            .map_or_else(Vec::new, |m| {
                m.overlapping(target.span)
                    .into_iter()
                    .filter(|&(_, f)| f > fence)
                    .map(|(s, _)| s)
                    .collect()
            });
        for span in later {
            self.land(fence, PhysSpan::new(target.backing, span))?;
        }
        Ok(())
    }

    /// Lands passed submissions in fence order, up to the first one a lock holds back.
    /// One not passed yet does not hold back later ones that passed on their own queue
    /// ([`Mem::retire_one`]): bytes both wrote stay with the later one (`in_flight`).
    fn land_passed(&mut self) -> Result<(), MemError> {
        if self.steps.every_point {
            while self.land_passed_steps(&|| true)? {}
            Ok(())
        } else {
            self.land_passed_steps(&|| false).map(|_| ())
        }
    }

    /// The next submission [`land_passed`](Self::land_passed) lands: the first passed
    /// one (in fence order, or alone on its queue), unless a lock holds it back.
    fn next_passed(&self) -> Option<usize> {
        for (i, p) in self.pending.iter().enumerate() {
            if p.fence > self.passed && !self.passed_alone.contains(&p.fence) {
                continue;
            }
            if p.targets.iter().any(|&t| self.locked(t)) {
                return None;
            }
            return Some(i);
        }
        None
    }

    /// [`land_passed`](Self::land_passed), in parts ([`LandSteps`]): the landing under
    /// way first, then the passed submissions in fence order. True when it stopped
    /// for `pause` with landing left ([`Landing`]; the next call goes on with it). It
    /// may stop between two submissions, between two write targets, between two pieces
    /// of a write target, and between two parts of a piece's runs; never inside a
    /// part, nor once a submission's labels begin (they land after all its data, with
    /// no stop between them).
    fn land_passed_steps(&mut self, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        loop {
            let mut landing = if let Some(landing) = self.landing.take() {
                landing
            } else {
                let Some(i) = self.next_passed() else { break };
                let Some(sub) = self.pending.remove(i) else { break };
                self.passed_alone.remove(&sub.fence);
                self.census_at_retire(&sub);
                self.stale_unowned(&sub);
                Landing { sub, done: Vec::new(), target: 0, runs: None }
            };
            // An error ends the landing (its submission is out of `pending` already).
            if self.land_some(&mut landing, pause)? {
                self.landing = Some(landing);
                return Ok(true);
            }
            self.card.release(landing.sub.fence);
            if self.next_passed().is_some() && pause() {
                return Ok(true);
            }
        }
        if !self.landed_lately.is_empty() {
            let oldest = self.pending.front().map(|p| p.fence);
            self.landed_lately.retain(|l| oldest.is_some_and(|f| f <= l.upto));
        }
        Ok(false)
    }

    /// A call that needs what a stopped landing still has to land: the landing goes to its
    /// end first (no stop). Nothing when no landing stopped.
    fn finish_landing(&mut self) -> Result<(), MemError> {
        if self.landing.is_some() {
            self.land_passed_steps(&|| false)?;
        }
        Ok(())
    }

    /// [`finish_landing`](Self::finish_landing) if what it still has to land lies in
    /// `phys` (its bytes are in flight there, under its fence or a later one that took
    /// them over).
    fn finish_landing_over(&mut self, phys: PhysSpan) -> Result<(), MemError> {
        let over = self
            .landing
            .as_ref()
            .is_some_and(|l| self.writers(phys).iter().any(|&f| f >= l.sub.fence));
        if over { self.finish_landing() } else { Ok(()) }
    }

    /// One submission's landing ([`Landing`]), from where it stopped, target by target:
    /// its writes, then its labels. True when it stopped for `pause`.
    fn land_some(&mut self, landing: &mut Landing, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        let fence = landing.sub.fence;
        if let Some(runs) = landing.runs.as_mut() {
            if self.land_runs(runs, pause)? {
                return Ok(true);
            }
            if let Some(runs) = landing.runs.take() {
                Self::note_runs(runs);
            }
        }
        while landing.target < landing.sub.targets.len() {
            let i = landing.target;
            let target = landing.sub.targets[i];
            let label = i >= landing.sub.writes;
            let named = i < landing.sub.named;
            // Its pieces not landed yet: still in flight under this fence.
            let mine: Vec<Span> = self.in_flight.get(&target.backing).map_or_else(Vec::new, |m| {
                m.overlapping(target.span).into_iter().filter(|&(_, f)| f == fence).map(|(s, _)| s).collect()
            });
            if label {
                // A later submission still in flight whose writes cover the label
                // took its bytes in `in_flight`, but it lands only what its card
                // changed: the label, which it may never store over, lands now, when
                // its own queue passed it, and the later one's bytes over it after.
                self.land_label_under_later(fence, target)?;
            } else {
                // So does what this one's card changed under a later submission's
                // write: the title is told of this one now, and the later one lands
                // only what lies between its own copies out (this one's stores made
                // before them would never land; made between them, only at its retire).
                // Taken again when the landing goes on: `done` leaves out what it brought
                // or looked at, so only bytes a later write took over meanwhile come.
                self.land_write_under_later(fence, target, &mut landing.done)?;
            }
            let mut left = mine.len();
            let by_pieces = !self.cfg.land_by_runs && !label && self.title.carries_bytes();
            for span in mine {
                left -= 1;
                if by_pieces {
                    // By 64 KiB piece (unless `Config::land_by_runs`): each piece out of flight
                    // as it lands; the rest stay in flight under the fence when it stops.
                    let mut at = span.start;
                    while at < span.end {
                        let end = ((at / PAGE_64K + 1) * PAGE_64K).min(span.end);
                        let piece = PhysSpan::new(target.backing, Span::new(at, end));
                        at = end;
                        if let Some(m) = self.in_flight.get_mut(&target.backing) {
                            m.remove(piece.span);
                        }
                        if self.land_piece_whole(fence, piece, named)? {
                            landing.done.push(piece);
                        } else if self.land_piece_runs(fence, piece, named, landing, pause)? {
                            return Ok(true);
                        }
                        if (at < span.end || left > 0) && pause() {
                            return Ok(true);
                        }
                    }
                    continue;
                }
                let piece = PhysSpan::new(target.backing, span);
                if let Some(m) = self.in_flight.get_mut(&target.backing) {
                    m.remove(span);
                }
                if label {
                    // A label writes all its bytes.
                    self.land(fence, piece)?;
                    continue;
                }
                if self.land_piece_runs(fence, piece, named, landing, pause)? {
                    return Ok(true);
                }
                // Between two pieces: the rest are in flight as they were.
                if left > 0 && pause() {
                    return Ok(true);
                }
            }
            landing.target += 1;
            // Between two write targets; not before the labels (they follow the data at
            // once).
            if landing.target < landing.sub.writes && pause() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Lands what submission `fence`'s card changed in `piece` (out of flight already),
    /// by runs: only what the card changed, so the title's stores to the other bytes,
    /// made while it ran, stay (they are stale on the card already). True when it stopped
    /// for `pause` inside the piece's runs (`landing.runs` holds them).
    fn land_piece_runs(&mut self, fence: Fence, piece: PhysSpan, named: bool, landing: &mut Landing, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        let asked = Instant::now();
        let changed = self.card.changed(fence, piece)?;
        Split::RetireAsk.add(asked.elapsed());
        self.card_changed(fence, piece, &changed, true);
        let changed = self.without_landed_lately(fence, piece, changed)?;
        self.stats.unchanged += piece.span.len() - changed.iter().map(|s| s.len()).sum::<u64>();
        landing.done.push(piece);
        if let Some(mut runs) = self.sort_runs(fence, piece, &changed, named) {
            cut_long_runs(&mut runs.land, LAND_CHUNK_BYTES);
            if self.land_runs(&mut runs, pause)? {
                landing.runs = Some(runs);
                return Ok(true);
            }
            Self::note_runs(runs);
        }
        Ok(false)
    }

    /// Lands `piece` (at most one 64 KiB block, out of flight already) of submission
    /// `fence`'s write whole, in one pass: the card's copies of
    /// it before and after the submission compared, the changed bytes stored into title
    /// memory through each view that shows them (once per physical byte), the guard of its
    /// block looked at once, nothing booked per run. False, with nothing done, where it
    /// must go by runs ([`Config::land_by_runs`] says where); the reason is counted.
    fn land_piece_whole(&mut self, fence: Fence, piece: PhysSpan, named: bool) -> Result<bool, MemError> {
        use std::sync::atomic::Ordering::Relaxed;
        let refuse = |why: PieceWhy| {
            LAND_PIECES[why as usize].fetch_add(1, Relaxed);
            Ok(false)
        };
        // An earlier landing's bytes kept over it: its runs go by `without_landed_lately`.
        if self.landed_lately.iter().any(|l| l.by != fence && fence <= l.upto && l.over.overlaps(piece)) {
            return refuse(PieceWhy::Lately);
        }
        // Bytes left on the card there: their books go by runs.
        if !self.on_card_parts(piece).is_empty() {
            return refuse(PieceWhy::OnCard);
        }
        // Another submission in flight writes it too: what lands is kept for it
        // (`note_landed`), by runs.
        if self.pending.iter().any(|p| p.fence != fence && p.targets[..p.writes].iter().any(|t| t.overlaps(piece))) {
            return refuse(PieceWhy::Shared);
        }
        // Bytes that stay on the card (G, and S a named write leaves with lazy S).
        for (p, rec) in self.ranges.book().records(piece) {
            if rec.class == Class::G || (named && rec.class == Class::S && self.lazy_s_in(p)) {
                return refuse(PieceWhy::Stays);
            }
        }
        // Every byte shown by a view, each through one.
        let views = self.space.views_of(piece);
        let shown = shown_once(&views);
        let covered: u64 = shown.iter().flat_map(|(_, _, g)| g.iter().map(|s| s.len())).sum();
        if covered != piece.span.len() {
            return refuse(PieceWhy::Unshown);
        }
        // The card's copies, into buffers kept between pieces (the card's lock is not held
        // while title memory is written).
        let t = Instant::now();
        let before_totals = crate::landing::totals();
        let (mut parts, mut before, mut after) =
            (std::mem::take(&mut self.piece_parts), std::mem::take(&mut self.piece_before), std::mem::take(&mut self.piece_after));
        parts.clear();
        before.clear();
        after.clear();
        let asked = Instant::now();
        let got = self.card.changed_parts(fence, piece, &mut |at, b, a| {
            parts.push((at, a.len(), b.is_some()));
            if let Some(b) = b {
                before.extend_from_slice(b);
            }
            after.extend_from_slice(a);
        });
        Split::RetireAsk.add(asked.elapsed());
        let landed = match got {
            None => {
                (self.piece_parts, self.piece_before, self.piece_after) = (parts, before, after);
                return refuse(PieceWhy::Card);
            }
            Some(Err(e)) => Err(e),
            Some(Ok(())) => self.store_piece(fence, piece, &shown, &parts, &before, &after),
        };
        (self.piece_parts, self.piece_before, self.piece_after) = (parts, before, after);
        let landed = landed?;
        LAND_PIECES[PieceWhy::Whole as usize].fetch_add(1, Relaxed);
        self.stats.pieces_whole += 1;
        self.stats.unchanged += piece.span.len() - landed.min(piece.span.len());
        self.stats.bytes_out += landed;
        for key in keys_of(piece) {
            self.apply_guard(key);
        }
        let ns = t.elapsed().as_nanos() as u64;
        if landed > 0 {
            self.ranges.book_mut().note_copy_out_parts(piece.backing, &[piece.span], ns);
        }
        crate::landing::landed(fence, piece, landed, &before_totals, t.elapsed());
        crate::landing::note_target(crate::landing::TargetNote {
            fence: fence.0,
            phys: piece,
            named,
            runs: 0,
            bytes: landed,
            landed: Vec::new(),
            left: 0,
            us: t.elapsed().as_micros() as u64,
            sort_us: 0,
            land_us: t.elapsed().as_micros() as u64,
            window_runs: 0,
            os_writes: 0,
            fresh_inserts: 0,
        });
        Ok(true)
    }

    /// [`land_piece_whole`](Self::land_piece_whole)'s stores: the parts the card gave
    /// (`parts`, their bytes before and after one after the other in `before` and
    /// `after`) written into title memory through the views `shown`. The bytes changed.
    ///
    /// Freshness first: where the card cannot say what it changed, or an earlier
    /// submission still to land declared the same bytes written, they stop being fresh
    /// (as [`card_changed`](Self::card_changed) does); the others keep what they had.
    /// Where a store fails, the whole piece stops being fresh (title and card may differ
    /// there).
    fn store_piece(
        &mut self,
        fence: Fence,
        piece: PhysSpan,
        shown: &[(Span, PhysSpan, Vec<Span>)],
        parts: &[(u64, usize, bool)],
        before: &[u8],
        after: &[u8],
    ) -> Result<u64, MemError> {
        let mut whole: Vec<Span> = Vec::new();
        if self.card.changes_known(fence, piece) {
            for p in self.pending.iter().take_while(|p| p.fence < fence) {
                whole.extend(p.targets[..p.writes].iter().filter(|t| t.backing == piece.backing).filter_map(|t| t.span.intersect(piece.span)));
            }
        } else {
            whole.push(piece.span);
        }
        for w in whole {
            let n = self.fresh_bytes(PhysSpan::new(piece.backing, w));
            self.stats.stale_whole += n;
            count_stage(2, n);
            if let Some(m) = self.fresh.get_mut(&piece.backing) {
                m.remove(w);
            }
        }
        let writing = Instant::now();
        let mut first = Ok(());
        let mut changed = 0u64;
        let (mut b_at, mut a_at) = (0usize, 0usize);
        for &(at, len, known) in parts {
            let after_part = &after[a_at..a_at + len];
            a_at += len;
            let before_part = known.then(|| {
                let b = &before[b_at..b_at + len];
                b_at += len;
                b
            });
            let part = Span::new(at, at + len as u64);
            for (va, view, gaps) in shown {
                for g in gaps {
                    let Some(x) = g.intersect(part) else { continue };
                    let from = (x.start - at) as usize..(x.end - at) as usize;
                    let addr = va.start + (x.start - view.span.start);
                    let r = self.title.write_changed(
                        addr,
                        PhysSpan::new(piece.backing, x),
                        before_part.map(|b| &b[from.clone()]),
                        &after_part[from],
                    );
                    match r {
                        Ok(n) => changed += n,
                        Err(e) => {
                            if first.is_ok() {
                                first = Err(e);
                            }
                        }
                    }
                }
            }
        }
        count_since(&LAND_WRITE_NS, writing);
        if !parts.is_empty() {
            self.count_landed_blocks(piece);
        }
        if first.is_err()
            && let Some(m) = self.fresh.get_mut(&piece.backing)
        {
            m.remove(piece.span);
        }
        // `VCSTORE_MEM_CHECK_EVERY` (a diagnostic): the bytes this piece keeps fresh are
        // compared three ways, as at a retire by runs ([`check_kept`](Self::check_kept)).
        if first.is_ok() && self.cfg.check_every > 0 {
            self.check_kept(fence, piece);
        }
        first.map(|()| changed)
    }

    /// Lands `runs` from where they stopped, [`LandSteps::runs`] at a time (at most
    /// [`LAND_CHUNK_BYTES`]), in order. True when it stopped for `pause` with runs left:
    /// the bytes from the next run to the piece's end are put back in flight under the
    /// fence then (once), and each later part takes its own bytes out before it lands,
    /// landing only those still in flight under this fence or a later one (a kernel write
    /// or a free dropped the others meanwhile).
    fn land_runs(&mut self, runs: &mut LandRuns, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        let most = self.steps.runs.max(1);
        let backing = runs.piece.backing;
        while runs.next < runs.land.len() {
            let from = runs.next;
            let mut to = from;
            let mut bytes = 0;
            while to < runs.land.len() && to - from < most && (to == from || bytes < LAND_CHUNK_BYTES) {
                bytes += runs.land[to].len();
                to += 1;
            }
            runs.next = to;
            let mut part = runs.land[from..to].to_vec();
            if runs.held {
                let end = runs.land.get(to).map_or(runs.piece.span.end, |s| s.start);
                part = self.take_back(runs.fence, PhysSpan::new(backing, Span::new(runs.land[from].start, end)), &part);
            }
            let (before, fresh_before) = (crate::landing::totals(), self.stats.fresh_inserts);
            let t = Instant::now();
            let landed = self.land_parts(runs.fence, backing, &part);
            let took = t.elapsed();
            let d = crate::landing::totals().since(&before);
            runs.note.land_us += took.as_micros() as u64;
            runs.note.window_runs += d.window_runs;
            runs.note.os_writes += d.os_writes;
            runs.note.fresh_inserts += self.stats.fresh_inserts - fresh_before;
            landed?;
            if runs.next < runs.land.len() && pause() {
                if !runs.held {
                    // Taken out of flight with the whole piece before it began: nothing
                    // else ran since, so this range is free in `in_flight`.
                    let rest = Span::new(runs.land[runs.next].start, runs.piece.span.end);
                    self.in_flight.entry(backing).or_default().insert(rest, runs.fence);
                    runs.held = true;
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The runs `part` (sorted) of `range` still to land after the lock was let go: those
    /// still in flight under `fence` or a later fence. `range`'s bytes under `fence` leave
    /// `in_flight` (they land now); a later fence's stay (it lands what it changes later).
    fn take_back(&mut self, fence: Fence, range: PhysSpan, part: &[Span]) -> Vec<Span> {
        let Some(m) = self.in_flight.get_mut(&range.backing) else {
            return Vec::new();
        };
        let still: Vec<Span> = m.overlapping(range.span).into_iter().filter(|&(_, f)| f >= fence).map(|(s, _)| s).collect();
        m.retain(range.span, |_, &f| f != fence);
        intersect_runs(part, &still)
    }

    /// A piece's landing is done: its note for the slow retire's log (the time is the
    /// time under the lock, the parts summed).
    fn note_runs(runs: LandRuns) {
        let mut note = runs.note;
        note.us = note.sort_us + note.land_us;
        crate::landing::note_target(note);
    }

    /// The bytes of a retiring submission's writes that no
    /// write in flight covers any more are made stale whole. A later submission took them
    /// over and landed first (on another queue), or a kernel write dropped them: nothing
    /// of this one's lands there, so what its card changed there is never looked at.
    /// Taken before its own bytes leave `in_flight` (its targets may overlap).
    fn stale_unowned(&mut self, sub: &Pending) {
        for &target in &sub.targets[..sub.writes] {
            let gaps = self.in_flight.get(&target.backing).map_or_else(|| vec![target.span], |m| m.gaps(target.span));
            for gap in gaps {
                let piece = PhysSpan::new(target.backing, gap);
                let n = self.fresh_bytes(piece);
                self.stats.stale_whole += n;
                count_stage(2, n);
                if let Some(m) = self.fresh.get_mut(&target.backing) {
                    m.remove(gap);
                }
            }
        }
    }

    /// The bytes submission `fence`'s card changed in its write `target` where a later
    /// submission, still in flight, took the bytes over: landed now, at its own retire
    /// (they stay the later one's in `in_flight`, which lands what it changed after).
    fn land_write_under_later(&mut self, fence: Fence, target: PhysSpan, done: &mut Vec<PhysSpan>) -> Result<(), MemError> {
        let later: Vec<Span> = self
            .in_flight
            .get(&target.backing)
            .map_or_else(Vec::new, |m| {
                m.overlapping(target.span)
                    .into_iter()
                    .filter(|&(_, f)| f > fence)
                    .map(|(s, _)| s)
                    .collect()
            });
        for span in later {
            let mut already: Vec<Span> = done.iter().filter(|d| d.backing == target.backing).map(|d| d.span).collect();
            for span in crate::span::uncovered(span, &mut already) {
                let piece = PhysSpan::new(target.backing, span);
                done.push(piece);
                self.land_changed_under_later(fence, piece)?;
            }
        }
        Ok(())
    }

    /// Lands what submission `fence`'s card changed in `piece`, which a later submission
    /// owns: only its runs' bytes, and not those an earlier landing brought already.
    fn land_changed_under_later(&mut self, fence: Fence, piece: PhysSpan) -> Result<(), MemError> {
        let asked = Instant::now();
        let changed = self.card.changed(fence, piece)?;
        Split::RetireAsk.add(asked.elapsed());
        self.card_changed(fence, piece, &changed, false);
        let changed = self.without_landed_lately(fence, piece, changed)?;
        OWN_UNDER_LATER.fetch_add(changed.iter().map(|s| s.len()).sum(), std::sync::atomic::Ordering::Relaxed);
        self.land_parts(fence, piece.backing, &changed)
    }

    /// `changed` (what submission `fence`'s copies out show changed in `piece`) without
    /// the bytes an earlier landing brought to title memory while `fence` was in flight
    /// and that are still what it brought ([`LandedLately`]): another submission's
    /// stores between this one's copies, landed in their time.
    fn without_landed_lately(&mut self, fence: Fence, piece: PhysSpan, mut changed: Vec<Span>) -> Result<Vec<Span>, MemError> {
        if changed.is_empty() || self.landed_lately.is_empty() {
            return Ok(changed);
        }
        for i in 0..self.landed_lately.len() {
            let l = &self.landed_lately[i];
            if l.by == fence || fence > l.upto || l.over.backing != piece.backing {
                continue;
            }
            let Some(both) = l.over.span.intersect(piece.span) else { continue };
            // This one's bytes there as it left them, read once.
            let mut after = self.buffers.take(both.len() as usize);
            let read = Instant::now();
            let read_back = self.card.read_back(fence, PhysSpan::new(piece.backing, both), &mut after[..both.len() as usize]);
            count_since(&LAND_READ_NS, read);
            if let Err(e) = read_back {
                self.buffers.give(after);
                return Err(e);
            }
            let l = &self.landed_lately[i];
            let before: u64 = changed.iter().map(|s| s.len()).sum();
            let kept = not_landed_already(&changed, &l.parts, |x| {
                let Some(x) = x.intersect(both) else { return false };
                let mine = (x.start - both.start) as usize..(x.end - both.start) as usize;
                let theirs = (x.start - l.over.span.start) as usize..(x.end - l.over.span.start) as usize;
                matches!((after.get(mine), l.bytes.get(theirs)), (Some(a), Some(b)) if a == b)
            });
            NOT_TWICE.fetch_add(before - kept.iter().map(|s| s.len()).sum::<u64>(), std::sync::atomic::Ordering::Relaxed);
            changed = kept;
            self.buffers.give(after);
            if changed.is_empty() {
                break;
            }
        }
        Ok(changed)
    }

    /// Keeps what just landed (`parts` of `over`, `buf` its bytes) if other submissions
    /// are in flight over it: their landings leave those bytes out ([`LandedLately`]).
    fn note_landed(&mut self, fence: Fence, over: PhysSpan, parts: &[Span], buf: &[u8]) {
        let n = over.span.len() as usize;
        if buf.len() < n || !self.pending.iter().any(|p| p.fence != fence && p.targets[..p.writes].iter().any(|t| t.overlaps(over))) {
            return;
        }
        let held: u64 = self.landed_lately.iter().map(|l| l.bytes.len() as u64).sum();
        if held + n as u64 > LATELY_BYTES {
            LATELY_FULL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        self.landed_lately.push(LandedLately {
            by: fence,
            upto: self.submitted,
            over,
            parts: parts.to_vec(),
            bytes: buf[..n].to_vec(),
        });
    }

    /// The census of a retiring submission ([`census`]): the write bytes it leaves to a
    /// later submission (not landed now), and the earlier submissions whose bytes it took
    /// over and now lands through its own copies out, with whether each had retired
    /// already (its title-visible completion came before this landing). Counted; the
    /// first [`CENSUS_LINES`] such retirements are logged while `VCSTORE_TRACE_ADDR` is on.
    fn census_at_retire(&mut self, sub: &Pending) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut left = 0u64;
        let mut to: Vec<Fence> = Vec::new();
        for &target in &sub.targets[..sub.writes] {
            if let Some(m) = self.in_flight.get(&target.backing) {
                for (s, f) in m.overlapping(target.span) {
                    if f != sub.fence {
                        left += s.len();
                        if !to.contains(&f) {
                            to.push(f);
                        }
                    }
                }
            }
        }
        if left != 0 {
            TAKEN[1].fetch_add(left, Relaxed);
            TAKEN[2].fetch_add(1, Relaxed);
        }
        if !sub.took.is_empty() {
            TAKEN[3].fetch_add(1, Relaxed);
        }
        if (left == 0 && sub.took.is_empty()) || !crate::traced::on() || CENSUS_SAID.fetch_add(1, Relaxed) >= CENSUS_LINES {
            return;
        }
        // Of those it took over: retired before this landing (no longer pending)?
        let carried: Vec<(u64, u64, bool)> = sub
            .took
            .iter()
            .map(|&(f, bytes)| (f.0, bytes, !self.pending.iter().any(|p| p.fence == f)))
            .collect();
        tracing::info!(
            fence = sub.fence.0,
            left_to_later_bytes = left,
            left_to = ?to.iter().map(|f| f.0).collect::<Vec<_>>(),
            carried = ?carried,
            "landing census: write bytes left to a later submission, and earlier ones' bytes this one lands (fence, bytes, retired before this landing)"
        );
    }

    /// What a card write changed in `outer` (the runs `parts`, sorted, disjoint), sorted
    /// into what lands and what is left on the card (card-only bytes, and S bytes of a
    /// named write with [`Config::lazy_s`]), all at once: one look at the classes over
    /// `outer`, the runs to leave on the card left there together; the runs to land are
    /// landed together, in parts ([`land_runs`](Self::land_runs),
    /// [`land_parts`](Self::land_parts)). A submission can leave a million runs of two
    /// bytes in one buffer; one landing each held `mem`'s lock for seconds. Also what the
    /// target's note says so far. `None` when there are no runs.
    fn sort_runs(&mut self, fence: Fence, outer: PhysSpan, parts: &[Span], named: bool) -> Option<LandRuns> {
        if parts.is_empty() {
            return None;
        }
        let began = Instant::now();
        let records = self.ranges.book().records(outer);
        let mut land: Vec<Span> = Vec::with_capacity(parts.len());
        let mut leave: Vec<Span> = Vec::new();
        // Runs landed with no record over them, and by class (in `Class::ALL`'s order).
        let mut landed_none = 0u64;
        let mut landed_by = [0u64; Class::ALL.len()];
        let class_index = |c: Class| Class::ALL.iter().position(|&a| a == c).unwrap_or(0);
        let mut lazy: Vec<Option<bool>> = vec![None; records.len()];
        let mut r = 0;
        let mut i = 0;
        while i < parts.len() {
            let part = parts[i];
            while r < records.len() && records[r].0.span.end <= part.start {
                r += 1;
            }
            // The runs from this one on that one record holds whole, or that lie before
            // the next record: taken together, one decision for all of them.
            let next = records.get(r).map(|(p, _)| p.span);
            let group_end = match next {
                None => u64::MAX,
                Some(p) if p.start >= part.end => p.start,
                Some(p) if p.start <= part.start && part.end <= p.end => p.end,
                Some(_) => 0,
            };
            if group_end != 0 {
                let j = i + parts[i..].partition_point(|q| q.end <= group_end);
                let group = &parts[i..j];
                match next.filter(|p| p.start <= part.start) {
                    None => {
                        land.extend_from_slice(group);
                        landed_none += group.len() as u64;
                    }
                    Some(p) => {
                        let class = records[r].1.class;
                        let stays = class == Class::G
                            || (named
                                && class == Class::S
                                && *lazy[r].get_or_insert_with(|| self.lazy_s_in(PhysSpan::new(outer.backing, p))));
                        if stays {
                            if class == Class::S {
                                self.stats.left_on_card_s += group.iter().map(|q| q.len()).sum::<u64>();
                            }
                            leave.extend_from_slice(group);
                        } else {
                            land.extend_from_slice(group);
                            landed_by[class_index(class)] += group.len() as u64;
                        }
                    }
                }
                i = j;
                continue;
            }
            // A run across a record's edge: cut at the records.
            let mut at = part.start;
            let mut k = r;
            while at < part.end {
                while k < records.len() && records[k].0.span.end <= at {
                    k += 1;
                }
                let Some((p, rec)) = records.get(k).filter(|(p, _)| p.span.start < part.end) else {
                    // No record over the rest: landed.
                    land.push(Span::new(at, part.end));
                    landed_none += 1;
                    break;
                };
                if p.span.start > at {
                    land.push(Span::new(at, p.span.start));
                    landed_none += 1;
                    at = p.span.start;
                    continue;
                }
                let piece = Span::new(at, part.end.min(p.span.end));
                let stays = rec.class == Class::G
                    || (named && rec.class == Class::S && *lazy[k].get_or_insert_with(|| self.lazy_s_in(*p)));
                if stays {
                    if rec.class == Class::S {
                        self.stats.left_on_card_s += piece.len();
                    }
                    leave.push(piece);
                } else {
                    land.push(piece);
                    landed_by[class_index(rec.class)] += 1;
                }
                at = piece.end;
            }
            i += 1;
        }
        let landed_by: Vec<(String, u64)> = (landed_none > 0)
            .then(|| ("none".to_owned(), landed_none))
            .into_iter()
            .chain(
                Class::ALL
                    .iter()
                    .zip(landed_by)
                    .filter(|&(_, n)| n > 0)
                    .map(|(c, n)| (format!("{c:?}"), n)),
            )
            .collect();
        let sorted = began.elapsed();
        let left = leave.len() as u64;
        self.leave_on_card_parts(outer.backing, &leave);
        Some(LandRuns {
            fence,
            piece: outer,
            land,
            next: 0,
            held: false,
            note: crate::landing::TargetNote {
                fence: fence.0,
                phys: outer,
                named,
                runs: parts.len() as u64,
                bytes: parts.iter().map(|p| p.len()).sum(),
                landed: landed_by,
                left,
                us: 0,
                sort_us: sorted.as_micros() as u64,
                land_us: 0,
                window_runs: 0,
                os_writes: 0,
                fresh_inserts: 0,
            },
        })
    }

    /// Leaves runs of `backing` on the card (newer there than in title memory): each
    /// block's guard looked at once.
    fn leave_on_card_parts(&mut self, backing: Backing, parts: &[Span]) {
        if parts.is_empty() {
            return;
        }
        let m = self.on_card.entry(backing).or_default();
        for &p in parts {
            self.stats.left_on_card += p.len();
            m.insert(p, ());
        }
        for key in keys_in_order(backing, parts) {
            self.block(key);
            self.apply_guard(key);
        }
    }

    /// Lands the runs `parts` (sorted, disjoint) of `backing` as submission `fence` left
    /// them, together: one read-back over them, one look at the views showing them, each
    /// page of title memory opened once for all its runs ([`TitleMemory::write_runs`]),
    /// one look at each block's guard, the bookkeeping by runs merged where they touch.
    /// Only the runs' bytes are written: the title's stores in between stay.
    fn land_parts(&mut self, fence: Fence, backing: Backing, parts: &[Span]) -> Result<(), MemError> {
        let (Some(first), Some(last)) = (parts.first(), parts.last()) else {
            return Ok(());
        };
        #[cfg(test)]
        LAND_PARTS_CALLS.set(LAND_PARTS_CALLS.get() + 1);
        let t = Instant::now();
        let before = crate::landing::totals();
        let over = PhysSpan::new(backing, Span::new(first.start, last.end));
        let mut buf = self.buffers.take(buffer_len(&self.title, over.span.len()));
        let read = Instant::now();
        let r = self.card.read_back(fence, over, &mut buf);
        count_since(&LAND_READ_NS, read);
        if let Err(e) = r {
            self.buffers.give(buf);
            return Err(e);
        }
        // Newer than anything left on the card there (before the write: the fresh marking
        // looks at what stays on the card).
        if let Some(m) = self.on_card.get_mut(&backing)
            && m.overlaps(over.span)
        {
            for &p in parts {
                m.remove(p);
            }
        }
        let written = self.write_title_parts(Some(fence), over, &buf, parts);
        self.note_landed(fence, over, parts, &buf);
        self.buffers.give(buf);
        for key in keys_in_order(backing, parts) {
            self.apply_guard(key);
        }
        let ns = t.elapsed().as_nanos() as u64;
        self.ranges.book_mut().note_copy_out_parts(backing, parts, ns);
        let bytes = parts.iter().map(|p| p.len()).sum();
        crate::landing::landed(fence, over, bytes, &before, t.elapsed());
        written
    }

    /// [`write_title`](Self::write_title) of the runs `parts` of `over` (`buf` holds
    /// `over`'s bytes), once per physical byte through the views that show it; the runs
    /// go to the title side together. Every run is tried; the first error is returned.
    fn write_title_parts(&mut self, fence: Option<Fence>, over: PhysSpan, buf: &[u8], parts: &[Span]) -> Result<(), MemError> {
        let views = self.space.views_of(over);
        let mut runs: Vec<(Addr, PhysSpan, &[u8])> = Vec::with_capacity(parts.len());
        for (va, piece, shown) in shown_once(&views) {
            for g in shown {
                // The runs inside this part of the view (`parts` is sorted).
                let from = parts.partition_point(|p| p.end <= g.start);
                for &part in parts[from..].iter().take_while(|p| p.start < g.end) {
                    let Some(part) = part.intersect(g) else { continue };
                    let at = va.start + (part.start - piece.span.start);
                    let bytes = part_of(buf, (part.start - over.span.start) as usize, part.len());
                    runs.push((at, PhysSpan::new(over.backing, part), bytes));
                }
            }
        }
        if !runs.is_sorted_by_key(|r| r.0) {
            runs.sort_by_key(|r| r.0);
        }
        let writing = Instant::now();
        let result = self.title.write_runs(&runs);
        count_since(&LAND_WRITE_NS, writing);
        let asked: u64 = parts.iter().map(|p| p.len()).sum();
        let landed: u64 = runs.iter().map(|r| r.1.span.len()).sum();
        // What landed, merged where runs touch.
        let mut merged: Vec<Span> = Vec::new();
        let mut phys: Vec<Span> = runs.iter().map(|r| r.1.span).collect();
        if !phys.is_sorted_by_key(|s| s.start) {
            phys.sort_by_key(|s| s.start);
        }
        for s in phys {
            match merged.last_mut() {
                Some(m) if m.end == s.start => m.end = s.end,
                _ => merged.push(s),
            }
        }
        self.count_landed_runs(over.backing, &merged);
        let same = if merged.len() > 1 && self.cfg.fresh_by_compare {
            self.same_as_card(fence, over, buf, landed, merged.len())
        } else {
            None
        };
        if let Some(same) = same {
            // The runs, and the bytes between them the title and the card agree on: a few
            // inserts instead of one per run.
            self.stats.fresh_inserts += same.len() as u64;
            self.stats.fresh_by_compare += 1;
            for s in same {
                self.make_fresh(PhysSpan::new(over.backing, s));
            }
        } else {
            // All at once: a landing can be millions of runs of a few bytes, and an
            // insert each was most of its time.
            self.stats.fresh_inserts += merged.len() as u64;
            self.fresh.entry(over.backing).or_default().insert_all(&merged, &());
        }
        self.stats.bytes_out += landed;
        self.stats.unlandable += asked.saturating_sub(landed);
        result
    }

    /// The parts of `over` where the title's bytes, read once through one view showing
    /// all of it, equal `buf`, the card's copy as the landing's submission left it: the
    /// runs just landed, and the bytes between them that the card did not change and the
    /// title did not store to meanwhile (the card's copy there is what was copied in).
    /// Byte by byte, so the result does not depend on how the card's writes were cut.
    /// Bytes a later write in flight or bytes left on the card cover are left out (the
    /// card's copy there is not `buf`, or will not be).
    ///
    /// `fence` is the landing's submission when `buf` is its read-back (`None`: `buf` is
    /// the card's whole copy now). A card whose read-back is not whole (it brought back
    /// only the changed bytes: `buf` holds nothing between the runs) is asked which bytes
    /// equal the title's instead ([`CardMemory::same_as`]); the bytes it cannot vouch for
    /// are left out.
    ///
    /// `None` (one insert per run instead) when the sides carry no bytes, no one view
    /// shows all of `over`, the read fails, the gaps are more than [`COMPARE_GAPS`] times
    /// the runs' bytes (the read would cost more than it saves), the parts would be no
    /// fewer than the `runs` merged runs, or the read-back is not whole and the card
    /// cannot tell.
    fn same_as_card(&mut self, fence: Option<Fence>, over: PhysSpan, buf: &[u8], landed: u64, runs: usize) -> Option<Vec<Span>> {
        const CHUNK: usize = 64;
        let len = over.span.len();
        if buf.len() as u64 != len || len == 0 || len - landed.min(len) > COMPARE_GAPS * landed {
            return None;
        }
        let va = self
            .space
            .views_of(over)
            .into_iter()
            .find(|(_, p)| p.span == over.span)
            .map(|(va, _)| va.start)?;
        if !self.cfg.compare_uncached && !self.cpu_cached(Span::new(va, va + len)) {
            NOT_COMPARED_UNCACHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
        let mut title = vec![0; buf.len()];
        self.title.read(va, over, &mut title).ok()?;
        // Not fresh: bytes that differ, and those a later write or the card still holds.
        let mut not: RangeMap<()> = RangeMap::new();
        if let Some(m) = self.in_flight.get(&over.backing) {
            for (s, _) in m.overlapping(over.span) {
                not.insert(s, ());
            }
        }
        for s in self.on_card_parts(over) {
            not.insert(s, ());
        }
        if let Some(fence) = fence.filter(|&f| !self.card.read_back_whole_for(f)) {
            let same = self.card.same_as(fence, over, &title)?;
            let mut said: RangeMap<()> = RangeMap::new();
            for s in same {
                said.insert(s, ());
            }
            let differ = said.gaps(over.span);
            if differ.len() >= runs {
                return None;
            }
            for d in differ {
                not.insert(d, ());
            }
            let same = not.gaps(over.span);
            return (same.len() < runs).then_some(same);
        }
        let mut differ: Vec<Span> = Vec::new();
        for (k, (t, c)) in title.chunks(CHUNK).zip(buf.chunks(CHUNK)).enumerate() {
            if t == c {
                continue;
            }
            for (i, _) in t.iter().zip(c).enumerate().filter(|(_, (a, b))| a != b) {
                let at = over.span.start + (k * CHUNK + i) as u64;
                match differ.last_mut() {
                    Some(d) if d.end == at => d.end = at + 1,
                    _ => {
                        if differ.len() >= runs {
                            return None;
                        }
                        differ.push(Span::new(at, at + 1));
                    }
                }
            }
        }
        for d in differ {
            not.insert(d, ());
        }
        let same = not.gaps(over.span);
        (same.len() < runs).then_some(same)
    }

    /// Whether S bytes a named card write left in `phys` stay on the card.
    fn lazy_s_in(&self, phys: PhysSpan) -> bool {
        self.cfg.lazy_s && keys_of(phys).all(|k| self.kind(k) == Kind::Cold)
    }

    /// Waits for and lands every GPU write in flight over these pieces: each writer on
    /// its own, not every submission before it (those may be on a queue that waits for
    /// the CPU).
    fn settle_pieces(&mut self, pieces: &[(Span, PhysSpan)]) -> Result<(), MemError> {
        let writers: BTreeSet<Fence> = pieces.iter().flat_map(|&(_, p)| self.writers(p)).collect();
        for fence in writers {
            self.retire_one_inner(fence)?;
        }
        if let Some(&(va, _)) = pieces.iter().find(|&&(_, p)| self.in_flight_over(p)) {
            return Err(MemError::Locked(va));
        }
        Ok(())
    }

    /// [`settle_pieces`](Self::settle_pieces), then lands what the card holds there too.
    fn settle_and_land(&mut self, pieces: &[(Span, PhysSpan)]) -> Result<(), MemError> {
        self.settle_pieces(pieces)?;
        for &(_, phys) in pieces {
            self.land_on_card(phys, None)?;
        }
        Ok(())
    }

    /// Before `span` stops showing `pieces`: lands what the card holds in the parts no
    /// view outside `span` shows (the bytes must stay reachable by the title).
    fn land_unshown(&mut self, span: Span, pieces: &[(Span, PhysSpan)]) -> Result<(), MemError> {
        self.settle_pieces(pieces)?;
        for &(_, phys) in pieces {
            let mut elsewhere: RangeMap<()> = RangeMap::new();
            for (v, p) in self.space.views_of(phys) {
                if !span.overlaps(v) {
                    elsewhere.insert(p.span, ());
                }
            }
            for gap in elsewhere.gaps(phys.span) {
                self.land_on_card(PhysSpan::new(phys.backing, gap), None)?;
            }
        }
        Ok(())
    }

    fn drop_in_flight(&mut self, phys: PhysSpan) {
        if let Some(m) = self.in_flight.get_mut(&phys.backing) {
            let dropped: u64 = m.remove(phys.span).iter().map(|(s, _)| s.len()).sum();
            self.stats.dropped_by_kernel += dropped;
        }
    }

    /// After mapping `span`: classes for memory seen for the first time, and our guards on
    /// the new views.
    fn mapped(&mut self, span: Span) {
        for (va, phys) in self.space.mapped(span) {
            self.ranges.observe(phys, Seen::Mapped);
            self.guard_new_view(va, phys);
        }
    }

    /// Before unmapping `span`: lift our guards from its views, and let the OS side forget
    /// what it keeps of them.
    fn unguard(&mut self, pieces: &[(Span, PhysSpan)]) {
        for &(va, phys) in pieces {
            if keys_of(phys).any(|k| self.blocks.get(&k).is_some_and(|b| b.guard != Guard::Open)) {
                self.os.set_guard(va, Guard::Open);
            }
            self.os.forget(va);
        }
    }

    /// The title's protection changed over `span`.
    fn protection_changed(&mut self, span: Span) {
        self.span_memo.changed(span);
        self.epoch_undone(Change::Protect);
        for (va, phys) in self.space.mapped(span) {
            let writable = self.space.views_of(phys).iter().any(|(v, _)| {
                self.space
                    .mapping_at(v.start)
                    .is_some_and(|(_, m)| m.prot.can_write())
            });
            self.ranges.observe(
                phys,
                Seen::Protected {
                    cpu_writable: writable,
                },
            );
            // The title's own protection call replaced ours on this view: put ours back.
            self.guard_new_view(va, phys);
            if !writable {
                // No view writes it any more: cold at once (still asked once more).
                for key in keys_of(phys) {
                    if self
                        .blocks
                        .get(&key)
                        .is_some_and(|b| b.phase != Phase::Cold)
                        && self.kind(key) == Kind::Cold
                    {
                        self.arm(key);
                    }
                }
            }
        }
    }
}

impl<T: TitleMemory, C: CardMemory, O: Guards> Mem for ClassMem<T, C, O> {
    fn submit_unnamed_writes(&mut self, sub: &Submission, unnamed: &[Span]) -> Result<(), MemError> {
        self.submit_with_unnamed(sub, unnamed)
    }

    fn reserve(&mut self, span: Span) -> Result<(), MemError> {
        self.space.reserve(span)
    }

    fn release(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
        self.remapped(span, Change::Unmap);
        for (va, phys) in self.space.release(span) {
            if matches!(phys.backing, Backing::Private(_)) {
                self.os.stop_watch(va);
                self.forget_backing(phys.backing);
            }
        }
        self.attrs.remove(span);
        Ok(())
    }

    fn section_created(&mut self, section: SectionId, bytes: u64) -> Result<(), MemError> {
        self.space.section_created(section, bytes)
    }

    fn section_gone(&mut self, section: SectionId) -> Result<(), MemError> {
        if !self.space.section_gone(section)? {
            self.forget_backing(Backing::Section(section));
        }
        Ok(())
    }

    fn map_pages(&mut self, at: Addr, pages: &[u64], prot: Protection) -> Result<(), MemError> {
        let span = AddressSpace::pages_span(at, pages.len())
            .ok_or(MemError::NotReserved(Span::new(at, at)))?;
        let old = self.space.mapped(span);
        self.land_unshown(span, &old)?;
        self.unguard(&old);
        if let Err(e) = self.space.map_pages(at, pages, prot) {
            for &(va, phys) in &old {
                self.guard_new_view(va, phys);
            }
            return Err(e);
        }
        self.remapped(span, Change::Map);
        self.mapped(span);
        Ok(())
    }

    fn pages_freed(&mut self, pages: &[u64]) -> Result<(), MemError> {
        for &n in pages {
            let phys = physical_page(n).ok_or(MemError::BadPage(n))?;
            if let Some(&(va, _)) = self.space.views_of(phys).first() {
                return Err(MemError::Overlap(va));
            }
        }
        for &n in pages {
            let phys = physical_page(n).ok_or(MemError::BadPage(n))?;
            self.ranges.forget(phys);
            if let Some(m) = self.in_flight.get_mut(&Backing::Pages) {
                m.remove(phys.span);
            }
            self.forget_blocks(phys);
            if let Some(m) = self.on_card.get_mut(&Backing::Pages) {
                m.remove(phys.span);
            }
            self.card.forget(phys);
        }
        Ok(())
    }

    fn map_view(
        &mut self,
        span: Span,
        section: SectionId,
        offset: u64,
        prot: Protection,
    ) -> Result<(), MemError> {
        let old = self.space.mapped(span);
        self.land_unshown(span, &old)?;
        self.unguard(&old);
        if let Err(e) = self.space.map_view(span, section, offset, prot) {
            for &(va, phys) in &old {
                self.guard_new_view(va, phys);
            }
            return Err(e);
        }
        self.remapped(span, Change::Map);
        self.mapped(span);
        self.mapped_at.insert(Backing::Section(section), self.stats.submissions);
        Ok(())
    }

    fn unmap(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
        self.remapped(span, Change::Unmap);
        for (_, phys) in self.space.unmap(span) {
            if let Backing::Section(id) = phys.backing
                && self.space.section_bytes(id).is_none()
                && !self.space.is_shown(phys.backing)
            {
                self.forget_backing(phys.backing);
            }
        }
        self.attrs.remove(span);
        Ok(())
    }

    fn protect(&mut self, span: Span, prot: Protection) -> Result<(), MemError> {
        self.space.protect(span, prot)?;
        self.protection_changed(span);
        Ok(())
    }

    fn allocate(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        let backing = self.space.commit_private(span, Protection::READ_WRITE)?;
        self.remapped(span, Change::Allocate);
        self.attrs.insert(span, attrs);
        // Private memory has one view: the OS can watch it, if it was allocated so.
        if self.os.start_watch(span) {
            self.watched.insert(backing);
        }
        self.ranges.observe(
            PhysSpan::new(backing, Span::new(0, span.len())),
            Seen::Allocated(attrs),
        );
        Ok(())
    }

    fn set_attrs(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        let pieces = self.space.resolve(span)?;
        self.span_memo.changed(span);
        self.epoch_undone(Change::Attributes);
        self.attrs.insert(span, attrs);
        for (_, phys) in pieces {
            self.ranges.observe(phys, Seen::Described(attrs));
        }
        Ok(())
    }

    fn free(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
        self.remapped(span, Change::Unmap);
        for (va, phys) in self.space.unmap(span) {
            if matches!(phys.backing, Backing::Private(_)) {
                self.os.stop_watch(va);
                self.ranges.forget(phys);
                self.forget_blocks(phys);
                if !self.space.is_shown(phys.backing) {
                    self.forget_backing(phys.backing);
                }
            }
        }
        self.attrs.remove(span);
        Ok(())
    }

    fn kernel_write_begin(&mut self, span: Span) -> Result<KernelWrite, MemError> {
        let pieces = self.space.resolve(span)?;
        self.settle_pieces(&pieces)?;
        for &(_, phys) in &pieces {
            // Bytes left on the card in these blocks land first: the kernel may write only
            // part of them.
            for key in keys_of(phys) {
                self.land_on_card(block_phys(key), None)?;
            }
            // The kernel cannot take our faults: open the blocks first.
            self.open_for_kernel(phys);
            self.kernel_touched(phys);
        }
        self.next_kernel += 1;
        self.kernel.insert(self.next_kernel, span);
        self.stats.kernel_writes += 1;
        Ok(KernelWrite::new(self.next_kernel))
    }

    fn kernel_write_end(&mut self, write: KernelWrite) -> Result<(), MemError> {
        let span = self
            .kernel
            .remove(&write.id())
            .ok_or(MemError::UnknownToken(write.id()))?;
        for (_, phys) in self.space.mapped(span) {
            self.drop_in_flight(phys);
            self.stale(phys);
            // The guards a use of the blocks meanwhile would have set are set now.
            for key in keys_of(phys) {
                self.apply_guard(key);
            }
        }
        Ok(())
    }

    fn kernel_wrote(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.resolve(span)?;
        self.stats.kernel_writes += 1;
        for (_, phys) in pieces {
            self.drop_in_flight(phys);
            self.drop_on_card(phys);
            self.kernel_touched(phys);
        }
        Ok(())
    }

    fn kernel_wrote_phys(&mut self, phys: PhysSpan) -> Result<(), MemError> {
        self.stats.kernel_writes += 1;
        self.drop_in_flight(phys);
        self.drop_on_card(phys);
        self.kernel_touched(phys);
        Ok(())
    }

    fn lock(&mut self, span: Span) -> Result<LockId, MemError> {
        let phys: Vec<PhysSpan> = self
            .space
            .mapped(span)
            .into_iter()
            .map(|(_, p)| p)
            .collect();
        // Nothing lands under a lock: a stopped landing over it ends first, as if it had
        // landed whole before the lock.
        for &p in &phys {
            self.finish_landing_over(p)?;
        }
        if self.cfg.span_memo {
            // Held through every view of what it locks, not only `span`.
            let views: Vec<Span> = phys.iter().flat_map(|&p| self.space.views_of(p)).map(|(va, _)| va).collect();
            for va in views {
                self.log_change(va);
            }
        }
        self.next_lock += 1;
        self.locks.insert(self.next_lock, (std::time::Instant::now(), phys));
        self.span_memo.changed(span);
        self.epoch_undone(Change::Lock);
        Ok(LockId(self.next_lock))
    }

    fn unlock(&mut self, lock: LockId) -> Result<(), MemError> {
        self.locks
            .remove(&lock.0)
            .ok_or(MemError::UnknownToken(lock.0))?;
        self.land_passed()
    }

    fn submit(&mut self, sub: &Submission) -> Result<(), MemError> {
        self.submit_inner(sub, &[])
    }

    fn retire(&mut self, fence: Fence) -> Result<(), MemError> {
        self.retire_inner(fence)
    }

    fn retire_one(&mut self, fence: Fence) -> Result<(), MemError> {
        self.retire_one_inner(fence)
    }

    fn retire_one_pausing(&mut self, fence: Fence, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        self.retire_one_with(fence, Some(pause))
    }

    fn land_more(&mut self, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        self.land_more_inner(pause)
    }

    fn settle(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.resolve(span)?;
        self.settle_and_land(&pieces)
    }

    fn update_label(
        &mut self,
        at: Addr,
        bytes: u8,
        f: &mut dyn FnMut(u64) -> u64,
    ) -> Result<u64, MemError> {
        let span = crate::iface::label_span(at, bytes)?;
        let pieces = self.space.resolve(span)?;
        let &[(_, phys)] = pieces.as_slice() else {
            return Err(MemError::BadLabel(at));
        };
        if self.locked(phys) {
            return Err(MemError::Locked(span));
        }
        // A stopped landing over it lands first, so it is not taken for a later write in
        // flight whose bytes land over the label.
        self.finish_landing_over(phys)?;
        // A submission still in flight over it finishes after this label in the card's
        // order: its bytes land over these, and no wait for it (another queue may wait
        // for the CPU, which may wait for this label).
        if self.in_flight_over(phys) {
            let value = self.title.update(at, phys, bytes, f)?;
            // Written past the guards, and the write in flight may leave these bytes
            // alone: the card's copy is stale unless that write changes them.
            self.stale(phys);
            return Ok(value);
        }
        // Else the value is the newest of the title's and the card's.
        self.settle_and_land(&pieces)?;
        let value = self.title.update(at, phys, bytes, f)?;
        // Written past the guards: as a kernel write, the card's copy is stale.
        self.kernel_wrote(span)?;
        Ok(value)
    }

    fn counters(&self) -> ClassCounters {
        self.ranges.book().counters()
    }

    fn census(&self) -> Option<crate::census::Census> {
        Some(crate::census::take(self.ranges.book(), &self.space))
    }

    fn fault(&mut self, at: Addr, write: bool) -> Result<bool, MemError> {
        Self::fault(self, at, write)
    }

    fn maps(&self, span: Span) -> Option<bool> {
        Some(self.space.resolve(span).is_ok())
    }

    fn mapped_parts(&self, span: Span) -> Option<Vec<Span>> {
        Some(self.space.mapped(span).into_iter().map(|(va, _)| va).collect())
    }

    fn mapped_run(&self, at: Addr, most: u64) -> Option<Span> {
        Some(self.space.mapped_run(at, most))
    }

    fn epoch(&mut self) {
        self.stats.epochs += 1;
        crate::sync_count::epoch();
        self.epoch_found.clear();
    }

    fn map_generation(&self) -> Option<u64> {
        Some(self.generation)
    }

    fn changed_since(&self, seq: u64) -> Option<ChangedSince> {
        if !self.cfg.span_memo {
            return None;
        }
        // Whole when no change after `seq` was dropped from the log.
        let oldest = self.changes.front().map_or(self.change_seq + 1, |c| c.0);
        let whole = seq >= self.change_seq || seq + 1 >= oldest;
        Some(ChangedSince {
            now: self.change_seq,
            spans: whole.then(|| self.changes.iter().filter(|c| c.0 > seq).map(|c| c.1).collect()),
        })
    }

    fn spans_seen(&self, spans: &[Span]) -> Option<[u64; SpanSeen::COUNT]> {
        let mut by = [0; SpanSeen::COUNT];
        for &span in spans.iter().filter(|s| !s.is_empty()) {
            by[SpanMemo::seen(&self.span_memo.resolved, &self.span_memo.ever_resolved, span) as usize] += 1;
        }
        Some(by)
    }

    fn held(&self, span: Span) -> Option<Vec<(Span, std::time::Duration)>> {
        let mut parts = Vec::new();
        if self.locks.is_empty() {
            return Some(parts);
        }
        for (va, phys) in self.space.mapped(span) {
            for (since, locked) in self.locks.values() {
                for l in locked.iter().filter(|l| l.backing == phys.backing) {
                    let (start, end) = (l.span.start.max(phys.span.start), l.span.end.min(phys.span.end));
                    if start < end {
                        let at = va.start + (start - phys.span.start);
                        parts.push((Span::new(at, at + (end - start)), since.elapsed()));
                    }
                }
            }
        }
        parts.sort_by_key(|&(s, _)| (s.start, s.end));
        Some(parts)
    }

    fn interpreted_written(&mut self, within: Span) -> Option<Vec<Span>> {
        // A part `mem` does not map: it cannot learn writes there.
        self.space.resolve(within).ok()?;
        Some(Self::interpreted_written(self, within))
    }

    fn written_for(&mut self, who: Watcher, within: Span) -> Option<Vec<Span>> {
        self.space.resolve(within).ok()?;
        Some(Self::written_for(self, who, within))
    }
}

impl<T: TitleMemory, C: CardMemory, O: Guards> ClassMem<T, C, O> {
    /// [`Mem::submit`], with writes the graph cannot name: `unnamed` are the ranges such
    /// a write may reach (a whole buffer bound for a computed address). Part 1's safety
    /// rule: they become S and land after the fence in full.
    pub fn submit_with_unnamed(
        &mut self,
        sub: &Submission,
        unnamed: &[Span],
    ) -> Result<(), MemError> {
        self.submit_inner(sub, unnamed)
    }

    fn submit_inner(&mut self, sub: &Submission, unnamed: &[Span]) -> Result<(), MemError> {
        let started = Instant::now();
        let work = !(sub.reads.is_empty() && sub.writes.is_empty() && unnamed.is_empty());
        let r = self.submit_core(sub, unnamed, work);
        crate::sync_count::core(SubmitKind::of(work), started.elapsed());
        r
    }

    /// [`submit_inner`](Self::submit_inner); `work`: the submission names title memory.
    fn submit_core(&mut self, sub: &Submission, unnamed: &[Span], work: bool) -> Result<(), MemError> {
        if sub.fence <= self.submitted {
            return Err(MemError::FenceOrder {
                last: self.submitted,
                got: sub.fence,
            });
        }
        // Lock ledger: the parts of this hold, summed for the 5-second line.
        let mut lap = Instant::now();
        let mut reads = Vec::new();
        for &span in &sub.reads {
            reads.extend(self.space.resolve(span)?);
        }
        let mut writes = Vec::new();
        for &span in &sub.writes {
            for (va, phys) in self.space.resolve(span)? {
                writes.extend(self.gpu_writable(va, phys));
            }
        }
        let named = writes.len();
        for &span in unnamed {
            for (va, phys) in self.space.resolve(span)? {
                writes.extend(self.gpu_writable(va, phys));
            }
        }
        let mut labels = Vec::new();
        for label in &sub.labels {
            let sized =
                matches!(label.bytes, 4 | 8) && label.at.is_multiple_of(u64::from(label.bytes));
            let span = Span::at(label.at, u64::from(label.bytes)).filter(|_| sized);
            let span = span.ok_or(MemError::BadLabel(label.at))?;
            match self.space.resolve(span)?.as_slice() {
                [(_, phys)] => labels.push((*phys, label.value)),
                _ => return Err(MemError::BadLabel(label.at)),
            }
        }
        if let Some(&(va, _)) = reads.iter().chain(&writes).find(|&&(_, p)| self.locked(p)) {
            return Err(MemError::Locked(va));
        }
        if let Some(&(phys, _)) = labels.iter().find(|&&(p, _)| self.locked(p)) {
            return Err(MemError::Locked(phys.span));
        }

        let mut views: Vec<(Span, PhysSpan)> = reads.iter().chain(&writes).copied().collect();
        for (label, &(phys, _)) in sub.labels.iter().zip(&labels) {
            views.push((Span::new(label.at, label.at + phys.span.len()), phys));
        }
        Split::SubmitResolve.lap(&mut lap);
        let memo = self.cfg.span_memo;
        // The census of unchanged spans (log only), outside the parts timed.
        let mut by = [0; SpanSeen::COUNT];
        let label_spans = sub.labels.iter().map(|l| Span::new(l.at, l.at + u64::from(l.bytes)));
        for span in sub.reads.iter().chain(&sub.writes).chain(unnamed).copied().chain(label_spans) {
            self.span_memo.note(SpanUse::Resolved, span, &mut by);
        }
        self.count_spans(SpanUse::Resolved, by);
        lap = Instant::now();
        if memo {
            // The card is told of a view once, until its mapping changes or the card's tile
            // shows other memory.
            views.retain(|&(va, _)| !va.is_empty() && !self.shown_memo.covers(va));
            if !views.is_empty() {
                self.card.shown(&views);
                for &(va, _) in &views {
                    self.shown_memo.insert(va, ());
                }
            }
            self.forget_displaced();
        } else if self.cfg.epoch_sync {
            // The card is told of a view once per epoch.
            views.retain(|&(va, _)| !va.is_empty() && !self.epoch_found.shown.covers(va));
            if !views.is_empty() {
                self.card.shown(&views);
                for &(va, _) in &views {
                    self.epoch_found.shown.insert(va, ());
                }
            }
        } else {
            self.card.shown(&views);
        }
        Split::SubmitShown.lap(&mut lap);
        let mut by = [0; SpanSeen::COUNT];
        for &(va, _) in &views {
            self.span_memo.note(SpanUse::Shown, va, &mut by);
        }
        self.count_spans(SpanUse::Shown, by);
        lap = Instant::now();

        let mut wanted: HashMap<Backing, RangeMap<Via>> = HashMap::new();
        for &(va, phys) in reads.iter().chain(&writes) {
            wanted
                .entry(phys.backing)
                .or_default()
                .insert(phys.span, Via(va.start));
        }
        let mut wanted: Vec<(Backing, Vec<(Span, Via)>)> = wanted
            .into_iter()
            .map(|(b, m)| (b, m.pieces().map(|(s, v)| (s, *v)).collect()))
            .collect();
        wanted.sort_by_key(|w| w.0);
        // What is known of CPU writes first, for every block the card uses (once per
        // epoch with `epoch_sync`: the blocks its earlier submissions looked at are left)...
        let mut keys: Vec<Key> = Vec::new();
        let mut left = 0;
        for (b, pieces) in &wanted {
            let synced = self.epoch_found.synced.get(b).filter(|_| self.cfg.epoch_sync);
            for &(s, _) in pieces {
                let all = PhysSpan::new(*b, s);
                let Some(m) = synced else {
                    keys.extend(keys_of(all));
                    continue;
                };
                let before = keys.len();
                for gap in m.gaps(s) {
                    keys.extend(keys_of(PhysSpan::new(*b, gap)));
                }
                left += (keys_of(all).count() as u64).saturating_sub((keys.len() - before) as u64);
            }
        }
        keys.sort_unstable();
        keys.dedup();
        if self.cfg.epoch_sync {
            self.stats.blocks_left_to_epoch += left;
            crate::sync_count::blocks_left(left);
            // Runs of neighbouring blocks, one insert each.
            let mut run: Option<PhysSpan> = None;
            for &key in &keys {
                let b = block_phys(key);
                if let Some(r) = run.as_mut().filter(|r| r.backing == b.backing && r.span.end == b.span.start) {
                    r.span.end = b.span.end;
                } else if let Some(r) = run.replace(b) {
                    self.epoch_found.synced.entry(r.backing).or_default().insert(r.span, ());
                }
            }
            if let Some(r) = run {
                self.epoch_found.synced.entry(r.backing).or_default().insert(r.span, ());
            }
        }
        let stamps = self.cfg.block_stamps;
        if stamps {
            self.mark_class_changes();
        }
        let mut skipped = 0;
        self.unasked_now.clear();
        for key in keys {
            if stamps && self.blocks.get(&key).is_some_and(Self::steady) {
                skipped += 1;
                continue;
            }
            self.sync_block(key);
        }
        if skipped > 0 {
            self.stats.blocks_skipped_steady += skipped;
            crate::unchanged_count::skipped_steady(skipped);
        }
        Split::SubmitBlocks.lap(&mut lap);
        // ...then copy what is not fresh, into a staging this submission owns.
        // Due every `check_every` submissions; taken by the first from there that reads or
        // writes title memory (many submissions name none: a fixed stride would keep
        // landing on those).
        if self.cfg.check_every > 0
            && (self.stats.submissions + 1).is_multiple_of(self.cfg.check_every)
        {
            self.check_due = true;
        }
        let check = (self.check_due && !wanted.is_empty()).then(|| wanted.clone());
        if check.is_some() {
            self.check_due = false;
        }
        let mut staging = Staging::reusing(sub.fence, self.buffers.take(0));
        for (backing, pieces) in wanted {
            for (span, via) in pieces {
                self.copy_in(via.0, PhysSpan::new(backing, span), &mut staging)?;
            }
        }
        if let Some(wanted) = check {
            self.check_against_card(sub.fence, &wanted, &staging);
        }
        Split::SubmitCopyIn.lap(&mut lap);
        // Log only, and left out of the parts' times.
        self.compare_unasked(&staging);
        lap = Instant::now();
        if staging.is_empty() {
            self.buffers.give(staging.into_bytes());
        } else {
            let staging = Arc::new(staging);
            self.card.upload_staged(&staging)?;
            self.stats.staged_live += staging.len() as u64;
            self.staged.push_back(staging);
            self.stats.staged_peak = self.stats.staged_peak.max(self.stats.staged_live);
            self.stats.staged_peak_subs = self.stats.staged_peak_subs.max(self.staged.len() as u64);
        }
        Split::SubmitUpload.lap(&mut lap);

        let card_sub = CardSubmission {
            fence: sub.fence,
            reads: reads.iter().map(|r| r.1).collect(),
            writes: writes.iter().map(|w| w.1).collect(),
            labels: labels.clone(),
        };
        self.card.execute(&card_sub)?;

        let targets: Vec<PhysSpan> = card_sub
            .writes
            .iter()
            .copied()
            .chain(labels.iter().map(|l| l.0))
            .collect();
        // Whose bytes this one takes over: earlier writers still in flight ([`census`]).
        let mut took: Vec<(Fence, u64)> = Vec::new();
        for &t in &card_sub.writes {
            if let Some(m) = self.in_flight.get(&t.backing) {
                for (s, f) in m.overlapping(t.span) {
                    if f == sub.fence {
                        continue;
                    }
                    match took.iter_mut().find(|e| e.0 == f) {
                        Some(e) => e.1 += s.len(),
                        None => took.push((f, s.len())),
                    }
                }
            }
        }
        TAKEN[0].fetch_add(took.iter().map(|e| e.1).sum(), std::sync::atomic::Ordering::Relaxed);
        for (i, &t) in targets.iter().enumerate() {
            self.in_flight
                .entry(t.backing)
                .or_default()
                .insert(t.span, sub.fence);
            // A write's bytes stay as they are until it retires, when the card says which
            // of them it changed ([`card_changed`](Self::card_changed)); in flight they
            // are not copied in. A label's bytes are the card's from now on. The watchers
            // are told now in both cases.
            if i < card_sub.writes.len() {
                self.unseen(t);
            } else {
                self.stale(t);
            }
        }
        let quiet = self.cfg.quiet_epochs;
        let now = self.now();
        for &w in &card_sub.writes[named..] {
            self.stats.unnamed_bytes += w.span.len();
            self.ranges.observe(
                w,
                Seen::GpuWrote {
                    named: false,
                    cpu_quiet: false,
                },
            );
        }
        // Whether the CPU left a block quiet is the block's own: a write is seen block by
        // block (runs of blocks alike seen at once), so what `mem` learns does not depend
        // on how the write's bytes were cut into spans (`crate::span::merged`).
        for &w in &card_sub.writes[..named] {
            let quiet_at = |k: Key| {
                self.blocks
                    .get(&k)
                    .is_none_or(|b| now.0 - b.last_write.0 >= quiet && !b.written)
            };
            let mut runs: Vec<(PhysSpan, bool)> = Vec::new();
            for k in keys_of(w) {
                let cpu_quiet = quiet_at(k);
                let part = Span::new(
                    (k.1 * PAGE_64K).max(w.span.start),
                    (k.1 + 1).saturating_mul(PAGE_64K).min(w.span.end),
                );
                match runs.last_mut() {
                    Some((run, q)) if *q == cpu_quiet => run.span.end = part.end,
                    _ => runs.push((PhysSpan::new(w.backing, part), cpu_quiet)),
                }
            }
            for (run, cpu_quiet) in runs {
                self.ranges.observe(
                    run,
                    Seen::GpuWrote {
                        named: true,
                        cpu_quiet,
                    },
                );
            }
        }
        self.pending.push_back(Pending {
            fence: sub.fence,
            targets,
            writes: card_sub.writes.len(),
            named,
            took,
        });
        self.submitted = sub.fence;
        self.stats.submissions += 1;
        if !work {
            self.stats.label_only += 1;
        }
        // The classes' clock moves per submission; with `epoch_sync`, per submission
        // with work only (a label alone books its bytes in flight and nothing else).
        if work || !self.cfg.epoch_sync {
            self.ranges.advance();
        }
        Split::SubmitRest.lap(&mut lap);
        Ok(())
    }

    /// [`Config::span_memo`]: what the card says no longer shows what it was told
    /// (displaced by another view, unmapped, or not shown for want of card memory) is
    /// told again at its next use.
    fn forget_displaced(&mut self) {
        if let Some(spans) = self.card.take_displaced() {
            for s in spans {
                self.shown_memo.remove(s);
            }
        } else {
            self.shown_memo = RangeMap::new();
        }
    }

    /// Spans counted for `work` ([`crate::unchanged_count`]).
    fn count_spans(&mut self, work: SpanUse, by: [u64; SpanSeen::COUNT]) {
        for (a, n) in self.stats.spans_seen[work as usize].iter_mut().zip(by) {
            *a += n;
        }
        crate::unchanged_count::spans(work, by);
    }

    /// [`gpu_writable`], counted.
    fn gpu_writable(&self, va: Span, phys: PhysSpan) -> Vec<(Span, PhysSpan)> {
        let (parts, barred) = gpu_writable(&self.attrs, va, phys);
        GPU_BARRED_BYTES.fetch_add(barred, std::sync::atomic::Ordering::Relaxed);
        parts
    }

    /// Whether the CPU reads all of `va` through its caches (the title said nothing else):
    /// a read of write-combined or uncached memory goes to memory at every access, many
    /// times slower, so it is not read back only to compare.
    fn cpu_cached(&self, va: Span) -> bool {
        self.attrs.overlapping(va).iter().all(|(_, a)| a.cpu == CpuCaching::Cached)
    }

    /// [`Config::check_every`]: the bytes of `wanted` (what the submission reads and
    /// writes) that `mem` holds fresh on the card, so did not stage, compared with the
    /// card's copy now. Left out: what this or a submission still in flight staged (its
    /// copy may not have run yet), what a card write in flight covers and what `mem` left
    /// on the card (the card's copy is the newer one there).
    fn check_against_card(
        &mut self,
        fence: Fence,
        wanted: &[(Backing, Vec<(Span, Via)>)],
        staging: &Staging,
    ) {
        /// Bytes compared per checked submission at most.
        const BUDGET: u64 = 128 << 20;
        /// Bytes read from the card at once.
        const CHUNK: u64 = 16 << 20;
        /// Differing ranges logged per checked submission.
        const LOGGED: u64 = 8;
        let mut skip: HashMap<Backing, RangeMap<()>> = HashMap::new();
        for st in self.staged.iter().map(AsRef::as_ref).chain(std::iter::once(staging)) {
            for (to, _) in st.slices() {
                skip.entry(to.backing).or_default().insert(to.span, ());
            }
        }
        for (b, m) in &self.in_flight {
            for (s, _) in m.pieces() {
                skip.entry(*b).or_default().insert(s, ());
            }
        }
        for (b, m) in &self.on_card {
            for (s, ()) in m.pieces() {
                skip.entry(*b).or_default().insert(s, ());
            }
        }
        // What may be compared: (backing, bytes, the address they were reached through).
        let mut read = 0;
        let mut candidates: Vec<(Backing, Span, Addr)> = Vec::new();
        for (backing, pieces) in wanted {
            for &(span, via) in pieces {
                read += span.len();
                let parts = skip.get(backing).map_or_else(|| vec![span], |m| m.gaps(span));
                for part in parts {
                    candidates.push((*backing, part, via.0 + (part.start - span.start)));
                }
            }
        }
        let total: u64 = candidates.iter().map(|c| c.1.len()).sum();
        // The window compared: `BUDGET` bytes of the candidates from where the last check
        // stopped, wrapping, so a few checks of a frame's reads cover all of them.
        let start = if total == 0 { 0 } else { self.check_cursor % total };
        let window = total.min(BUDGET);
        let mut chunks: Vec<(Backing, Span, Addr)> = Vec::new();
        let mut take = |from: u64, to: u64| {
            let mut pos = 0;
            for &(b, part, at) in &candidates {
                let (lo, hi) = (pos, pos + part.len());
                pos = hi;
                let (first, last) = (lo.max(from), hi.min(to));
                let mut cut = first;
                while cut < last {
                    let end = last.min(cut + CHUNK);
                    let piece = Span::new(part.start + (cut - lo), part.start + (end - lo));
                    chunks.push((b, piece, at + (cut - lo)));
                    cut = end;
                }
            }
        };
        take(start, (start + window).min(total));
        if start + window > total {
            take(0, start + window - total);
        }
        self.check_cursor = if total == 0 { 0 } else { (start + window) % total };
        let (mut checked, mut differing, mut ranges, mut failed) = (0, 0, 0, 0);
        let over = total - window;
        let (mut title, mut card) = (Vec::new(), Vec::new());
        for (backing, part, at) in chunks {
            let phys = PhysSpan::new(backing, part);
            let n = part.len() as usize;
            title.resize(buffer_len(&self.title, part.len()), 0);
            card.clear();
            card.resize(n, 0);
            if self.title.read(at, phys, &mut title).is_err()
                || self.card.read_now(phys, &mut card).is_err()
            {
                failed += part.len();
                continue;
            }
            checked += part.len();
            let title = &title[..n];
            let diff = title.iter().zip(&card).filter(|(a, b)| a != b).count() as u64;
            if diff == 0 {
                continue;
            }
            differing += diff;
            ranges += 1;
            if ranges <= LOGGED {
                let first = title.iter().zip(&card).position(|(a, b)| a != b).unwrap_or(0);
                let off = part.start + first as u64;
                let key = (backing, off / PAGE_64K);
                let one = PhysSpan::new(backing, Span::new(off, off + 1));
                tracing::warn!(
                    fence = fence.0,
                    at = format_args!("{:#x}", at + first as u64),
                    range = format_args!("{:#x}+{:#x}", at, part.len()),
                    ?backing,
                    offset = format_args!("{off:#x}"),
                    differing = diff,
                    card_zero = card.iter().all(|&b| b == 0),
                    title_zero = title.iter().all(|&b| b == 0),
                    class = ?self.ranges.class_at(one),
                    kind = ?self.kind(key),
                    block = ?self.blocks.get(&key),
                    fresh = self.is_fresh(one),
                    kept_at_retire_of = ?self.kept_by.get(&backing).and_then(|m| m.get(off)).map(|(_, f)| f.0),
                    watched = self.watched.contains(&backing),
                    // Whether the title can have changed the byte unseen: through how
                    // many addresses it is shown (a store through one view of a page
                    // must be learnt through every one), and how long ago its section
                    // was last mapped somewhere (a new view of pages held fresh).
                    views = self.space.views_of(one).len(),
                    mapped_submissions_ago = ?self.mapped_at.get(&backing).map(|&s| self.stats.submissions.saturating_sub(s)),
                    "mem check: the card's copy differs from the title's where mem holds it fresh"
                );
            }
        }
        self.stats.checks += 1;
        self.stats.checked_bytes += checked;
        self.stats.check_differing_bytes += differing;
        self.stats.check_differing_ranges += ranges;
        tracing::info!(
            fence = fence.0,
            read,
            staged = staging.len(),
            checked,
            differing,
            ranges,
            total,
            from = start,
            over,
            failed,
            "mem check: a submission's reads against the card"
        );
    }

    fn retire_inner(&mut self, fence: Fence) -> Result<(), MemError> {
        if fence > self.submitted {
            return Err(MemError::FenceNotSubmitted(fence));
        }
        // A landing that stopped lands before any later one.
        self.finish_landing()?;
        self.card.wait(fence)?;
        self.passed = self.passed.max(fence);
        // The card has run the copies of submissions up to here: their stagings go.
        while self
            .staged
            .front()
            .is_some_and(|st| st.fence <= self.passed)
        {
            if let Some(st) = self.staged.pop_front() {
                self.stats.staged_live -= st.len() as u64;
                // Kept for a later staging once no one else holds it.
                if let Ok(st) = Arc::try_unwrap(st) {
                    self.buffers.give(st.into_bytes());
                }
            }
        }
        self.land_passed()
    }

    fn retire_one_inner(&mut self, fence: Fence) -> Result<(), MemError> {
        self.retire_one_with(fence, None).map(|_| ())
    }

    /// [`Mem::retire_one`]; with `pause` ([`Mem::retire_one_pausing`]), the landing may
    /// stop for it (true: stopped, [`Landing`]).
    fn retire_one_with(&mut self, fence: Fence, pause: Option<&dyn Fn() -> bool>) -> Result<bool, MemError> {
        if fence > self.submitted {
            return Err(MemError::FenceNotSubmitted(fence));
        }
        // A landing that stopped lands before any later one; a settle that finds its
        // bytes in flight comes here for it too.
        self.finish_landing()?;
        // Lock ledger: the parts of this hold, summed for the 5-second line.
        let mut lap = Instant::now();
        self.card.wait(fence)?;
        if fence > self.passed {
            self.passed_alone.insert(fence);
        }
        // The card has run this submission's copies (on its queue, before it).
        let live = &mut self.stats.staged_live;
        let mut gone = Vec::new();
        self.staged.retain(|st| {
            let keep = st.fence != fence;
            if !keep {
                *live -= st.len() as u64;
                gone.push(Arc::clone(st));
            }
            keep
        });
        // Kept for a later staging once no one else holds them.
        for st in gone {
            if let Ok(st) = Arc::try_unwrap(st) {
                self.buffers.give(st.into_bytes());
            }
        }
        Split::RetireRest.lap(&mut lap);
        let before = land_totals();
        let landed = match pause {
            Some(pause) => self.land_passed_steps(pause),
            None => self.land_passed().map(|()| false),
        };
        add_land_parts(before, lap.elapsed());
        landed
    }

    /// [`Mem::land_more`]: a stopped landing goes on.
    fn land_more_inner(&mut self, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        let lap = Instant::now();
        let before = land_totals();
        let landed = self.land_passed_steps(pause);
        add_land_parts(before, lap.elapsed());
        landed
    }
}

/// `ClassMem` on a fake title, card and OS, as tests and the replay use it.
pub type FakeClassMem = ClassMem<FakeTitle, FakeCard, FakeOs>;

impl FakeClassMem {
    /// On fakes, with `cfg`.
    #[must_use]
    pub fn fake(cfg: Config) -> Self {
        Self::new(
            FakeTitle::default(),
            FakeCard::default(),
            FakeOs::default(),
            cfg,
        )
    }
}

/// Tests of landings in parts ([`LandSteps`]): a one-block section at `0x10` blocks,
/// the block after it reserved (for a view beside it), the card's read-write, filled by
/// the CPU; submission 1 writes its first `0x1000` bytes, unnamed (landed in full). The
/// caller sets the card to change every other two bytes: 1,024 runs.
#[cfg(test)]
pub(crate) fn many_runs(x: &mut dyn Harness) {
    let block = Span::new(0x10 * PAGE_64K, 0x11 * PAGE_64K);
    x.reserve(Span::new(block.start, block.end + PAGE_64K)).unwrap();
    x.section_created(1, PAGE_64K).unwrap();
    x.section_created(2, PAGE_64K).unwrap();
    x.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
    x.set_attrs(block, Attrs { gpu: GpuAccess::ReadWrite, ..Attrs::default() }).unwrap();
    x.cpu_write(block, 100).unwrap();
    let sub = Submission { fence: Fence(1), ..Submission::default() };
    x.submit_unnamed_writes(&sub, &[Span::new(block.start, block.start + 0x1000)]).unwrap();
}

impl<T: TitleMemory, C: CardMemory> ClassMem<T, C, FakeOs> {
    /// Takes the faults an access to `va` of this kind would take, as the OS would
    /// deliver them, until none is left. A fault that is not ours is the title's own: the
    /// fake lets the access through (the oracle has no guards to refuse it either).
    fn take_faults(&mut self, va: Span, write: bool) -> Result<(), MemError> {
        let mut left = 4 * (va.len() / PAGE_64K + 2);
        while let Some(at) = self.os.blocked(va, write) {
            if !self.fault(at, write)? {
                return Ok(());
            }
            left -= 1;
            if left == 0 {
                return Err(MemError::Card("a fault was taken and not handled"));
            }
        }
        Ok(())
    }

    fn inside_kernel_write(&self, span: Span) -> bool {
        self.kernel.values().any(|k| k.contains(span))
    }
}

impl<T: FakeTitleSide, C: FakeCardSide> Harness for ClassMem<T, C, FakeOs> {
    fn cpu_write(&mut self, span: Span, seed: u64) -> Result<(), MemError> {
        for (va, phys) in self.space.resolve(span)? {
            self.take_faults(va, true)?;
            self.title.fill(phys, seed);
            self.os.wrote(va);
        }
        Ok(())
    }

    fn kernel_fill(&mut self, span: Span, seed: u64) -> Result<(), MemError> {
        // Inside an announced kernel write, the kernel writes through the title's view:
        // write-watch sees it and our guards would refuse it (the call would fail).
        // Otherwise it is `DirectStorage` writing through a view of its own: neither.
        let announced = self.inside_kernel_write(span);
        for (va, phys) in self.space.resolve(span)? {
            if announced {
                if self.os.blocked(va, true).is_some() {
                    self.stats.kernel_refused += 1;
                }
                self.os.wrote(va);
            }
            self.title.fill(phys, seed);
        }
        Ok(())
    }

    fn phys_write(&mut self, phys: PhysSpan, seed: u64) {
        self.title.fill(phys, seed);
    }

    fn cpu_digest(&mut self, span: Span) -> Result<u64, MemError> {
        let mut runs = Runs::new();
        for (va, phys) in self.space.resolve(span)? {
            self.take_faults(va, false)?;
            self.title.runs(phys, &mut runs);
        }
        Ok(runs.digest())
    }

    fn card_digests(&self) -> &[(Fence, u64)] {
        self.card.digests()
    }

    fn submit_unnamed(&mut self, sub: &Submission, unnamed: &[Span]) -> Result<(), MemError> {
        self.submit_with_unnamed(sub, unnamed)
    }

    fn in_flight_parts(&self, span: Span) -> Vec<Span> {
        crate::replay::in_flight_parts(&self.space, span, |b| self.in_flight.get(&b))
    }

    fn peek_all(&mut self) -> Vec<(Span, u64)> {
        crate::replay::digests_of_space(&self.space, |phys| {
            let mut runs = Runs::new();
            // What the title would read there: a fault lands the card's bytes.
            crate::replay::look(
                &self.title,
                &self.card,
                phys,
                self.on_card.get(&phys.backing),
                self.in_flight.get(&phys.backing),
                &mut runs,
            );
            runs.digest()
        })
    }

    fn peek(&mut self, span: Span) -> Option<u64> {
        let mut runs = Runs::new();
        for (_, phys) in self.space.resolve(span).ok()? {
            crate::replay::look(
                &self.title,
                &self.card,
                phys,
                self.on_card.get(&phys.backing),
                self.in_flight.get(&phys.backing),
                &mut runs,
            );
        }
        Some(runs.digest())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::copy::FakeAlwaysCopy;
    use crate::iface::{GpuAccess, Label, UseHint};
    use crate::replay::{Checks, replay_with};
    use crate::trace::{Event, Record};

    const P: u64 = PAGE_64K;

    fn s(a: u64, b: u64) -> Span {
        Span::new(a, b)
    }

    fn texture() -> Attrs {
        Attrs {
            gpu: GpuAccess::Read,
            hint: UseHint::Texture,
            ..Attrs::default()
        }
    }

    /// A private texture (write-watched), filled, then read by the card while the CPU
    /// leaves it alone until it is armed; the CPU writes it after the last ask and before
    /// the arming.
    fn write_before_arming() -> Vec<Event> {
        let tex = s(0x40 * P, 0x41 * P);
        let mut ev = vec![Event::Allocate(tex, texture()), Event::CpuWrite(tex)];
        let mut fence = 0;
        let mut read = |ev: &mut Vec<Event>| {
            fence += 1;
            ev.push(Event::Submit(Submission {
                fence: Fence(fence),
                reads: vec![tex],
                ..Submission::default()
            }));
            ev.push(Event::Retire(Fence(fence)));
        };
        for _ in 0..3 {
            read(&mut ev);
        }
        // Quiet for 3 epochs since the write the first ask saw: the next use arms it. The
        // write below is after the last ask, made while the block is open: no fault.
        ev.push(Event::CpuWrite(s(tex.start + 0x100, tex.start + 0x180)));
        read(&mut ev);
        read(&mut ev);
        ev
    }

    fn run(mem: &mut FakeClassMem, events: Vec<Event>) -> crate::replay::ReplayReport {
        replay_with(
            events
                .into_iter()
                .map(|event| Ok(Record { nanos: 0, event })),
            mem,
            &mut FakeAlwaysCopy::fake(),
            Checks {
                at_retire: true,
                ..Checks::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn asking_once_more_catches_a_write_made_before_the_protection() {
        let cfg = Config::quiet(3);
        let mut m = FakeClassMem::fake(cfg);
        let report = run(&mut m, write_before_arming());
        assert!(report.agrees(), "{:#?}", report.divergences);
        assert_eq!(m.stats().armed_caught, 1);

        // Arming without the last ask lets the card read stale bytes: the replay sees it.
        let mut broken = FakeClassMem::fake(cfg);
        broken.skip_once_more = true;
        let report = run(&mut broken, write_before_arming());
        assert!(!report.agrees());
        assert!(
            report.divergences[0]
                .what
                .contains("read other bytes on the card"),
            "{:#?}",
            report.divergences
        );
    }

    /// A card write is seen block by block: two writes that touch, one over a block the
    /// CPU left alone and one reaching into a block it just wrote, class the same bytes
    /// as the one span they merge into.
    #[test]
    fn a_card_write_is_classed_the_same_however_its_spans_are_cut() {
        let classes_after = |writes: Vec<Span>| {
            let mut m = FakeClassMem::fake(Config::quiet(2));
            let all = s(0x10 * P, 0x12 * P);
            m.reserve(all).unwrap();
            m.section_created(1, 2 * P).unwrap();
            m.map_view(all, 1, 0, Protection::READ_WRITE).unwrap();
            let rw = Attrs {
                gpu: GpuAccess::ReadWrite,
                ..Attrs::default()
            };
            m.set_attrs(all, rw).unwrap();
            // The card reads both blocks for a while; the CPU leaves them alone.
            for f in 1..=3 {
                m.submit(&Submission {
                    fence: Fence(f),
                    reads: vec![all],
                    ..Submission::default()
                })
                .unwrap();
                m.retire(Fence(f)).unwrap();
            }
            // The CPU writes the second block now; the first it never wrote.
            m.cpu_write(s(0x11 * P, 0x11 * P + 0x40), 1).unwrap();
            m.submit(&Submission {
                fence: Fence(4),
                writes,
                ..Submission::default()
            })
            .unwrap();
            let book = m.ranges().book();
            [0, 0x80, 0x100, P - 1, P, P + 0x100]
                .map(|o| book.class_at(Backing::Section(1), o))
        };
        let found = vec![s(0x10 * P, 0x10 * P + 0x100), s(0x10 * P + 0x80, 0x11 * P + 0x100)];
        let merged = crate::span::merged(&found);
        assert_eq!(merged.len(), 1);
        let a = classes_after(found);
        assert_eq!(a, classes_after(merged));
        assert_eq!(a[0], Some(Class::G), "the block the CPU left alone");
        assert_ne!(a[4], Some(Class::G), "the block the CPU just wrote");
    }

    /// #139: a card write over a view the title maps GPU-read-only (or not GPU-visible) is
    /// not declared there and never lands there: the title's own bytes stay. Beside it,
    /// where the GPU may write (said, or not said), the write lands as before.
    #[test]
    fn card_writes_never_land_where_the_title_maps_the_gpu_without_write() {
        let mut m = FakeClassMem::fake(Config::default());
        let all = s(0x10 * P, 0x14 * P);
        m.reserve(all).unwrap();
        m.section_created(1, 4 * P).unwrap();
        m.map_view(all, 1, 0, Protection::READ_WRITE).unwrap();
        let gpu = |gpu| Attrs { gpu, ..Attrs::default() };
        let (writable, read_only, unseen, unsaid) =
            (s(0x10 * P, 0x11 * P), s(0x11 * P, 0x12 * P), s(0x12 * P, 0x13 * P), s(0x13 * P, 0x14 * P));
        m.set_attrs(writable, gpu(GpuAccess::ReadWrite)).unwrap();
        m.set_attrs(read_only, gpu(GpuAccess::Read)).unwrap();
        m.set_attrs(unseen, gpu(GpuAccess::None)).unwrap();
        m.cpu_write(all, 5).unwrap();
        let before = [writable, read_only, unseen, unsaid].map(|r| m.cpu_digest(r).unwrap());
        let barred = gpu_protection_clips()[0];
        m.submit(&Submission {
            fence: Fence(1),
            writes: vec![all],
            ..Submission::default()
        })
        .unwrap();
        m.retire(Fence(1)).unwrap();
        let after = [writable, read_only, unseen, unsaid].map(|r| m.cpu_digest(r).unwrap());
        assert_ne!(after[0], before[0], "GPU read-write: the card's write lands");
        assert_eq!(after[1], before[1], "GPU read-only: the title's bytes stay");
        assert_eq!(after[2], before[2], "not GPU-visible: the title's bytes stay");
        assert_ne!(after[3], before[3], "nothing said of the GPU: it may write, the write lands");
        assert!(!m.in_flight(read_only), "never declared written");
        assert!(gpu_protection_clips()[0] >= barred + 2 * P, "counted");
    }

    /// #139: with [`Config::compare_uncached`] off, the title's bytes are read back to compare
    /// with the card's only through views the CPU reads cached (said, or not said);
    /// write-combined and uncached ones are not.
    #[test]
    fn write_combined_and_uncached_views_are_not_read_back_to_compare() {
        let mut m = FakeClassMem::fake(Config::default());
        let all = s(0x10 * P, 0x13 * P);
        m.reserve(all).unwrap();
        m.section_created(1, 3 * P).unwrap();
        m.map_view(all, 1, 0, Protection::READ_WRITE).unwrap();
        let cpu = |cpu| Attrs { cpu, gpu: GpuAccess::ReadWrite, ..Attrs::default() };
        m.set_attrs(s(0x10 * P, 0x11 * P), cpu(CpuCaching::Cached)).unwrap();
        m.set_attrs(s(0x11 * P, 0x12 * P), cpu(CpuCaching::WriteCombined)).unwrap();
        m.set_attrs(s(0x12 * P, 0x12 * P + 0x100), cpu(CpuCaching::Uncached)).unwrap();
        assert!(m.cpu_cached(s(0x10 * P, 0x11 * P)));
        assert!(!m.cpu_cached(s(0x10 * P, 0x11 * P + 1)), "one write-combined byte");
        assert!(!m.cpu_cached(s(0x12 * P, 0x12 * P + 0x80)), "uncached");
        assert!(m.cpu_cached(s(0x12 * P + 0x100, 0x13 * P)), "nothing said: cached");
    }

    /// Fresh bytes are copied once, whatever submission reads them next and whether or
    /// not the copy has run yet: the backend runs every staging's copies on one upload
    /// queue, in staging order, and each submission's queue waits for its own there, so a
    /// copy staged earlier is on the card before any later submission runs. A title write
    /// (here beside the bytes read: the block goes stale) makes them copied again, once.
    #[test]
    fn fresh_bytes_are_copied_once_for_every_later_submission() {
        let mut m = FakeClassMem::fake(Config::default());
        let all = s(0x10 * P, 0x11 * P);
        m.reserve(all).unwrap();
        m.section_created(1, P).unwrap();
        m.map_view(all, 1, 0, Protection::READ_WRITE).unwrap();
        m.set_attrs(
            all,
            Attrs {
                gpu: GpuAccess::Read,
                ..Attrs::default()
            },
        )
        .unwrap();
        let copied = |m: &mut FakeClassMem, f: u64| {
            let before = m.stats().bytes_in;
            m.submit(&Submission {
                fence: Fence(f),
                reads: vec![all],
                ..Submission::default()
            })
            .unwrap();
            m.stats().bytes_in - before
        };
        assert_eq!(copied(&mut m, 1), P, "first use");
        assert_eq!(copied(&mut m, 2), 0, "fence 1's copy is ahead of it, run or not");
        m.cpu_write(s(0x10 * P + 0x800, 0x10 * P + 0x840), 7).unwrap();
        assert!(copied(&mut m, 3) > 0, "written: copied again");
        assert_eq!(copied(&mut m, 4), 0, "once");
        m.retire(Fence(4)).unwrap();
        assert_eq!(copied(&mut m, 5), 0);
    }

    /// `check_every`: a write `mem` saw is staged and checks clean; a write it missed
    /// (bytes changed behind its back) shows as card bytes that differ where `mem` holds
    /// them fresh.
    #[test]
    fn the_check_finds_a_write_mem_missed() {
        let mut m = FakeClassMem::fake(Config {
            check_every: 1,
            ..Config::default()
        });
        let all = s(0x10 * P, 0x11 * P);
        m.reserve(all).unwrap();
        m.section_created(1, P).unwrap();
        m.map_view(all, 1, 0, Protection::READ_WRITE).unwrap();
        m.set_attrs(
            all,
            Attrs {
                gpu: GpuAccess::Read,
                ..Attrs::default()
            },
        )
        .unwrap();
        let read = |m: &mut FakeClassMem, f: u64| {
            m.submit(&Submission {
                fence: Fence(f),
                reads: vec![all],
                ..Submission::default()
            })
            .unwrap();
            m.retire(Fence(f)).unwrap();
        };
        m.cpu_write(s(0x10 * P, 0x10 * P + 0x100), 1).unwrap();
        read(&mut m, 1);
        read(&mut m, 2);
        // A write `mem` is told of (it faults on the guard): staged again, clean.
        m.cpu_write(s(0x10 * P + 0x40, 0x10 * P + 0x80), 2).unwrap();
        read(&mut m, 3);
        assert_eq!(m.stats().checks, 3);
        assert!(m.stats().checked_bytes > 0);
        assert_eq!(m.stats().check_differing_bytes, 0);
        // Bytes changed behind `mem`'s back: the card's copy is stale and not staged.
        m.title_mut()
            .fill(PhysSpan::new(Backing::Section(1), s(0x200, 0x240)), 9);
        read(&mut m, 4);
        let st = m.stats();
        assert_eq!(st.checks, 4);
        assert_eq!(st.check_differing_ranges, 1);
        assert!(st.check_differing_bytes > 0 && st.check_differing_bytes <= 0x40);
    }

    /// A card write changed every other two bytes of a buffer (as an unnamed write that
    /// leaves a million such runs): the bytes between the runs are the card's still, so
    /// the landing holds the range fresh with one insert, not one per run. A title store
    /// in flight to bytes the card left alone keeps those out of it (two inserts).
    #[test]
    fn a_landing_whose_gaps_match_the_card_is_fresh_in_few_inserts() {
        for store in [false, true] {
            let mut m = FakeClassMem::fake(Config {
                lazy_s: false,
                ..Config::BY_RUNS
            });
            m.card_mut().touch_stride = 2;
            let block = s(0x10 * P, 0x11 * P);
            let buf = s(block.start, block.start + 0x1000);
            m.reserve(block).unwrap();
            m.section_created(1, P).unwrap();
            m.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
            m.set_attrs(
                block,
                Attrs {
                    gpu: GpuAccess::ReadWrite,
                    ..Attrs::default()
                },
            )
            .unwrap();
            m.cpu_write(buf, 100).unwrap();
            // Unnamed: S, landed in full after the fence.
            m.submit_with_unnamed(
                &Submission {
                    fence: Fence(1),
                    writes: vec![buf],
                    ..Submission::default()
                },
                &[buf],
            )
            .unwrap();
            if store {
                // Bytes 2..4: a run the card does not touch.
                m.cpu_write(s(buf.start + 2, buf.start + 4), 200).unwrap();
            }
            let (before, calls) = (m.stats(), LAND_PARTS_CALLS.get());
            m.retire(Fence(1)).unwrap();
            let st = m.stats();
            let phys = |a, b| PhysSpan::new(Backing::Section(1), s(a, b));
            assert_eq!(st.bytes_out - before.bytes_out, 0x800, "every other two bytes landed");
            if store {
                assert!(!m.is_fresh(phys(2, 4)), "the title's store is not the card's");
            }
            // Landed in parts (small parts, [`LandSteps`]), each part compares its own
            // runs and the bytes between parts are not compared: the counts are per part.
            if LAND_PARTS_CALLS.get() - calls > 1 {
                continue;
            }
            let inserts = st.fresh_inserts - before.fresh_inserts;
            assert_eq!(st.fresh_by_compare - before.fresh_by_compare, 1);
            if store {
                assert_eq!(inserts, 2, "around the title's store");
                assert!(m.is_fresh(phys(0, 2)) && m.is_fresh(phys(4, 6)));
            } else {
                assert_eq!(inserts, 1, "one insert for the landing");
                assert!(m.is_fresh(phys(0, 0xffe)), "from the first run to the end of the last");
            }
        }
    }

    /// A submission lands what its card changed at its own retire, also where a later
    /// submission still in flight declared the same range and took its bytes over (the
    /// title is told of the first one then; the later one lands only what lies between
    /// its own copies out). The census counts the bytes changing hands.
    #[test]
    fn a_write_lands_at_its_own_retire_under_a_later_write_in_flight() {
        let mut m = FakeClassMem::fake(Config {
            lazy_s: false,
            ..Config::BY_RUNS
        });
        let block = s(0x10 * P, 0x11 * P);
        let buf = s(block.start, block.start + 0x1000);
        m.reserve(block).unwrap();
        m.section_created(1, P).unwrap();
        m.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
        m.cpu_write(buf, 100).unwrap();
        let before = census();
        let card = |m: &mut FakeClassMem| {
            let mut out = vec![0; 0x1000];
            m.card_mut().pages.read(PhysSpan::new(Backing::Section(1), s(0, 0x1000)), &mut out);
            out
        };
        let mut outputs = Vec::new();
        for fence in [1, 2] {
            m.submit_with_unnamed(
                &Submission {
                    fence: Fence(fence),
                    writes: vec![buf],
                    ..Submission::default()
                },
                &[buf],
            )
            .unwrap();
            outputs.push(card(&mut m));
        }
        assert_ne!(outputs[0], outputs[1], "each wrote its own bytes");
        let landed = m.stats().bytes_out;
        m.retire_one(Fence(1)).unwrap();
        assert_eq!(m.stats().bytes_out - landed, 0x1000, "the first lands its bytes at its own retire");
        let mut title = vec![0; 0x1000];
        // (Read past the write still in flight: the title's own bytes, as a load sees them.)
        m.title_mut().read(buf.start, PhysSpan::new(Backing::Section(1), s(0, 0x1000)), &mut title).unwrap();
        assert_eq!(title, outputs[0], "what the title is told of is in its memory");
        let now = census();
        // (Counted over the process: other tests may add to them meanwhile.)
        assert!(now[0] - before[0] >= 0x1000, "taken over at the second's submit");
        assert!(now[1] - before[1] >= 0x1000 && now[2] > before[2], "under the second at the first's retire");
        m.retire_one(Fence(2)).unwrap();
        assert!(census()[3] > before[3]);
        m.title_mut().read(buf.start, PhysSpan::new(Backing::Section(1), s(0, 0x1000)), &mut title).unwrap();
        assert_eq!(title, outputs[1], "then the second's, which it wrote after");
    }

    /// A landing leaves out the bytes an earlier landing brought while it was in flight
    /// and that are still those: only where its own bytes differ does it land.
    #[test]
    fn a_landing_leaves_out_what_an_earlier_one_brought() {
        let changed = [s(0, 8), s(16, 32), s(40, 48)];
        let landed = [s(4, 20), s(44, 60)];
        // Nothing the same: all of it lands.
        assert_eq!(not_landed_already(&changed, &landed, |_| false), changed);
        // All the same where they overlap: only the rest lands.
        assert_eq!(not_landed_already(&changed, &landed, |_| true), [s(0, 4), s(20, 32), s(40, 44)]);
        // The same in one place only.
        assert_eq!(not_landed_already(&changed, &landed, |x| x == s(16, 20)), [s(0, 8), s(20, 32), s(40, 48)]);
        assert_eq!(not_landed_already(&changed, &[], |_| true), changed);
    }

    /// A kernel write (a file read into title memory) cannot take our faults: its pages
    /// stay writable from its begin to its end, also when a submission uses the block
    /// meanwhile, which would guard it again (the read then failed on a read-only
    /// buffer, and the title's load with it). The guard is set when the write ends, and
    /// what the kernel wrote is copied at the next use.
    #[test]
    fn a_block_under_a_kernel_write_stays_open_through_a_submission() {
        let mut m = FakeClassMem::fake(Config::quiet(1));
        m.os_mut().can_watch = false;
        let block = s(0x10 * P, 0x11 * P);
        let buf = s(block.start, block.start + 0x1000);
        m.reserve(block).unwrap();
        m.section_created(1, P).unwrap();
        m.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
        m.cpu_write(buf, 100).unwrap();
        let read = |m: &mut FakeClassMem, fence| {
            m.submit(&Submission {
                fence: Fence(fence),
                reads: vec![buf],
                ..Submission::default()
            })
            .unwrap();
            m.retire(Fence(fence)).unwrap();
        };
        read(&mut m, 1);
        read(&mut m, 2);
        assert_eq!(m.os_mut().guard_at(buf.start), Guard::ReadOnly, "guarded once used");
        let write = m.kernel_write_begin(buf).unwrap();
        assert_eq!(m.os_mut().guard_at(buf.start), Guard::Open, "opened for the kernel");
        read(&mut m, 3);
        assert_eq!(m.os_mut().guard_at(buf.start), Guard::Open, "still open: the kernel is writing");
        let before = m.stats().bytes_in;
        m.kernel_fill(buf, 300).unwrap();
        assert_eq!(m.stats().kernel_refused, 0, "the kernel's write is not refused");
        m.kernel_write_end(write).unwrap();
        assert_eq!(m.os_mut().guard_at(buf.start), Guard::ReadOnly, "guarded again once it ended");
        read(&mut m, 4);
        assert!(m.stats().bytes_in > before, "what the kernel wrote is copied at the next use");
    }

    /// As above, on a card that reads back only the bytes it changed (the device's card
    /// finding the changes itself): the bytes between the runs are not in the read-back,
    /// so the card says which equal the title's. A title store in flight that wrote zeros
    /// there (the value such a read-back has between the runs) is not taken for the
    /// card's; the rest is held fresh in a few inserts, not one per run.
    #[test]
    fn a_landing_read_back_in_part_is_compared_by_the_card() {
        let mut m = FakeClassMem::fake(Config {
            lazy_s: false,
            ..Config::BY_RUNS
        });
        m.card_mut().touch_stride = 2;
        m.card_mut().changed_only = true;
        let block = s(0x10 * P, 0x11 * P);
        let buf = s(block.start, block.start + 0x1000);
        m.reserve(block).unwrap();
        m.section_created(1, P).unwrap();
        m.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
        m.set_attrs(
            block,
            Attrs {
                gpu: GpuAccess::ReadWrite,
                ..Attrs::default()
            },
        )
        .unwrap();
        m.cpu_write(buf, 100).unwrap();
        m.submit_with_unnamed(
            &Submission {
                fence: Fence(1),
                writes: vec![buf],
                ..Submission::default()
            },
            &[buf],
        )
        .unwrap();
        // Bytes 2..4, a run the card does not touch: the title stores zeros.
        let phys = |a, b| PhysSpan::new(Backing::Section(1), s(a, b));
        m.cpu_write(s(buf.start + 2, buf.start + 4), 200).unwrap();
        m.title_mut().pages.write(phys(2, 4), &[0, 0]);
        let (before, calls) = (m.stats(), LAND_PARTS_CALLS.get());
        m.retire(Fence(1)).unwrap();
        let st = m.stats();
        assert_eq!(st.bytes_out - before.bytes_out, 0x800, "every other two bytes landed");
        assert!(!m.is_fresh(phys(2, 4)), "the title's store is not the card's");
        // Landed in parts (small parts, [`LandSteps`]), each part compares its own runs
        // and the bytes between parts are not compared: the counts are per part.
        if LAND_PARTS_CALLS.get() - calls == 1 {
            assert_eq!(st.fresh_by_compare - before.fresh_by_compare, 1, "the card told");
            assert!(m.is_fresh(phys(0, 2)) && m.is_fresh(phys(4, 0xffe)));
            assert_eq!(st.fresh_inserts - before.fresh_inserts, 2, "around the title's store");
        }
        let mut got = [9u8; 2];
        m.title_mut().pages.read(phys(2, 4), &mut got);
        assert_eq!(got, [0, 0], "the title's store stays");
    }

    /// A range whose stale bytes are many small runs is copied in with one read of title
    /// memory for the runs that lie close together, not one each; the bytes staged are
    /// the stale runs alone, and the card ends up with the title's bytes.
    #[test]
    fn stale_runs_close_together_are_read_from_the_title_at_once() {
        let mut m = FakeClassMem::fake(Config::BY_RUNS);
        let block = s(0x10 * P, 0x13 * P);
        m.reserve(block).unwrap();
        m.section_created(1, 3 * P).unwrap();
        m.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
        let read = |m: &mut FakeClassMem, fence: u64| {
            m.submit(&Submission { fence: Fence(fence), reads: vec![block], ..Submission::default() }).unwrap();
            m.retire(Fence(fence)).unwrap();
        };
        m.cpu_write(block, 1).unwrap();
        read(&mut m, 1);
        let first = m.stats();
        assert_eq!((first.bytes_in, first.title_reads), (3 * P, 1), "one stale range: one read");
        // 100 runs of 3 bytes every 64 bytes in the first block, and one far from them, go
        // stale with other bytes in the title (as a card's sparse stores leave them once
        // only changed bytes go stale; a CPU write here makes its whole block stale).
        let backing = Backing::Section(1);
        let mut runs: Vec<Span> = (0..100u64).map(|i| s(0x100 + i * 64, 0x103 + i * 64)).collect();
        runs.push(s(2 * P + 8, 2 * P + 16));
        for &run in &runs {
            m.fresh.get_mut(&backing).expect("fresh").remove(run);
            m.title_mut().pages.write(PhysSpan::new(backing, run), &vec![0xa5; run.len() as usize]);
        }
        read(&mut m, 2);
        let st = m.stats();
        assert_eq!(st.bytes_in - first.bytes_in, 308, "the stale runs alone are staged");
        assert_eq!(st.title_reads - first.title_reads, 2, "one read for the 100 runs, one for the far one");
        let phys = PhysSpan::new(Backing::Section(1), s(0, 3 * P));
        let (mut title, mut card) = (vec![0u8; (3 * P) as usize], vec![0u8; (3 * P) as usize]);
        m.title_mut().pages.read(phys, &mut title);
        m.card_mut().pages.read(phys, &mut card);
        assert!(title == card, "the card holds the title's bytes");
    }

    /// Stale runs a few bytes apart go to the card as one piece with the fresh bytes
    /// between them; runs farther apart each alone. The card holds the title's bytes.
    #[test]
    fn stale_runs_a_few_bytes_apart_are_staged_as_one_piece() {
        {
            let mut m = FakeClassMem::fake(Config::BY_RUNS);
            let block = s(0x10 * P, 0x11 * P);
            m.reserve(block).unwrap();
            m.section_created(1, P).unwrap();
            m.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
            let read = |m: &mut FakeClassMem, fence: u64| {
                m.submit(&Submission { fence: Fence(fence), reads: vec![block], ..Submission::default() }).unwrap();
                m.retire(Fence(fence)).unwrap();
            };
            m.cpu_write(block, 1).unwrap();
            read(&mut m, 1);
            let first = m.stats();
            let uploaded = m.card_mut().uploaded;
            // Ten runs of 3 bytes every 16 (13 fresh bytes between them), and one 1,000
            // bytes further.
            let backing = Backing::Section(1);
            let mut runs: Vec<Span> = (0..10u64).map(|i| s(0x100 + i * 16, 0x103 + i * 16)).collect();
            runs.push(s(0x100 + 1000, 0x100 + 1004));
            for &run in &runs {
                m.fresh.get_mut(&backing).expect("fresh").remove(run);
                m.title_mut().pages.write(PhysSpan::new(backing, run), &vec![0x5a; run.len() as usize]);
            }
            read(&mut m, 2);
            let st = m.stats();
            assert_eq!(st.bytes_in - first.bytes_in, 34, "the stale bytes, counted alike");
            // Joined: the ten runs and the nine gaps of 13 bytes in one piece, the far run
            // in another.
            assert_eq!(m.card_mut().uploaded - uploaded, 34 + 9 * 13);
            let phys = PhysSpan::new(backing, s(0, P));
            let (mut title, mut card) = (vec![0u8; P as usize], vec![0u8; P as usize]);
            m.title_mut().pages.read(phys, &mut title);
            m.card_mut().pages.read(phys, &mut card);
            assert!(title == card, "the card holds the title's bytes");
            assert!(m.is_fresh(phys));
        }
    }

    /// As above, on a card that reads back in part only its large writes (the device's
    /// card hashes those by pieces whatever its mode, and copies the others out whole):
    /// asked by submission, not once for the card, or the zeros such a read-back has
    /// between the runs would be compared as the card's bytes.
    #[test]
    fn a_large_landing_read_back_in_part_is_compared_by_the_card() {
        let mut m = FakeClassMem::fake(Config {
            lazy_s: false,
            ..Config::BY_RUNS
        });
        m.card_mut().touch_stride = 2;
        m.card_mut().changed_only_from = 0x1000;
        let block = s(0x10 * P, 0x11 * P);
        let buf = s(block.start, block.start + 0x1000);
        m.reserve(block).unwrap();
        m.section_created(1, P).unwrap();
        m.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
        m.set_attrs(
            block,
            Attrs {
                gpu: GpuAccess::ReadWrite,
                ..Attrs::default()
            },
        )
        .unwrap();
        m.cpu_write(buf, 100).unwrap();
        m.submit_with_unnamed(
            &Submission {
                fence: Fence(1),
                writes: vec![buf],
                ..Submission::default()
            },
            &[buf],
        )
        .unwrap();
        // Bytes 2..4, a run the card does not touch: the title stores zeros.
        let phys = |a, b| PhysSpan::new(Backing::Section(1), s(a, b));
        m.cpu_write(s(buf.start + 2, buf.start + 4), 200).unwrap();
        m.title_mut().pages.write(phys(2, 4), &[0, 0]);
        let (before, calls) = (m.stats(), LAND_PARTS_CALLS.get());
        m.retire(Fence(1)).unwrap();
        let st = m.stats();
        assert_eq!(st.bytes_out - before.bytes_out, 0x800, "every other two bytes landed");
        assert!(!m.is_fresh(phys(2, 4)), "the title's store is not the card's");
        // Landed in parts (small parts, [`LandSteps`]), each part compares its own runs
        // and the bytes between parts are not compared: the counts are per part.
        if LAND_PARTS_CALLS.get() - calls == 1 {
            assert_eq!(st.fresh_by_compare - before.fresh_by_compare, 1, "the card told");
            assert!(m.is_fresh(phys(0, 2)) && m.is_fresh(phys(4, 0xffe)));
            assert_eq!(st.fresh_inserts - before.fresh_inserts, 2, "around the title's store");
        }
        let mut got = [9u8; 2];
        m.title_mut().pages.read(phys(2, 4), &mut got);
        assert_eq!(got, [0, 0], "the title's store stays");
    }

    /// A card write into a section the title sees through `views` (each `(address,
    /// section offset, length)`), every other `stride` bytes changed: what `mem` and the
    /// oracle hold after its landing, `mem`'s bytes landed, and the alias map's operations.
    fn land_through_views(views: &[(u64, u64, u64)], write: Span, stride: u64) -> (bool, u64, u64) {
        use crate::replay::Harness;
        let mut m = FakeClassMem::fake(Config {
            lazy_s: false,
            ..Config::BY_RUNS
        });
        let mut o = FakeAlwaysCopy::fake();
        m.card_mut().touch_stride = stride;
        o.card_mut().touch_stride = stride;
        let section_len = views.iter().map(|v| v.1 + v.2).max().unwrap();
        let rw = Attrs {
            gpu: GpuAccess::ReadWrite,
            ..Attrs::default()
        };
        for x in [&mut m as &mut dyn Harness, &mut o as &mut dyn Harness] {
            x.section_created(1, section_len).unwrap();
            for &(at, offset, len) in views {
                x.reserve(s(at, at + len)).unwrap();
                x.map_view(s(at, at + len), 1, offset, Protection::READ_WRITE).unwrap();
                x.set_attrs(s(at, at + len), rw).unwrap();
            }
            x.cpu_write(write, 100).unwrap();
            x.submit_unnamed_writes(
                &Submission {
                    fence: Fence(1),
                    writes: vec![write],
                    ..Submission::default()
                },
                &[write],
            )
            .unwrap();
            x.retire(Fence(1)).unwrap();
        }
        let ops = ALIAS_MAP_OPS.get();
        let same = m.peek_all() == o.peek_all();
        (same, m.stats().bytes_out, ops)
    }

    /// A section shown through sixteen 64 KiB views one after another (as the HLE maps
    /// them) is no alias: a landing of 131,072 runs over all of it takes each view whole,
    /// with no map, and lands what the oracle lands.
    #[test]
    fn adjacent_views_land_without_an_alias_map() {
        let views: Vec<(u64, u64, u64)> = (0..16).map(|i| (0x100 * P + i * P, i * P, P)).collect();
        let before = ALIAS_MAP_OPS.get();
        let (same, bytes_out, ops) = land_through_views(&views, s(0x100 * P, 0x110 * P), 4);
        assert!(same, "the title's bytes are the oracle's");
        assert_eq!(bytes_out, 8 * P, "every other four bytes, once");
        assert_eq!(ops - before, 0, "no alias map");
    }

    /// Two views of the same 64 KiB of a section (aliases): the card's write through one
    /// lands once per physical byte, the map cut by view, not by run: one operation for
    /// each of the two views showing it, per landing call (a landing in parts,
    /// [`LandSteps`], makes one call a part; its 8,192 runs are two parts at
    /// 4,096 a part).
    #[test]
    fn aliased_views_land_each_byte_once_cut_by_view() {
        let views = [(0x100 * P, 0, P), (0x200 * P, 0, P), (0x101 * P, P, P)];
        let (before, calls_before) = (ALIAS_MAP_OPS.get(), LAND_PARTS_CALLS.get());
        let (same, bytes_out, ops) = land_through_views(&views, s(0x100 * P, 0x100 * P + 0x8000), 2);
        let calls = LAND_PARTS_CALLS.get() - calls_before;
        assert!(same, "the title's bytes are the oracle's, through both views");
        assert_eq!(bytes_out, 0x4000, "once per physical byte");
        assert!(calls >= 1, "landed");
        assert_eq!(ops - before, 2 * calls, "one operation for each of the two views, per landing call");
    }

    /// The blocks a landing's runs touch, each once and in order, however many runs
    /// fall in each and whether a run crosses into the next block.
    #[test]
    fn a_landing_s_blocks_come_once_each() {
        let b = Backing::Section(1);
        let parts: Vec<Span> = (0..0x300).map(|i| s(i * 0x100, i * 0x100 + 2)).collect();
        let mut with_edge = parts.clone();
        with_edge.push(s(3 * P - 1, 3 * P + 1));
        with_edge.push(s(5 * P + 4, 5 * P + 8));
        assert_eq!(keys_in_order(b, &parts), vec![(b, 0), (b, 1), (b, 2)]);
        assert_eq!(
            keys_in_order(b, &with_edge),
            vec![(b, 0), (b, 1), (b, 2), (b, 3), (b, 5)]
        );
    }

    /// A check falls due every `check_every` submissions and is taken by the first from
    /// there that names title memory, not by one that names none.
    #[test]
    fn a_due_check_waits_for_a_submission_that_reads() {
        let mut m = FakeClassMem::fake(Config {
            check_every: 2,
            ..Config::BY_RUNS
        });
        let all = s(0x10 * P, 0x11 * P);
        m.reserve(all).unwrap();
        m.section_created(1, P).unwrap();
        m.map_view(all, 1, 0, Protection::READ_WRITE).unwrap();
        let submit = |m: &mut FakeClassMem, f: u64, reads: Vec<Span>| {
            m.submit(&Submission {
                fence: Fence(f),
                reads,
                ..Submission::default()
            })
            .unwrap();
            m.retire(Fence(f)).unwrap();
        };
        submit(&mut m, 1, vec![all]);
        submit(&mut m, 2, Vec::new());
        assert_eq!(m.stats().checks, 0, "due at the second, which reads nothing");
        submit(&mut m, 3, Vec::new());
        submit(&mut m, 4, vec![all]);
        assert_eq!(m.stats().checks, 1, "taken by the next that reads");
        submit(&mut m, 5, vec![all]);
        assert_eq!(m.stats().checks, 1, "not due again until the sixth");
    }

    /// Random layouts: private allocations (watched or not, touching or apart, some freed
    /// or reprotected in part, so a backing shows in several pieces) and a section shown
    /// at two addresses; random CPU and kernel writes, uses by the card, and questions of
    /// each watcher over random ranges. Asking write-watch once per run of blocks gives
    /// every watcher the same spans as asking block by block, leaves the same pages to be
    /// reported later (the same reset), and keeps every other count the same.
    #[test]
    fn written_for_by_runs_gives_what_block_by_block_gives() {
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let watchers = [Watcher::Desc, Watcher::Fill, Watcher::Refill];
        let mut queries = [0u64; 2];
        for _layout in 0..60 {
            let mut a = FakeClassMem::fake(Config::quiet(2));
            let mut b = FakeClassMem::fake(Config::quiet(2));
            b.per_block_asks = true;
            let base = 0x100 * P;
            let mut at = base;
            let mut allocs = Vec::new();
            for _ in 0..=next(6) {
                at += [0, 0x1000 * next(16), P * next(3)][next(3) as usize];
                let len = (1 + next(6)) * P - 0x1000 * next(16);
                let span = s(at, at + len);
                let watch = next(4) != 0;
                let attrs = if next(2) == 0 { texture() } else { Attrs::default() };
                for m in [&mut a, &mut b] {
                    m.os_mut().can_watch = watch;
                    m.allocate(span, attrs).unwrap();
                }
                allocs.push(span);
                at = span.end;
            }
            // A section shown at two addresses past the allocations (never watched).
            let sec_at = (at / P + 2) * P;
            let sec = s(sec_at, sec_at + 4 * P);
            let alias = s(sec.end + P, sec.end + 5 * P);
            for m in [&mut a, &mut b] {
                m.reserve(s(sec.start, alias.end)).unwrap();
                m.section_created(1, 4 * P).unwrap();
                m.map_view(sec, 1, 0, Protection::READ_WRITE).unwrap();
                m.map_view(alias, 1, 0, Protection::READ_WRITE).unwrap();
            }
            let end = alias.end;
            let rand_span = |next: &mut dyn FnMut(u64) -> u64| {
                let start = base + 0x1000 * next((end - base) / 0x1000);
                let len = 0x1000 * (1 + next(48));
                s(start, (start + len).min(end))
            };
            let mut fence = 0;
            for _step in 0..120 {
                match next(9) {
                    0..=2 => {
                        let span = rand_span(&mut next);
                        let seed = next(1000);
                        let ra = a.cpu_write(span, seed);
                        let rb = b.cpu_write(span, seed);
                        assert_eq!(ra.is_ok(), rb.is_ok());
                    }
                    3..=5 => {
                        let who = watchers[next(3) as usize];
                        let span = rand_span(&mut next);
                        assert_eq!(a.written_for(who, span), b.written_for(who, span), "{who:?} {span:?}");
                    }
                    6 => {
                        let span = rand_span(&mut next);
                        if a.space().resolve(span).is_ok() {
                            fence += 1;
                            let sub = Submission {
                                fence: Fence(fence),
                                reads: vec![span],
                                ..Submission::default()
                            };
                            for m in [&mut a, &mut b] {
                                m.submit(&sub).unwrap();
                                m.retire(Fence(fence)).unwrap();
                            }
                        }
                    }
                    7 => {
                        let span = rand_span(&mut next);
                        assert_eq!(a.kernel_wrote(span).is_ok(), b.kernel_wrote(span).is_ok());
                    }
                    _ => {
                        let alloc = allocs[next(allocs.len() as u64) as usize];
                        let from = alloc.start + 0x1000 * next(alloc.len() / 0x1000);
                        let part = s(from, (from + 0x1000 * (1 + next(8))).min(alloc.end));
                        if a.space().resolve(part).is_err() {
                            continue;
                        }
                        if next(4) == 0 {
                            a.free(part).unwrap();
                            b.free(part).unwrap();
                        } else {
                            let prot = if next(2) == 0 { Protection::READ } else { Protection::READ_WRITE };
                            a.protect(part, prot).unwrap();
                            b.protect(part, prot).unwrap();
                        }
                    }
                }
            }
            for who in watchers {
                let all = s(base, end);
                assert_eq!(a.written_for(who, all), b.written_for(who, all), "{who:?}");
            }
            let all = s(0, end + P);
            assert_eq!(a.os_mut().take_written(all), b.os_mut().take_written(all), "the same pages left to report");
            let (sa, mut sb) = (a.stats(), b.stats());
            assert!(sa.watch_asks <= sb.watch_asks);
            queries[0] += sa.watch_asks;
            queries[1] += sb.watch_asks;
            sb.watch_asks = sa.watch_asks;
            assert_eq!(sa, sb);
            let (ca, cb) = (Mem::counters(&a), Mem::counters(&b));
            for class in crate::class::Class::ALL {
                let untimed = |c: &crate::class::Counter| crate::class::Counter { nanos: 0, ..*c };
                assert_eq!(untimed(ca.get(class)), untimed(cb.get(class)), "{class:?}");
            }
            assert!(a.os().watch_calls <= b.os().watch_calls);
        }
        assert!(queries[0] < queries[1], "fewer questions: {queries:?}");
    }

    /// One watched allocation of 16 blocks, its view cut in pieces by a change of
    /// protection: one question for all of it, where block by block asked 16 (17 with
    /// the cut), and none for a section the OS does not watch.
    #[test]
    fn written_for_asks_write_watch_once_per_run_of_blocks() {
        let heap = s(0x100 * P, 0x110 * P);
        let sec = s(0x200 * P, 0x204 * P);
        let calls = |per_block: bool| {
            let mut m = FakeClassMem::fake(Config::quiet(2));
            m.per_block_asks = per_block;
            m.allocate(heap, Attrs::default()).unwrap();
            m.protect(s(heap.start + 0x3000, heap.start + P + 0x2000), Protection::READ).unwrap();
            m.reserve(sec).unwrap();
            m.section_created(1, 4 * P).unwrap();
            m.map_view(sec, 1, 0, Protection::READ_WRITE).unwrap();
            m.cpu_write(s(heap.start + 5 * P, heap.start + 5 * P + 0x10), 1).unwrap();
            m.cpu_write(s(heap.start + 6 * P - 0x10, heap.start + 6 * P + 0x10), 2).unwrap();
            let before = m.os().watch_calls;
            let first = m.written_for(Watcher::Fill, heap);
            let given = m.written_for(Watcher::Fill, s(heap.start, sec.end));
            let mid = s(heap.start + 4 * P, heap.start + 8 * P);
            m.cpu_write(s(mid.start + 0x2000, mid.start + 0x2010), 3).unwrap();
            let third = m.written_for(Watcher::Fill, mid);
            (m.os().watch_calls - before, m.stats(), (first, given, third))
        };
        let (batched, st, got) = calls(false);
        let (per_block, _, reference) = calls(true);
        assert_eq!(got, reference);
        assert_eq!(got.0, vec![heap], "all of it, the first time");
        assert_eq!(got.1, vec![s(heap.end, sec.end)], "then only what it had not been given");
        assert_eq!(got.2, vec![s(0x104 * P + 0x2000, 0x104 * P + 0x3000)]);
        // 16 blocks, then 16 again (and the section's 4 blocks asked nothing), then 4.
        assert_eq!(batched, 3, "one question per run of blocks");
        assert_eq!(per_block, 18 + 18 + 4, "block by block, and the two cut blocks twice");
        assert_eq!(st.watch_blocks, 16 + 16 + 4);
    }

    /// The same submissions landed in one go and in parts of three runs, stopping at
    /// every point and going on at once ([`LandSteps`]): two writes over the same bytes
    /// (the later one takes them over, so the earlier lands under it) and a label. The
    /// title's bytes, the card's and the bytes landed are the same, and the oracle's.
    #[test]
    fn a_landing_in_parts_lands_what_one_go_lands() {
        let block = s(0x10 * P, 0x11 * P);
        let go = |m: &mut dyn Harness| {
            many_runs(m);
            let label = Label { at: block.start + 0x2000, bytes: 8, value: 7 };
            let sub = Submission { fence: Fence(2), labels: vec![label], ..Submission::default() };
            m.submit_unnamed_writes(&sub, &[s(block.start + 0x800, block.start + 0x1800)]).unwrap();
            m.retire_one(Fence(1)).unwrap();
            m.retire_one(Fence(2)).unwrap();
        };
        let cfg = Config { lazy_s: false, ..Config::BY_RUNS };
        let card = |m: &FakeClassMem| {
            let mut b = vec![0; P as usize];
            m.card().pages.read(PhysSpan::new(Backing::Section(1), s(0, P)), &mut b);
            b
        };
        let mut whole = FakeClassMem::fake(cfg);
        whole.set_land_steps(LandSteps::ONE_GO).unwrap();
        whole.card_mut().touch_stride = 2;
        go(&mut whole);
        let mut parts = FakeClassMem::fake(cfg);
        parts.set_land_steps(LandSteps { runs: 3, every_point: true }).unwrap();
        parts.card_mut().touch_stride = 2;
        go(&mut parts);
        let mut o = FakeAlwaysCopy::fake();
        o.card_mut().touch_stride = 2;
        go(&mut o);
        assert_eq!(parts.peek_all(), whole.peek_all());
        assert_eq!(parts.peek_all(), o.peek_all(), "the oracle's");
        assert_eq!(card(&parts), card(&whole));
        assert_eq!(parts.stats().bytes_out, whole.stats().bytes_out, "each byte landed once");
        assert!(parts.landing.is_none() && parts.in_flight.values().all(RangeMap::is_empty));
    }

    /// A landing stops after its first part (`pause` says so at every point); while it
    /// waits, the title stores into bytes the card did not change, maps and unmaps a view
    /// beside it, `DirectStorage` writes bytes it has still to land, and a submission
    /// writes others. Then it goes on to the end. The title's bytes are the oracle's,
    /// which retired first and did the rest after: the stores stay, the kernel's bytes
    /// stay, every byte the card changed lands once, and the later write lands over it.
    #[test]
    fn calls_between_the_parts_of_a_landing_see_it_whole() {
        let block = s(0x10 * P, 0x11 * P);
        let beside = s(block.end, block.end + P);
        let store = s(block.start + 0xF02, block.start + 0xF04);
        let kernel = s(block.start + 0xE00, block.start + 0xE10);
        let later = Submission { fence: Fence(2), ..Submission::default() };
        let later_write = s(block.start + 0xD00, block.start + 0xD40);
        let between = |m: &mut dyn Harness| {
            m.cpu_write(store, 200).unwrap();
            m.map_view(beside, 2, 0, Protection::READ_WRITE).unwrap();
            m.cpu_write(s(beside.start, beside.start + 0x40), 201).unwrap();
            m.unmap(beside).unwrap();
            m.kernel_fill(kernel, 300).unwrap();
            m.kernel_wrote(kernel).unwrap();
            m.submit_unnamed_writes(&later, &[later_write]).unwrap();
        };
        let mut m = FakeClassMem::fake(Config { lazy_s: false, ..Config::BY_RUNS });
        m.set_land_steps(LandSteps { runs: 2, every_point: false }).unwrap();
        m.card_mut().touch_stride = 2;
        many_runs(&mut m);
        assert_eq!(m.retire_one_pausing(Fence(1), &|| true), Ok(true), "stopped after a part");
        assert!(m.landing.is_some());
        between(&mut m);
        while m.land_more(&|| true).unwrap() {}
        // Every other two bytes of 0x1000, but for the kernel's 16 bytes (4 runs).
        assert_eq!(m.stats().bytes_out, 0x800 - 8, "each byte the card changed landed once");
        m.retire_one(Fence(2)).unwrap();

        let mut o = FakeAlwaysCopy::fake();
        o.card_mut().touch_stride = 2;
        many_runs(&mut o);
        o.retire_one(Fence(1)).unwrap();
        between(&mut o);
        o.retire_one(Fence(2)).unwrap();
        assert_eq!(m.peek_all(), o.peek_all());
        assert_eq!(m.cpu_digest(store).unwrap(), o.cpu_digest(store).unwrap(), "the store stays");
        assert!(m.landing.is_none() && m.in_flight.values().all(RangeMap::is_empty));
    }

    /// Tests of landings by piece (the default): a four-block section at
    /// `0x10` blocks, the card's read-write, filled by the CPU; submission 1 writes, unnamed,
    /// from inside its first block to inside its fourth (four pieces, two of them in part).
    fn four_pieces(x: &mut dyn Harness) -> Span {
        let all = s(0x10 * P, 0x14 * P);
        x.reserve(all).unwrap();
        x.section_created(1, 4 * P).unwrap();
        x.map_view(all, 1, 0, Protection::READ_WRITE).unwrap();
        x.set_attrs(all, Attrs { gpu: GpuAccess::ReadWrite, ..Attrs::default() }).unwrap();
        x.cpu_write(all, 100).unwrap();
        let write = s(all.start + 0x100, all.end - 0x100);
        let sub = Submission { fence: Fence(1), ..Submission::default() };
        x.submit_unnamed_writes(&sub, &[write]).unwrap();
        write
    }

    fn whole_card(m: &FakeClassMem, len: u64) -> Vec<u8> {
        let mut b = vec![0; len as usize];
        m.card().pages.read(PhysSpan::new(Backing::Section(1), s(0, len)), &mut b);
        b
    }

    /// The same submissions landed by runs in one go, and by piece in parts stopping at
    /// every point (or not) and going on at once: a write over four pieces, then a label
    /// and a later write over parts of it (the later one takes those bytes over; the
    /// earlier lands them under it). The title's bytes, the card's and the bytes landed
    /// are the same, and the oracle's, whatever the card changes.
    #[test]
    fn a_landing_by_pieces_lands_what_a_landing_by_runs_lands() {
        let all = s(0x10 * P, 0x14 * P);
        let go = |m: &mut dyn Harness| {
            four_pieces(m);
            let label = Label { at: all.start + 2 * P + 0x40, bytes: 8, value: 7 };
            let sub = Submission { fence: Fence(2), labels: vec![label], ..Submission::default() };
            m.submit_unnamed_writes(&sub, &[s(all.start + 3 * P + 0x800, all.start + 3 * P + 0x1800)]).unwrap();
            m.retire_one(Fence(1)).unwrap();
            m.retire_one(Fence(2)).unwrap();
        };
        for stride in [0, 2, 0x40, 0x1000] {
            for every_point in [false, true] {
                let mut runs = FakeClassMem::fake(Config { lazy_s: false, ..Config::BY_RUNS });
                runs.set_land_steps(LandSteps::ONE_GO).unwrap();
                runs.card_mut().touch_stride = stride;
                go(&mut runs);
                let mut pieces = FakeClassMem::fake(Config { lazy_s: false, ..Config::default() });
                pieces.set_land_steps(LandSteps { runs: 3, every_point }).unwrap();
                pieces.card_mut().touch_stride = stride;
                go(&mut pieces);
                let mut o = FakeAlwaysCopy::fake();
                o.card_mut().touch_stride = stride;
                go(&mut o);
                let at = format!("stride {stride:#x}, every point {every_point}");
                assert_eq!(pieces.peek_all(), runs.peek_all(), "{at}");
                assert_eq!(pieces.peek_all(), o.peek_all(), "the oracle's, {at}");
                assert_eq!(whole_card(&pieces, 4 * P), whole_card(&runs, 4 * P), "{at}");
                assert_eq!(pieces.stats().bytes_out, runs.stats().bytes_out, "each byte landed once, {at}");
                assert!(pieces.stats().pieces_whole >= 4, "{at}: {:?}", pieces.stats());
                assert!(pieces.landing.is_none() && pieces.in_flight.values().all(RangeMap::is_empty), "{at}");
            }
        }
    }

    /// A landing by piece stops after its first piece; while it waits, the title stores
    /// into bytes the card did not change, `DirectStorage` writes bytes it has still to
    /// land, and a submission writes others it has still to land. Then it goes on to the
    /// end. The title's bytes are the oracle's, which retired first and did the rest
    /// after.
    #[test]
    fn calls_between_the_pieces_of_a_landing_see_it_whole() {
        let all = s(0x10 * P, 0x14 * P);
        let store = s(all.start + P + 0xF02, all.start + P + 0xF04);
        let kernel = s(all.start + 2 * P + 0xE00, all.start + 2 * P + 0xE10);
        let later = Submission { fence: Fence(2), ..Submission::default() };
        let later_write = s(all.start + 3 * P + 0xD00, all.start + 3 * P + 0xD40);
        let between = |m: &mut dyn Harness| {
            m.cpu_write(store, 200).unwrap();
            m.kernel_fill(kernel, 300).unwrap();
            m.kernel_wrote(kernel).unwrap();
            m.submit_unnamed_writes(&later, &[later_write]).unwrap();
        };
        let mut m = FakeClassMem::fake(Config { lazy_s: false, ..Config::default() });
        m.card_mut().touch_stride = 2;
        four_pieces(&mut m);
        assert_eq!(m.retire_one_pausing(Fence(1), &|| true), Ok(true), "stopped after a piece");
        assert!(m.landing.is_some());
        assert_eq!(m.stats().pieces_whole, 1);
        between(&mut m);
        while m.land_more(&|| true).unwrap() {}
        m.retire_one(Fence(2)).unwrap();

        let mut o = FakeAlwaysCopy::fake();
        o.card_mut().touch_stride = 2;
        four_pieces(&mut o);
        o.retire_one(Fence(1)).unwrap();
        between(&mut o);
        o.retire_one(Fence(2)).unwrap();
        assert_eq!(m.peek_all(), o.peek_all());
        assert_eq!(m.cpu_digest(store).unwrap(), o.cpu_digest(store).unwrap(), "the store stays");
        assert!(m.landing.is_none() && m.in_flight.values().all(RangeMap::is_empty));
    }

    /// A piece shown at two addresses, one of them write-combined, written by a named
    /// write through the other: landed whole, each changed byte once, through one view;
    /// what both addresses show is the oracle's.
    #[test]
    fn a_piece_shown_at_two_addresses_lands_once() {
        use crate::iface::CpuCaching;
        let (a, b) = (s(0x20 * P, 0x21 * P), s(0x30 * P, 0x31 * P));
        let go = |x: &mut dyn Harness| {
            x.section_created(1, P).unwrap();
            for (va, cpu) in [(a, CpuCaching::Cached), (b, CpuCaching::WriteCombined)] {
                x.reserve(va).unwrap();
                x.map_view(va, 1, 0, Protection::READ_WRITE).unwrap();
                x.set_attrs(va, Attrs { gpu: GpuAccess::ReadWrite, cpu, ..Attrs::default() }).unwrap();
            }
            x.cpu_write(a, 100).unwrap();
            x.submit(&Submission { fence: Fence(1), writes: vec![s(a.start + 0x40, a.end - 0x40)], ..Submission::default() }).unwrap();
            x.cpu_write(s(b.start + 0x2, b.start + 0x4), 200).unwrap();
            x.retire(Fence(1)).unwrap();
        };
        let mut m = FakeClassMem::fake(Config { lazy_s: false, ..Config::default() });
        m.card_mut().touch_stride = 0x40;
        go(&mut m);
        let mut o = FakeAlwaysCopy::fake();
        o.card_mut().touch_stride = 0x40;
        go(&mut o);
        assert_eq!(m.peek_all(), o.peek_all());
        assert_eq!(m.cpu_digest(a).unwrap(), o.cpu_digest(a).unwrap());
        assert_eq!(m.cpu_digest(b).unwrap(), o.cpu_digest(b).unwrap());
        assert_eq!(m.stats().pieces_whole, 1);
        // Every other 0x40 bytes of 0xFF80: once each, not once per address.
        assert_eq!(m.stats().bytes_out, (P - 0x80) / 2);
    }

    /// A section shown at two addresses, read by the card until its block is cold, then
    /// written whole by a submission; while it is in flight the title stores through the
    /// other address into bytes the card leaves. Landed by piece and by runs: the store is
    /// not kept fresh (the retire's check finds no byte held fresh that differs), the next
    /// submission reads the oracle's bytes, and the title's are the oracle's.
    #[test]
    fn a_store_through_another_view_while_a_piece_is_in_flight_is_not_kept_fresh() {
        let (a, b) = (s(0x20 * P, 0x21 * P), s(0x30 * P, 0x31 * P));
        let go = |x: &mut dyn Harness| {
            x.section_created(1, P).unwrap();
            for va in [a, b] {
                x.reserve(va).unwrap();
                x.map_view(va, 1, 0, Protection::READ_WRITE).unwrap();
                x.set_attrs(va, Attrs { gpu: GpuAccess::ReadWrite, ..Attrs::default() }).unwrap();
            }
            x.cpu_write(a, 100).unwrap();
            for f in 1..=4 {
                x.submit(&Submission { fence: Fence(f), reads: vec![a], ..Submission::default() }).unwrap();
                x.retire(Fence(f)).unwrap();
            }
            x.submit_unnamed_writes(&Submission { fence: Fence(5), ..Submission::default() }, &[a]).unwrap();
            // In flight: through the other address, into a run the card leaves (the
            // second 0x40 bytes: odd runs are not touched).
            x.cpu_write(s(b.start + 0x40, b.start + 0x80), 200).unwrap();
            x.retire(Fence(5)).unwrap();
            x.submit(&Submission { fence: Fence(6), reads: vec![a, b], ..Submission::default() }).unwrap();
            x.retire(Fence(6)).unwrap();
        };
        for base in [Config::default(), Config::BY_RUNS] {
            let cfg = Config { lazy_s: false, quiet_epochs: 1, check_every: 1, ..base };
            let mut m = FakeClassMem::fake(cfg);
            m.card_mut().touch_stride = 0x40;
            go(&mut m);
            let mut o = FakeAlwaysCopy::fake();
            o.card_mut().touch_stride = 0x40;
            go(&mut o);
            let by = if cfg.land_by_runs { "by runs" } else { "by piece" };
            assert_eq!(m.peek_all(), o.peek_all(), "{by}");
            assert_eq!(m.card_digests(), o.card_digests(), "{by}: every submission read the oracle's bytes");
            let st = m.stats();
            assert_eq!((st.kept_differing_title, st.kept_differing_card, st.check_differing_bytes), (0, 0, 0), "{by}: {st:?}");
            assert!(cfg.land_by_runs || st.pieces_whole > 0, "{st:?}");
        }
    }

    /// [`Config::epoch_sync`]: two write-watched blocks read by every submission.
    fn epoch_mem(epoch_sync: bool) -> (FakeClassMem, Span) {
        let mut m = FakeClassMem::fake(Config { epoch_sync, ..Config::default() });
        let all = s(0x10 * P, 0x12 * P);
        m.allocate(all, Attrs { gpu: GpuAccess::Read, ..Attrs::default() }).unwrap();
        m.cpu_write(all, 3).unwrap();
        (m, all)
    }

    /// Bytes submission `f`, reading `all`, staged.
    fn staged_by(m: &mut FakeClassMem, f: u64, all: Span) -> u64 {
        let before = m.stats().bytes_in;
        m.submit(&Submission { fence: Fence(f), reads: vec![all], ..Submission::default() }).unwrap();
        m.stats().bytes_in - before
    }

    /// With `epoch_sync`, the segments of one epoch bring each block up to date once (the
    /// first that names it) and stage its bytes once; off, every submission looks again.
    #[test]
    fn the_segments_of_one_epoch_look_at_each_block_once() {
        let (mut m, all) = epoch_mem(true);
        m.epoch();
        assert_eq!(staged_by(&mut m, 1, all), 2 * P, "first use");
        assert_eq!(m.stats().block_syncs, 2);
        assert_eq!(staged_by(&mut m, 2, all), 0);
        assert_eq!(staged_by(&mut m, 3, all), 0);
        assert_eq!(m.stats().block_syncs, 2, "the epoch looked already");
        assert_eq!(m.stats().blocks_left_to_epoch, 4);
        m.epoch();
        assert_eq!(staged_by(&mut m, 4, all), 0);
        assert_eq!(m.stats().block_syncs, 4, "a new epoch looks again");

        let (mut off, all) = epoch_mem(false);
        off.epoch();
        for f in 1..=3 {
            staged_by(&mut off, f, all);
        }
        assert_eq!(off.stats().block_syncs, 6, "off: every submission looks");
        assert_eq!(off.stats().blocks_left_to_epoch, 0);
    }

    /// What `epoch_sync` gives up, and no more: a CPU write between two submissions of one
    /// epoch that only write-watch tells is not staged for the second, and is staged at
    /// the next epoch's first.
    #[test]
    fn a_cpu_write_between_epochs_is_seen() {
        let word = |all: Span| s(all.start + 0x800, all.start + 0x840);
        let (mut m, all) = epoch_mem(true);
        m.epoch();
        assert_eq!(staged_by(&mut m, 1, all), 2 * P);
        m.cpu_write(word(all), 9).unwrap();
        assert_eq!(staged_by(&mut m, 2, all), 0, "inside the epoch: left to the next");
        m.epoch();
        assert!(staged_by(&mut m, 3, all) > 0, "the next epoch sees it");
        assert_eq!(staged_by(&mut m, 4, all), 0, "once");

        let (mut off, all) = epoch_mem(false);
        off.epoch();
        staged_by(&mut off, 1, all);
        off.cpu_write(word(all), 9).unwrap();
        assert!(staged_by(&mut off, 2, all) > 0, "off: seen at the next submission");
    }

    /// A change of mapping inside an epoch drops what the epoch found: a view mapped anew
    /// is looked at again, as off.
    #[test]
    fn a_change_of_mapping_ends_what_the_epoch_found() {
        let (mut m, all) = epoch_mem(true);
        m.epoch();
        staged_by(&mut m, 1, all);
        let generation = m.map_generation();
        m.set_attrs(all, Attrs { gpu: GpuAccess::Read, ..Attrs::default() }).unwrap();
        assert_ne!(m.map_generation(), generation, "the bridge asks again too");
        staged_by(&mut m, 2, all);
        assert_eq!(m.stats().block_syncs, 4, "looked at again after the change");
    }

    /// With `epoch_sync`, a submission with a label alone books it in flight and nothing
    /// else: no block looked at, the classes' clock unmoved; the label lands as the
    /// oracle's does.
    #[test]
    fn a_label_alone_does_no_synchronisation() {
        let (mut m, all) = epoch_mem(true);
        let mut o = FakeAlwaysCopy::fake();
        o.allocate(all, Attrs { gpu: GpuAccess::Read, ..Attrs::default() }).unwrap();
        o.cpu_write(all, 3).unwrap();
        m.epoch();
        staged_by(&mut m, 1, all);
        let (syncs, clock) = (m.stats().block_syncs, m.ranges().epoch());
        let label = Label { at: all.start + 0x1000, bytes: 8, value: 0x1234_5678 };
        let alone = Submission { fence: Fence(2), labels: vec![label], ..Submission::default() };
        m.submit(&alone).unwrap();
        o.submit(&alone).unwrap();
        assert_eq!(m.stats().block_syncs, syncs, "no block looked at");
        assert_eq!(m.ranges().epoch(), clock, "the classes' clock did not move");
        assert_eq!(m.stats().label_only, 1);
        m.retire(Fence(2)).unwrap();
        o.retire(Fence(2)).unwrap();
        let at = s(label.at, label.at + 8);
        assert_eq!(m.cpu_digest(at).unwrap(), o.cpu_digest(at).unwrap(), "the label landed");
        assert_eq!(m.peek_all(), o.peek_all());

        // Off, the same label moves the clock.
        let (mut off, all) = epoch_mem(false);
        staged_by(&mut off, 1, all);
        let clock = off.ranges().epoch();
        off.submit(&alone).unwrap();
        assert_ne!(off.ranges().epoch(), clock);
    }

    /// The census of looks ([`crate::unchanged_count`]): looks by reason, each look once.
    fn looks(m: &FakeClassMem) -> [u64; LookReason::COUNT] {
        m.stats().looks_by_reason
    }

    fn minus(a: [u64; LookReason::COUNT], b: [u64; LookReason::COUNT]) -> [u64; LookReason::COUNT] {
        std::array::from_fn(|i| a[i] - b[i])
    }

    /// A block looked at again with nothing new is counted as a look a stamp could skip;
    /// a CPU write between two looks is counted written, in its own block only.
    #[test]
    fn looks_are_counted_by_why_they_were_needed() {
        let (mut m, all) = epoch_mem(true);
        let one = |r: LookReason| {
            let mut a = [0; LookReason::COUNT];
            a[r as usize] = 1;
            a
        };
        let two = |r: LookReason| one(r).map(|n| 2 * n);
        m.epoch();
        staged_by(&mut m, 1, all);
        assert_eq!(looks(&m), two(LookReason::First));
        // The second look ends the streak of the first's write: a change of state.
        let before = looks(&m);
        m.epoch();
        staged_by(&mut m, 2, all);
        assert_eq!(minus(looks(&m), before), two(LookReason::PhaseDue));
        let before = looks(&m);
        m.epoch();
        staged_by(&mut m, 3, all);
        assert_eq!(minus(looks(&m), before), two(LookReason::Nothing), "nothing new: skippable");
        // A write after the last look is seen at the next one, in its block.
        m.cpu_write(s(all.start + 0x800, all.start + 0x840), 9).unwrap();
        let before = looks(&m);
        m.epoch();
        assert!(staged_by(&mut m, 4, all) > 0, "the write is staged");
        let mut want = one(LookReason::Written);
        want[LookReason::Nothing as usize] = 1;
        assert_eq!(minus(looks(&m), before), want);
        assert_eq!(looks(&m).iter().sum::<u64>(), m.stats().block_syncs, "each look once");
    }

    /// The order of reasons: the first that holds names the look.
    #[test]
    fn a_look_takes_the_first_reason_that_holds() {
        let b = Block {
            watch: true,
            phase: Phase::Open,
            guard: Guard::Open,
            last_write: Epoch(0),
            streak: 0,
            written: false,
            since: 0,
            cold_kind: false,
        };
        let why = |before: Option<Block>, after: Block, look| FakeClassMem::look_reason(before, &after, look);
        assert_eq!(why(None, b, BlockLook::Written), LookReason::First);
        assert_eq!(why(Some(b), b, BlockLook::StaleUnread), LookReason::Unwatched);
        assert_eq!(why(Some(b), b, BlockLook::Written), LookReason::Written);
        assert_eq!(why(Some(Block { written: true, ..b }), b, BlockLook::Clean), LookReason::Written, "a fault or the kernel told");
        let both = Block { since: SINCE_FAULTED | SINCE_LANDED, ..b };
        assert_eq!(why(Some(both), b, BlockLook::Clean), LookReason::Faulted);
        assert_eq!(why(Some(Block { since: SINCE_LANDED, ..b }), b, BlockLook::Clean), LookReason::LandedIn);
        assert_eq!(why(Some(b), Block { phase: Phase::Cold, ..b }, BlockLook::Clean), LookReason::PhaseDue);
        assert_eq!(why(Some(b), Block { guard: Guard::ReadOnly, ..b }, BlockLook::Clean), LookReason::PhaseDue);
        assert_eq!(why(Some(Block { streak: 2, ..b }), b, BlockLook::Clean), LookReason::PhaseDue);
        assert_eq!(why(Some(b), b, BlockLook::Clean), LookReason::Nothing);
    }

    /// Landed runs mark each block they touch once, and only blocks `mem` keeps.
    #[test]
    fn landed_runs_mark_their_blocks() {
        let (mut m, all) = epoch_mem(false);
        staged_by(&mut m, 1, all);
        let backing = m.space.resolve(all).unwrap()[0].1.backing;
        let keys: Vec<Key> = m.blocks.keys().copied().filter(|k| k.0 == backing).collect();
        assert_eq!(keys.len(), 2);
        let first = keys[0].1 * P;
        m.count_landed_runs(backing, &[s(first + 8, first + 16), s(first + 32, first + 40), s(first + 100 * P, first + 101 * P)]);
        assert_eq!(m.blocks[&keys[0]].since, SINCE_LANDED);
        assert_eq!(m.blocks[&keys[1]].since, 0, "no run in it");
        m.count_landed_runs(backing, &[s(first + P - 8, first + P + 8)]);
        assert_eq!(m.blocks[&keys[1]].since, SINCE_LANDED, "a run across two blocks");
        let before = looks(&m);
        staged_by(&mut m, 2, all);
        let d = minus(looks(&m), before);
        assert_eq!(d[LookReason::LandedIn as usize] + d[LookReason::PhaseDue as usize], 2, "{d:?}");
        assert!(m.blocks.values().all(|b| b.since == 0), "a look clears it");
    }

    /// The census of copies ([`crate::copy_in_count`]): a block made stale unasked and
    /// staged again with the same bytes is found the same, whatever order its parts were
    /// staged in; with a byte changed, or cut otherwise, it is not (the count of "same" is
    /// a floor); a block with nothing staged is counted but not compared.
    #[test]
    fn blocks_made_stale_unasked_are_compared_with_their_last_copy() {
        let mut m = FakeClassMem::fake(Config::default());
        let key: Key = (Backing::Section(1), 0x10);
        let other: Key = (Backing::Private(2), 3);
        let block = block_phys(key).span;
        let half = P / 2;
        let first_half = PhysSpan::new(key.0, s(block.start, block.start + half));
        let second_half = PhysSpan::new(key.0, s(block.start + half, block.end));
        let mut bytes: Vec<u8> = (0..P).map(|at| (at * 7 + at / 251) as u8).collect();
        // 0: the halves in order; 1: the second half first; 2: whole.
        let stage = |bytes: &[u8], cut: u8| {
            let mut staging = Staging::new(Fence(1));
            match cut {
                0 => {
                    staging.push(first_half, &bytes[..half as usize]);
                    staging.push(second_half, &bytes[half as usize..]);
                }
                1 => {
                    staging.push(second_half, &bytes[half as usize..]);
                    staging.push(first_half, &bytes[..half as usize]);
                }
                _ => staging.push(PhysSpan::new(key.0, block), bytes),
            }
            staging
        };
        let use_once = |m: &mut FakeClassMem, bytes: &[u8], cut: u8| {
            m.unasked_now = vec![(key, Unasked::HotUnwatchedShared), (other, Unasked::CopiedNoClass)];
            m.compare_unasked(&stage(bytes, cut));
            assert!(m.unasked_now.is_empty());
            let counts = m.stats().unasked;
            (counts[Unasked::HotUnwatchedShared as usize], counts[Unasked::CopiedNoClass as usize])
        };
        assert_eq!(use_once(&mut m, &bytes, 0), ([1, 0, 0], [1, 0, 0]), "nothing to compare with yet");
        assert_eq!(use_once(&mut m, &bytes, 1), ([2, 1, 1], [2, 0, 0]), "the same, its parts staged in another order");
        bytes[0x1234] ^= 1;
        assert_eq!(use_once(&mut m, &bytes, 1), ([3, 2, 1], [3, 0, 0]), "a byte changed");
        assert_eq!(use_once(&mut m, &bytes, 1), ([4, 3, 2], [4, 0, 0]));
        assert_eq!(use_once(&mut m, &bytes, 2), ([5, 4, 2], [5, 0, 0]), "cut otherwise: counted changed");
        // Forgotten memory forgets its hashes.
        m.forget_blocks(PhysSpan::new(key.0, block));
        assert_eq!(use_once(&mut m, &bytes, 2), ([6, 4, 2], [6, 0, 0]), "nothing to compare with after a forget");
    }

    /// Every look that makes a block stale unasked is counted once, with its reason (here a
    /// section with no write-watch, used in three epochs).
    #[test]
    fn each_block_made_stale_unasked_is_counted_once_by_why() {
        let mut m = FakeClassMem::fake(Config::quiet(1));
        m.os_mut().can_watch = false;
        let block = s(0x10 * P, 0x11 * P);
        m.reserve(block).unwrap();
        m.section_created(1, P).unwrap();
        m.map_view(block, 1, 0, Protection::READ_WRITE).unwrap();
        m.cpu_write(block, 100).unwrap();
        for fence in 1..=3 {
            m.epoch();
            m.submit(&Submission { fence: Fence(fence), reads: vec![block], ..Submission::default() }).unwrap();
            m.retire(Fence(fence)).unwrap();
        }
        let st = m.stats();
        let counted: u64 = st.unasked.iter().map(|u| u[0]).sum();
        // A block's first look is counted "first look" whatever it found.
        let unwatched = st.looks_by_reason[LookReason::Unwatched as usize];
        let first = st.looks_by_reason[LookReason::First as usize];
        assert!(unwatched <= counted && counted <= unwatched + first, "{st:?}");
        assert!(counted > 0, "{st:?}");
        assert_eq!(st.unasked[Unasked::HotUnwatchedPrivate as usize], [0; 3], "no private memory here");
    }

    /// Spans resolved and views shown are counted first time, unchanged, then changed
    /// after a change over them; the bridge's question remembers nothing.
    #[test]
    fn spans_are_counted_by_whether_they_changed() {
        let (mut m, all) = epoch_mem(false);
        let resolved = |m: &FakeClassMem| m.stats().spans_seen[SpanUse::Resolved as usize];
        let shown = |m: &FakeClassMem| m.stats().spans_seen[SpanUse::Shown as usize];
        assert_eq!(m.spans_seen(&[all]), Some([1, 0, 0]), "never resolved");
        staged_by(&mut m, 1, all);
        assert_eq!(resolved(&m), [1, 0, 0]);
        assert_eq!(shown(&m), [1, 0, 0]);
        assert_eq!(m.spans_seen(&[all]), Some([0, 0, 1]));
        assert_eq!(m.spans_seen(&[all]), Some([0, 0, 1]), "asking remembers nothing");
        staged_by(&mut m, 2, all);
        assert_eq!(resolved(&m), [1, 0, 1]);
        assert_eq!(shown(&m), [1, 0, 1]);
        m.set_attrs(all, Attrs { gpu: GpuAccess::Read, ..Attrs::default() }).unwrap();
        assert_eq!(m.spans_seen(&[all]), Some([0, 1, 0]), "changed since");
        staged_by(&mut m, 3, all);
        assert_eq!(resolved(&m), [1, 1, 1]);
        assert_eq!(shown(&m), [1, 1, 1]);
        // A protection change over part of it: changed again.
        m.protect(s(all.start, all.start + P), Protection::READ_WRITE).unwrap();
        staged_by(&mut m, 4, all);
        assert_eq!(resolved(&m), [1, 2, 1]);
        assert_eq!(shown(&m), [1, 2, 1], "shown apart from resolved");
    }

    /// [`Config::span_memo`] in `mem`: a view the card was told of is not told again in
    /// later epochs, until its mapping changes or the card says its tile shows other
    /// memory; off, each epoch tells it again.
    #[test]
    fn with_the_span_memo_a_view_is_shown_until_it_changes() {
        let va = s(0x40 * P, 0x41 * P);
        let setup = |span_memo: bool| {
            let mut m = FakeClassMem::fake(Config { epoch_sync: true, span_memo, ..Config::default() });
            m.reserve(va).unwrap();
            m.section_created(1, P).unwrap();
            m.map_view(va, 1, 0, Protection::READ_WRITE).unwrap();
            m
        };
        let mut fence = 0;
        let mut epoch_use = |m: &mut FakeClassMem| {
            fence += 1;
            m.epoch();
            staged_by(m, fence, va);
            m.card().views_shown
        };
        let mut on = setup(true);
        assert_eq!(epoch_use(&mut on), 1);
        assert_eq!(epoch_use(&mut on), 1, "not told again in the next epoch");
        on.unmap(va).unwrap();
        on.map_view(va, 1, 0, Protection::READ_WRITE).unwrap();
        assert_eq!(epoch_use(&mut on), 2, "mapped again: told again");
        on.protect(va, Protection::READ).unwrap();
        let lock = on.lock(va).unwrap();
        on.unlock(lock).unwrap();
        assert_eq!(epoch_use(&mut on), 2, "a protection or a lock does not change what is shown");
        on.card_mut().displaced.push(va);
        assert_eq!(epoch_use(&mut on), 2, "the card says so after this use");
        assert_eq!(epoch_use(&mut on), 3, "displaced on the card: told again");
        on.card_mut().displaced_lost = true;
        assert_eq!(epoch_use(&mut on), 3);
        assert_eq!(epoch_use(&mut on), 4, "too many displaced: all told again");

        let mut off = setup(false);
        assert_eq!(epoch_use(&mut off), 1);
        assert_eq!(epoch_use(&mut off), 2, "off: each epoch tells it again");
    }

    /// [`Mem::changed_since`]: the ranges whose mapped or held answers may have changed,
    /// every view of what a lock holds among them; a lock let go and a protection are not;
    /// a caller further behind than the log is told to forget all; off, no log.
    #[test]
    fn the_change_log_names_what_maps_and_held_may_answer_differently() {
        let (a, b) = (s(0x40 * P, 0x41 * P), s(0x80 * P, 0x81 * P));
        let mut m = FakeClassMem::fake(Config { span_memo: true, ..Config::default() });
        for v in [a, b] {
            m.reserve(v).unwrap();
        }
        m.map_pages(a.start, &[7], Protection::READ_WRITE).unwrap();
        m.map_pages(b.start, &[7], Protection::READ).unwrap();
        let start = m.changed_since(0).unwrap();
        assert_eq!(start.spans, Some(vec![a, b]), "both mappings");
        let lock = m.lock(s(a.start, a.start + 0x100)).unwrap();
        let after_lock = m.changed_since(start.now).unwrap();
        let spans = after_lock.spans.unwrap();
        assert!(spans.iter().any(|x| x.overlaps(a)) && spans.iter().any(|x| x.overlaps(b)), "every view of the locked page: {spans:?}");
        m.unlock(lock).unwrap();
        m.protect(a, Protection::READ).unwrap();
        assert_eq!(m.changed_since(after_lock.now).unwrap(), ChangedSince { now: after_lock.now, spans: Some(Vec::new()) });
        for _ in 0..CHANGES_KEPT {
            m.unmap(b).unwrap();
            m.map_pages(b.start, &[7], Protection::READ).unwrap();
        }
        assert_eq!(m.changed_since(after_lock.now).unwrap().spans, None, "further behind than the log");
        let now = m.changed_since(0).unwrap().now;
        assert_eq!(m.changed_since(now).unwrap().spans, Some(Vec::new()));

        let off = FakeClassMem::fake(Config::default());
        assert_eq!(off.changed_since(0), None);
    }
}
