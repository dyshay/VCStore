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
    Attrs, Fence, KernelWrite, LockId, Mem, MemError, Protection, SectionId, Submission, Watcher,
};
use crate::range_map::{Piece, RangeMap};
use crate::ranges::{HOT_STREAK, Ranges, Seen};
use crate::replay::Harness;
use crate::space::{AddressSpace, physical_page};
use crate::span::{Addr, Backing, PAGE_64K, PhysSpan, Span};
use crate::short::{CopyOut, FetchedMap, LandJob, LandOut};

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
}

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
}

/// A submission's spans as physical pieces: reads, writes (named first, then unnamed) and
/// labels with their values.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Resolved {
    reads: Vec<(Span, PhysSpan)>,
    writes: Vec<(Span, PhysSpan)>,
    named: usize,
    labels: Vec<(PhysSpan, u64)>,
}

/// What a submission reads and writes, by backing: each piece and the address it was
/// reached through.
type Wanted = Vec<(Backing, Vec<(Span, Via)>)>;

/// A submission decided and not yet published: what its copies are and what to publish
/// once they are made ([`crate::short`]).
#[derive(Debug)]
struct Prepared {
    fence: Fence,
    /// [`ClassMem::map_gen`] and [`ClassMem::lock_gen`] when it was decided, and the
    /// blocks it brought up to date.
    map_gen: u64,
    lock_gen: u64,
    synced: Vec<Key>,
    /// The queue it runs on ([`Mem::submit_on`]).
    queue: Option<u32>,
    sub: Submission,
    unnamed: Vec<Span>,
    resolved: Resolved,
    /// The pieces to copy (marked fresh at the decision), each with the address read.
    copies: Vec<(Addr, PhysSpan)>,
    /// What [`Config::check_every`] compares, when due.
    check: Option<Wanted>,
}

/// What the mechanisms did.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct MechStats {
    /// Submissions taken.
    pub submissions: u64,
    /// Bytes copied to the card.
    pub bytes_in: u64,
    /// Fresh bytes not taken as on the card: their copy, made for a submission on
    /// another queue, had not passed ([`Mem::submit_on`]). Copied again unless a card
    /// write in flight or the card's own copy holds them.
    pub bytes_in_other_queue: u64,
    /// Bytes landed from the card.
    pub bytes_out: u64,
    /// Bytes not copied in because a GPU write was in flight over them.
    pub kept_on_card: u64,
    /// Bytes a GPU write left that no view showed when they were to land.
    pub unlandable: u64,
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
    /// Short holds (`VCSTORE_MEM_SHORT_HOLDS`, [`crate::short`]): submissions whose copies
    /// were read outside the lock, and of those, made again under it (the address space
    /// changed under their spans, or a read failed).
    pub short_submits: u64,
    pub short_submits_redone: u64,
    /// Landings whose read-backs were fetched outside the lock, the card questions their
    /// end answered from the fetch, and those it had to ask the card (under the lock).
    pub short_lands: u64,
    pub short_land_hits: u64,
    pub short_land_misses: u64,
    /// Bytes the landings read back outside the lock, and of those, bytes a landing then
    /// wrote from them (the rest was left on the card, or changed meanwhile).
    pub short_fetched_bytes: u64,
    pub short_fetched_landed: u64,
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
    locks: HashMap<u64, Vec<PhysSpan>>,
    next_lock: u64,
    kernel: HashMap<u64, Span>,
    next_kernel: u64,
    /// Physical bytes whose card copy equals the title's.
    fresh: HashMap<Backing, RangeMap<()>>,
    blocks: BTreeMap<Key, Block>,
    /// Bytes the card wrote and `mem` left there: the card's copy is newer.
    on_card: HashMap<Backing, RangeMap<()>>,
    /// Stagings of submissions in flight, in fence order.
    staged: VecDeque<Arc<Staging>>,
    /// Bytes each staging still in flight copies, by backing and by the queue its
    /// submission runs on ([`Mem::submit_on`]), with its fence; cleared as each staging's
    /// fence passes. A queue's map keeps its last copy of a byte (one queue runs its
    /// copies in order); every queue's is kept, so fresh bytes any other queue's copy
    /// still carries are known not to be on the card for this one yet.
    copies: HashMap<Backing, BTreeMap<u32, RangeMap<Fence>>>,
    /// The queue of the submission being taken ([`Mem::submit_on`]).
    queue: Option<u32>,
    /// Private backings the OS watches.
    watched: HashSet<Backing>,
    /// Addresses each [`Watcher`] was given by [`written_for`](Self::written_for) and that
    /// no write (CPU, kernel, card) nor a change of mapping touched since.
    seen: [RangeMap<()>; Watcher::COUNT],
    stats: MechStats,
    /// Buffers kept between stagings and landings ([`crate::card::Buffers`]).
    buffers: crate::card::Buffers,
    /// A check of the card's copy is due ([`Config::check_every`]).
    check_due: bool,
    /// Where the next check starts in its submission's bytes to compare (each compares a
    /// window of them, the next window the next time).
    check_cursor: u64,
    /// Bumped by every change of the address space: a submission begun before one is made
    /// again whole at its end ([`crate::short`]).
    map_gen: u64,
    /// Bumped by every lock taken: a submission begun before one checks its locks again.
    lock_gen: u64,
    /// A submission begun and not ended ([`crate::short`]).
    prepared: Option<Prepared>,
    /// The read-backs fetched outside the lock, while a landing ends ([`crate::short`]).
    fetched: Option<FetchedMap>,
    /// Tests only: arm without asking once more (to show the replay catches it).
    #[cfg(test)]
    skip_once_more: bool,
}

/// The address a physical piece was reached through (for the copy in).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Via(Addr);

impl Piece for Via {
    fn skip(&self, by: u64) -> Self {
        Self(self.0 + by)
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
            staged: VecDeque::new(),
            copies: HashMap::new(),
            queue: None,
            watched: HashSet::new(),
            seen: std::array::from_fn(|_| RangeMap::new()),
            stats: MechStats::default(),
            buffers: crate::card::Buffers::default(),
            check_due: false,
            check_cursor: 0,
            map_gen: 0,
            lock_gen: 0,
            prepared: None,
            fetched: None,
            #[cfg(test)]
            skip_once_more: false,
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
        self.locks.values().flatten().any(|l| l.overlaps(phys))
    }

    // --- Fresh bytes --------------------------------------------------------------------

    fn stale(&mut self, phys: PhysSpan) {
        if let Some(m) = self.fresh.get_mut(&phys.backing) {
            m.remove(phys.span);
        }
        // What the watchers were given there is out of date too, through every view.
        if self.seen.iter().any(|s| !s.is_empty()) {
            for (va, _) in self.space.views_of(phys) {
                for s in &mut self.seen {
                    s.remove(va);
                }
            }
        }
    }

    /// The addresses of `span` show other bytes now (mapped, unmapped, freed).
    fn remapped(&mut self, span: Span) {
        for s in &mut self.seen {
            s.remove(span);
        }
    }

    /// `st`'s copies have run: no longer waiting on their queue.
    fn copied(&mut self, st: &Staging) {
        if self.copies.is_empty() {
            return;
        }
        for (to, _) in st.slices() {
            if let Some(queues) = self.copies.get_mut(&to.backing) {
                for m in queues.values_mut() {
                    m.retain(to.span, |_, &f| f != st.fence);
                }
                queues.retain(|_, m| !m.is_empty());
                if queues.is_empty() {
                    self.copies.remove(&to.backing);
                }
            }
        }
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
        })
    }

    /// The guard a block should have now.
    fn wanted_guard(&self, key: Key, b: &Block) -> Guard {
        if !self.on_card_parts(block_phys(key)).is_empty() {
            return Guard::NoAccess;
        }
        match b.phase {
            Phase::Open => Guard::Open,
            Phase::Guarded | Phase::Armed | Phase::Cold => Guard::ReadOnly,
        }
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
        for key in keys {
            self.learn_writes(key);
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

    /// Asks write-watch about the block; marks what was written stale. Whether anything
    /// was.
    fn ask(&mut self, key: Key) -> bool {
        let mut any = false;
        for (va, phys) in self.space.views_of(block_phys(key)) {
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
        let now = self.now();
        let kind = self.kind(key);
        let quiet = self.cfg.quiet_epochs;
        let b = *self.block(key);
        match kind {
            Kind::Copied => {
                self.stale(block_phys(key));
                self.block(key).phase = Phase::Open;
            }
            Kind::Hot => {
                if b.phase != Phase::Open {
                    // Writes were faulting while it was guarded; from now on write-watch
                    // (or nothing) tells.
                    self.block(key).phase = Phase::Open;
                }
                if !b.watch {
                    self.stale(block_phys(key));
                } else if now.0 - b.last_write.0 >= quiet {
                    self.arm(key);
                } else if self.ask(key) {
                    self.saw_write(key, block_phys(key), false);
                }
            }
            Kind::Cold => match b.phase {
                Phase::Open if b.watch => {
                    if now.0 - b.last_write.0 >= quiet {
                        self.arm(key);
                    } else if self.ask(key) {
                        self.saw_write(key, block_phys(key), false);
                    }
                }
                Phase::Open => {
                    // No write-watch: guard it from now on; what was written while it was
                    // open is not known, so all of it is stale.
                    self.stale(block_phys(key));
                    self.block(key).phase = Phase::Guarded;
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
        self.apply_guard(key);
        let b = self.block(key);
        b.streak = if b.written { b.streak + 1 } else { 0 };
        b.written = false;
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
        let keys: Vec<Key> = keys_of(phys).collect();
        for key in keys {
            self.blocks.remove(&key);
        }
        self.stale(phys);
    }

    fn forget_backing(&mut self, backing: Backing) {
        self.ranges
            .forget(PhysSpan::new(backing, Span::new(0, u64::MAX)));
        self.card
            .forget(PhysSpan::new(backing, Span::new(0, u64::MAX)));
        self.in_flight.remove(&backing);
        self.fresh.remove(&backing);
        self.copies.remove(&backing);
        self.on_card.remove(&backing);
        self.blocks.retain(|k, _| k.0 != backing);
        self.watched.remove(&backing);
    }

    // --- Copies -------------------------------------------------------------------------

    /// Lands `phys` as submission `fence` left it.
    fn land(&mut self, fence: Fence, phys: PhysSpan) -> Result<(), MemError> {
        let t = Instant::now();
        let before = crate::landing::totals();
        let mut buf = self.buffers.take(buffer_len(&self.title, phys.span.len()));
        self.card.read_back(fence, phys, &mut buf)?;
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
                self.title
                    .write(at, PhysSpan::new(phys.backing, part), bytes)?;
                done.insert(part, ());
            }
        }
        let landed: u64 = done.pieces().map(|(s, ())| s.len()).sum();
        for (s, ()) in done.pieces() {
            self.make_fresh(PhysSpan::new(phys.backing, s));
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
        let mut i = 0;
        while let Some(front) = self.pending.get(i) {
            if front.fence > self.passed && !self.passed_alone.contains(&front.fence) {
                i += 1;
                continue;
            }
            if front.targets.iter().any(|&t| self.locked(t)) {
                break;
            }
            let Some(sub) = self.pending.remove(i) else {
                break;
            };
            self.passed_alone.remove(&sub.fence);
            for (i, &target) in sub.targets.iter().enumerate() {
                let label = i >= sub.writes;
                let named = i < sub.named;
                let mine: Vec<Span> =
                    self.in_flight
                        .get(&target.backing)
                        .map_or_else(Vec::new, |m| {
                            m.overlapping(target.span)
                                .into_iter()
                                .filter(|&(_, f)| f == sub.fence)
                                .map(|(s, _)| s)
                                .collect()
                        });
                if label {
                    // A later submission still in flight whose writes cover the label
                    // took its bytes in `in_flight`, but it lands only what its card
                    // changed: the label, which it may never store over, lands now, when
                    // its own queue passed it, and the later one's bytes over it after.
                    self.land_label_under_later(sub.fence, target)?;
                }
                for span in mine {
                    let piece = PhysSpan::new(target.backing, span);
                    if let Some(m) = self.in_flight.get_mut(&target.backing) {
                        m.remove(span);
                    }
                    if label {
                        // A label writes all its bytes.
                        self.land(sub.fence, piece)?;
                        continue;
                    }
                    // Only what the card changed: the title's stores to the other bytes,
                    // made while it ran, stay (they are stale on the card already).
                    let changed = self.card_changed(sub.fence, piece)?;
                    self.stats.unchanged +=
                        span.len() - changed.iter().map(|s| s.len()).sum::<u64>();
                    self.land_or_leave_parts(sub.fence, piece, &changed, named)?;
                }
            }
            self.card.release(sub.fence);
        }
        Ok(())
    }

    /// What submission `fence` changed in `piece`: from the fetch made outside the lock
    /// when it holds `piece` ([`crate::short`]), else from the card.
    fn card_changed(&mut self, fence: Fence, piece: PhysSpan) -> Result<Vec<Span>, MemError> {
        if let Some(m) = &self.fetched {
            if let Some(changed) = m.changed(fence, piece) {
                self.stats.short_land_hits += 1;
                return Ok(changed);
            }
            if !m.is_empty() {
                self.stats.short_land_misses += 1;
            }
        }
        self.card.changed(fence, piece)
    }

    /// What [`land_passed`](Self::land_passed) would ask the card about now, to fetch
    /// outside the lock ([`crate::short`]): the spans each submission it would land still
    /// holds in flight, of its writes (labels are a few bytes, asked under the lock).
    fn landing_jobs(&self) -> Vec<LandJob> {
        let mut jobs = Vec::new();
        for sub in &self.pending {
            if sub.fence > self.passed && !self.passed_alone.contains(&sub.fence) {
                continue;
            }
            if sub.targets.iter().any(|&t| self.locked(t)) {
                break;
            }
            let Some(source) = self.card.land_source(sub.fence) else {
                continue;
            };
            for (i, &target) in sub.targets[..sub.writes].iter().enumerate() {
                let Some(m) = self.in_flight.get(&target.backing) else {
                    continue;
                };
                for (span, f) in m.overlapping(target.span) {
                    if f == sub.fence {
                        let piece = PhysSpan::new(target.backing, span);
                        jobs.push(LandJob {
                            fence: sub.fence,
                            piece,
                            // What stays on the card needs only what changed, not its bytes.
                            read: !self.stays_on_card(piece, i < sub.named),
                            source: Arc::clone(&source),
                        });
                    }
                }
            }
        }
        jobs
    }

    /// Whether every byte of `piece`, written by the card (`named`: a write the graph
    /// named), is left on the card rather than landed, as
    /// [`land_or_leave_parts`](Self::land_or_leave_parts) decides now: class G, or S of a
    /// named write in the cold machine with [`Config::lazy_s`]. A guess for the fetch only:
    /// the end decides again.
    fn stays_on_card(&self, piece: PhysSpan, named: bool) -> bool {
        let mut at = piece.span.start;
        for (p, rec) in self.ranges.book().records(piece) {
            if p.span.start > at {
                return false;
            }
            let stays = rec.class == Class::G || (named && rec.class == Class::S && self.lazy_s_in(p));
            if !stays {
                return false;
            }
            at = at.max(p.span.end);
        }
        at >= piece.span.end
    }

    /// Lands what a card write changed in `outer` (the runs `parts`, sorted, disjoint),
    /// or leaves it on the card (card-only bytes, and S bytes of a named write with
    /// [`Config::lazy_s`]), all at once: one look at the classes over `outer`, the runs
    /// to leave on the card left together, the runs to land landed together
    /// ([`land_parts`](Self::land_parts)). A submission can leave a million runs of two
    /// bytes in one buffer; one landing each held `mem`'s lock for seconds.
    fn land_or_leave_parts(&mut self, fence: Fence, outer: PhysSpan, parts: &[Span], named: bool) -> Result<(), MemError> {
        if parts.is_empty() {
            return Ok(());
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
        let (before, fresh_before) = (crate::landing::totals(), self.stats.fresh_inserts);
        let t_land = Instant::now();
        let landed = self.land_parts(fence, outer.backing, &land);
        let land_took = t_land.elapsed();
        let d = crate::landing::totals().since(&before);
        crate::landing::note_target(crate::landing::TargetNote {
            fence: fence.0,
            phys: outer,
            named,
            runs: parts.len() as u64,
            bytes: parts.iter().map(|p| p.len()).sum(),
            landed: landed_by,
            left,
            us: began.elapsed().as_micros() as u64,
            sort_us: sorted.as_micros() as u64,
            land_us: land_took.as_micros() as u64,
            window_runs: d.window_runs,
            os_writes: d.os_writes,
            fresh_inserts: self.stats.fresh_inserts - fresh_before,
        });
        landed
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
        let t = Instant::now();
        let before = crate::landing::totals();
        let over = PhysSpan::new(backing, Span::new(first.start, last.end));
        let len = buffer_len(&self.title, over.span.len());
        // The read-back fetched outside the lock when it holds these runs, else the card's.
        let fetched = self.fetched.as_mut().and_then(|m| m.take_bytes(fence, over));
        let (owned, from, slot) = if let Some((i, bytes, from)) = fetched {
            self.stats.short_fetched_landed += parts.iter().map(|p| p.len()).sum::<u64>();
            (bytes, from, Some(i))
        } else {
            let mut buf = self.buffers.take(len);
            if let Err(e) = self.card.read_back(fence, over, &mut buf) {
                self.buffers.give(buf);
                return Err(e);
            }
            (buf, 0, None)
        };
        // Newer than anything left on the card there (before the write: the fresh marking
        // looks at what stays on the card).
        if let Some(m) = self.on_card.get_mut(&backing)
            && m.overlaps(over.span)
        {
            for &p in parts {
                m.remove(p);
            }
        }
        let written = self.write_title_parts(Some(fence), over, &owned[from..from + len], parts);
        match (slot, self.fetched.as_mut()) {
            (Some(i), Some(m)) => m.put(fence, backing, i, owned),
            _ => self.buffers.give(owned),
        }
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
        let result = self.title.write_runs(&runs);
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
            self.stats.fresh_inserts += merged.len() as u64;
            for s in merged {
                self.make_fresh(PhysSpan::new(over.backing, s));
            }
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
        if let Some(fence) = fence.filter(|_| !self.card.read_back_is_whole()) {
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

    fn submit_on(
        &mut self,
        queue: Option<u32>,
        sub: &Submission,
        unnamed: &[Span],
    ) -> Result<(), MemError> {
        self.queue = queue;
        let r = self.submit_inner(sub, unnamed);
        self.queue = None;
        r
    }

    fn reserve(&mut self, span: Span) -> Result<(), MemError> {
        self.space.reserve(span)
    }

    fn release(&mut self, span: Span) -> Result<(), MemError> {
        self.map_gen += 1;
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
        self.remapped(span);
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
        self.map_gen += 1;
        if !self.space.section_gone(section)? {
            self.forget_backing(Backing::Section(section));
        }
        Ok(())
    }

    fn map_pages(&mut self, at: Addr, pages: &[u64], prot: Protection) -> Result<(), MemError> {
        self.map_gen += 1;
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
        self.remapped(span);
        self.mapped(span);
        Ok(())
    }

    fn pages_freed(&mut self, pages: &[u64]) -> Result<(), MemError> {
        self.map_gen += 1;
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
        self.map_gen += 1;
        let old = self.space.mapped(span);
        self.land_unshown(span, &old)?;
        self.unguard(&old);
        if let Err(e) = self.space.map_view(span, section, offset, prot) {
            for &(va, phys) in &old {
                self.guard_new_view(va, phys);
            }
            return Err(e);
        }
        self.remapped(span);
        self.mapped(span);
        Ok(())
    }

    fn unmap(&mut self, span: Span) -> Result<(), MemError> {
        self.map_gen += 1;
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
        self.remapped(span);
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
        self.map_gen += 1;
        let backing = self.space.commit_private(span, Protection::READ_WRITE)?;
        self.remapped(span);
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
        self.attrs.insert(span, attrs);
        for (_, phys) in pieces {
            self.ranges.observe(phys, Seen::Described(attrs));
        }
        Ok(())
    }

    fn free(&mut self, span: Span) -> Result<(), MemError> {
        self.map_gen += 1;
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
        self.remapped(span);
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
        self.lock_gen += 1;
        let phys = self
            .space
            .mapped(span)
            .into_iter()
            .map(|(_, p)| p)
            .collect();
        self.next_lock += 1;
        self.locks.insert(self.next_lock, phys);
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

    fn submit_begin(&mut self, queue: Option<u32>, sub: &Submission, unnamed: &[Span]) -> Result<Option<CopyOut>, MemError> {
        self.queue = queue;
        let r = self.submit_begin_inner(sub, unnamed);
        self.queue = None;
        r
    }

    fn submit_end(&mut self, copied: CopyOut) -> Result<(), MemError> {
        let queue = self.prepared.as_ref().and_then(|p| p.queue);
        self.queue = queue;
        let r = self.submit_end_inner(copied);
        self.queue = None;
        r
    }

    fn land_begin(&mut self, fence: Fence) -> Result<Option<LandOut>, MemError> {
        self.land_begin_inner(fence)
    }

    fn land_end(&mut self, fetched: LandOut) -> Result<(), MemError> {
        self.land_end_inner(fetched)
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
        // A submission still in flight over it finishes after this label in the card's
        // order: its bytes land over these, and no wait for it (another queue may wait
        // for the CPU, which may wait for this label).
        if self.in_flight_over(phys) {
            return self.title.update(at, phys, bytes, f);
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

    fn fault(&mut self, at: Addr, write: bool) -> Result<bool, MemError> {
        Self::fault(self, at, write)
    }

    fn maps(&self, span: Span) -> Option<bool> {
        Some(self.space.resolve(span).is_ok())
    }

    fn mapped_parts(&self, span: Span) -> Option<Vec<Span>> {
        Some(self.space.mapped(span).into_iter().map(|(va, _)| va).collect())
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
        self.submit_made(sub, unnamed, &[])
    }

    /// The whole submission under the lock; `synced` as for
    /// [`submit_decide`](Self::submit_decide).
    fn submit_made(&mut self, sub: &Submission, unnamed: &[Span], synced: &[Key]) -> Result<(), MemError> {
        let p = self.submit_decide(sub, unnamed, synced)?;
        let mut staging = Staging::reusing(sub.fence, self.buffers.take(0));
        let mut took = Vec::with_capacity(p.copies.len());
        for &(at, piece) in &p.copies {
            let t = Instant::now();
            // Read straight into the staging (a kept buffer: `Buffers`).
            let title = &mut self.title;
            let len = buffer_len(title, piece.span.len());
            if let Err(e) = staging.push_with(piece, len, |out| title.read(at, piece, out)) {
                // Nothing of it goes to the card: what the decision marked fresh is not.
                self.unmark(&p.copies);
                self.buffers.give(staging.into_bytes());
                return Err(e);
            }
            took.push(t.elapsed().as_nanos() as u64);
        }
        self.submit_publish(p, staging, &took)
    }

    /// A submission's spans resolved to physical pieces.
    fn resolve_sub(&self, sub: &Submission, unnamed: &[Span]) -> Result<Resolved, MemError> {
        let mut reads = Vec::new();
        for &span in &sub.reads {
            reads.extend(self.space.resolve(span)?);
        }
        let mut writes = Vec::new();
        for &span in &sub.writes {
            writes.extend(self.space.resolve(span)?);
        }
        let named = writes.len();
        for &span in unnamed {
            writes.extend(self.space.resolve(span)?);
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
        Ok(Resolved {
            reads,
            writes,
            named,
            labels,
        })
    }

    /// Refuses a submission over a range the CPU locks.
    fn refuse_locked(&self, r: &Resolved) -> Result<(), MemError> {
        if let Some(&(va, _)) = r.reads.iter().chain(&r.writes).find(|&&(_, p)| self.locked(p)) {
            return Err(MemError::Locked(va));
        }
        if let Some(&(phys, _)) = r.labels.iter().find(|&&(p, _)| self.locked(p)) {
            return Err(MemError::Locked(phys.span));
        }
        Ok(())
    }

    /// Everything of a submission up to its copies: its checks, the blocks' writes learnt,
    /// and the pieces to copy, marked fresh now ([`crate::short`], the begin). Nothing is
    /// published.
    /// `synced`: blocks a decision of this same submission already brought up to date
    /// (it is made again): not counted as a use twice.
    fn submit_decide(&mut self, sub: &Submission, unnamed: &[Span], synced: &[Key]) -> Result<Prepared, MemError> {
        // One begun at a time: one never ended goes nowhere, so nothing it copied is fresh.
        if let Some(old) = self.prepared.take() {
            self.unmark(&old.copies);
        }
        if sub.fence <= self.submitted {
            return Err(MemError::FenceOrder {
                last: self.submitted,
                got: sub.fence,
            });
        }
        let resolved = self.resolve_sub(sub, unnamed)?;
        self.refuse_locked(&resolved)?;
        let Resolved {
            reads,
            writes,
            labels,
            ..
        } = &resolved;

        let mut views: Vec<(Span, PhysSpan)> = reads.iter().chain(writes).copied().collect();
        for (label, &(phys, _)) in sub.labels.iter().zip(labels) {
            views.push((Span::new(label.at, label.at + phys.span.len()), phys));
        }
        self.card.shown(&views);

        let mut wanted: HashMap<Backing, RangeMap<Via>> = HashMap::new();
        for &(va, phys) in reads.iter().chain(writes) {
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
        // What is known of CPU writes first, for every block the card uses...
        let mut keys: Vec<Key> = wanted
            .iter()
            .flat_map(|(b, pieces)| {
                pieces
                    .iter()
                    .flat_map(move |(s, _)| keys_of(PhysSpan::new(*b, *s)))
            })
            .collect();
        keys.sort_unstable();
        keys.dedup();
        for &key in &keys {
            if synced.binary_search(&key).is_err() {
                self.sync_block(key);
            }
        }
        // ...then what to copy: what is not fresh, into a staging this submission owns.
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
        let mut copies = Vec::new();
        for (backing, pieces) in wanted {
            for (span, via) in pieces {
                self.copy_plan(via.0, PhysSpan::new(backing, span), &mut copies);
            }
        }
        Ok(Prepared {
            fence: sub.fence,
            map_gen: self.map_gen,
            lock_gen: self.lock_gen,
            synced: keys,
            queue: self.queue,
            sub: sub.clone(),
            unnamed: unnamed.to_vec(),
            resolved,
            copies,
            check,
        })
    }

    /// The pieces copied by a submission that never reached the card: not fresh after all.
    fn unmark(&mut self, copies: &[(Addr, PhysSpan)]) {
        for &(_, piece) in copies {
            self.stale(piece);
        }
    }

    /// [`Mem::submit_begin`]: decided under the lock, its copies to read outside it, when
    /// the title side has a reader for other threads ([`crate::short`]).
    fn submit_begin_inner(&mut self, sub: &Submission, unnamed: &[Span]) -> Result<Option<CopyOut>, MemError> {
        let reader = match self.title.shared_reader() {
            Some(r) if self.title.carries_bytes() => r,
            _ => return self.submit_inner(sub, unnamed).map(|()| None),
        };
        let p = self.submit_decide(sub, unnamed, &[])?;
        let staging = Staging::reusing(sub.fence, self.buffers.take(0));
        if p.copies.is_empty() {
            return self.submit_publish(p, staging, &[]).map(|()| None);
        }
        self.stats.short_submits += 1;
        let out = CopyOut {
            fence: p.fence,
            copies: p.copies.clone(),
            staging,
            reader,
            took: Vec::with_capacity(p.copies.len()),
            failed: None,
        };
        self.prepared = Some(p);
        Ok(Some(out))
    }

    /// [`Mem::submit_end`]: publishes the submission begun, or, if the address space
    /// changed under its spans or a copy failed, undoes it and makes it again whole.
    fn submit_end_inner(&mut self, out: CopyOut) -> Result<(), MemError> {
        let p = match self.prepared.take() {
            Some(p) if p.fence == out.fence => p,
            other => {
                self.prepared = other;
                return Err(MemError::Card("a submission ended that was not begun"));
            }
        };
        // Any change of a mapping since the decision: made again whole (an address may have
        // shown other pages while it was read, even if it shows the same ones now, and the
        // card must be shown the views again). A lock taken meanwhile: refused as a
        // submission over a locked range is.
        if out.failed.is_some() || p.map_gen != self.map_gen {
            self.stats.short_submits_redone += 1;
            self.unmark(&p.copies);
            self.buffers.give(out.staging.into_bytes());
            let synced = p.synced;
            return self.submit_made(&p.sub, &p.unnamed, &synced);
        }
        if p.lock_gen != self.lock_gen
            && let Err(e) = self.refuse_locked(&p.resolved)
        {
            self.unmark(&p.copies);
            self.buffers.give(out.staging.into_bytes());
            return Err(e);
        }
        self.submit_publish(p, out.staging, &out.took)
    }

    /// The pieces of `phys` (reached at `va`) to copy: neither fresh (for this queue) nor
    /// covered by a GPU write in flight nor left on the card. Each is marked fresh now.
    fn copy_plan(&mut self, va: Addr, phys: PhysSpan, out: &mut Vec<(Addr, PhysSpan)>) {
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
        // Fresh, except where that is a copy still waiting on another queue: two queues are
        // not ordered, so this submission may run before that copy has (it copies them
        // again, on its own queue).
        let mut elsewhere: Vec<Span> = match (self.queue, self.copies.get(&phys.backing)) {
            (Some(q), Some(queues)) => queues
                .iter()
                .filter(|&(&other, _)| other != q)
                .flat_map(|(_, m)| m.overlapping(phys.span))
                .map(|(s, _)| s)
                .collect(),
            _ => Vec::new(),
        };
        if let Some(m) = self.fresh.get(&phys.backing) {
            let fresh = m.overlapping(phys.span).into_iter().map(|(s, ())| s);
            if elsewhere.is_empty() {
                skip.extend(fresh);
            } else {
                for f in fresh {
                    let still = crate::span::uncovered(f, &mut elsewhere);
                    let held: u64 = still.iter().map(|s| s.len()).sum();
                    self.stats.bytes_in_other_queue += f.len() - held;
                    skip.extend(still);
                }
            }
        }
        for part in crate::span::uncovered(phys.span, &mut skip) {
            let piece = PhysSpan::new(phys.backing, part);
            out.push((va + (part.start - phys.span.start), piece));
            self.make_fresh(piece);
        }
    }

    /// A decided submission whose copies are in `staging` goes to the card and is
    /// published: its staging, its execution, its writes in flight, its landing to come.
    /// `took`: nanoseconds each copy took.
    fn submit_publish(&mut self, p: Prepared, staging: Staging, took: &[u64]) -> Result<(), MemError> {
        let Prepared {
            fence,
            resolved,
            copies,
            check,
            ..
        } = p;
        let Resolved {
            reads,
            writes,
            named,
            labels,
        } = resolved;
        let sub = Submission {
            fence,
            ..Submission::default()
        };
        // Fences strictly increase, whatever happened since the decision.
        if fence <= self.submitted {
            self.unmark(&copies);
            self.buffers.give(staging.into_bytes());
            return Err(MemError::FenceOrder {
                last: self.submitted,
                got: fence,
            });
        }
        for (&(_, piece), &ns) in copies.iter().zip(took) {
            self.ranges.book_mut().note_copy_in(piece, ns);
            self.stats.bytes_in += piece.span.len();
        }
        if let Some(wanted) = check {
            self.check_against_card(sub.fence, &wanted, &staging);
        }
        if staging.is_empty() {
            self.buffers.give(staging.into_bytes());
        } else {
            let staging = Arc::new(staging);
            if let Err(e) = self.card.upload_staged(&staging) {
                // Not on the card: what the decision marked fresh is not.
                self.unmark(&copies);
                return Err(e);
            }
            if let Some(queue) = self.queue {
                for (to, _) in staging.slices() {
                    self.copies
                        .entry(to.backing)
                        .or_default()
                        .entry(queue)
                        .or_default()
                        .insert(to.span, sub.fence);
                }
            }
            self.stats.staged_live += staging.len() as u64;
            self.staged.push_back(staging);
            self.stats.staged_peak = self.stats.staged_peak.max(self.stats.staged_live);
            self.stats.staged_peak_subs = self.stats.staged_peak_subs.max(self.staged.len() as u64);
        }

        let card_sub = CardSubmission {
            fence: sub.fence,
            reads: reads.iter().map(|r| r.1).collect(),
            writes: writes.iter().map(|w| w.1).collect(),
            labels: labels.clone(),
        };
        if let Err(e) = self.card.execute(&card_sub) {
            // The card may not run its copies: nothing it staged is held fresh.
            self.unmark(&copies);
            return Err(e);
        }

        let targets: Vec<PhysSpan> = card_sub
            .writes
            .iter()
            .copied()
            .chain(labels.iter().map(|l| l.0))
            .collect();
        for &t in &targets {
            self.in_flight
                .entry(t.backing)
                .or_default()
                .insert(t.span, sub.fence);
            // The card's copy is newer until it lands.
            self.stale(t);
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
        });
        self.submitted = sub.fence;
        self.stats.submissions += 1;
        self.ranges.advance();
        Ok(())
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
                    watched = self.watched.contains(&backing),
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
                self.copied(&st);
                // Kept for a later staging once no one else holds it.
                if let Ok(st) = Arc::try_unwrap(st) {
                    self.buffers.give(st.into_bytes());
                }
            }
        }
        self.land_passed()
    }

    fn retire_one_inner(&mut self, fence: Fence) -> Result<(), MemError> {
        self.retire_one_passed(fence)?;
        self.land_passed()
    }

    /// [`Mem::land_begin`]: [`retire_one`](Mem::retire_one) up to its landing, and what
    /// the landing will ask the card, to fetch outside the lock ([`crate::short`]). With
    /// nothing to fetch, it lands now.
    fn land_begin_inner(&mut self, fence: Fence) -> Result<Option<LandOut>, MemError> {
        self.retire_one_passed(fence)?;
        let jobs = if self.title.carries_bytes() { self.landing_jobs() } else { Vec::new() };
        if jobs.is_empty() {
            return self.land_passed().map(|()| None);
        }
        self.stats.short_lands += 1;
        let spare = self.buffers.lend(jobs.len().min(4));
        Ok(Some(LandOut {
            jobs,
            spare,
            fetched: Vec::new(),
            bytes: 0,
        }))
    }

    /// [`Mem::land_end`]: lands what passed, as [`retire_one`](Mem::retire_one) does, its
    /// questions to the card answered from `out` where it holds them.
    fn land_end_inner(&mut self, out: LandOut) -> Result<(), MemError> {
        let LandOut { spare, fetched, bytes, .. } = out;
        self.stats.short_fetched_bytes += bytes;
        for b in spare {
            self.buffers.give(b);
        }
        self.fetched = Some(FetchedMap::new(fetched));
        let landed = self.land_passed();
        if let Some(m) = self.fetched.take() {
            for b in m.into_buffers() {
                self.buffers.give(b);
            }
        }
        landed
    }

    /// [`retire_one`](Mem::retire_one) before its landing: `fence` passed on its own
    /// queue, its staging dropped.
    fn retire_one_passed(&mut self, fence: Fence) -> Result<(), MemError> {
        if fence > self.submitted {
            return Err(MemError::FenceNotSubmitted(fence));
        }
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
            self.copied(&st);
            if let Ok(st) = Arc::try_unwrap(st) {
                self.buffers.give(st.into_bytes());
            }
        }
        Ok(())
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
    use crate::iface::{GpuAccess, UseHint};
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

    /// Each submission's copies run on its own queue, and two queues are not ordered: bytes
    /// fresh by a copy another queue has not run yet are not on the card for this queue's
    /// submission, which copies them again while any other queue's copy of them is in
    /// flight. Copies on its own queue alone, or passed, are enough; a `mem` told no queue
    /// copies as before.
    #[test]
    fn bytes_another_queues_copy_still_carries_are_copied_again() {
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
        m.cpu_write(s(0x10 * P, 0x10 * P + 0x100), 1).unwrap();
        let read = |f: u64| Submission {
            fence: Fence(f),
            reads: vec![all],
            ..Submission::default()
        };
        let copied = |m: &mut FakeClassMem, q: Option<u32>, f: u64| {
            let before = m.stats().bytes_in;
            m.submit_on(q, &read(f), &[]).unwrap();
            m.stats().bytes_in - before
        };
        assert_eq!(copied(&mut m, Some(0), 1), P, "first use: copied on queue 0");
        assert_eq!(copied(&mut m, Some(0), 2), 0, "queue 0 runs its own copy first");
        assert_eq!(copied(&mut m, Some(1), 3), P, "queue 1 may run before queue 0's copy");
        assert_eq!(m.stats().bytes_in_other_queue, P);
        // Queue 1's own copy is ahead of it, but queue 0's may still land after it: the
        // same bytes here, which `mem` does not tell from a write between (below).
        assert_eq!(copied(&mut m, Some(1), 4), P, "queue 0's copy is still in flight");
        // Queue 0's copy passed; queue 1's (fence 3) has not: queue 0 copies again.
        m.retire_one(Fence(1)).unwrap();
        m.retire_one(Fence(2)).unwrap();
        assert_eq!(copied(&mut m, Some(0), 5), P);
        // Every copy passed: fresh is on the card for every queue.
        m.retire(Fence(5)).unwrap();
        assert_eq!(copied(&mut m, Some(1), 6), 0);
        assert_eq!(copied(&mut m, Some(2), 7), 0);
        assert_eq!(copied(&mut m, None, 8), 0);
        assert!(m.copies.is_empty(), "no copy left in flight");
    }

    /// A CPU write between two queues' copies: queue 0's older copy may run after queue
    /// 1's newer one, so the bytes stay unknown on the card while queue 0's copy is in
    /// flight, however many times queue 1 copied them since.
    #[test]
    fn a_write_between_two_queues_copies_keeps_the_older_copy_in_view() {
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
        let read = |f: u64| Submission {
            fence: Fence(f),
            reads: vec![all],
            ..Submission::default()
        };
        let copied = |m: &mut FakeClassMem, q: u32, f: u64| {
            let before = m.stats().bytes_in;
            m.submit_on(Some(q), &read(f), &[]).unwrap();
            m.stats().bytes_in - before
        };
        assert_eq!(copied(&mut m, 0, 1), P);
        // The title writes beside what is read (the block goes stale): queue 1 copies.
        m.cpu_write(s(0x10 * P + 0x800, 0x10 * P + 0x840), 7).unwrap();
        assert!(copied(&mut m, 1, 2) > 0);
        // Queue 0's copy (fence 1) has not passed: it may still land its older bytes after
        // queue 1's, so queue 1 copies again.
        assert_eq!(copied(&mut m, 1, 3), P, "queue 0's copy is still in flight");
        m.retire_one(Fence(1)).unwrap();
        assert_eq!(copied(&mut m, 1, 4), 0, "only queue 1's copies are in flight");
        m.retire(Fence(4)).unwrap();
        assert!(m.copies.is_empty());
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
                ..Config::default()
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
            let before = m.stats();
            m.retire(Fence(1)).unwrap();
            let st = m.stats();
            let phys = |a, b| PhysSpan::new(Backing::Section(1), s(a, b));
            assert_eq!(st.bytes_out - before.bytes_out, 0x800, "every other two bytes landed");
            let inserts = st.fresh_inserts - before.fresh_inserts;
            assert_eq!(st.fresh_by_compare - before.fresh_by_compare, 1);
            if store {
                assert_eq!(inserts, 2, "around the title's store");
                assert!(!m.is_fresh(phys(2, 4)), "the title's store is not the card's");
                assert!(m.is_fresh(phys(0, 2)) && m.is_fresh(phys(4, 6)));
            } else {
                assert_eq!(inserts, 1, "one insert for the landing");
                assert!(m.is_fresh(phys(0, 0xffe)), "from the first run to the end of the last");
            }
        }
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
            ..Config::default()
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
        let before = m.stats();
        m.retire(Fence(1)).unwrap();
        let st = m.stats();
        assert_eq!(st.bytes_out - before.bytes_out, 0x800, "every other two bytes landed");
        assert_eq!(st.fresh_by_compare - before.fresh_by_compare, 1, "the card told");
        assert!(!m.is_fresh(phys(2, 4)), "the title's store is not the card's");
        assert!(m.is_fresh(phys(0, 2)) && m.is_fresh(phys(4, 0xffe)));
        assert_eq!(st.fresh_inserts - before.fresh_inserts, 2, "around the title's store");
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
            ..Config::default()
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
    /// lands once per physical byte, the map cut by view, not by run.
    #[test]
    fn aliased_views_land_each_byte_once_cut_by_view() {
        let views = [(0x100 * P, 0, P), (0x200 * P, 0, P), (0x101 * P, P, P)];
        let before = ALIAS_MAP_OPS.get();
        let (same, bytes_out, ops) = land_through_views(&views, s(0x100 * P, 0x100 * P + 0x8000), 2);
        assert!(same, "the title's bytes are the oracle's, through both views");
        assert_eq!(bytes_out, 0x4000, "once per physical byte");
        assert_eq!(ops - before, 2, "one operation for each of the two views showing it");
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
            ..Config::default()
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
}
