//! `ClassMem`: the `mem` whose classes have mechanisms (milestone A weeks 3-4), each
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
//! | **G→C, interpreted** | Copied at every use (fences and descriptors the CPU writes often are never guarded, part 1 item 4). |
//!
//! **Safety rule** (part 1): a card write the graph cannot name
//! ([`ClassMem::submit_with_unnamed`]) makes its range S, and S lands after its fence in
//! full, never left on the card.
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

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use crate::card::{
    CardMemory, CardSubmission, FakeCard, FakeCardSide, FakeTitle, FakeTitleSide, Runs, Staging,
    TitleMemory, buffer_len, part_of,
};
use crate::class::{Class, ClassCounters, Epoch};
use crate::guard::{FakeOs, Guard, Guards};
use crate::iface::{
    Attrs, Fence, KernelWrite, LockId, Mem, MemError, Protection, SectionId, Submission,
};
use crate::range_map::{Piece, RangeMap};
use crate::ranges::{HOT_STREAK, Ranges, Seen};
use crate::replay::Harness;
use crate::space::AddressSpace;
use crate::span::{Addr, Backing, PAGE_64K, PhysSpan, Span};

/// Settings of the mechanisms.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Config {
    /// Epochs (submissions) a block must go without a write before it is armed cold.
    pub quiet_epochs: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self { quiet_epochs: 64 }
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
    /// Copied at every use: G→C and interpreted ranges, which the CPU writes often and
    /// which must not be guarded.
    Copied,
    /// C→G hot: never guarded (it is written at every use). With write-watch, only the
    /// pages written since the last use are copied; without, all it uses.
    Hot,
    /// The cold machine: C→G cold, S and G.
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

/// A submission whose writes are not landed yet.
#[derive(Clone, Debug)]
struct Pending {
    fence: Fence,
    /// Its writes, then its labels: the order they land in.
    targets: Vec<PhysSpan>,
    /// How many of `targets` are writes (the rest are labels, which always land).
    writes: usize,
}

/// What the mechanisms did.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct MechStats {
    /// Submissions taken.
    pub submissions: u64,
    /// Bytes copied to the card.
    pub bytes_in: u64,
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
    /// Bytes landed by a fault (a title access to bytes left on the card).
    pub landed_on_fault: u64,
    /// Bytes our own code read from the card's copy.
    pub card_reads: u64,
    /// Bytes in stagings of submissions still in flight.
    pub staged_live: u64,
    /// The most bytes staged at once.
    pub staged_peak: u64,
    /// The most submissions holding a staging at once.
    pub staged_peak_subs: u64,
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
    /// Private backings the OS watches.
    watched: HashSet<Backing>,
    stats: MechStats,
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
        Self {
            cfg,
            space: AddressSpace::new(),
            ranges: Ranges::new(),
            attrs: RangeMap::new(),
            title,
            card,
            os,
            in_flight: HashMap::new(),
            pending: VecDeque::new(),
            submitted: Fence(0),
            passed: Fence(0),
            locks: HashMap::new(),
            next_lock: 0,
            kernel: HashMap::new(),
            next_kernel: 0,
            fresh: HashMap::new(),
            blocks: BTreeMap::new(),
            on_card: HashMap::new(),
            staged: VecDeque::new(),
            watched: HashSet::new(),
            stats: MechStats::default(),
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
        if has(&[Class::GtoC, Class::Interpreted]) {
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

    /// Leaves `phys` on the card (its bytes are newer there) and closes its blocks.
    fn leave_on_card(&mut self, phys: PhysSpan) {
        self.stats.left_on_card += phys.span.len();
        self.on_card
            .entry(phys.backing)
            .or_default()
            .insert(phys.span, ());
        for key in keys_of(phys) {
            self.block(key);
            self.apply_guard(key);
        }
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
        for part in self.on_card_parts(phys) {
            let piece = PhysSpan::new(phys.backing, part);
            let t = Instant::now();
            let mut buf = vec![0; buffer_len(&self.title, part.len())];
            self.card.read_now(piece, &mut buf)?;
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
            return Ok(false);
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
        for run in runs {
            self.land_on_card(PhysSpan::new(key.0, run), Some(write))?;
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
        self.in_flight.remove(&backing);
        self.fresh.remove(&backing);
        self.on_card.remove(&backing);
        self.blocks.retain(|k, _| k.0 != backing);
        self.watched.remove(&backing);
    }

    // --- Copies -------------------------------------------------------------------------

    /// Copies the parts of `phys` (reached at `va`) that are neither fresh nor covered by
    /// a GPU write in flight.
    fn copy_in(&mut self, va: Addr, phys: PhysSpan, staging: &mut Staging) -> Result<(), MemError> {
        let mut skip: RangeMap<()> = RangeMap::new();
        let mut in_flight = 0;
        if let Some(m) = self.in_flight.get(&phys.backing) {
            for (s, _) in m.overlapping(phys.span) {
                in_flight += s.len();
                skip.insert(s, ());
            }
        }
        self.stats.kept_on_card += in_flight;
        for s in self.on_card_parts(phys) {
            skip.insert(s, ());
        }
        if let Some(m) = self.fresh.get(&phys.backing) {
            for (s, ()) in m.overlapping(phys.span) {
                skip.insert(s, ());
            }
        }
        let mut buf = Vec::new();
        for part in skip.gaps(phys.span) {
            let piece = PhysSpan::new(phys.backing, part);
            let at = va + (part.start - phys.span.start);
            let t = Instant::now();
            buf.resize(buffer_len(&self.title, part.len()), 0);
            self.title.read(at, piece, &mut buf)?;
            staging.push(piece, &buf);
            self.ranges
                .book_mut()
                .note_copy_in(piece, t.elapsed().as_nanos() as u64);
            self.stats.bytes_in += part.len();
            self.make_fresh(piece);
        }
        Ok(())
    }

    /// Lands `phys` as submission `fence` left it.
    fn land(&mut self, fence: Fence, phys: PhysSpan) -> Result<(), MemError> {
        let t = Instant::now();
        let mut buf = vec![0; buffer_len(&self.title, phys.span.len())];
        self.card.read_back(fence, phys, &mut buf)?;
        self.write_title(phys, &buf)?;
        // Newer than anything left on the card there.
        self.drop_on_card(phys);
        self.ranges
            .book_mut()
            .note_copy_out(phys, t.elapsed().as_nanos() as u64);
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

    fn land_passed(&mut self) -> Result<(), MemError> {
        while let Some(front) = self.pending.front() {
            if front.fence > self.passed || front.targets.iter().any(|&t| self.locked(t)) {
                break;
            }
            let Some(sub) = self.pending.pop_front() else {
                break;
            };
            for (i, &target) in sub.targets.iter().enumerate() {
                let label = i >= sub.writes;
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
                for span in mine {
                    let piece = PhysSpan::new(target.backing, span);
                    if let Some(m) = self.in_flight.get_mut(&target.backing) {
                        m.remove(span);
                    }
                    if label {
                        self.land(sub.fence, piece)?;
                        continue;
                    }
                    // Card-only bytes stay there; the rest lands.
                    let mut at = span.start;
                    for (p, r) in self.ranges.book().records(piece) {
                        if p.span.start > at {
                            self.land(
                                sub.fence,
                                PhysSpan::new(target.backing, Span::new(at, p.span.start)),
                            )?;
                        }
                        if r.class == Class::G {
                            self.leave_on_card(p);
                        } else {
                            self.land(sub.fence, p)?;
                        }
                        at = p.span.end;
                    }
                    if at < span.end {
                        self.land(
                            sub.fence,
                            PhysSpan::new(target.backing, Span::new(at, span.end)),
                        )?;
                    }
                }
            }
            self.card.release(sub.fence);
        }
        Ok(())
    }

    fn settle_pieces(&mut self, pieces: &[(Span, PhysSpan)]) -> Result<(), MemError> {
        let need = pieces
            .iter()
            .filter_map(|&(_, p)| self.last_writer(p))
            .max();
        if let Some(fence) = need {
            self.retire(fence)?;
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

    /// Before unmapping `span`: lift our guards from its views.
    fn unguard(&mut self, pieces: &[(Span, PhysSpan)]) {
        for &(va, phys) in pieces {
            if keys_of(phys).any(|k| self.blocks.get(&k).is_some_and(|b| b.guard != Guard::Open)) {
                self.os.set_guard(va, Guard::Open);
            }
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
    fn reserve(&mut self, span: Span) -> Result<(), MemError> {
        self.space.reserve(span)
    }

    fn release(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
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
        self.mapped(span);
        Ok(())
    }

    fn pages_freed(&mut self, pages: &[u64]) -> Result<(), MemError> {
        for &n in pages {
            let phys = PhysSpan::new(Backing::Pages, Span::new(n * PAGE_64K, (n + 1) * PAGE_64K));
            if let Some(&(va, _)) = self.space.views_of(phys).first() {
                return Err(MemError::Overlap(va));
            }
        }
        for &n in pages {
            let phys = PhysSpan::new(Backing::Pages, Span::new(n * PAGE_64K, (n + 1) * PAGE_64K));
            self.ranges.forget(phys);
            if let Some(m) = self.in_flight.get_mut(&Backing::Pages) {
                m.remove(phys.span);
            }
            self.forget_blocks(phys);
            if let Some(m) = self.on_card.get_mut(&Backing::Pages) {
                m.remove(phys.span);
            }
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
        self.mapped(span);
        Ok(())
    }

    fn unmap(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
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
        let pieces = self.space.mapped(span);
        self.land_unshown(span, &pieces)?;
        self.unguard(&pieces);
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

    fn settle(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.resolve(span)?;
        self.settle_and_land(&pieces)
    }

    fn counters(&self) -> ClassCounters {
        self.ranges.book().counters()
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
        if sub.fence <= self.submitted {
            return Err(MemError::FenceOrder {
                last: self.submitted,
                got: sub.fence,
            });
        }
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
        if let Some(&(va, _)) = reads.iter().chain(&writes).find(|&&(_, p)| self.locked(p)) {
            return Err(MemError::Locked(va));
        }
        if let Some(&(phys, _)) = labels.iter().find(|&&(p, _)| self.locked(p)) {
            return Err(MemError::Locked(phys.span));
        }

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
        for key in keys {
            self.sync_block(key);
        }
        // ...then copy what is not fresh, into a staging this submission owns.
        let mut staging = Staging::new(sub.fence);
        for (backing, pieces) in wanted {
            for (span, via) in pieces {
                self.copy_in(via.0, PhysSpan::new(backing, span), &mut staging)?;
            }
        }
        if !staging.is_empty() {
            let staging = Arc::new(staging);
            self.card.upload_staged(&staging)?;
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
        self.card.execute(&card_sub)?;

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
        for &w in &card_sub.writes[..named] {
            let cpu_quiet = keys_of(w).all(|k| {
                self.blocks
                    .get(&k)
                    .is_none_or(|b| now.0 - b.last_write.0 >= quiet && !b.written)
            });
            self.ranges.observe(
                w,
                Seen::GpuWrote {
                    named: true,
                    cpu_quiet,
                },
            );
        }
        self.pending.push_back(Pending {
            fence: sub.fence,
            targets,
            writes: card_sub.writes.len(),
        });
        self.submitted = sub.fence;
        self.stats.submissions += 1;
        self.ranges.advance();
        Ok(())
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
            }
        }
        self.land_passed()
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
        let cfg = Config { quiet_epochs: 3 };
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
}
