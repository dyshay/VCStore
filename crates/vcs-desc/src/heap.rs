//! The title's view heaps on the host's visible heap.
//!
//! | Region | Holds |
//! |---|---|
//! | **Direct** `[0, T)` | Slot `i` of the title's bound view heap at its own index `i`, for shaders that index the heap by a computed value |
//! | **Guard** `T` | A null view: translated shaders clamp an index they compute into the whole heap to `T` |
//! | **Ring** `(T, own)` | Tables made per submission, freed by fence ([`crate::ring`]) |
//! | **Own** `[own, views - 1)` | The host's own views, which it writes itself ([`Layout::own`]: the views of title memory by address) |
//! | **Null** `views - 1` | A null view: translated shaders read it for any other index at or past it |
//!
//! At each submission [`DescHeap::check_at_submission`] reads the slots `mem` says were
//! written ([`Interpreted`]), keeps their words (the shadow), decodes and checks them,
//! and places the direct ones. Tables are then resolved from the shadow, never from title
//! memory: what a submission sees is what was checked for it.
//!
//! A table is bound **in place** when it lies in the direct region and every entry is
//! read as a shader resource (the direct region's usage). Otherwise its entries go to a
//! run of the ring; a table with the same entries (words, generations, usages) made in
//! the last [`RING_FRAMES`] frames is reused.
//!
//! **Tables for lists recorded before their submission** ([`DescHeap::table_held`],
//! [`DescHeap::one_view`]): the host value a list binds must be known when it is
//! recorded, which is before its submission and its fence. Such a table is made from the
//! words the caller read (the title's memory as it is at recording, which is later than
//! the title's own submission of the work), in a run **held** until the submission is
//! known ([`DescHeap::submitted`] gives it its fence; [`crate::ring`]). A table with the
//! same entries made in the last half of the ring is reused (held again), so a reused run
//! never keeps more than half the ring from being freed behind it.
//!
//! Nothing is aliased silently:
//! - a full ring answers with the fence to wait for ([`DescError::RingFull`]) and counts
//!   a stall; [`DescHeap::table_or_wait`] waits and retries, and never drops the table;
//! - a table longer than the ring is refused ([`DescError::TableTooLarge`]);
//! - a slot whose view cannot be made (staging full of this frame's views, the host
//!   refused) reads null and is counted;
//! - title slots at or past `T` that hold a view are counted
//!   ([`Counters::beyond_direct`]): a shader indexing them by a computed value reads the
//!   guard's null view (its index is clamped to `T`; `vcs_shader::emit::set_direct_bounds`),
//!   never the ring, and only a census can say `T` is high enough.
//!
//! **Resources placed again.** A direct slot's host view names a host resource. When the
//! title places another resource at an address a direct slot's view names, the core bumps
//! the generation its [`Host::generation`] gives for that address and calls
//! [`DescHeap::resource_moved`] with the resource's bytes before the next check; the check
//! makes those slots again. Tables need nothing: their key holds the generation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use crate::cache::{CacheCounters, CacheError, ViewCache, ViewKey};
use crate::decode::{IMAGE_BYTES, Invalid, View, decode_view, view_words};
use crate::host::{Host, HostSlot, Usage};
use crate::interp::Interpreted;
use crate::ring::{Fence, Ring, RingError, RunId};
use crate::strides::Strides;

/// The null `slot` takes when `view`, used as `usage`, cannot be made: one of the kind
/// its host view would have been ([`crate::views::null_dim`]).
fn null_for(host: &mut dyn Host, slot: HostSlot, view: &View, usage: Usage) {
    host.null_as(slot, crate::views::null_dim(view, usage), matches!(usage, Usage::Uav | Usage::UavRaw));
}

/// Bytes of a slot of the console's view heap.
pub const VIEW_SLOT_BYTES: u64 = 32;

/// Frames a table made in the ring may be reused for.
pub const RING_FRAMES: u64 = 3;

/// Slots read from title memory at once.
const READ_CHUNK: u32 = 2048;

/// Where the regions of the visible heap lie.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Layout {
    views: u32,
    direct: u32,
    /// Slots kept for the host's own views, just below the null slot.
    own: u32,
}

/// Why a layout was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayoutError {
    /// No room for the guard, a ring slot and the null slot after the direct region.
    NoRing,
}

impl Layout {
    /// NVIDIA's shader-visible view heap (resource binding tier 3 without a larger
    /// reported limit, and tiers 1-2).
    pub const NVIDIA_VIEWS: u32 = 1_000_000;
    /// The direct region starts from the highest title slot seen
    /// in use was about 720,000. To be fixed by a census.
    pub const DIRECT_DEFAULT: u32 = 720_896;

    /// Slots the default layouts keep for the host's own views ([`Layout::own`]): a
    /// null view and one view per host copy of title memory reached by address (one
    /// per GiB of a window of up to 255 GiB).
    pub const OWN_DEFAULT: u32 = 256;

    /// A heap of `views` views with a direct region of `direct` slots.
    pub fn new(views: u32, direct: u32) -> Result<Self, LayoutError> {
        Self::with_own(views, direct, 0)
    }

    /// A heap of `views` views with a direct region of `direct` slots and `own` slots
    /// kept for the host's own views, taken from the ring's end.
    pub fn with_own(views: u32, direct: u32, own: u32) -> Result<Self, LayoutError> {
        if views < 3 || direct > views - 3 || own > views - 3 - direct {
            return Err(LayoutError::NoRing);
        }
        Ok(Self { views, direct, own })
    }

    /// Views in the visible heap.
    #[must_use]
    pub const fn views(&self) -> u32 {
        self.views
    }

    /// Slots of the direct region, `[0, direct)`.
    #[must_use]
    pub const fn direct(&self) -> u32 {
        self.direct
    }

    /// The null slot, the heap's last.
    #[must_use]
    pub const fn null_slot(&self) -> HostSlot {
        self.views - 1
    }

    /// The guard: a null view right after the direct region, the slot translated shaders
    /// clamp an index they compute into the whole heap to (`T`).
    #[must_use]
    pub const fn guard(&self) -> HostSlot {
        self.direct
    }

    /// The ring's slots, between the guard and the host's own slots.
    #[must_use]
    pub const fn ring(&self) -> Range<u32> {
        self.direct + 1..self.views - 1 - self.own
    }

    /// The slots kept for the host's own views, which nothing here writes: right below
    /// the null slot, so translated shaders' clamp to the null slot keeps them reachable.
    #[must_use]
    pub const fn own(&self) -> Range<u32> {
        self.views - 1 - self.own..self.views - 1
    }
}

/// One of the title's shader-visible view heaps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TitleHeap {
    /// Its first byte (the address its GPU handles start from).
    pub base: u64,
    /// Its slots, 32 bytes each.
    pub slots: u32,
}

impl TitleHeap {
    /// Its bytes.
    #[must_use]
    pub fn span(&self) -> Range<u64> {
        self.base..self.base + u64::from(self.slots) * VIEW_SLOT_BYTES
    }
}

/// A registered title heap.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct HeapId(pub u32);

/// Where a table is bound: its first slot in the visible heap.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    /// In place, in the direct region (or the null slot for an empty table).
    Direct(HostSlot),
    /// A run of the ring.
    Ring(HostSlot),
}

impl Bound {
    /// The first slot.
    #[must_use]
    pub const fn first(self) -> HostSlot {
        match self {
            Self::Direct(s) | Self::Ring(s) => s,
        }
    }
}

/// Why a table was not bound.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DescError {
    /// No such heap.
    NoHeap(HeapId),
    /// The table's address is not a slot of the heap.
    NotInHeap(u64),
    /// The table's address is not at a slot's start.
    Misaligned(u64),
    /// The ring has no room until `wait_for` has passed (and [`DescHeap::retire`] was
    /// told).
    RingFull {
        /// The fence to wait for.
        wait_for: Fence,
    },
    /// The table is longer than the whole ring.
    TableTooLarge(u32),
    /// The ring has no room, and its oldest run is held by a list not submitted yet: no
    /// fence to wait for.
    RingHeld,
}

/// Counts since the start (`beyond_direct` is a gauge).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Counters {
    /// Submissions checked.
    pub checks: u64,
    /// Slots read from title memory.
    pub slots_read: u64,
    /// Slots whose words changed.
    pub slots_changed: u64,
    /// 4 KiB pages of title memory read (each range's pages), and pages holding at
    /// least one changed slot (each counted once a check): what a check would read if
    /// it learnt writes page by page instead of by the 64 KiB blocks `mem` gives.
    pub pages_read: u64,
    pub pages_changed: u64,
    /// Pages whose bytes were the shadow's, not decoded ([`DescHeap::set_page_skip`]).
    pub pages_skipped: u64,
    /// Changed slots holding words that are no descriptor (read as null).
    pub invalid: u64,
    /// Slots that could not be read (read as null).
    pub unreadable: u64,
    /// Direct slots given a view.
    pub direct_views: u64,
    /// Direct slots made null.
    pub direct_nulls: u64,
    /// Slots of the direct heap at or past the direct region that hold a view now.
    pub beyond_direct: u64,
    /// Tables bound in place.
    pub tables_in_place: u64,
    /// Tables found made in the ring.
    pub tables_reused: u64,
    /// Tables made in the ring.
    pub tables_made: u64,
    /// Table entries past their heap's end (read as null).
    pub entries_past_end: u64,
    /// Times the ring was full.
    pub ring_stalls: u64,
    /// Slots left null because no view could be made for them.
    pub no_view: u64,
    /// Direct slots made again because their resource was placed again
    /// ([`DescHeap::resource_moved`]).
    pub moved: u64,
    /// Tables made in the ring for lists recorded before their submission
    /// ([`DescHeap::table_held`]), and those reused so.
    pub held_made: u64,
    pub held_reused: u64,
    /// One-view tables made ([`DescHeap::one_view`]) and reused.
    pub one_view_made: u64,
    pub one_view_reused: u64,
    /// Times the ring was full with its oldest run held by a list not submitted yet.
    pub ring_held: u64,
    /// Direct slots made null because the host resource their view named is gone
    /// ([`DescHeap::views_gone`]).
    pub gone: u64,
}

/// What one check found.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CheckReport {
    /// Slots read.
    pub read: u64,
    /// Slots that changed.
    pub changed: u64,
    /// Changed slots that are not descriptors.
    pub invalid: u64,
    /// 4 KiB pages read, and pages holding at least one changed slot.
    pub pages_read: u64,
    pub pages_changed: u64,
}

/// Bytes of a page of title memory, for the counts of pages.
const PAGE_4K: u64 = 4096;

/// Whether `bytes`, slots as read from title memory, hold the words of `shadow`.
fn same_bytes(shadow: &[[u32; 8]], bytes: &[u8]) -> bool {
    shadow
        .as_flattened()
        .iter()
        .zip(bytes.as_chunks::<4>().0)
        .all(|(w, b)| *w == u32::from_le_bytes(*b))
}

struct Registered {
    heap: TitleHeap,
    /// The words of each slot as last checked.
    shadow: Vec<[u32; 8]>,
    /// Read every slot at the next check.
    full_pass: bool,
}

struct TableEntry {
    run: RunId,
    at: HostSlot,
    made: u64,
    /// The ring slots given out before it was made ([`DescHeap::slots_given`]).
    given: u64,
}

type TableKey = Vec<Option<ViewKey>>;

/// The title's view heaps on the host's visible heap.
pub struct DescHeap {
    layout: Layout,
    heaps: Vec<Option<Registered>>,
    direct: Option<HeapId>,
    /// Place every direct slot at the next check.
    refresh_direct: bool,
    cache: ViewCache,
    ring: Ring<TableKey>,
    tables: HashMap<TableKey, TableEntry>,
    /// Direct slots by the address their view names, and the address of each.
    by_address: BTreeMap<u64, BTreeSet<u32>>,
    direct_address: HashMap<u32, u64>,
    /// Direct slots to make again at the next check ([`DescHeap::resource_moved`]).
    moved: BTreeSet<u32>,
    frame: u64,
    counters: Counters,
    /// Direct slots a shader writes through: made as read-write views
    /// ([`DescHeap::writable`]).
    writable: BTreeSet<u32>,
    /// Ring slots given out since the start (the age of a run, for reuse).
    slots_given: u64,
    /// The table of strides by host slot ([`crate::strides`]).
    strides: Strides,
    /// The buffer views the direct region holds: slot to (address, bytes).
    buffers: BTreeMap<u32, (u64, u64)>,
    /// Moves each time `buffers` changes.
    buffers_version: u64,
    /// The pages holding a changed slot in the check under way (counted once each).
    changed_pages: std::collections::HashSet<u64>,
    /// A page read whose bytes are the shadow's is not decoded ([`Self::set_page_skip`]).
    page_skip: bool,
    /// Tests: each changed direct slot is placed as soon as it is read, as before the
    /// placing was put after the reading (the order of the host's calls is the same).
    #[cfg(test)]
    place_at_once: bool,
}

impl DescHeap {
    /// Direct slot `i` is written through by a shader (its translation says so): from the
    /// next check on it is made as a read-write view (raw for a buffer), and stays so.
    /// Whether it was not already.
    pub fn writable(&mut self, i: u32) -> bool {
        if i >= self.layout.direct() || !self.writable.insert(i) {
            return false;
        }
        self.moved.insert(i);
        true
    }

    /// A heap laid out as `layout` over `host`, whose staging slots the content cache
    /// takes. Writes the null slot.
    ///
    /// # Panics
    /// If the host's visible heap is smaller than the layout's.
    pub fn new(layout: Layout, host: &mut dyn Host) -> Self {
        assert!(
            host.views() >= layout.views(),
            "the host heap holds {} views, the layout {}",
            host.views(),
            layout.views()
        );
        host.null(layout.null_slot());
        host.null(layout.guard());
        let ring = layout.ring();
        Self {
            layout,
            heaps: Vec::new(),
            direct: None,
            refresh_direct: false,
            cache: ViewCache::new(host.staging()),
            ring: Ring::new(ring.start, ring.end),
            tables: HashMap::new(),
            by_address: BTreeMap::new(),
            direct_address: HashMap::new(),
            moved: BTreeSet::new(),
            frame: 0,
            counters: Counters::default(),
            writable: BTreeSet::new(),
            slots_given: 0,
            strides: Strides::new(),
            buffers: BTreeMap::new(),
            buffers_version: 0,
            changed_pages: std::collections::HashSet::new(),
            page_skip: false,
            #[cfg(test)]
            place_at_once: false,
        }
    }

    /// The layout.
    #[must_use]
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Counts since the start.
    #[must_use]
    pub fn counters(&self) -> Counters {
        self.counters
    }

    /// The content cache's counts.
    #[must_use]
    pub fn cache_counters(&self) -> CacheCounters {
        self.cache.counters()
    }

    /// The words of slot `index` of heap `heap` as the last check read them.
    #[must_use]
    pub fn slot_words(&self, heap: HeapId, index: u32) -> Option<[u32; 8]> {
        self.heaps.get(heap.0 as usize)?.as_ref()?.shadow.get(index as usize).copied()
    }

    /// Slots the ring holds now.
    #[must_use]
    pub fn ring_used(&self) -> u32 {
        self.ring.used()
    }

    /// Slots of the ring in all.
    #[must_use]
    pub fn ring_capacity(&self) -> u32 {
        self.ring.capacity()
    }

    /// Runs placed at the ring's start because its end had no room.
    #[must_use]
    pub fn ring_wraps(&self) -> u64 {
        self.ring.wraps()
    }

    /// The title made a shader-visible view heap. Its slots are read at the next check.
    pub fn register(&mut self, heap: TitleHeap) -> HeapId {
        let reg = Registered {
            heap,
            shadow: vec![[0; 8]; heap.slots as usize],
            full_pass: true,
        };
        let id = HeapId(self.heaps.len() as u32);
        self.heaps.push(Some(reg));
        id
    }

    /// The title released a heap.
    pub fn unregister(&mut self, id: HeapId) {
        if let Some(h) = self.heaps.get_mut(id.0 as usize) {
            *h = None;
        }
        if self.direct == Some(id) {
            self.direct = None;
            self.refresh_direct = true;
        }
    }

    /// Whether a check compares each 4 KiB page it reads with the shadow as a whole first,
    /// and decodes and compares slot by slot only the pages that differ (the same slots
    /// change; what it saves is the per-slot work on pages nobody changed).
    pub fn set_page_skip(&mut self, on: bool) {
        self.page_skip = on;
    }

    /// The title bound `id` as its view heap: its slots take the direct region from the
    /// next check on.
    pub fn set_direct(&mut self, id: Option<HeapId>) {
        if self.direct != id {
            self.direct = id;
            self.refresh_direct = true;
        }
    }

    /// A new frame begins (the title's frame count).
    pub fn begin_frame(&mut self, frame: u64) {
        self.frame = frame;
        self.cache.begin_frame(frame);
    }

    /// The card has passed `done`: ring runs used last by submissions up to it are
    /// freed.
    pub fn retire(&mut self, done: Fence) {
        for key in self.ring.retire(done) {
            if let Some(entry) = self.tables.get(&key)
                && self.ring.at(entry.run).is_none()
            {
                self.tables.remove(&key);
            }
        }
    }

    /// A submission is about to go to the card: reads and checks the slots written since
    /// the last check, and places the direct ones.
    pub fn check_at_submission(
        &mut self,
        mem: &mut dyn Interpreted,
        host: &mut dyn Host,
    ) -> CheckReport {
        self.counters.checks += 1;
        let mut report = CheckReport::default();
        let mut buf = Vec::new();
        self.changed_pages.clear();
        for h in 0..self.heaps.len() {
            let Some(reg) = self.heaps[h].as_mut() else {
                continue;
            };
            let span = reg.heap.span();
            let mut ranges = mem.written(span.clone());
            if reg.full_pass {
                reg.full_pass = false;
                ranges = vec![span.clone()];
            }
            let direct = self.direct == Some(HeapId(h as u32));
            // The direct slots that changed, placed once all the heap's ranges are read
            // (in the order read), so the host is told of their views at once first
            // (`Host::will_place`).
            let mut to_place = Vec::new();
            for r in ranges {
                let start = r.start.max(span.start);
                let end = r.end.min(span.end);
                if start >= end {
                    continue;
                }
                report.pages_read += end.div_ceil(PAGE_4K) - start / PAGE_4K;
                let first = ((start - span.start) / VIEW_SLOT_BYTES) as u32;
                let last = (end - span.start).div_ceil(VIEW_SLOT_BYTES) as u32;
                let mut at = first;
                while at < last {
                    let n = READ_CHUNK.min(last - at);
                    self.check_slots(h, at, n, direct, &mut buf, mem, &mut report, &mut to_place);
                    #[cfg(test)]
                    if self.place_at_once {
                        // As before: each chunk's slots placed as read, the host told of
                        // nothing.
                        for (i, decoded) in std::mem::take(&mut to_place) {
                            self.place_direct(i, decoded, host);
                        }
                    }
                    at += n;
                }
            }
            self.place_read(to_place, host);
        }
        report.pages_changed = self.changed_pages.len() as u64;
        self.counters.pages_read += report.pages_read;
        self.counters.pages_changed += report.pages_changed;
        if self.refresh_direct {
            self.refresh_direct = false;
            self.moved.clear();
            self.place_all_direct(host);
        } else if !self.moved.is_empty() {
            self.place_moved(host);
        }
        report
    }

    /// The core placed a resource again over `span`, an address range direct slots' views
    /// may name (a placed resource made at the address of one released or aliased): the
    /// direct slots whose view starts in `span` are made again at the next
    /// [`check_at_submission`](Self::check_at_submission), with the generation
    /// [`Host::generation`] gives then.
    ///
    /// What the core must do, in order, before the next submission's check:
    /// 1. answer the new generation for views naming `span` from [`Host::generation`]
    ///    (the resource side's `D3d12Maker::generation` on the card);
    /// 2. call this with the new resource's bytes.
    ///
    /// Returns the direct slots marked. Ring tables need no call: their key holds the
    /// generation, so the next table asked for is made again.
    pub fn resource_moved(&mut self, span: Range<u64>) -> usize {
        if span.is_empty() {
            return 0;
        }
        let before = self.moved.len();
        for slots in self.by_address.range(span).map(|(_, s)| s) {
            self.moved.extend(slots.iter().copied());
        }
        self.moved.len() - before
    }

    /// Whether a direct slot's view names `address` now (a host copy at that address is
    /// in use by any shader that indexes the direct region).
    #[must_use]
    pub fn names_address(&self, address: u64) -> bool {
        self.by_address.contains_key(&address)
    }

    /// The host released the resources views at `starts` named (copies it made for
    /// views with no resource behind them, released once the card is done with them):
    /// the direct slots whose view starts at one of them are, at once,
    /// - made again at the next check if `live` says their view still has a host
    ///   resource (another copy at the same address; a title texture placed there),
    /// - otherwise made null, and their words forgotten, so a title write of the same
    ///   words later is seen as a change and placed again.
    ///
    /// No slot is left naming a released resource. The caller has already changed the
    /// generation [`Host::generation`] gives for those addresses, so no cached view of the
    /// released resource is found again (tables included: their key holds it).
    ///
    /// Returns the slots made null and the slots to make again.
    pub fn views_gone(&mut self, starts: &[u64], live: &mut dyn FnMut(&View) -> bool, host: &mut dyn Host) -> (usize, usize) {
        let slots: Vec<u32> = starts
            .iter()
            .filter_map(|a| self.by_address.get(a))
            .flat_map(|s| s.iter().copied())
            .collect();
        let Some(id) = self.direct else {
            return (0, 0);
        };
        let (mut nulled, mut again) = (0, 0);
        for i in slots {
            let Some(reg) = self.heaps.get_mut(id.0 as usize).and_then(Option::as_mut) else {
                break;
            };
            let Some(words) = reg.shadow.get_mut(i as usize) else { continue };
            match decode_view(*words) {
                Ok(v) if v != View::Null && live(&v) => {
                    self.moved.insert(i);
                    again += 1;
                }
                _ => {
                    *words = [0; 8];
                    self.moved.remove(&i);
                    self.index_direct(i, None);
                    host.null(i);
                    self.placed(i, None);
                    self.counters.gone += 1;
                    nulled += 1;
                }
            }
        }
        (nulled, again)
    }

    /// Makes the direct slots of [`resource_moved`](Self::resource_moved) again.
    fn place_moved(&mut self, host: &mut dyn Host) {
        let moved = std::mem::take(&mut self.moved);
        let Some(reg) = self
            .direct
            .and_then(|id| self.heaps.get(id.0 as usize)?.as_ref())
        else {
            return;
        };
        let words: Vec<(u32, [u32; 8])> = moved
            .into_iter()
            .filter_map(|i| Some((i, *reg.shadow.get(i as usize)?)))
            .collect();
        let decoded: Vec<(u32, Result<View, Invalid>)> = words.into_iter().map(|(i, w)| (i, decode_view(w))).collect();
        self.counters.moved += decoded.len() as u64;
        self.place_read(decoded, host);
    }

    /// Places direct slots `slots` (slot, what its words decode to), in order, after
    /// telling the host of their views (`Host::will_place`).
    fn place_read(&mut self, slots: Vec<(u32, Result<View, Invalid>)>, host: &mut dyn Host) {
        if slots.is_empty() {
            return;
        }
        let views: Vec<View> = slots
            .iter()
            .filter_map(|(_, d)| d.as_ref().ok().filter(|v| **v != View::Null).copied())
            .collect();
        if !views.is_empty() {
            host.will_place(&views);
        }
        for (i, decoded) in slots {
            self.place_direct(i, decoded, host);
        }
    }

    /// Notes what address direct slot `i`'s view names now (`None`: none).
    fn index_direct(&mut self, i: u32, address: Option<u64>) {
        let old = match address {
            Some(a) => self.direct_address.insert(i, a),
            None => self.direct_address.remove(&i),
        };
        if old == address {
            return;
        }
        if let Some(old) = old
            && let Some(slots) = self.by_address.get_mut(&old)
        {
            slots.remove(&i);
            if slots.is_empty() {
                self.by_address.remove(&old);
            }
        }
        if let Some(a) = address {
            self.by_address.entry(a).or_default().insert(i);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_slots(
        &mut self,
        h: usize,
        first: u32,
        n: u32,
        direct: bool,
        buf: &mut Vec<u8>,
        mem: &mut dyn Interpreted,
        report: &mut CheckReport,
        to_place: &mut Vec<(u32, Result<View, Invalid>)>,
    ) {
        let Some(reg) = self.heaps[h].as_mut() else {
            return;
        };
        let base = reg.heap.base + u64::from(first) * VIEW_SLOT_BYTES;
        buf.clear();
        buf.resize(n as usize * IMAGE_BYTES, 0);
        let whole = mem.read(base, buf);
        let mut k = 0;
        while k < n {
            // A 4 KiB page read whole whose bytes are the shadow's holds no changed slot:
            // counted as read, not decoded (`page_skip`).
            if self.page_skip && whole {
                let at = base + u64::from(k) * VIEW_SLOT_BYTES;
                if k == 0 || at.is_multiple_of(PAGE_4K) {
                    let len = (((at / PAGE_4K + 1) * PAGE_4K - at) / VIEW_SLOT_BYTES).min(u64::from(n - k)) as u32;
                    let Some(reg) = self.heaps[h].as_ref() else {
                        return;
                    };
                    let (from, to) = ((first + k) as usize, (first + k + len) as usize);
                    let bytes = &buf[k as usize * IMAGE_BYTES..(k + len) as usize * IMAGE_BYTES];
                    if same_bytes(&reg.shadow[from..to], bytes) {
                        self.counters.slots_read += u64::from(len);
                        self.counters.pages_skipped += 1;
                        report.read += u64::from(len);
                        k += len;
                        continue;
                    }
                }
            }
            let i = first + k;
            k += 1;
            let at = k - 1;
            let bytes: &mut [u8; IMAGE_BYTES] = (&mut buf
                [at as usize * IMAGE_BYTES..(at as usize + 1) * IMAGE_BYTES])
                .try_into()
                .expect("32 bytes");
            if !whole && !mem.read(base + u64::from(at) * VIEW_SLOT_BYTES, bytes) {
                // Unmapped: the GPU would fault; the host reads null.
                *bytes = [0; IMAGE_BYTES];
                self.counters.unreadable += 1;
            }
            let words = view_words(bytes);
            self.counters.slots_read += 1;
            report.read += 1;
            let Some(reg) = self.heaps[h].as_mut() else {
                return;
            };
            let old = std::mem::replace(&mut reg.shadow[i as usize], words);
            if old == words {
                continue;
            }
            self.counters.slots_changed += 1;
            report.changed += 1;
            self.changed_pages.insert((base + u64::from(at) * VIEW_SLOT_BYTES) / PAGE_4K);
            let decoded = decode_view(words);
            if decoded.is_err() {
                self.counters.invalid += 1;
                report.invalid += 1;
            }
            if !direct {
                continue;
            }
            if i < self.layout.direct() {
                if !self.refresh_direct {
                    to_place.push((i, decoded));
                }
            } else {
                let was = !matches!(decode_view(old), Ok(View::Null) | Err(_));
                let is = !matches!(decoded, Ok(View::Null) | Err(_));
                match (was, is) {
                    (false, true) => self.counters.beyond_direct += 1,
                    (true, false) => self.counters.beyond_direct -= 1,
                    _ => {}
                }
            }
        }
    }

    /// Places every direct slot from the shadow of the direct heap (null where there is
    /// none), and recounts the views past the direct region.
    fn place_all_direct(&mut self, host: &mut dyn Host) {
        let words: Vec<[u32; 8]> = match self
            .direct
            .and_then(|id| self.heaps.get(id.0 as usize)?.as_ref())
        {
            Some(reg) => reg.shadow.clone(),
            None => Vec::new(),
        };
        self.by_address.clear();
        self.direct_address.clear();
        let told: Vec<View> = words
            .iter()
            .take(self.layout.direct() as usize)
            .filter_map(|w| decode_view(*w).ok().filter(|v| *v != View::Null))
            .collect();
        if !told.is_empty() {
            host.will_place(&told);
        }
        for i in 0..self.layout.direct() {
            if let Some(w) = words.get(i as usize) {
                self.place_direct(i, decode_view(*w), host);
            } else {
                host.null(i);
                self.placed(i, None);
                self.counters.direct_nulls += 1;
            }
        }
        self.counters.beyond_direct = words
            .iter()
            .skip(self.layout.direct() as usize)
            .filter(|w| !matches!(decode_view(**w), Ok(View::Null) | Err(_)))
            .count() as u64;
    }

    fn place_direct(&mut self, i: u32, decoded: Result<View, Invalid>, host: &mut dyn Host) {
        let view = match decoded {
            Ok(View::Null) | Err(_) => {
                self.index_direct(i, None);
                host.null(i);
                self.placed(i, None);
                self.counters.direct_nulls += 1;
                return;
            }
            Ok(v) => v,
        };
        self.index_direct(
            i,
            match view {
                View::Buffer(b) => Some(b.address),
                View::Image(im) => Some(im.address),
                View::Null => None,
            },
        );
        let generation = host.generation(&view);
        let usage = match (self.writable.contains(&i), &view) {
            (true, View::Buffer(_)) => Usage::UavRaw,
            (true, _) => Usage::Uav,
            // Translated shaders read a buffer they take from the heap as raw bytes (a
            // constant buffer too: `vcs_shader::emit::constants_raw`), and a raw read
            // through a typed or structured view reads nothing on the host.
            (false, View::Buffer(_)) => Usage::SrvRaw,
            (false, _) => Usage::Srv,
        };
        let key = ViewKey::of(&view, generation, usage).expect("not null");
        let got = self.cache.get(&key, &view, host);
        if let Err(CacheError::Make(e)) = got {
            crate::census::note(e.0, crate::census::From::Direct(i), usage, key.words, &view);
        }
        if let Ok(staged) = got {
            host.copy(i, staged);
            self.placed(i, Some(&view));
            self.counters.direct_views += 1;
        } else {
            null_for(host, i, &view, usage);
            self.placed(i, None);
            self.counters.no_view += 1;
        }
    }

    /// Host slot `i` now holds `view` (`None`: a null): its word in the table of strides,
    /// and, in the direct region, the buffer views it lists.
    fn placed(&mut self, i: u32, view: Option<&View>) {
        self.strides.set(i, view.map_or(0, crate::strides::word));
        if i >= self.layout.direct() {
            return;
        }
        let changed = match view {
            Some(View::Buffer(b)) => {
                let span = (b.address, b.bytes());
                self.buffers.insert(i, span) != Some(span)
            }
            _ => self.buffers.remove(&i).is_some(),
        };
        if changed {
            self.buffers_version += 1;
        }
    }

    /// The table of strides by host slot, to give its changes to the host
    /// ([`Strides::take`]).
    pub fn strides_mut(&mut self) -> &mut Strides {
        &mut self.strides
    }

    /// The buffer views the direct region holds, as (address, bytes), and a version that
    /// moves whenever they change: what a shader that picks buffers from the whole heap
    /// may read.
    pub fn direct_buffers(&self) -> (u64, impl Iterator<Item = (u64, u64)> + '_) {
        (self.buffers_version, self.buffers.values().copied())
    }

    /// The host slots of the table at `at` in heap `heap`, one entry per `usages`, for
    /// the submission of `fence`. Entries are taken from the last check.
    pub fn table(
        &mut self,
        heap: HeapId,
        at: u64,
        usages: &[Usage],
        fence: Fence,
        host: &mut dyn Host,
    ) -> Result<Bound, DescError> {
        let reg = self
            .heaps
            .get(heap.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(DescError::NoHeap(heap))?;
        let span = reg.heap.span();
        if !span.contains(&at) {
            return Err(DescError::NotInHeap(at));
        }
        if !(at - span.start).is_multiple_of(VIEW_SLOT_BYTES) {
            return Err(DescError::Misaligned(at));
        }
        let first = ((at - span.start) / VIEW_SLOT_BYTES) as u32;
        let n = usages.len() as u32;
        if n == 0 {
            return Ok(Bound::Direct(self.layout.null_slot()));
        }
        let end = u64::from(first) + u64::from(n);
        if self.direct == Some(heap)
            && end <= u64::from(self.layout.direct().min(reg.heap.slots))
            && usages.iter().all(|u| *u == Usage::Srv)
        {
            self.counters.tables_in_place += 1;
            return Ok(Bound::Direct(first));
        }
        // The entries, from the shadow.
        let mut views = Vec::with_capacity(usages.len());
        let mut key: TableKey = Vec::with_capacity(usages.len());
        for (k, usage) in usages.iter().enumerate() {
            let i = first as usize + k;
            let view = if let Some(w) = reg.shadow.get(i) {
                decode_view(*w).ok().filter(|v| *v != View::Null)
            } else {
                self.counters.entries_past_end += 1;
                None
            };
            key.push(view.and_then(|v| ViewKey::of(&v, host.generation(&v), *usage)));
            views.push(view);
        }
        if let Some(entry) = self.tables.get(&key) {
            if self.frame.saturating_sub(entry.made) < RING_FRAMES
                && self.ring.touch(entry.run, fence)
            {
                self.counters.tables_reused += 1;
                return Ok(Bound::Ring(entry.at));
            }
            self.tables.remove(&key);
        }
        let (_, slot) = self.make_in_ring(key, &views, Some(fence), Some(first), host)?;
        Ok(Bound::Ring(slot))
    }

    /// A run of the ring for `key`, made from `views` (null where `None`): used by the
    /// submission of `fence`, or held (`None`) until [`submitted`](Self::submitted).
    fn make_in_ring(
        &mut self,
        key: TableKey,
        views: &[Option<View>],
        fence: Option<Fence>,
        first: Option<u32>,
        host: &mut dyn Host,
    ) -> Result<(RunId, HostSlot), DescError> {
        let n = views.len() as u32;
        let (run, slot) = match self.ring.alloc(n, fence.unwrap_or(Fence(0)), key.clone()) {
            Ok(r) => r,
            Err(RingError::Full { wait_for }) => {
                self.counters.ring_stalls += 1;
                return Err(DescError::RingFull { wait_for });
            }
            Err(RingError::Held) => {
                self.counters.ring_stalls += 1;
                self.counters.ring_held += 1;
                return Err(DescError::RingHeld);
            }
            Err(RingError::TooLarge) => return Err(DescError::TableTooLarge(n)),
        };
        if fence.is_none() {
            self.ring.hold(run);
        }
        let given = self.slots_given;
        self.slots_given += u64::from(n);
        for (k, (entry, view)) in key.iter().zip(views).enumerate() {
            let dst = slot + k as u32;
            let (Some(entry), Some(view)) = (entry, view) else {
                host.null(dst);
                self.placed(dst, None);
                continue;
            };
            let got = self.cache.get(entry, view, host);
            if let Err(CacheError::Make(e)) = got {
                let from = crate::census::From::Table { first, entry: k as u32 };
                crate::census::note(e.0, from, entry.usage, entry.words, view);
            }
            if let Ok(staged) = got {
                host.copy(dst, staged);
                self.placed(dst, Some(view));
            } else {
                null_for(host, dst, view, entry.usage);
                self.placed(dst, None);
                self.counters.no_view += 1;
            }
        }
        self.counters.tables_made += 1;
        self.tables.insert(
            key,
            TableEntry {
                run,
                at: slot,
                made: self.frame,
                given,
            },
        );
        Ok((run, slot))
    }

    /// A held run of the ring for `key` made from `views`, or one made recently with the
    /// same key, held again (module documentation). Whether it was reused.
    fn held_in_ring(
        &mut self,
        key: TableKey,
        views: &[Option<View>],
        host: &mut dyn Host,
    ) -> Result<(RunId, HostSlot, bool), DescError> {
        if let Some(entry) = self.tables.get(&key) {
            let recent = self.slots_given - entry.given < u64::from(self.ring.capacity() / 2);
            if recent && self.ring.hold(entry.run) {
                self.counters.tables_reused += 1;
                return Ok((entry.run, entry.at, true));
            }
            self.tables.remove(&key);
        }
        self.make_in_ring(key, views, None, None, host)
            .map(|(run, slot)| (run, slot, false))
    }

    /// The usage of an entry holding `view`: read-write if the program writes through it
    /// (`written`), raw for a buffer (as the direct region's slots: translated shaders
    /// read and write the buffers they take from a table as raw bytes).
    fn entry_usage(view: &View, written: bool) -> Usage {
        match (written, view) {
            (true, View::Buffer(_)) => Usage::UavRaw,
            (true, _) => Usage::Uav,
            (false, View::Buffer(_)) => Usage::SrvRaw,
            (false, _) => Usage::Srv,
        }
    }

    /// A table for a list recorded before its submission: its entries made from `words`
    /// (the title's descriptors as the caller read them; `written` lists, by index, the
    /// entries the program writes through), in a run of the ring held until
    /// [`submitted`](Self::submitted) is told the run. Returns the run, its first slot,
    /// and whether it was reused.
    ///
    /// # Errors
    /// A full ring ([`DescError::RingFull`], or [`DescError::RingHeld`]: the caller cannot
    /// wait for a fence its own list will carry), or a table empty or longer than the
    /// ring ([`DescError::TableTooLarge`]).
    pub fn table_held(
        &mut self,
        words: &[[u32; 8]],
        written: &[u32],
        host: &mut dyn Host,
    ) -> Result<(RunId, HostSlot, bool), DescError> {
        if words.is_empty() {
            return Err(DescError::TableTooLarge(0));
        }
        let mut views = Vec::with_capacity(words.len());
        let mut key: TableKey = Vec::with_capacity(words.len());
        for (k, w) in words.iter().enumerate() {
            let view = decode_view(*w).ok().filter(|v| *v != View::Null);
            key.push(view.and_then(|v| {
                let usage = Self::entry_usage(&v, written.contains(&(k as u32)));
                ViewKey::of(&v, host.generation(&v), usage)
            }));
            views.push(view);
        }
        let r = self.held_in_ring(key, &views, host)?;
        if r.2 {
            self.counters.held_reused += 1;
        } else {
            self.counters.held_made += 1;
        }
        Ok(r)
    }

    /// A one-view table of `view` used as `usage`, for a list recorded before its
    /// submission, held as [`table_held`](Self::table_held)'s are.
    ///
    /// # Errors
    /// As [`table_held`](Self::table_held); a null view is [`DescError::TableTooLarge`]`(0)`.
    pub fn one_view(
        &mut self,
        view: View,
        usage: Usage,
        host: &mut dyn Host,
    ) -> Result<(RunId, HostSlot, bool), DescError> {
        let key = ViewKey::of(&view, host.generation(&view), usage)
            .ok_or(DescError::TableTooLarge(0))?;
        let r = self.held_in_ring(vec![Some(key)], &[Some(view)], host)?;
        if r.2 {
            self.counters.one_view_reused += 1;
        } else {
            self.counters.one_view_made += 1;
        }
        Ok(r)
    }

    /// The lists holding `runs` ([`table_held`](Self::table_held),
    /// [`one_view`](Self::one_view)) were submitted with `fence`: each run lives until
    /// that fence has passed ([`retire`](Self::retire)). Each hold is given once.
    pub fn submitted(&mut self, runs: &[RunId], fence: Fence) {
        for &r in runs {
            self.ring.release(r, fence);
        }
    }

    /// [`table`](Self::table), waiting while the ring is full: `wait(fence)` must return
    /// once the card has passed `fence` (submitting what carries it first, if it was not
    /// submitted yet) and give the fence passed. Errors other than a full ring are
    /// returned as they are; a full ring is returned only if `wait` gives back an earlier
    /// fence than asked.
    pub fn table_or_wait(
        &mut self,
        heap: HeapId,
        at: u64,
        usages: &[Usage],
        fence: Fence,
        host: &mut dyn Host,
        wait: &mut dyn FnMut(Fence) -> Fence,
    ) -> Result<Bound, DescError> {
        loop {
            match self.table(heap, at, usages, fence, host) {
                Err(DescError::RingFull { wait_for }) => {
                    let done = wait(wait_for);
                    if done < wait_for {
                        return Err(DescError::RingFull { wait_for });
                    }
                    self.retire(done);
                }
                other => return other,
            }
        }
    }
}

#[cfg(test)]
mod tests;
