//! The title's samplers on the host's shader-visible sampler heap.
//!
//! Every host's sampler heap holds 2,048 samplers ([`HOST_SAMPLERS`]); the console's
//! sampler heaps can hold far more. The heap is laid out as the view heap is
//! ([`crate::heap`]):
//!
//! | Region | Holds |
//! |---|---|
//! | **Direct** `[0, S)` | Slot `i` of the title's bound sampler heap at its own index `i`, for shaders that index the heap by a computed value |
//! | **Guard** `S` | The default sampler: translated shaders clamp an index they compute into the whole sampler heap to `S` (`vcs_shader::emit::set_direct_bounds`) |
//! | **Cache** `(S, 2048)` | Sampler tables, by content |
//!
//! **By content.** A table of samplers is keyed by its samplers' canonical words
//! ([`Sampler::encode`] of the decoded words, so unused bits do not split one table in
//! two). A table with the same samplers is found where it was made, whatever title slots
//! it came from and however old it is: titles use few distinct samplers, so most tables
//! are found. The map compares whole keys, never a hash alone.
//!
//! **Running out.** A table needs a contiguous run. Runs are taken free first; then runs
//! whose tables the card is done with (their last submission's fence has passed and was
//! [`retire`](SamplerHeap::retire)d) are taken back. When the only room is held by
//! tables a submission still in flight uses, [`SamplerHeap::table`] says so
//! ([`SamplerError::RanOut`], with the fence to wait for) and counts it; it never gives
//! a slot a live table holds. [`SamplerHeap::table_or_wait`] waits and retries.
//!
//! **Held tables.** A list recorded before its submission is known takes its tables with
//! [`SamplerHeap::table_held`] (entries as read from title memory at recording): each is
//! held, never taken back, until [`SamplerHeap::submitted`] gives it its submission's
//! fence; from then on it is taken back as any other once that fence has passed.
//!
//! Every slot holds the default sampler from the start, so an index a shader computes
//! never reads a slot no sampler was made in. Words that are no sampler, or entries past
//! the title heap's end, take the default sampler and are counted; so does a sampler the
//! host refused to make.

use std::collections::HashMap;
use std::ops::Range;

use crate::decode::{Filter, MipFilter, Sampler};
use crate::heap::{Bound, HeapId, LayoutError};
use crate::host::{Host, HostSlot};
use crate::interp::Interpreted;
use crate::ring::Fence;

/// Samplers in every host's shader-visible sampler heap.
pub const HOST_SAMPLERS: u32 = 2048;

/// Bytes of a slot of the console's sampler heap.
pub const SAMPLER_SLOT_BYTES: u64 = 16;

/// Slots read from title memory at once.
const READ_CHUNK: u32 = 2048;

/// The sampler the guard holds, and entries that are no sampler: point filtering,
/// clamped to the last texel, the base level.
pub const DEFAULT_SAMPLER: Sampler = Sampler {
    address: [2, 2, 2],
    max_aniso_log2: 0,
    compare: 0,
    unnormalized: false,
    reduction: 0,
    lod: [0, 0xFFF],
    lod_bias: 0,
    mag: Filter::Point,
    min: Filter::Point,
    z: MipFilter::None,
    mip: MipFilter::None,
    border: 0,
    border_index: 0,
    rest: [0; 4],
};

/// Where the regions of the host's sampler heap lie.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SamplerLayout {
    direct: u32,
}

impl SamplerLayout {
    /// The direct region taken until a census measures the title's highest sampler slot
    /// indexed by a computed value and its samplers per frame in tables: half the heap.
    pub const DIRECT_DEFAULT: u32 = 1024;

    /// A sampler heap with a direct region of `direct` slots.
    pub fn new(direct: u32) -> Result<Self, LayoutError> {
        if direct > HOST_SAMPLERS - 2 {
            return Err(LayoutError::NoRing);
        }
        Ok(Self { direct })
    }

    /// Slots of the direct region, `[0, direct)`.
    #[must_use]
    pub const fn direct(&self) -> u32 {
        self.direct
    }

    /// The guard, right after the direct region: the default sampler.
    #[must_use]
    pub const fn guard(&self) -> HostSlot {
        self.direct
    }

    /// The cache's slots.
    #[must_use]
    pub const fn cache(&self) -> Range<u32> {
        self.direct + 1..HOST_SAMPLERS
    }
}

impl Default for SamplerLayout {
    fn default() -> Self {
        Self {
            direct: Self::DIRECT_DEFAULT,
        }
    }
}

/// One of the title's shader-visible sampler heaps.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TitleSamplerHeap {
    /// Its first byte.
    pub base: u64,
    /// Its slots, 16 bytes each.
    pub slots: u32,
}

impl TitleSamplerHeap {
    /// Its bytes.
    #[must_use]
    pub fn span(&self) -> Range<u64> {
        self.base..self.base + u64::from(self.slots) * SAMPLER_SLOT_BYTES
    }
}

/// Why a sampler table was not bound.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SamplerError {
    /// No such heap.
    NoHeap(HeapId),
    /// The table's address is not a slot of the heap.
    NotInHeap(u64),
    /// The table's address is not at a slot's start.
    Misaligned(u64),
    /// Every run long enough is held by tables in flight: once `wait_for` has passed
    /// (and [`SamplerHeap::retire`] was told), one is free; unless only tables held by
    /// lists not yet submitted stand in the way (`wait_for` has passed already).
    RanOut {
        /// The fence to wait for.
        wait_for: Fence,
    },
    /// The table is longer than the whole cache.
    TableTooLarge(u32),
}

/// Counts since the start (`beyond_direct` is a gauge).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SamplerCounters {
    /// Slots read from title memory.
    pub slots_read: u64,
    /// Slots whose words changed.
    pub slots_changed: u64,
    /// Words that are no sampler (the default sampler is used).
    pub invalid: u64,
    /// Slots that could not be read (the default sampler is used).
    pub unreadable: u64,
    /// Direct slots made.
    pub direct_made: u64,
    /// Slots of the direct heap at or past the direct region that hold words now.
    pub beyond_direct: u64,
    /// Tables bound in place.
    pub tables_in_place: u64,
    /// Tables found made.
    pub tables_found: u64,
    /// Tables made.
    pub tables_made: u64,
    /// Tables taken back to make room.
    pub tables_evicted: u64,
    /// Table entries past their heap's end (the default sampler).
    pub entries_past_end: u64,
    /// Times every run was in flight.
    pub ran_out: u64,
    /// Samplers the host refused to make (the default sampler is used).
    pub refused: u64,
}

struct Registered {
    heap: TitleSamplerHeap,
    shadow: Vec<[u32; 4]>,
    full_pass: bool,
}

struct Entry {
    at: u32,
    len: u32,
    last_use: Fence,
    /// Holds of lists not submitted yet ([`SamplerHeap::table_held`]).
    held: u32,
}

/// A table held by a list not submitted yet ([`SamplerHeap::table_held`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct HeldTable(pub u32);

type TableKey = Vec<[u32; 4]>;

const FREE: u32 = u32::MAX;

/// The title's sampler heaps on the host's sampler heap.
pub struct SamplerHeap {
    layout: SamplerLayout,
    heaps: Vec<Option<Registered>>,
    direct: Option<HeapId>,
    refresh_direct: bool,
    /// Per cache slot: the number of the table holding it, or [`FREE`].
    owner: Vec<u32>,
    /// Tables by content, and their numbers.
    tables: HashMap<TableKey, u32>,
    entries: HashMap<u32, (TableKey, Entry)>,
    next_table: u32,
    done: Fence,
    counters: SamplerCounters,
}

/// The canonical words of a slot's words: the default sampler's for words that are no
/// sampler.
fn canonical(words: [u32; 4]) -> [u32; 4] {
    Sampler::decode(words).unwrap_or(DEFAULT_SAMPLER).encode()
}

fn make(host: &mut dyn Host, slot: HostSlot, words: [u32; 4], counters: &mut SamplerCounters) {
    let sampler = Sampler::decode(words).unwrap_or(DEFAULT_SAMPLER);
    if host.make_sampler(slot, &sampler).is_err() {
        counters.refused += 1;
        let _ = host.make_sampler(slot, &DEFAULT_SAMPLER);
    }
}

impl SamplerHeap {
    /// A sampler heap laid out as `layout` over `host`. Writes the guard.
    ///
    /// # Panics
    /// If the host's sampler heap is not [`HOST_SAMPLERS`] samplers.
    pub fn new(layout: SamplerLayout, host: &mut dyn Host) -> Self {
        assert_eq!(
            host.samplers(),
            HOST_SAMPLERS,
            "the host sampler heap holds {} samplers",
            host.samplers()
        );
        let mut counters = SamplerCounters::default();
        for slot in 0..HOST_SAMPLERS {
            make(host, slot, DEFAULT_SAMPLER.encode(), &mut counters);
        }
        Self {
            layout,
            heaps: Vec::new(),
            direct: None,
            refresh_direct: false,
            owner: vec![FREE; layout.cache().len()],
            tables: HashMap::new(),
            entries: HashMap::new(),
            next_table: 0,
            done: Fence(0),
            counters,
        }
    }

    /// The layout.
    #[must_use]
    pub fn layout(&self) -> SamplerLayout {
        self.layout
    }

    /// Counts since the start.
    #[must_use]
    pub fn counters(&self) -> SamplerCounters {
        self.counters
    }

    /// Cache slots held by tables now.
    #[must_use]
    pub fn cache_used(&self) -> u32 {
        self.owner.iter().filter(|o| **o != FREE).count() as u32
    }

    /// The title made a shader-visible sampler heap. Its slots are read at the next check.
    pub fn register(&mut self, heap: TitleSamplerHeap) -> HeapId {
        let id = HeapId(self.heaps.len() as u32);
        self.heaps.push(Some(Registered {
            heap,
            shadow: vec![[0; 4]; heap.slots as usize],
            full_pass: true,
        }));
        id
    }

    /// The title released a sampler heap.
    pub fn unregister(&mut self, id: HeapId) {
        if let Some(h) = self.heaps.get_mut(id.0 as usize) {
            *h = None;
        }
        if self.direct == Some(id) {
            self.direct = None;
            self.refresh_direct = true;
        }
    }

    /// The title bound `id` as its sampler heap: its slots take the direct region from
    /// the next check on.
    pub fn set_direct(&mut self, id: Option<HeapId>) {
        if self.direct != id {
            self.direct = id;
            self.refresh_direct = true;
        }
    }

    /// The card has passed `done`: tables last used by submissions up to it may be taken
    /// back for room.
    pub fn retire(&mut self, done: Fence) {
        self.done = self.done.max(done);
    }

    /// A submission is about to go to the card: reads the sampler slots written since the
    /// last check, and makes the direct ones.
    pub fn check_at_submission(&mut self, mem: &mut dyn Interpreted, host: &mut dyn Host) {
        let mut buf = Vec::new();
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
            for r in ranges {
                let start = r.start.max(span.start);
                let end = r.end.min(span.end);
                if start >= end {
                    continue;
                }
                let first = ((start - span.start) / SAMPLER_SLOT_BYTES) as u32;
                let last = (end - span.start).div_ceil(SAMPLER_SLOT_BYTES) as u32;
                let mut at = first;
                while at < last {
                    let n = READ_CHUNK.min(last - at);
                    self.check_slots(h, at, n, direct, &mut buf, mem, host);
                    at += n;
                }
            }
        }
        if self.refresh_direct {
            self.refresh_direct = false;
            self.make_all_direct(host);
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
        host: &mut dyn Host,
    ) {
        let Some(reg) = self.heaps[h].as_ref() else {
            return;
        };
        let base = reg.heap.base + u64::from(first) * SAMPLER_SLOT_BYTES;
        let size = SAMPLER_SLOT_BYTES as usize;
        buf.clear();
        buf.resize(n as usize * size, 0);
        let whole = mem.read(base, buf);
        for k in 0..n {
            let i = first + k;
            let bytes = &mut buf[k as usize * size..(k as usize + 1) * size];
            if !whole && !mem.read(base + u64::from(k) * SAMPLER_SLOT_BYTES, bytes) {
                bytes.fill(0);
                self.counters.unreadable += 1;
            }
            let mut words = [0u32; 4];
            for (j, w) in words.iter_mut().enumerate() {
                *w = u32::from_le_bytes([
                    bytes[4 * j],
                    bytes[4 * j + 1],
                    bytes[4 * j + 2],
                    bytes[4 * j + 3],
                ]);
            }
            self.counters.slots_read += 1;
            let Some(reg) = self.heaps[h].as_mut() else {
                return;
            };
            let old = std::mem::replace(&mut reg.shadow[i as usize], words);
            if old == words {
                continue;
            }
            self.counters.slots_changed += 1;
            if Sampler::decode(words).is_err() {
                self.counters.invalid += 1;
            }
            if !direct {
                continue;
            }
            if i < self.layout.direct() {
                if !self.refresh_direct {
                    make(host, i, words, &mut self.counters);
                    self.counters.direct_made += 1;
                }
            } else {
                match (old != [0; 4], words != [0; 4]) {
                    (false, true) => self.counters.beyond_direct += 1,
                    (true, false) => self.counters.beyond_direct -= 1,
                    _ => {}
                }
            }
        }
    }

    fn make_all_direct(&mut self, host: &mut dyn Host) {
        let words: Vec<[u32; 4]> = match self
            .direct
            .and_then(|id| self.heaps.get(id.0 as usize)?.as_ref())
        {
            Some(reg) => reg.shadow.clone(),
            None => Vec::new(),
        };
        for i in 0..self.layout.direct() {
            let w = words
                .get(i as usize)
                .copied()
                .unwrap_or(DEFAULT_SAMPLER.encode());
            make(host, i, w, &mut self.counters);
            self.counters.direct_made += 1;
        }
        self.counters.beyond_direct = words
            .iter()
            .skip(self.layout.direct() as usize)
            .filter(|w| **w != [0; 4])
            .count() as u64;
    }

    /// The host slots of the table of `n` samplers at `at` in heap `heap`, for the
    /// submission of `fence`. Entries are taken from the last check.
    pub fn table(
        &mut self,
        heap: HeapId,
        at: u64,
        n: u32,
        fence: Fence,
        host: &mut dyn Host,
    ) -> Result<Bound, SamplerError> {
        let reg = self
            .heaps
            .get(heap.0 as usize)
            .and_then(Option::as_ref)
            .ok_or(SamplerError::NoHeap(heap))?;
        let span = reg.heap.span();
        if !span.contains(&at) {
            return Err(SamplerError::NotInHeap(at));
        }
        if !(at - span.start).is_multiple_of(SAMPLER_SLOT_BYTES) {
            return Err(SamplerError::Misaligned(at));
        }
        let first = ((at - span.start) / SAMPLER_SLOT_BYTES) as u32;
        if n == 0 {
            return Ok(Bound::Direct(self.layout.guard()));
        }
        if self.direct == Some(heap)
            && u64::from(first) + u64::from(n)
                <= u64::from(self.layout.direct().min(reg.heap.slots))
        {
            self.counters.tables_in_place += 1;
            return Ok(Bound::Direct(first));
        }
        let mut key: TableKey = Vec::with_capacity(n as usize);
        for k in 0..n {
            let words = if let Some(w) = reg.shadow.get((first + k) as usize) {
                canonical(*w)
            } else {
                self.counters.entries_past_end += 1;
                DEFAULT_SAMPLER.encode()
            };
            key.push(words);
        }
        let (_, slot) = self.cached(key, Some(fence), host)?;
        Ok(Bound::Ring(slot))
    }

    /// The host slot of the first of a table of `words` (its entries' words, as read from
    /// title memory) in the cache, for a list whose submission is not known yet: the table
    /// is held until [`submitted`](Self::submitted) is told of it.
    ///
    /// # Errors
    /// [`SamplerError::RanOut`] when every run long enough is held or in flight
    /// ([`SamplerError::TableTooLarge`] for none or more than the cache).
    pub fn table_held(
        &mut self,
        words: &[[u32; 4]],
        host: &mut dyn Host,
    ) -> Result<(HeldTable, HostSlot), SamplerError> {
        if words.is_empty() {
            return Err(SamplerError::TableTooLarge(0));
        }
        let key: TableKey = words.iter().map(|w| canonical(*w)).collect();
        self.cached(key, None, host)
    }

    /// The submission of `fence` carries the held tables `held` ([`table_held`](
    /// Self::table_held)): each is taken back once `fence` has passed (and no other hold
    /// remains).
    pub fn submitted(&mut self, held: &[HeldTable], fence: Fence) {
        for h in held {
            if let Some((_, e)) = self.entries.get_mut(&h.0) {
                e.held = e.held.saturating_sub(1);
                e.last_use = e.last_use.max(fence);
            }
        }
    }

    /// The table of `key` in the cache, found or made: used by the submission of `fence`,
    /// or held (`None`). Its number and its first host slot.
    fn cached(
        &mut self,
        key: TableKey,
        fence: Option<Fence>,
        host: &mut dyn Host,
    ) -> Result<(HeldTable, HostSlot), SamplerError> {
        let base = self.layout.cache().start;
        if let Some(&id) = self.tables.get(&key) {
            let (_, entry) = self.entries.get_mut(&id).expect("a table's entry");
            match fence {
                Some(f) => entry.last_use = entry.last_use.max(f),
                None => entry.held += 1,
            }
            self.counters.tables_found += 1;
            return Ok((HeldTable(id), base + entry.at));
        }
        let n = key.len() as u32;
        let at = self.room(n)?;
        let id = self.next_table;
        self.next_table = self.next_table.wrapping_add(1);
        for (k, words) in key.iter().enumerate() {
            self.owner[at as usize + k] = id;
            make(host, base + at + k as u32, *words, &mut self.counters);
        }
        self.tables.insert(key.clone(), id);
        self.entries.insert(
            id,
            (
                key,
                Entry {
                    at,
                    len: n,
                    last_use: fence.unwrap_or(Fence(0)),
                    held: u32::from(fence.is_none()),
                },
            ),
        );
        self.counters.tables_made += 1;
        Ok((HeldTable(id), base + at))
    }

    /// A run of `n` cache slots (offsets in the cache): free slots first, else slots of
    /// tables the card is done with, which are taken back.
    fn room(&mut self, n: u32) -> Result<u32, SamplerError> {
        let size = self.owner.len() as u32;
        if n > size {
            return Err(SamplerError::TableTooLarge(n));
        }
        if let Some(at) = self.first_fit(n, |o| o == FREE) {
            return Ok(at);
        }
        let done = self.done;
        let entries = &self.entries;
        let takeable = |o: u32| {
            o == FREE
                || entries
                    .get(&o)
                    .is_some_and(|(_, e)| e.held == 0 && e.last_use <= done)
        };
        let Some(at) = self.first_fit(n, takeable) else {
            self.counters.ran_out += 1;
            let wait_for = self
                .entries
                .values()
                .filter(|(_, e)| e.held == 0)
                .map(|(_, e)| e.last_use)
                .filter(|f| *f > done)
                .min()
                .unwrap_or(done);
            return Err(SamplerError::RanOut { wait_for });
        };
        let mut taken: Vec<u32> = self.owner[at as usize..(at + n) as usize]
            .iter()
            .copied()
            .filter(|o| *o != FREE)
            .collect();
        taken.dedup();
        for id in taken {
            if let Some((key, e)) = self.entries.remove(&id) {
                self.tables.remove(&key);
                self.owner[e.at as usize..(e.at + e.len) as usize].fill(FREE);
                self.counters.tables_evicted += 1;
            }
        }
        Ok(at)
    }

    fn first_fit(&self, n: u32, ok: impl Fn(u32) -> bool) -> Option<u32> {
        let mut run = 0;
        for (k, o) in self.owner.iter().enumerate() {
            if ok(*o) {
                run += 1;
                if run == n {
                    return Some(k as u32 + 1 - n);
                }
            } else {
                run = 0;
            }
        }
        None
    }

    /// [`table`](Self::table), waiting while every run is in flight: `wait(fence)` must
    /// return once the card has passed `fence` and give the fence passed. A run out is
    /// returned only if `wait` gives back an earlier fence than asked.
    pub fn table_or_wait(
        &mut self,
        heap: HeapId,
        at: u64,
        n: u32,
        fence: Fence,
        host: &mut dyn Host,
        wait: &mut dyn FnMut(Fence) -> Fence,
    ) -> Result<Bound, SamplerError> {
        loop {
            match self.table(heap, at, n, fence, host) {
                // Only held tables stand in the way: no fence frees them.
                Err(SamplerError::RanOut { wait_for }) if wait_for <= self.done => {
                    return Err(SamplerError::RanOut { wait_for });
                }
                Err(SamplerError::RanOut { wait_for }) => {
                    let done = wait(wait_for);
                    if done < wait_for {
                        return Err(SamplerError::RanOut { wait_for });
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
