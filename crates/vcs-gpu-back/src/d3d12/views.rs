//! The host copies made for image views the title made from memory, with no resource
//! behind them (`D3d12Host::view_texture`): which are live, when one is released, and when
//! its host texture may go.
//!
//! A title can manage a pool of memory itself and stream textures through it, writing
//! views of each texture where it lands: each description (address, size, mips, format,
//! layout) gets a host copy, filled from the title's bytes. Kept for ever, they grew
//! without bound while a world loaded. A copy is now released on a signal that it is dead:
//!
//! - **Another texture over it** ([`Why::Overlap`]): a new description whose bytes overlap
//!   a copy's, and which is not the same texture seen another way (same address,
//!   dimension, width and height: a view of fewer mips, or of another format of its size,
//!   keeps both). The title reuses the memory for another texture. The old copy is only
//!   marked then (superseded), and released at a later turn once no direct slot names its
//!   address ([`ViewCopies::settle`]): a slot still naming it may still be drawn, and
//!   releasing it made that slot read null, and its copy made again when the slot was
//!   written again (20,000 copies made again in a boot).
//! - **Unmapped** ([`Why::Unmapped`]): `mem` no longer maps all of its bytes (checked a
//!   few copies at a time, [`ViewCopies::sweep`]).
//! - **A title texture over it** ([`Why::TitleResource`]): the title created a texture
//!   over its bytes; its views name that texture's copy from then on.
//! - **Idle and over the cap** ([`Why::Lru`], `VCSTORE_VIEW_LRU`): see below.
//!
//! A copy released for another texture and asked for again soon after (within
//! [`TOMBSTONE_FOR`]) is not a dead texture but two the title uses together: both are kept
//! from then on, and never released for overlapping each other again (counted: revived).
//! So two views that are both in use cost one extra fill, never a release and a remake at
//! every check.
//!
//! **Releasing safely** (`D3d12Host::views_tick`, on the submitting thread between two
//! submissions): its address gets another generation ([`ViewCopies::generation`]), so no
//! view of it made before is found in the view cache or a table again; the direct slots
//! naming it are made null (`vcs_desc::DescHeap::views_gone`); and its host texture is kept
//! until every list opened before the release has been executed ([`Lists`]: a list
//! recorded but not submitted may hold a table naming it), then until every queue has
//! passed what it had executed then ([`Releases`]).
//!
//! **Idle** (`VCSTORE_VIEW_IDLE`): a copy no table made for a draw named (nor a view made
//! of it) in [`IDLE_AFTER`] is idle. Idle copies only feed the LRU: they are still checked
//! for changes and filled again (a copy a shader reads by indexing the heap is never named
//! by a table, so nearly every copy was idle, and was left stale). The LRU never releases
//! a copy a direct slot names. **LRU** (`VCSTORE_VIEW_LRU`, which needs the idle state): while the
//! live copies take more bytes than the cap (the card's local budget, less what the rest
//! of the process uses there and [`HEADROOM`]), idle copies are released, the longest idle
//! first. A copy released wrongly is made and filled again when a view names it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use vcs_graph::ResourceId;

use crate::host::HostFenceId;
use crate::mem_bridge::lock;

/// An image view's texture: address, dimension, width, height, layers, mips, format,
/// layout.
pub type Key = (u64, u32, u64, u32, u16, u16, u32, u32);

/// The first number of the host's own textures for image views made from memory (above
/// the title's resources' numbers).
pub const VIEW_TEXTURES: u32 = 0xC000_0000;
/// How many numbers they take (then numbers are given again from the first).
const NUMBERS: u32 = 0x4000_0000;

/// A copy released for another texture and asked for again within this is kept with it.
pub const TOMBSTONE_FOR: Duration = Duration::from_secs(60);
/// A copy named by no direct slot and no table for this long is idle (`VCSTORE_VIEW_IDLE`).
pub const IDLE_AFTER: Duration = Duration::from_secs(2);
/// Copies looked at per sweep (unmapped, idle), and a sweep at most this often (at a
/// submission): 36,000 copies are gone round in about a second.
pub const SWEEP: usize = 2048;
pub const SWEEP_EVERY: Duration = Duration::from_millis(50);
/// Card memory left free below the budget by the LRU cap.
pub const HEADROOM: u64 = 1 << 30;

/// `VCSTORE_VIEW_IDLE=1` (off by default; a performance path being measured): copies of
/// image views no slot or table named lately are not checked for changes nor filled again
/// (module documentation).
#[must_use]
pub fn idle_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_VIEW_IDLE").is_some_and(|v| v == "1"))
}

/// `VCSTORE_VIEW_LRU=1` (off by default; a performance path being measured; needs
/// `VCSTORE_VIEW_IDLE=1`): idle copies are released, the longest idle first, while the
/// copies take more than the card's budget allows (module documentation).
#[must_use]
pub fn lru_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_VIEW_LRU").is_some_and(|v| v == "1"))
}

/// Why a copy was released.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Why {
    Overlap = 0,
    Unmapped = 1,
    TitleResource = 2,
    Lru = 3,
}

/// What happened to the copies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ViewCounters {
    /// Live copies and their title bytes.
    pub live: u64,
    pub live_bytes: u64,
    /// Released, by [`Why`]: another texture over it, unmapped, a title texture over it,
    /// idle over the cap.
    pub released: [u64; 4],
    /// Copies released for another texture and asked for again soon: kept together since.
    pub revived: u64,
    /// Idle now, and copies woken (named again while idle).
    pub idle: u64,
    pub woken: u64,
    /// Superseded copies kept because a direct slot still names them (now).
    pub superseded_kept: u64,
    /// The cap on the copies' bytes (`VCSTORE_VIEW_LRU`; 0: none known).
    pub cap: u64,
}

struct Copy {
    key: Key,
    end: u64,
    bytes: u64,
    /// When a view, a slot or a table last named it.
    named: Instant,
    idle: bool,
    doomed: Option<Why>,
    /// Another texture's description overlaps it: released once no direct slot names it.
    superseded: bool,
}

/// The copies' bookkeeping (module documentation). No device: `D3d12Host` acts on what
/// it says.
pub struct ViewCopies {
    by_key: HashMap<Key, ResourceId>,
    copies: HashMap<ResourceId, Copy>,
    /// Copies by their first byte, to find those a range overlaps.
    by_start: BTreeMap<u64, Vec<ResourceId>>,
    /// The most bytes a copy ever took (how far below a range a copy overlapping it may
    /// start).
    longest: u64,
    next: u32,
    doomed: Vec<ResourceId>,
    /// Copies another texture's description overlaps, released at a turn once no direct
    /// slot names them ([`Self::settle`]).
    superseded: std::collections::VecDeque<ResourceId>,
    /// The generation of the views of each address where a copy was released.
    generations: HashMap<u64, u32>,
    released_generations: u32,
    /// Descriptions released for another texture, and when.
    tombstones: HashMap<Key, Instant>,
    /// Descriptions kept together with the copies they overlap.
    together: HashSet<Key>,
    /// Where the next sweep starts, and when the last one ran.
    cursor: u64,
    swept: Option<Instant>,
    counters: ViewCounters,
    /// Whether copies go idle, and whether idle ones go over the cap.
    pub idle_after: Option<Duration>,
    pub lru: bool,
}

impl Default for ViewCopies {
    fn default() -> Self {
        Self::new(idle_on().then_some(IDLE_AFTER), lru_on())
    }
}

/// What [`ViewCopies::ask`] found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Asked {
    /// A new copy, to make.
    New(ResourceId),
    /// The copy made before; `woke`: it was idle.
    Made { id: ResourceId, woke: bool },
}

impl Asked {
    #[must_use]
    pub const fn id(self) -> ResourceId {
        match self {
            Self::New(id) | Self::Made { id, .. } => id,
        }
    }
}

/// Asks `mem` of spans (first byte, end) whether it no longer maps all of each.
pub type Unmapped<'a> = dyn FnMut(&[(u64, u64)]) -> Vec<bool> + 'a;

/// A released copy: its number, why, and its address.
pub type Gone = (ResourceId, Why, u64);

const fn same_texture(a: &Key, b: &Key) -> bool {
    a.0 == b.0 && a.1 == b.1 && a.2 == b.2 && a.3 == b.3
}

impl ViewCopies {
    #[must_use]
    pub fn new(idle_after: Option<Duration>, lru: bool) -> Self {
        Self {
            by_key: HashMap::new(),
            copies: HashMap::new(),
            by_start: BTreeMap::new(),
            longest: 0,
            next: 0,
            doomed: Vec::new(),
            superseded: std::collections::VecDeque::new(),
            generations: HashMap::new(),
            released_generations: 0,
            tombstones: HashMap::new(),
            together: HashSet::new(),
            cursor: 0,
            swept: None,
            counters: ViewCounters::default(),
            idle_after,
            lru,
        }
    }

    /// The copy of description `key`, whose title bytes are `bytes` (0: unknown), made now
    /// if there is none: a new one marks the live copies it overlaps for release, unless
    /// they are the same texture seen another way, or kept together with it (module
    /// documentation).
    pub fn ask(&mut self, key: Key, bytes: u64, now: Instant) -> Asked {
        if let Some(&id) = self.by_key.get(&key)
            && let Some(c) = self.copies.get_mut(&id)
        {
            c.named = now;
            let woke = std::mem::replace(&mut c.idle, false);
            if woke {
                self.counters.idle -= 1;
                self.counters.woken += 1;
            }
            return Asked::Made { id, woke };
        }
        let id = ResourceId(VIEW_TEXTURES + self.next % NUMBERS);
        self.next = self.next.wrapping_add(1);
        let (start, end) = (key.0, key.0.saturating_add(bytes.max(1)));
        let revived = self.tombstones.remove(&key).is_some_and(|t| now.saturating_duration_since(t) < TOMBSTONE_FOR);
        for o in self.overlapping(start, end) {
            let Some(old) = self.copies.get(&o) else { continue };
            if old.doomed.is_some() || same_texture(&old.key, &key) || self.together.contains(&key) && self.together.contains(&old.key) {
                continue;
            }
            if revived {
                let k = old.key;
                self.together.insert(k);
                self.together.insert(key);
                self.counters.revived += 1;
                continue;
            }
            if let Some(c) = self.copies.get_mut(&o)
                && !c.superseded
            {
                c.superseded = true;
                self.superseded.push_back(o);
            }
        }
        self.by_key.insert(key, id);
        self.copies.insert(id, Copy { key, end, bytes, named: now, idle: false, doomed: None, superseded: false });
        self.by_start.entry(start).or_default().push(id);
        self.longest = self.longest.max(end - start);
        self.counters.live += 1;
        self.counters.live_bytes += bytes;
        Asked::New(id)
    }

    /// The live copies whose bytes overlap `start..end`.
    fn overlapping(&self, start: u64, end: u64) -> Vec<ResourceId> {
        self.by_start
            .range(start.saturating_sub(self.longest)..end)
            .flat_map(|(_, ids)| ids.iter().copied())
            .filter(|id| self.copies.get(id).is_some_and(|c| c.end > start))
            .collect()
    }

    fn doom(&mut self, id: ResourceId, why: Why) {
        if let Some(c) = self.copies.get_mut(&id)
            && c.doomed.is_none()
        {
            c.doomed = Some(why);
            self.doomed.push(id);
        }
    }

    /// Looks at the next [`SWEEP`] superseded copies (in turn, from where the last call
    /// stopped): those no direct slot names now (`referenced`) are released, the others
    /// wait for a later turn. Called at the sweep's pace: looking at every superseded copy
    /// at every submission (10,000 kept while a world loaded) took a tenth of the
    /// submitting thread.
    pub fn settle(&mut self, referenced: &dyn Fn(u64) -> bool) {
        let n = self.superseded.len().min(SWEEP);
        for _ in 0..n {
            let Some(id) = self.superseded.pop_front() else { break };
            let Some(c) = self.copies.get(&id) else { continue };
            if c.doomed.is_some() {
                continue;
            }
            if referenced(c.key.0) {
                self.superseded.push_back(id);
            } else {
                self.doom(id, Why::Overlap);
            }
        }
        self.counters.superseded_kept = self.superseded.len() as u64;
    }

    /// Slots or tables named the views at `addresses`: their copies are in use. The copies
    /// that were idle (to check at the next submission).
    pub fn named(&mut self, addresses: &[u64], now: Instant) -> Vec<ResourceId> {
        let mut woke = Vec::new();
        for a in addresses {
            let Some(ids) = self.by_start.get(a) else { continue };
            for id in ids {
                if let Some(c) = self.copies.get_mut(id) {
                    c.named = now;
                    if std::mem::replace(&mut c.idle, false) {
                        woke.push(*id);
                    }
                }
            }
        }
        self.counters.idle -= woke.len() as u64;
        self.counters.woken += woke.len() as u64;
        woke
    }

    /// The live copies whose views start at `addresses`.
    #[must_use]
    pub fn ids_at(&self, addresses: &[u64]) -> Vec<ResourceId> {
        addresses.iter().filter_map(|a| self.by_start.get(a)).flatten().copied().collect()
    }

    /// The title created or released textures over `spans`: copies overlapping one where
    /// `texture_at` now finds a title texture at their address are released.
    pub fn title_textures(&mut self, spans: &[(u64, u64)], texture_at: &dyn Fn(u64) -> bool) {
        for &(start, end) in spans {
            for id in self.overlapping(start, end) {
                if self.copies.get(&id).is_some_and(|c| texture_at(c.key.0)) {
                    self.doom(id, Why::TitleResource);
                }
            }
        }
    }

    /// Looks at the next [`SWEEP`] copies (from where the last sweep stopped, by address):
    /// those `unmapped` says `mem` no longer maps all of are released; with idle copies on, a
    /// copy is idle when no table or view named it for [`Self::idle_after`]. The copies that
    /// went idle and those that woke.
    pub fn sweep(&mut self, now: Instant, unmapped: &mut Unmapped<'_>) -> (Vec<ResourceId>, Vec<ResourceId>) {
        let (picked, next) = self.sweep_pick();
        self.cursor = next.unwrap_or(0);
        let spans = self.spans_of(&picked);
        let gone = if spans.is_empty() { Vec::new() } else { unmapped(&spans) };
        let (mut slept, mut woke) = (Vec::new(), Vec::new());
        for (k, &(id, _)) in picked.iter().enumerate() {
            if gone.get(k).copied().unwrap_or(false) {
                self.doom(id, Why::Unmapped);
                continue;
            }
            let Some(after) = self.idle_after else { continue };
            let Some(c) = self.copies.get_mut(&id) else { continue };
            if c.doomed.is_some() {
                continue;
            }
            let idle = now.saturating_duration_since(c.named) >= after;
            if idle != c.idle {
                c.idle = idle;
                if idle {
                    slept.push(id);
                } else {
                    c.named = now;
                    woke.push(id);
                }
            }
        }
        self.counters.idle = self.counters.idle + slept.len() as u64 - woke.len() as u64;
        self.counters.woken += woke.len() as u64;
        (slept, woke)
    }

    /// The copies the next sweep looks at (from the cursor, at most [`SWEEP`] starts'
    /// worth), with their first byte, and where the sweep after it starts.
    fn sweep_pick(&self) -> (Vec<(ResourceId, u64)>, Option<u64>) {
        let mut picked: Vec<(ResourceId, u64)> = Vec::with_capacity(SWEEP);
        let from = self.cursor;
        let mut next = None;
        // From the cursor to the last, then from the first back to the cursor.
        for range in [(from, u64::MAX), (0, from)] {
            if next.is_some() {
                break;
            }
            for (&start, ids) in self.by_start.range(range.0..range.1) {
                if picked.len() >= SWEEP {
                    next = Some(start);
                    break;
                }
                picked.extend(ids.iter().map(|&id| (id, start)));
            }
        }
        (picked, next)
    }

    fn spans_of(&self, picked: &[(ResourceId, u64)]) -> Vec<(u64, u64)> {
        picked.iter().map(|&(id, start)| (start, self.copies.get(&id).map_or(start + 1, |c| c.end))).collect()
    }

    /// The spans the sweep would ask `unmapped` of if one ran at `now` with nothing
    /// changed before it (`None`: no sweep is due then), so a caller can ask `mem` of
    /// them beforehand with its other questions. Changes nothing.
    #[must_use]
    pub fn sweep_spans(&self, now: Instant) -> Option<Vec<(u64, u64)>> {
        if self.swept.is_some_and(|t| now.saturating_duration_since(t) < SWEEP_EVERY) {
            return None;
        }
        Some(self.spans_of(&self.sweep_pick().0))
    }

    /// Whether a sweep is due at `now` ([`SWEEP_EVERY`]); if so, it is counted as run.
    pub fn sweep_due(&mut self, now: Instant) -> bool {
        if self.swept.is_some_and(|t| now.saturating_duration_since(t) < SWEEP_EVERY) {
            return false;
        }
        self.swept = Some(now);
        true
    }

    /// Sets the cap from the card's local budget and use (bytes): the budget less the
    /// rest of the card's use and [`HEADROOM`].
    pub fn set_budget(&mut self, budget: u64, usage: u64) {
        let others = usage.saturating_sub(self.counters.live_bytes);
        self.counters.cap = budget.saturating_sub(others.saturating_add(HEADROOM));
    }

    /// With the LRU on and a cap known, releases idle copies, the longest idle first,
    /// until the live ones fit under the cap; never one a direct slot names now
    /// (`referenced`: it may have been named since it went idle).
    pub fn over_cap(&mut self, referenced: &dyn Fn(u64) -> bool) {
        if !self.lru || self.idle_after.is_none() || self.counters.cap == 0 {
            return;
        }
        let doomed: u64 = self.doomed.iter().filter_map(|id| self.copies.get(id)).map(|c| c.bytes).sum();
        let mut live = self.counters.live_bytes.saturating_sub(doomed);
        if live <= self.counters.cap {
            return;
        }
        let mut idle: Vec<(Instant, ResourceId, u64)> =
            self.copies.iter().filter(|(_, c)| c.idle && c.doomed.is_none()).map(|(id, c)| (c.named, *id, c.bytes)).collect();
        idle.sort_unstable_by_key(|e| (e.0, e.1.0));
        for (_, id, bytes) in idle {
            if live <= self.counters.cap {
                break;
            }
            if self.copies.get(&id).is_some_and(|c| referenced(c.key.0)) {
                continue;
            }
            self.doom(id, Why::Lru);
            live = live.saturating_sub(bytes);
        }
    }

    /// The copies marked for release, taken out: each address gets another generation; a
    /// copy released for another texture leaves a tombstone ([`TOMBSTONE_FOR`]).
    pub fn take_doomed(&mut self, now: Instant) -> Vec<Gone> {
        let mut out = Vec::with_capacity(self.doomed.len());
        for id in std::mem::take(&mut self.doomed) {
            let Some(c) = self.copies.remove(&id) else { continue };
            let why = c.doomed.unwrap_or(Why::Overlap);
            self.by_key.remove(&c.key);
            let start = c.key.0;
            if let Some(v) = self.by_start.get_mut(&start) {
                v.retain(|i| *i != id);
                if v.is_empty() {
                    self.by_start.remove(&start);
                }
            }
            self.released_generations = self.released_generations.wrapping_add(1);
            // Spread over the word (an odd multiplier), never 0 (no release yet).
            let g = self.released_generations.wrapping_mul(0x9E37_79B9) | 1;
            self.generations.insert(start, g);
            if why == Why::Overlap {
                self.tombstones.insert(c.key, now);
            }
            self.counters.live -= 1;
            self.counters.live_bytes -= c.bytes;
            self.counters.idle -= u64::from(c.idle);
            self.counters.released[why as usize] += 1;
            out.push((id, why, start));
        }
        if self.tombstones.len() > 4096 {
            self.tombstones.retain(|_, t| now.saturating_duration_since(*t) < TOMBSTONE_FOR);
        }
        out
    }

    /// The generation of views at `address` from copies released there: 0 if none was.
    /// The view's full generation mixes it with the title resource's
    /// (`vcstore`'s `DescRun`), so a view of a released copy is never taken for another.
    #[must_use]
    pub fn generation(&self, address: u64) -> u32 {
        self.generations.get(&address).copied().unwrap_or(0)
    }

    /// Whether description `key` has a live copy.
    #[must_use]
    pub fn live(&self, key: &Key) -> bool {
        self.by_key.get(key).and_then(|id| self.copies.get(id)).is_some_and(|c| c.doomed.is_none())
    }

    #[must_use]
    pub const fn counters(&self) -> ViewCounters {
        self.counters
    }
}

/// Lists opened and not executed yet, by the number each was opened with: a host copy
/// released now may be named by a table one of them holds (recorded, not submitted), so
/// it waits for them ([`Releases`]).
#[derive(Default)]
pub struct Lists {
    next: Mutex<u64>,
    open: Arc<Mutex<BTreeSet<u64>>>,
}

/// A list's place among the open ones; dropped (with the list, or once it is executed),
/// the list is no longer open.
pub struct Ticket {
    seq: u64,
    open: Arc<Mutex<BTreeSet<u64>>>,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        lock(&self.open).remove(&self.seq);
    }
}

impl Lists {
    /// A list is opened.
    pub fn open(&self) -> Ticket {
        let mut n = lock(&self.next);
        let seq = *n;
        *n += 1;
        lock(&self.open).insert(seq);
        Ticket { seq, open: Arc::clone(&self.open) }
    }

    /// The number the next list opened gets: lists opened before now have lower ones.
    pub fn now(&self) -> u64 {
        *lock(&self.next)
    }

    /// The oldest list still open, if any.
    pub fn oldest(&self) -> Option<u64> {
        lock(&self.open).first().copied()
    }
}

/// Where each queue stood: (its fence, the value it last signalled).
pub type Marks = Vec<(HostFenceId, u64)>;

/// Host resources released, kept until the card is done with them: first until every
/// list opened before the release is executed (no list recorded but not submitted holds
/// them), then until every queue has passed what it had executed by then.
pub struct Releases<R> {
    /// Each with the number of the first list opened after its release.
    waiting: Vec<(R, u64)>,
    fenced: Vec<(R, Marks)>,
}

impl<R> Default for Releases<R> {
    fn default() -> Self {
        Self { waiting: Vec::new(), fenced: Vec::new() }
    }
}

impl<R> Releases<R> {
    /// `r` is released; lists opened before `opened` may name it.
    pub fn release(&mut self, r: R, opened: u64) {
        self.waiting.push((r, opened));
    }

    /// Moves on: those whose lists are all executed (`oldest` open list, if any) wait for
    /// the queues as `marks` gives them now; those whose queues all passed their marks
    /// (`completed`) are dropped. How many were dropped.
    pub fn pump(&mut self, oldest: Option<u64>, marks: &dyn Fn() -> Marks, completed: &dyn Fn(HostFenceId) -> u64) -> usize {
        if self.waiting.iter().any(|(_, opened)| oldest.is_none_or(|o| o >= *opened)) {
            let now = marks();
            let (ready, wait): (Vec<_>, Vec<_>) = std::mem::take(&mut self.waiting).into_iter().partition(|(_, opened)| oldest.is_none_or(|o| o >= *opened));
            self.waiting = wait;
            self.fenced.extend(ready.into_iter().map(|(r, _)| (r, now.clone())));
        }
        let before = self.fenced.len();
        self.fenced.retain(|(_, m)| m.iter().any(|&(f, v)| completed(f) < v));
        before - self.fenced.len()
    }

    /// Waiting for lists, and for the queues.
    #[must_use]
    pub fn held(&self) -> (usize, usize) {
        (self.waiting.len(), self.fenced.len())
    }
}

#[cfg(test)]
mod tests;
