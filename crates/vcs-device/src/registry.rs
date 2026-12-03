//! What the device layer made, as `gpu-front` asks for it when it decodes a list
//! ([`vcs_gpu_front::Objects`]): resources and their place in title memory, command
//! signatures, and the render-target and depth views the title wrote with our calls.
//!
//! New code. Descriptor tables are not read yet (`vcs-desc` is not wired): a table names
//! no view, so a work only declares what its root arguments and targets name.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use vcs_gpu_back::ResKind;
use vcs_gpu_front::stream::{Bind, RootSigId, SignatureId, TargetView};
use vcs_gpu_front::{Objects, ResourceInfo, Signature, TableView};
use vcs_graph::ResourceId;
use vcs_mem::Span;

fn read<T>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(PoisonError::into_inner)
}

/// Resources by their span, found by address in `O(c log n)` (`c` the size classes in
/// use, at most 64), hit or miss.
///
/// The answer to [`find`](Self::find) is the resource starting last at or before the
/// address that holds it; of several starting there, the first added. Resources may
/// overlap (placed resources share a heap), so the nearest start below may not hold the
/// address while one further down does. Before this index, a miss walked every start
/// below the address: misses are common (an address no host resource holds) and cost a
/// walk of the whole map each.
///
/// So the spans are also kept by size class (`c`: length in `[2^c, 2^(c+1))`): a span of
/// class `c` that holds `addr` starts within `2^(c+1) - 1` bytes below it, and in that
/// window only spans that end at or before `addr` are passed over (one at most per class
/// when spans of a class do not overlap).
pub struct SpanIndex {
    /// By start: `(end, id)` in the order added.
    by_start: BTreeMap<u64, Vec<(u64, ResourceId)>>,
    /// By size class: `(start, end)` and how many resources have that span.
    classes: [BTreeMap<(u64, u64), u32>; 64],
    /// The classes that hold a span.
    used: u64,
}

impl Default for SpanIndex {
    fn default() -> Self {
        Self { by_start: BTreeMap::new(), classes: std::array::from_fn(|_| BTreeMap::new()), used: 0 }
    }
}

/// The size class of a span of `len` bytes (`len > 0`).
fn class(len: u64) -> usize {
    63 - len.leading_zeros() as usize
}

impl SpanIndex {
    pub fn insert(&mut self, span: Span, id: ResourceId) {
        self.by_start.entry(span.start).or_default().push((span.end, id));
        if !span.is_empty() {
            let c = class(span.len());
            *self.classes[c].entry((span.start, span.end)).or_default() += 1;
            self.used |= 1 << c;
        }
    }

    /// Resource `id`, added at `span`, goes.
    pub fn remove(&mut self, span: Span, id: ResourceId) {
        let Some(v) = self.by_start.get_mut(&span.start) else { return };
        let before = v.len();
        v.retain(|&(_, i)| i != id);
        let gone = before - v.len();
        if v.is_empty() {
            self.by_start.remove(&span.start);
        }
        if gone == 0 || span.is_empty() {
            return;
        }
        let c = class(span.len());
        if let Some(n) = self.classes[c].get_mut(&(span.start, span.end)) {
            *n = n.saturating_sub(u32::try_from(gone).unwrap_or(u32::MAX));
            if *n == 0 {
                self.classes[c].remove(&(span.start, span.end));
                if self.classes[c].is_empty() {
                    self.used &= !(1 << c);
                }
            }
        }
    }

    /// The resource starting last at or before `addr` that holds it (of those starting
    /// there, the first added).
    #[must_use]
    pub fn find(&self, addr: u64) -> Option<ResourceId> {
        let (_, nearest) = self.by_start.range(..=addr).next_back()?;
        if let Some(&(_, id)) = nearest.iter().find(|&&(end, _)| addr < end) {
            return Some(id);
        }
        // The nearest start does not hold it: the last start below that does, class by class.
        let mut best: Option<u64> = None;
        let mut used = self.used;
        while used != 0 {
            let c = used.trailing_zeros() as usize;
            used &= used - 1;
            let width = if c >= 63 { u64::MAX } else { (1u64 << (c + 1)) - 1 };
            let lo = addr.saturating_sub(width).max(best.map_or(0, |b| b + 1));
            if lo > addr {
                continue;
            }
            if let Some((&(start, _), _)) = self.classes[c].range((lo, 0)..=(addr, u64::MAX)).rev().find(|((_, end), _)| addr < *end) {
                best = Some(start);
            }
        }
        let list = self.by_start.get(&best?)?;
        list.iter().find(|&&(end, _)| addr < end).map(|&(_, id)| id)
    }
}

/// The layer's objects as numbers.
#[derive(Default)]
pub struct Registry {
    next: AtomicU32,
    resources: RwLock<HashMap<ResourceId, ResourceInfo>>,
    /// Resources by their span, found by address ([`SpanIndex`]).
    spans: RwLock<SpanIndex>,
    signatures: RwLock<HashMap<SignatureId, Signature>>,
    /// Object addresses of signatures and root signatures, to their numbers.
    numbers: RwLock<HashMap<usize, u32>>,
    /// Render-target and depth views by the address of their descriptor.
    views: RwLock<HashMap<u64, TargetView>>,
    /// Every resource span ever added, by start (the furthest end), for the census of
    /// views made from memory: an address a released resource held.
    ever: RwLock<BTreeMap<u64, u64>>,
    /// Spans where a texture was added or removed since [`Registry::take_moved`] last
    /// ran, at most [`MOVED_KEPT`] (then [`Registry::moved_lost`] counts the rest).
    moved: RwLock<Vec<Span>>,
    moved_lost: std::sync::atomic::AtomicU64,
    /// Resources added and removed since the start ([`Registry::generation`]).
    changes: std::sync::atomic::AtomicU64,
}

/// Spans [`Registry::take_moved`] keeps between two calls: a run that never asks (no
/// descriptor heaps) keeps no more.
pub const MOVED_KEPT: usize = 1 << 16;

impl Registry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next: AtomicU32::new(1),
            ..Self::default()
        }
    }

    fn number(&self) -> u32 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    /// A new resource at `span`: its number.
    pub fn add_resource(&self, span: Span, kind: ResKind, subresources: u32) -> ResourceId {
        self.add_resource_with_planes(span, kind, subresources, subresources)
    }

    /// A new resource whose sub-resources repeat `plane_subresources` times per plane.
    pub fn add_resource_with_planes(
        &self,
        span: Span,
        kind: ResKind,
        subresources: u32,
        plane_subresources: u32,
    ) -> ResourceId {
        let subresources = subresources.max(1);
        let id = ResourceId(self.number());
        write(&self.resources).insert(
            id,
            ResourceInfo {
                span,
                kind,
                subresources,
                plane_subresources: plane_subresources.max(1).min(subresources),
                metadata: None,
            },
        );
        write(&self.spans).insert(span, id);
        write(&self.ever).entry(span.start).and_modify(|e| *e = (*e).max(span.end)).or_insert(span.end);
        if kind == ResKind::Texture {
            self.moved(span);
        }
        self.changes.fetch_add(1, Ordering::Release);
        id
    }

    /// A number that moves whenever a resource is added or removed: what was computed
    /// from the resources' spans holds while it stays.
    pub fn generation(&self) -> u64 {
        self.changes.load(Ordering::Acquire)
    }

    /// A texture's span changed hands (added or removed).
    fn moved(&self, span: Span) {
        let mut m = write(&self.moved);
        if m.len() < MOVED_KEPT {
            m.push(span);
        } else {
            self.moved_lost.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The spans where a texture was added or removed since the last call: views naming
    /// them name another resource now (`vcs_desc::DescHeap::resource_moved`).
    pub fn take_moved(&self) -> Vec<Span> {
        std::mem::take(&mut *write(&self.moved))
    }

    /// Spans not kept because more than [`MOVED_KEPT`] came between two
    /// [`take_moved`](Self::take_moved) calls.
    pub fn moved_lost(&self) -> u64 {
        self.moved_lost.load(Ordering::Relaxed)
    }

    /// Whether a resource ever held `addr` (looking at the 64 spans that start nearest
    /// below it: a census, not an answer to act on).
    #[must_use]
    pub fn ever_held(&self, addr: u64) -> bool {
        read(&self.ever).range(..=addr).rev().take(64).any(|(_, &end)| addr < end)
    }

    /// The title released resource `id`.
    pub fn remove_resource(&self, id: ResourceId) {
        if let Some(info) = write(&self.resources).remove(&id) {
            if info.kind == ResKind::Texture {
                self.moved(info.span);
            }
            write(&self.spans).remove(info.span, id);
            self.changes.fetch_add(1, Ordering::Release);
        }
    }

    /// The number of the object at `address` (a signature, a root signature), made the
    /// first time it is asked.
    pub fn object_number(&self, address: usize) -> u32 {
        if let Some(&n) = read(&self.numbers).get(&address) {
            return n;
        }
        *write(&self.numbers).entry(address).or_insert_with(|| self.number())
    }

    /// The title released the object at `address` (a later object may take it).
    pub fn forget_object(&self, address: usize) {
        write(&self.numbers).remove(&address);
    }

    pub fn add_signature(&self, address: usize, signature: Signature) -> SignatureId {
        let id = SignatureId(self.object_number(address));
        write(&self.signatures).insert(id, signature);
        id
    }

    pub fn set_view(&self, handle: u64, view: Option<TargetView>) {
        match view {
            Some(v) => write(&self.views).insert(handle, v),
            None => write(&self.views).remove(&handle),
        };
    }

    #[must_use]
    pub fn view(&self, handle: u64) -> Option<TargetView> {
        read(&self.views).get(&handle).copied()
    }

    /// Descriptors copied: the views at `src` go to `dst` too, `step` bytes apart.
    pub fn copy_views(&self, dst: u64, src: u64, count: u64, step: u64) {
        let mut views = write(&self.views);
        for i in 0..count {
            let v = views.get(&(src + i * step)).copied();
            match v {
                Some(v) => views.insert(dst + i * step, v),
                None => views.remove(&(dst + i * step)),
            };
        }
    }
}

impl Objects for Registry {
    fn resource(&self, id: ResourceId) -> Option<ResourceInfo> {
        read(&self.resources).get(&id).copied()
    }

    fn resource_at(&self, addr: u64) -> Option<(ResourceId, ResourceInfo)> {
        let id = read(&self.spans).find(addr)?;
        self.resource(id).map(|r| (id, r))
    }

    fn signature(&self, id: SignatureId) -> Option<Signature> {
        read(&self.signatures).get(&id).cloned()
    }

    fn table(&self, _: Option<RootSigId>, _: Bind, _: u32, _: u64) -> Vec<TableView> {
        Vec::new()
    }

    /// Asked of the run's `mem` (the HLE's seam); `None` with no `mem` installed.
    fn mapped_run(&self, addr: u64, most: u64) -> Option<Span> {
        vcs_hle::seam::mem::with(|m| m.mapped_run(addr, most)).flatten()
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Subresource;

    use super::*;

    #[test]
    fn resources_are_found_by_address_and_go_when_released() {
        let r = Registry::new();
        let a = r.add_resource(Span::new(0x1000, 0x2000), ResKind::Buffer, 1);
        let b = r.add_resource(Span::new(0x1800, 0x1900), ResKind::Buffer, 1);
        assert_eq!(r.resource_at(0x1850).map(|x| x.0), Some(b));
        assert_eq!(r.resource_at(0x1f00).map(|x| x.0), Some(a));
        assert_eq!(r.resource_at(0x2000), None);
        r.remove_resource(b);
        assert_eq!(r.resource_at(0x1850).map(|x| x.0), Some(a));
        assert_ne!(r.object_number(8), r.object_number(16));
        assert_eq!(r.object_number(8), r.object_number(8));
    }

    #[test]
    fn copied_descriptors_carry_their_views() {
        let r = Registry::new();
        let v = TargetView {
            sub: Subresource::new(4, 0),
            format: 28,
        };
        r.set_view(0x100, Some(v));
        r.copy_views(0x500, 0x100, 2, 112);
        assert_eq!(r.view(0x500), Some(v));
        assert_eq!(r.view(0x500 + 112), None);
    }
}

#[cfg(test)]
mod moved_tests {
    use super::*;

    /// A texture added or removed is a span views must be made again for; buffers are
    /// not (their views are of the window buffer, whatever resource holds the bytes).
    #[test]
    fn textures_added_and_removed_are_taken_once() {
        let r = Registry::new();
        let t = r.add_resource(Span::new(0x1000, 0x2000), ResKind::Texture, 1);
        let _b = r.add_resource(Span::new(0x8000, 0x9000), ResKind::Buffer, 1);
        assert_eq!(r.take_moved(), [Span::new(0x1000, 0x2000)]);
        assert!(r.take_moved().is_empty(), "taken once");
        r.remove_resource(t);
        let again = r.add_resource(Span::new(0x1000, 0x2000), ResKind::Texture, 1);
        assert_ne!(again, t, "a texture placed again has another number");
        assert_eq!(r.take_moved(), [Span::new(0x1000, 0x2000), Span::new(0x1000, 0x2000)]);
    }

    #[test]
    fn spans_past_the_bound_are_counted_not_kept() {
        let r = Registry::new();
        for k in 0..=MOVED_KEPT as u64 {
            r.add_resource(Span::new(k * 0x1000, k * 0x1000 + 0x100), ResKind::Texture, 1);
        }
        assert_eq!(r.moved_lost(), 1);
        assert_eq!(r.take_moved().len(), MOVED_KEPT);
    }
}

#[cfg(test)]
mod span_index_tests {
    use super::*;

    /// The walk [`SpanIndex`] replaced: every start at or below `addr`, from the nearest.
    fn walk(by: &BTreeMap<u64, Vec<(u64, ResourceId)>>, addr: u64) -> Option<ResourceId> {
        let (_, list) = by.range(..=addr).rev().find(|(_, v)| v.iter().any(|&(end, _)| addr < end))?;
        list.iter().find(|&&(end, _)| addr < end).map(|&(_, id)| id)
    }

    /// A small generator (xorshift), so the cases are the same each run.
    struct Gen(u64);
    impl Gen {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn hits_misses_and_nesting() {
        let mut x = SpanIndex::default();
        let (outer, small, inner, empty) = (ResourceId(1), ResourceId(2), ResourceId(3), ResourceId(4));
        x.insert(Span::new(0x1000, 0x9000), outer);
        x.insert(Span::new(0x2000, 0x2100), small);
        x.insert(Span::new(0x2000, 0x3000), inner);
        x.insert(Span::new(0x5000, 0x5000), empty);
        assert_eq!(x.find(0xfff), None, "below everything");
        assert_eq!(x.find(0x1000), Some(outer));
        assert_eq!(x.find(0x2050), Some(small), "the first added at the start that holds it");
        assert_eq!(x.find(0x2100), Some(inner), "the first added ended: the next one there");
        assert_eq!(x.find(0x3000), Some(outer), "both nested ones ended: the outer one");
        assert_eq!(x.find(0x5000), Some(outer), "an empty span holds nothing");
        assert_eq!(x.find(0x9000), None, "one past the end");
        x.remove(Span::new(0x1000, 0x9000), outer);
        assert_eq!(x.find(0x3000), None, "a miss once the outer one went");
        assert_eq!(x.find(0x2050), Some(small));
        x.remove(Span::new(0x2000, 0x2100), small);
        assert_eq!(x.find(0x2050), Some(inner));
        x.remove(Span::new(0x2000, 0x3000), inner);
        x.remove(Span::new(0x5000, 0x5000), empty);
        assert_eq!(x.find(0x2050), None);
        assert_eq!(x.used, 0);
        assert!(x.by_start.is_empty());
    }

    #[test]
    fn same_span_twice_counts() {
        let mut x = SpanIndex::default();
        let s = Span::new(0x100, 0x200);
        x.insert(s, ResourceId(1));
        x.insert(s, ResourceId(2));
        x.insert(Span::new(0x80, 0x400), ResourceId(3));
        x.remove(s, ResourceId(1));
        assert_eq!(x.find(0x180), Some(ResourceId(2)));
        assert_eq!(x.find(0x300), Some(ResourceId(3)));
        x.remove(s, ResourceId(2));
        assert_eq!(x.find(0x180), Some(ResourceId(3)));
        x.remove(s, ResourceId(2));
        assert_eq!(x.find(0x180), Some(ResourceId(3)), "removing one not there changes nothing");
    }

    #[test]
    fn extremes_of_the_address_space() {
        let mut x = SpanIndex::default();
        x.insert(Span::new(0, u64::MAX), ResourceId(1));
        x.insert(Span::new(u64::MAX - 8, u64::MAX), ResourceId(2));
        x.insert(Span::new(1 << 40, (1 << 40) + 1), ResourceId(3));
        assert_eq!(x.find(u64::MAX - 1), Some(ResourceId(2)));
        assert_eq!(x.find(u64::MAX), None);
        assert_eq!(x.find((1 << 40) + 1), Some(ResourceId(1)));
        assert_eq!(x.find(0), Some(ResourceId(1)));
    }

    /// Random overlapping spans of many sizes, added and removed: the index answers as
    /// the walk did at every address asked.
    #[test]
    fn answers_as_the_walk_did() {
        let mut g = Gen(0x9e37_79b9_7f4a_7c15);
        let mut x = SpanIndex::default();
        let mut by: BTreeMap<u64, Vec<(u64, ResourceId)>> = BTreeMap::new();
        let mut live: Vec<(Span, ResourceId)> = Vec::new();
        for n in 1..=6000u32 {
            if live.is_empty() || g.below(3) != 0 {
                let start = g.below(1 << 24) & !0xff;
                let len = match g.below(4) {
                    0 => 0,
                    1 => g.below(0x1000),
                    2 => g.below(0x10_0000),
                    _ => g.below(0x80_0000),
                };
                let span = Span::new(start, start + len);
                let id = ResourceId(n);
                x.insert(span, id);
                by.entry(start).or_default().push((span.end, id));
                live.push((span, id));
            } else {
                let (span, id) = live.swap_remove(usize::try_from(g.below(live.len() as u64)).unwrap());
                x.remove(span, id);
                let v = by.get_mut(&span.start).unwrap();
                v.retain(|&(_, i)| i != id);
                if v.is_empty() {
                    by.remove(&span.start);
                }
            }
            for _ in 0..8 {
                let addr = g.below((1 << 24) + (1 << 23));
                assert_eq!(x.find(addr), walk(&by, addr), "address {addr:#x} after {n} changes");
            }
        }
    }

    /// Micro-bench (`cargo test -p vcs-device --release -- --ignored --nocapture
    /// lookups_against_the_walk`): ns per lookup, hits and misses, index against walk.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn lookups_against_the_walk() {
        let mut g = Gen(0x1234_5678_9abc_def1);
        let mut x = SpanIndex::default();
        let mut by: BTreeMap<u64, Vec<(u64, ResourceId)>> = BTreeMap::new();
        // 20000 resources with gaps between them, a few large ones over them.
        let mut at = 0u64;
        for n in 0..20_000u32 {
            let len = 0x1000 + g.below(0x4_0000);
            let span = Span::new(at, at + len);
            x.insert(span, ResourceId(n));
            by.entry(at).or_default().push((span.end, ResourceId(n)));
            at += len + g.below(0x2_0000);
        }
        let addrs: Vec<u64> = (0..200_000).map(|_| g.below(at)).collect();
        let t = std::time::Instant::now();
        let hits = addrs.iter().filter(|&&a| std::hint::black_box(x.find(a)).is_some()).count();
        let index = t.elapsed();
        let t = std::time::Instant::now();
        let walk_hits = addrs.iter().filter(|&&a| std::hint::black_box(walk(&by, a)).is_some()).count();
        let walked = t.elapsed();
        assert_eq!(hits, walk_hits);
        let per = |d: std::time::Duration| d.as_nanos() as f64 / addrs.len() as f64;
        println!("{} lookups, {} hits: index {:.0} ns, walk {:.0} ns", addrs.len(), hits, per(index), per(walked));
    }
}
