//! What the device layer made, as `gpu-front` asks for it when it decodes a list
//! ([`vcs_gpu_front::Objects`]): resources and their place in title memory, command
//! signatures, and the render-target and depth views the title wrote with our calls.
//!
//! New code. Of what descriptor tables name, only the views of depth buffers that have
//! companions are read ([`Registry::table`], #187); otherwise a work declares what its
//! root arguments and targets name.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use vcs_gpu_back::ResKind;
use vcs_gpu_front::stream::{Bind, RootSigId, SignatureId, TargetView};
use vcs_gpu_front::{Objects, ResourceInfo, Signature, TableUsage, TableView};
use vcs_graph::{ResourceId, Subresource};
use vcs_mem::Span;

use crate::rootsig::{self, ViewRange};

fn read<T>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(PoisonError::into_inner)
}

/// Bytes of a slot of the console's view heap.
const SLOT_BYTES: usize = vcs_desc::decode::IMAGE_BYTES;

/// Title memory at `at`, through the OS's copy (fails instead of faulting).
#[cfg(windows)]
fn title_bytes(at: u64, out: &mut [u8]) -> bool {
    use vcs_mem::TitleMemory;
    let none = vcs_mem::PhysSpan::new(vcs_mem::Backing::Pages, Span::new(0, 0));
    vcs_mem::win::ProcessTitle.read(at, none, out).is_ok()
}

#[cfg(not(windows))]
fn title_bytes(_: u64, _: &mut [u8]) -> bool {
    false
}

/// The sub-resources image view `i` reaches, if it names a plane of a depth buffer that
/// has a companion for it, pushed onto `out` as unordered-access uses (`write`) or
/// shader-resource ones. A view of the stencil plane is in 8-bit integers at an address
/// inside the buffer, one of the depth plane at its start (as `vcs_desc::views` makes their
/// host views); the view's layers, and its one mip (written) or its mips (read).
fn depth_planes(depths: &Depths, i: &vcs_desc::decode::ImageView, write: bool, out: &mut Vec<TableView>) {
    let Some(id) = depths.spans.find(i.address) else { return };
    let Some(&(span, c)) = depths.by_id.get(&id) else { return };
    let plane = if i.format == vcs_desc::formats::gpu::R8_UINT {
        1
    } else if i.address == span.start {
        0
    } else {
        return;
    };
    let first_mip = u32::from(i.base_level);
    let last_mip = if write { first_mip } else { u32::from(i.last_level.max(i.base_level)) };
    if !c.planes[plane as usize] || first_mip >= c.mips || i.dim.multisampled() {
        return;
    }
    let (first, layers) = if i.dim.arrayed() { (i.base_array, i.layers()) } else { (0, 1) };
    let per_plane = c.mips * c.layers;
    let usage = if write { TableUsage::Uav } else { TableUsage::Srv };
    for layer in first..first.saturating_add(layers).min(c.layers) {
        for mip in first_mip..=last_mip.min(c.mips - 1) {
            out.push(TableView {
                usage,
                target: Some(Subresource { resource: id, index: mip + layer * c.mips + plane * per_plane }),
                span: None,
                counter: None,
            });
        }
    }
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
    /// The view ranges of the descriptor tables of root signatures that have some
    /// ([`rootsig::view_ranges`]).
    view_ranges: RwLock<HashMap<RootSigId, Arc<[ViewRange]>>>,
    /// Depth buffers the host keeps companions for ([`DepthCompanions`]).
    depths: RwLock<Depths>,
    /// Whether a depth plane was reported written through a table: shader-resource
    /// ranges are read from then on ([`Registry::table_with`]).
    written: AtomicBool,
    /// What tables were found to hold, until written ([`TableCache`]).
    table_cache: std::sync::Mutex<TableCache>,
    /// Ranges answered from it.
    table_hits: AtomicU64,
    /// Uses of depth planes through descriptor tables reported so far, and the tables
    /// read for them with the time it took ([`Registry::table_with`]).
    depth_uses: AtomicU64,
    tables_read: AtomicU64,
    read_ns: AtomicU64,
}

/// A depth buffer the host keeps companions for (#187: colour textures standing for its
/// planes in unordered-access writes, `vcs_gpu_back::companion`): what
/// [`Registry::table`] needs to name the sub-resources a view of it reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthCompanions {
    pub mips: u32,
    pub layers: u32,
    /// Whether plane 0 (depth) and plane 1 (stencil) have a companion.
    pub planes: [bool; 2],
}

/// The depth buffers with companions, found by address.
#[derive(Default)]
struct Depths {
    spans: SpanIndex,
    by_id: HashMap<ResourceId, (Span, DepthCompanions)>,
    /// Moves when one is added or removed: what a table was found to hold of them holds
    /// while it stays ([`TableCache`]).
    generation: u64,
}

/// For each run of pages asked about, the parts written since the last question (`None`:
/// all of it) ([`Registry::refresh_tables_with`]).
pub type WrittenRuns = Vec<Option<Vec<Span>>>;

/// Bytes of the pages a table's entries are watched by.
const PAGE: u64 = 4096;

/// Entries of [`TableCache::tables`] kept at most (then it starts again).
const TABLES_KEPT: usize = 1 << 16;

/// What the view ranges of tables were found to hold of depth buffers with companions,
/// kept until a page they lie on is written ([`Registry::refresh_tables`]) or the depth
/// buffers change. A title binds the same table for many works between two writes of its
/// entries, and reading them is costly: the shader-visible heaps are write-combined, so
/// each read goes to memory, about 20 microseconds for a range measured in a run.
#[derive(Default)]
struct TableCache {
    /// The generation of each page (4 KiB) a kept range lies on.
    pages: BTreeMap<u64, u64>,
    /// By the range's first entry, its entries and whether it is written.
    tables: HashMap<(u64, u32, bool), Cached>,
}

struct Cached {
    /// The pages it lies on with their generations when it was read.
    pages: Vec<(u64, u64)>,
    /// [`Depths::generation`] when it was read.
    depths: u64,
    found: Vec<TableView>,
}

impl TableCache {
    /// What was found in the range at `at` of `count` entries, if still valid.
    fn get(&self, key: (u64, u32, bool), depths: u64) -> Option<&[TableView]> {
        let c = self.tables.get(&key)?;
        let valid = c.depths == depths && c.pages.iter().all(|(p, g)| self.pages.get(p) == Some(g));
        valid.then_some(c.found.as_slice())
    }

    fn put(&mut self, key: (u64, u32, bool), depths: u64, found: Vec<TableView>) {
        if self.tables.len() >= TABLES_KEPT {
            self.tables.clear();
            self.pages.clear();
        }
        let end = key.0.saturating_add(u64::from(key.1) * SLOT_BYTES as u64).max(key.0.saturating_add(1));
        let pages = (key.0 / PAGE..=(end - 1) / PAGE)
            .map(|p| {
                let p = p * PAGE;
                (p, *self.pages.entry(p).or_insert(0))
            })
            .collect();
        self.tables.insert(key, Cached { pages, depths, found });
    }

    /// The runs of adjacent pages kept.
    fn runs(&self) -> Vec<Span> {
        let mut runs: Vec<Span> = Vec::new();
        for &p in self.pages.keys() {
            match runs.last_mut() {
                Some(r) if r.end == p => r.end = p + PAGE,
                _ => runs.push(Span::new(p, p + PAGE)),
            }
        }
        runs
    }

    /// Pages in `span` were written: what lies on them is read again.
    fn written(&mut self, span: Span) {
        for (_, g) in self.pages.range_mut(span.start / PAGE * PAGE..span.end) {
            *g += 1;
        }
    }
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
        let mut depths = write(&self.depths);
        if let Some((span, _)) = depths.by_id.remove(&id) {
            depths.spans.remove(span, id);
            depths.generation += 1;
        }
    }

    /// The host keeps companions for the planes of depth buffer `id` ([`DepthCompanions`]):
    /// its unordered-access views in descriptor tables are reported from now on.
    pub fn add_depth_companions(&self, id: ResourceId, companions: DepthCompanions) {
        let Some(info) = self.resource(id) else { return };
        let mut depths = write(&self.depths);
        if depths.by_id.insert(id, (info.span, companions)).is_none() {
            depths.spans.insert(info.span, id);
        }
        depths.generation += 1;
    }

    /// The title created the root signature at `address` from `blob`: the view ranges of
    /// its tables are kept, if it has any (a root signature made again at the same address
    /// replaces them).
    pub fn set_root_signature(&self, address: usize, blob: &[u8]) {
        let id = RootSigId(self.object_number(address));
        let ranges = rootsig::view_ranges(blob).unwrap_or_default();
        let mut all = write(&self.view_ranges);
        if ranges.is_empty() {
            all.remove(&id);
        } else {
            all.insert(id, ranges.into());
        }
    }

    /// Uses of depth planes through descriptor tables reported so far ([`Objects::table`]),
    /// tables read for them, the microseconds those reads and decodes took, and the view
    /// ranges answered from what was read before ([`TableCache`]).
    pub fn depth_uses(&self) -> (u64, u64, u64, u64) {
        (
            self.depth_uses.load(Ordering::Relaxed),
            self.tables_read.load(Ordering::Relaxed),
            self.read_ns.load(Ordering::Relaxed) / 1000,
            self.table_hits.load(Ordering::Relaxed),
        )
    }

    /// Before a list is built: what was found in tables on pages the title wrote since the
    /// last call is forgotten (asked of the run's `mem`, which tells each asker the writes
    /// since its own last question; with no `mem`, all of it).
    pub fn refresh_tables(&self) {
        self.refresh_tables_with(&mut |runs: &[Span]| {
            vcs_hle::seam::mem::with(|m| runs.iter().map(|&r| m.written_for(vcs_mem::Watcher::Tables, r)).collect()).unwrap_or_else(|| vec![None; runs.len()])
        });
    }

    /// [`refresh_tables`](Self::refresh_tables) with `written`: for runs of pages, the
    /// parts of each written since the last question (`None`: all of it).
    pub fn refresh_tables_with(&self, written: &mut dyn FnMut(&[Span]) -> WrittenRuns) {
        let mut cache = self.table_cache.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.pages.is_empty() {
            return;
        }
        let runs = cache.runs();
        for (run, parts) in runs.iter().zip(written(&runs)) {
            match parts {
                Some(parts) => {
                    for p in parts {
                        cache.written(p);
                    }
                }
                None => cache.written(*run),
            }
        }
    }

    /// [`Objects::table`], reading the table's descriptors with `fetch` (title address,
    /// bytes to fill; whether it could).
    ///
    /// Only the views of depth buffers with companions are reported: the work graph must
    /// see a work write such a buffer through unordered access, so that its barriers move
    /// the buffer into unordered access, where the host copies the planes into their
    /// companions, and see a later work read it, so that they move it out again, where
    /// the host copies the companions back (`vcs_gpu_back::companion`). A read through a
    /// shader-resource view left undeclared left the buffer in unordered access, and the
    /// reader saw the depth plane without the writes. Cheap where it does not apply:
    /// nothing is read with no such buffer, nor for a table its root signature gives no
    /// view range; shader-resource ranges only once a plane was written through a table.
    /// What a range was found to hold is kept until its pages are written
    /// ([`Registry::refresh_tables`], before each list is built) or the depth buffers
    /// change.
    pub fn table_with(&self, root: Option<RootSigId>, slot: u32, handle: u64, fetch: &mut dyn FnMut(u64, &mut [u8]) -> bool) -> Vec<TableView> {
        let depths = read(&self.depths);
        if depths.by_id.is_empty() {
            return Vec::new();
        }
        let Some(ranges) = root.and_then(|r| read(&self.view_ranges).get(&r).cloned()) else {
            return Vec::new();
        };
        let reads = self.written.load(Ordering::Relaxed);
        let mut out = Vec::new();
        let mut bytes = Vec::new();
        for r in ranges.iter().filter(|r| r.slot == slot && (r.write || reads)) {
            let at = handle.saturating_add(u64::from(r.first) * SLOT_BYTES as u64);
            let key = (at, r.count, r.write);
            if let Some(found) = self.table_cache.lock().unwrap_or_else(PoisonError::into_inner).get(key, depths.generation) {
                out.extend_from_slice(found);
                self.table_hits.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let started = std::time::Instant::now();
            bytes.resize(r.count as usize * SLOT_BYTES, 0);
            let ok = fetch(at, &mut bytes);
            let mut found = Vec::new();
            if ok {
                for words in bytes.as_chunks::<SLOT_BYTES>().0 {
                    if let Ok(vcs_desc::View::Image(i)) = vcs_desc::decode_view(vcs_desc::decode::view_words(words)) {
                        depth_planes(&depths, &i, r.write, &mut found);
                    }
                }
            }
            self.tables_read.fetch_add(1, Ordering::Relaxed);
            self.read_ns.fetch_add(u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
            out.extend_from_slice(&found);
            // A range that could not be read is not kept: it is asked again.
            if ok {
                self.table_cache.lock().unwrap_or_else(PoisonError::into_inner).put(key, depths.generation, found);
            }
        }
        if !reads && out.iter().any(|v| v.usage == TableUsage::Uav) {
            self.written.store(true, Ordering::Relaxed);
        }
        self.depth_uses.fetch_add(out.len() as u64, Ordering::Relaxed);
        out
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

    /// Read from title memory as the heap holds it now ([`Registry::table_with`]).
    fn table(&self, root: Option<RootSigId>, _: Bind, slot: u32, handle: u64) -> Vec<TableView> {
        self.table_with(root, slot, handle, &mut title_bytes)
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

#[cfg(test)]
mod table_tests {
    use vcs_desc::decode::{Dim, ImageView, Sel};
    use vcs_desc::formats::gpu;

    use super::*;
    use crate::rootsig::tests::rts0;

    const SRV: u32 = 0;
    const UAV: u32 = 1;
    const APPEND: u32 = u32::MAX;
    /// The depth buffer: 32-bit depth with stencil, 2 mips, one layer.
    const DEPTH: Span = Span { start: 0x10_0000, end: 0x20_0000 };
    const HEAP: u64 = 0xD000_0000;

    /// An image view of `format` at `address`, mip `mip`.
    fn image(address: u64, format: u16, mip: u8) -> [u32; 8] {
        ImageView {
            address,
            dim: Dim::D2,
            width: 64,
            height: 64,
            depth: 1,
            base_array: 0,
            format,
            swizzle: Sel::XYZW,
            base_level: mip,
            last_level: mip,
            tiling: 0,
            min_lod: 0,
            bc_swizzle: 0,
            rest: [0; 3],
        }
        .encode()
    }

    /// Heap slots from `HEAP` on, as title memory.
    fn heap(slots: &[[u32; 8]]) -> Vec<u8> {
        slots.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// A reader of `mem` at `HEAP`, counting its reads.
    fn reader<'a>(mem: &'a [u8], reads: &'a mut u32) -> impl FnMut(u64, &mut [u8]) -> bool + 'a {
        move |at, out| {
            *reads += 1;
            let Some(from) = at.checked_sub(HEAP).and_then(|o| usize::try_from(o).ok()) else { return false };
            let Some(src) = mem.get(from..from + out.len()) else { return false };
            out.copy_from_slice(src);
            true
        }
    }

    /// A registry with the depth buffer (companions for both planes) and a root signature
    /// at `0x5000`: slot 0 a root constant, slot 1 a table of 2 shader-resource views then
    /// 2 unordered-access views, slot 2 a table of shader-resource views only.
    fn registry() -> (Registry, ResourceId, RootSigId) {
        let r = Registry::new();
        let id = r.add_resource_with_planes(DEPTH, ResKind::Texture, 4, 2);
        r.add_depth_companions(id, DepthCompanions { mips: 2, layers: 1, planes: [true, true] });
        r.set_root_signature(0x5000, &rts0(2, &[None, Some(&[(SRV, 2, 0), (UAV, 2, APPEND)]), Some(&[(SRV, 8, 0)])]));
        let root = RootSigId(r.object_number(0x5000));
        (r, id, root)
    }

    fn uav(id: ResourceId, index: u32) -> TableView {
        TableView { usage: TableUsage::Uav, target: Some(Subresource { resource: id, index }), span: None, counter: None }
    }

    fn srv(id: ResourceId, index: u32) -> TableView {
        TableView { usage: TableUsage::Srv, ..uav(id, index) }
    }

    /// #187: the depth plane's mip 1 and the stencil plane (8-bit integers inside the
    /// buffer) written through the table's unordered-access entries are reported as
    /// unordered-access uses of their sub-resources (plane after plane, mip after mip).
    /// Its shader-resource entries are read only once a plane was written through a table:
    /// then the same views there are reported as reads, so the graph moves the buffer out
    /// of unordered access before them.
    #[test]
    fn views_of_depth_planes_in_a_table_are_reported() {
        let (r, id, root) = registry();
        let mem = heap(&[
            image(DEPTH.start, gpu::R32_FLOAT, 0),
            image(DEPTH.start + 0x8_0000, gpu::R8_UINT, 0),
            image(DEPTH.start, gpu::R32_FLOAT, 1),
            image(DEPTH.start + 0x8_0000, gpu::R8_UINT, 0),
        ]);
        let mut reads = 0;
        let got = r.table_with(Some(root), 1, HEAP, &mut reader(&mem, &mut reads));
        assert_eq!(got, vec![uav(id, 1), uav(id, 2)]);
        assert_eq!(reads, 1, "the unordered-access range alone is read");
        assert_eq!(r.depth_uses().0, 2);
        let got = r.table_with(Some(root), 1, HEAP, &mut reader(&mem, &mut reads));
        assert_eq!(got, vec![srv(id, 0), srv(id, 2), uav(id, 1), uav(id, 2)]);
        assert_eq!(reads, 2, "the shader-resource range read once a plane was written, the other kept");
        let (uses, read, _, hits) = r.depth_uses();
        assert_eq!((uses, read, hits), (6, 2, 1));
    }

    /// What a range holds is kept until mem says a page it lies on was written (or says
    /// nothing: no mem), so a table bound by many works is read once between writes.
    #[test]
    fn what_a_table_holds_is_kept_until_its_page_is_written() {
        let r = Registry::new();
        let id = r.add_resource_with_planes(DEPTH, ResKind::Texture, 4, 2);
        r.add_depth_companions(id, DepthCompanions { mips: 2, layers: 1, planes: [true, true] });
        r.set_root_signature(0x7000, &rts0(2, &[Some(&[(UAV, 2, 0)])]));
        let root = RootSigId(r.object_number(0x7000));
        let written = heap(&[image(DEPTH.start, gpu::R32_FLOAT, 0), [0; 8]]);
        let cleared = heap(&[[0; 8]; 2]);
        let mut reads = 0;
        assert_eq!(r.table_with(Some(root), 0, HEAP, &mut reader(&written, &mut reads)), vec![uav(id, 0)]);
        // Another page written: kept.
        r.refresh_tables_with(&mut |runs: &[Span]| runs.iter().map(|_| Some(vec![Span::new(HEAP + PAGE, HEAP + 2 * PAGE)])).collect());
        assert_eq!(r.table_with(Some(root), 0, HEAP, &mut reader(&cleared, &mut reads)), vec![uav(id, 0)], "kept");
        assert_eq!(reads, 1);
        // Its page written: read again.
        r.refresh_tables_with(&mut |runs: &[Span]| runs.iter().map(|&s| Some(vec![Span::new(s.start + 8, s.start + 16)])).collect());
        assert!(r.table_with(Some(root), 0, HEAP, &mut reader(&cleared, &mut reads)).is_empty());
        assert_eq!(reads, 2);
        // No mem to ask: all of it read again.
        r.refresh_tables_with(&mut |runs: &[Span]| vec![None; runs.len()]);
        assert_eq!(r.table_with(Some(root), 0, HEAP, &mut reader(&written, &mut reads)), vec![uav(id, 0)]);
        assert_eq!(reads, 3);
        // The depth buffers changed: read again.
        let other = r.add_resource_with_planes(Span::new(0x40_0000, 0x50_0000), ResKind::Texture, 1, 1);
        r.add_depth_companions(other, DepthCompanions { mips: 1, layers: 1, planes: [true, false] });
        assert_eq!(r.table_with(Some(root), 0, HEAP, &mut reader(&written, &mut reads)), vec![uav(id, 0)]);
        assert_eq!(reads, 4);
        assert_eq!(r.depth_uses().3, 1, "one range answered from what was kept");
    }

    /// A shader-resource view of the depth plane reads every mip it names that the buffer
    /// has.
    #[test]
    fn a_read_names_each_mip_of_its_view() {
        let (r, id, root) = registry();
        let mut views = image(DEPTH.start, gpu::R32_FLOAT, 0);
        // Last level 3: past the buffer's 2 mips.
        views[3] |= 3 << 16;
        let written = heap(&[[0; 8], [0; 8], image(DEPTH.start, gpu::R32_FLOAT, 0), [0; 8]]);
        let mut reads = 0;
        assert_eq!(r.table_with(Some(root), 1, HEAP, &mut reader(&written, &mut reads)), vec![uav(id, 0)]);
        let mut slots = [[0; 8]; 8];
        slots[0] = views;
        let read = heap(&slots);
        assert_eq!(r.table_with(Some(root), 2, HEAP, &mut reader(&read, &mut reads)), vec![srv(id, 0), srv(id, 1)]);
    }

    /// A table whose root signature gives it only shader-resource ranges reads nothing and
    /// reports nothing while no plane was written through a table; nor does any table
    /// while no depth buffer has companions, nor a table bound with no root signature known.
    #[test]
    fn tables_without_unordered_access_ranges_report_nothing_before_a_write() {
        let (r, _, root) = registry();
        let mem = heap(&[image(DEPTH.start, gpu::R32_FLOAT, 0); 8]);
        let mut reads = 0;
        assert!(r.table_with(Some(root), 2, HEAP, &mut reader(&mem, &mut reads)).is_empty());
        assert!(r.table_with(Some(root), 0, HEAP, &mut reader(&mem, &mut reads)).is_empty(), "a root constant");
        assert!(r.table_with(None, 1, HEAP, &mut reader(&mem, &mut reads)).is_empty());
        let other = RootSigId(r.object_number(0x6000));
        assert!(r.table_with(Some(other), 1, HEAP, &mut reader(&mem, &mut reads)).is_empty(), "a root signature never made");
        assert_eq!(reads, 0);

        let none = Registry::new();
        none.add_resource_with_planes(DEPTH, ResKind::Texture, 4, 2);
        none.set_root_signature(0x5000, &rts0(2, &[Some(&[(UAV, 4, 0)])]));
        let root = RootSigId(none.object_number(0x5000));
        assert!(none.table_with(Some(root), 0, HEAP, &mut reader(&mem, &mut reads)).is_empty());
        assert_eq!(reads, 0, "no depth buffer with companions: nothing read");
    }

    /// Views of other memory, of a plane with no companion, of a mip the buffer does not
    /// have, null or invalid slots, and memory that cannot be read: nothing. A released
    /// buffer is no longer reported.
    #[test]
    fn only_planes_with_companions_are_reported() {
        let r = Registry::new();
        // 24-bit depth with stencil: a companion for the stencil plane only.
        let id = r.add_resource_with_planes(DEPTH, ResKind::Texture, 2, 1);
        r.add_depth_companions(id, DepthCompanions { mips: 1, layers: 1, planes: [false, true] });
        r.set_root_signature(0x5000, &rts0(1, &[Some(&[(UAV, 6, 0)])]));
        let root = RootSigId(r.object_number(0x5000));
        let mem = heap(&[
            image(DEPTH.start, gpu::R32_FLOAT, 0),
            image(0x40_0000, gpu::R32_FLOAT, 0),
            image(DEPTH.start + 0x100, gpu::R32_FLOAT, 0),
            image(DEPTH.start + 0x8_0000, gpu::R8_UINT, 1),
            [0; 8],
            image(DEPTH.start + 0x8_0000, gpu::R8_UINT, 0),
        ]);
        let mut reads = 0;
        assert_eq!(r.table_with(Some(root), 0, HEAP, &mut reader(&mem, &mut reads)), vec![uav(id, 1)]);
        assert!(r.table_with(Some(root), 0, HEAP + 0x1000, &mut reader(&mem, &mut reads)).is_empty(), "unreadable");
        r.remove_resource(id);
        assert!(r.table_with(Some(root), 0, HEAP, &mut reader(&mem, &mut reads)).is_empty(), "released");
    }

    /// The list as the front builds it: a dispatch through the table writes the depth
    /// plane, then a draw tests depth against it. The dispatch declares the plane in
    /// unordered access and the draw in depth write, so the graph moves the buffer into
    /// unordered access and out again, where the host syncs its companion (the device
    /// tests of `vcs_gpu_back`'s companions check that sync on the card). The table is
    /// read from this process's memory, as in a run.
    #[cfg(windows)]
    #[test]
    fn a_dispatch_through_a_table_writes_the_depth_plane_a_later_draw_tests() {
        use vcs_gpu_front::stream::{self, Call, DepthView, RootValue};
        use vcs_graph::{Access, Command, State};

        let (r, id, root) = registry();
        let mem = heap(&[[0; 8], [0; 8], image(DEPTH.start, gpu::R32_FLOAT, 0), [0; 8]]);
        let handle = mem.as_ptr() as u64;
        let depth = TargetView { sub: Subresource { resource: id, index: 0 }, format: 40 };
        let calls = [
            Call::SetRootSignature { bind: Bind::Compute, root },
            Call::SetRoot { bind: Bind::Compute, slot: 1, value: RootValue::Table(handle) },
            Call::Dispatch { x: 1, y: 1, z: 1 },
            Call::SetTargets { colors: Vec::new(), depth: Some(DepthView { view: depth, read_only: true }) },
            Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 },
        ];
        let mut s = Vec::new();
        for c in &calls {
            stream::put(&mut s, c);
        }
        let built = vcs_gpu_front::build(&s, &r);
        let works: Vec<Vec<Access>> = built
            .list
            .iter()
            .filter_map(|c| match c {
                Command::Work { accesses, .. } => Some(accesses.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(works.len(), 2);
        assert!(works[0].contains(&Access::new(depth.sub, State::UNORDERED_ACCESS)), "{:?}", works[0]);
        assert!(works[1].contains(&Access::new(depth.sub, State::DEPTH_READ)), "{:?}", works[1]);
        assert_eq!(r.depth_uses().0, 1);
    }
}
