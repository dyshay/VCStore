// The device methods' places and the shape of the copy follow VIctory (GPL-3.0),
// crates/victory-gpu/src/resource.rs and queue.rs at 3126bff1; the rest is new.
//! Page pools, and the queue calls that copy page mappings from them.
//!
//! **What the console promises.** A title reserves a range of graphics memory that can
//! take physical pages, maps physical pages into it, and registers it as a *page pool*
//! (`RegisterPagePoolX`, or `RegisterPagePool2X` with a flag for 2 MiB pages). The pool
//! is then the source of page-mapping copies a graphics or DMA queue performs:
//! `CopyPageMappingsX` (ranges of a destination), `CopyPageMappingsBatchX` (several
//! destinations) and `ClearPageMappingsX` (one null range). Each range of a copy says,
//! for the next pages of the destination, one of:
//!
//! - consecutive pool pages from a start index;
//! - one pool page, repeated over every page of the range;
//! - no page (unmapped);
//! - leave these pages as they are.
//!
//! Pages are 64 KiB, or 2 MiB with the copy's 2 MiB flag. Registering locks the pool's
//! physical pages until it is unregistered; using a pool that is not registered is an
//! error of the copy; the title keeps the pool's pages mapped for as long as copied
//! mappings use them (a copy takes no reference). On the console a copy changes only the
//! GPU's page tables, at its place on the queue (the pipeline drained before, the GPU's
//! address cache after); the CPU's mappings stay as they were. Titles stream textures
//! this way: pool pages filled, then mapped into a reserved range a placed (tiled)
//! resource covers.
//!
//! **Here** the pool's reservation and its physical pages reach `mem` as the HLE maps
//! them (`xmem`'s views of the pages' sections). A copy is checked as the console checks
//! it, then made with `xmem`'s page aliasing (`map_aliases`): every destination page
//! shows the pool page's section through a view of its own, and `mem` is told of each
//! view, so the aliasing is per physical page, as `mem` models it. A copy that names a
//! pool page with no physical page behind it changes nothing and is logged.
//!
//! **Shortcut, until `mem` has a GPU view of its own**: the copy is made when the title
//! calls it, for the CPU and the GPU alike, not at its place on the queue. Work submitted
//! before it that the card has not run yet sees the new pages, and the CPU sees them too.
//! (`VIctory` takes the same shortcut.)

use std::collections::BTreeMap;
use std::sync::{Mutex, Once, PoisonError};

use vcs_gpu_front::events::{self, Event};
use vcs_res::object::{E_INVALIDARG, E_OUTOFMEMORY, HRESULT, S_OK, This};

/// 64 KiB, the pool's page unless 2 MiB pages are asked for.
pub const PAGE: u64 = 64 << 10;
/// 2 MiB pages.
pub const LARGE_PAGE: u64 = 2 << 20;

/// The copy's flag for 2 MiB pages (the other flag, no hazard, only spares a drain).
const COPY_2MB_PAGES: u32 = 2;
/// The registration's flag for 2 MiB pages.
const POOL_2MB_PAGES: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pool {
    at: u64,
    bytes: u64,
}

struct Pools {
    last: usize,
    live: BTreeMap<usize, Pool>,
}

/// Live registrations by handle. Handles are never given twice, so a late unregistration
/// cannot take a newer pool at the same address.
static POOLS: Mutex<Pools> = Mutex::new(Pools { last: 0, live: BTreeMap::new() });

fn pools() -> std::sync::MutexGuard<'static, Pools> {
    POOLS.lock().unwrap_or_else(PoisonError::into_inner)
}

fn register_pool(at: u64, pages: u32, page: u64, out: *mut usize) -> HRESULT {
    if out.is_null() || pages == 0 || !at.is_multiple_of(PAGE) {
        tracing::warn!(at = format_args!("{at:#x}"), pages, "a page pool the console would refuse");
        return E_INVALIDARG;
    }
    let bytes = u64::from(pages) * page;
    let mut p = pools();
    let Some(handle) = p.last.checked_add(1) else {
        return E_OUTOFMEMORY;
    };
    p.last = handle;
    p.live.insert(handle, Pool { at, bytes });
    tracing::info!(at = format_args!("{at:#x}"), pages, page, handle, "page pool registered");
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(handle) };
    S_OK
}

/// Device method `RegisterPagePoolX(address, pages, handle out)`: 64 KiB pages.
pub extern "system" fn register(_: This, at: u64, pages: u32, out: *mut usize) -> HRESULT {
    register_pool(at, pages, PAGE, out)
}

/// Device method `RegisterPagePool2X(address, pages, flags, handle out)`: flag 1 for
/// 2 MiB pages.
pub extern "system" fn register2(_: This, at: u64, pages: u32, flags: u32, out: *mut usize) -> HRESULT {
    let page = if flags & POOL_2MB_PAGES != 0 { LARGE_PAGE } else { PAGE };
    register_pool(at, pages, page, out)
}

/// Device method `UnregisterPagePoolX(handle)`.
pub extern "system" fn unregister(_: This, handle: usize) -> HRESULT {
    match pools().live.remove(&handle) {
        Some(pool) => {
            tracing::debug!(at = format_args!("{:#x}", pool.at), handle, "page pool unregistered");
            S_OK
        }
        None => E_INVALIDARG,
    }
}

/// Whether `[at, at + bytes)` lies in one registered pool.
fn registered(at: u64, bytes: u64) -> bool {
    let end = at.checked_add(bytes);
    pools().live.values().any(|p| p.at <= at && end.is_some_and(|e| e <= p.at + p.bytes))
}

/// `D3D12XBOX_PAGE_MAPPING_RANGE`: type, first pool page, page count.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub kind: u32,
    pub start: u32,
    pub count: u32,
}

/// `D3D12XBOX_PAGE_MAPPING_BATCH`: destination, range count, ranges.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    pub destination: u64,
    pub count: u32,
    pub ranges: *const Range,
}

const INCREMENTING: u32 = 0;
const CONSTANT: u32 = 1;
const NULL_PAGES: u32 = 2;
const SKIP: u32 = 3;

/// Why the console would refuse a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A destination not on a page boundary.
    Destination(u64),
    /// Ranges take pool pages but no pool (or a misaligned one) is given.
    NoPool,
    /// The pool given is not (or not wholly) registered.
    NotRegistered(u64),
    /// A range reaches past the pool's pages.
    PastPool { start: u32, count: u32 },
    /// A range type the console does not have.
    Kind(u32),
}

/// The views a copy makes, in order: `(to, from, bytes)`, `from` 0 to unmap. The pool is
/// `pool_pages` pages at `pool`; `registered` says whether a span lies in a registered
/// pool.
pub fn plan(
    batches: &[(u64, &[Range])],
    pool: u64,
    pool_pages: u32,
    flags: u32,
    registered: impl Fn(u64, u64) -> bool,
) -> Result<Vec<(u64, u64, u64)>, Refusal> {
    let page = if flags & COPY_2MB_PAGES != 0 { LARGE_PAGE } else { PAGE };
    let uses_pool = batches.iter().flat_map(|b| b.1).any(|r| matches!(r.kind, INCREMENTING | CONSTANT));
    if uses_pool {
        if pool == 0 || pool_pages == 0 || !pool.is_multiple_of(PAGE) {
            return Err(Refusal::NoPool);
        }
        if !registered(pool, u64::from(pool_pages) * page) {
            return Err(Refusal::NotRegistered(pool));
        }
    }
    let mut out = Vec::new();
    for &(destination, ranges) in batches {
        if !destination.is_multiple_of(PAGE) {
            return Err(Refusal::Destination(destination));
        }
        let mut at = destination;
        for r in ranges {
            let bytes = u64::from(r.count) * page;
            let source = pool + u64::from(r.start) * page;
            let fits = |n: u32| r.start.checked_add(n).is_some_and(|end| end <= pool_pages);
            match r.kind {
                INCREMENTING if fits(r.count) => {
                    if bytes > 0 {
                        out.push((at, source, bytes));
                    }
                }
                CONSTANT if r.count == 0 || fits(1) => {
                    out.extend((0..u64::from(r.count)).map(|k| (at + k * page, source, page)));
                }
                NULL_PAGES => {
                    if bytes > 0 {
                        out.push((at, 0, bytes));
                    }
                }
                SKIP => {}
                INCREMENTING | CONSTANT => {
                    return Err(Refusal::PastPool { start: r.start, count: r.count });
                }
                other => return Err(Refusal::Kind(other)),
            }
            at += bytes;
        }
    }
    Ok(out)
}

/// The mapper of the views a copy makes: `xmem`'s page aliasing (tests: a recorder).
fn map(views: &[(u64, u64, u64)]) -> bool {
    #[cfg(not(test))]
    return vcs_hle::modules::xmem::map_aliases(views);
    #[cfg(test)]
    return tests::record(views);
}

/// Checks and makes a copy (the module's documentation); `queue_kind` is the queue's
/// D3D12 type.
pub fn copy(queue_kind: u32, batches: &[(u64, &[Range])], pool: u64, pool_pages: u32, flags: u32) -> HRESULT {
    const COMPUTE: u32 = 2;
    if queue_kind == COMPUTE {
        static SAID: Once = Once::new();
        events::note(Event::PageRefused, 1);
        SAID.call_once(|| tracing::warn!("a page-mapping copy on a compute queue, which the console refuses (first of them)"));
        return E_INVALIDARG;
    }
    let views = match plan(batches, pool, pool_pages, flags, registered) {
        Ok(views) => views,
        Err(refusal) => {
            static SAID: Once = Once::new();
            events::note(Event::PageRefused, 1);
            SAID.call_once(|| tracing::warn!(?refusal, pool = format_args!("{pool:#x}"), pool_pages, "a page-mapping copy the console refuses (first of them)"));
            return E_INVALIDARG;
        }
    };
    // The GPU-event census (`vcs_gpu_front::events`): the ranges of a copy made, and
    // the pages it changes.
    events::note(Event::PageRange, batches.iter().map(|(_, r)| r.len() as u64).sum());
    events::note(Event::PageChanged, views.iter().map(|&(_, _, bytes)| bytes / PAGE).sum());
    if !views.is_empty() && !map(&views) {
        static SAID: Once = Once::new();
        SAID.call_once(|| {
            tracing::warn!(pool = format_args!("{pool:#x}"), "a page-mapping copy from a pool page with no physical page: nothing changed (first of them)");
        });
    }
    S_OK
}

/// The ranges of a batch from the title's pointer (none for a null one).
pub fn ranges<'a>(ranges: *const Range, count: u32) -> &'a [Range] {
    if ranges.is_null() || count == 0 {
        &[]
    } else {
        // SAFETY: the title passes `count` ranges.
        unsafe { std::slice::from_raw_parts(ranges, count as usize) }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;

    use super::*;

    thread_local! {
        static MAPPED: RefCell<Vec<(u64, u64, u64)>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) fn record(views: &[(u64, u64, u64)]) -> bool {
        MAPPED.with(|m| m.borrow_mut().extend_from_slice(views));
        true
    }

    pub(crate) fn mapped() -> Vec<(u64, u64, u64)> {
        MAPPED.with(|m| std::mem::take(&mut *m.borrow_mut()))
    }

    const fn r(kind: u32, start: u32, count: u32) -> Range {
        Range { kind, start, count }
    }

    /// Registration checks its arguments, gives a new handle each time, and a handle is
    /// unregistered once.
    #[test]
    fn pools_register_and_unregister_once() {
        let mut a = 0usize;
        let mut b = 0usize;
        assert_eq!(register(std::ptr::null(), 0x10_0000_0000, 4, &mut a), S_OK);
        assert_eq!(register2(std::ptr::null(), 0x10_0000_0000, 4, POOL_2MB_PAGES, &mut b), S_OK);
        assert!(a != 0 && b != 0 && a != b);
        assert!(registered(0x10_0000_0000 + 4 * LARGE_PAGE - PAGE, PAGE), "the 2 MiB pool reaches further");
        assert_eq!(unregister(std::ptr::null(), b), S_OK);
        assert!(!registered(0x10_0000_0000 + 4 * PAGE, PAGE));
        assert_eq!(unregister(std::ptr::null(), b), E_INVALIDARG);
        assert_eq!(unregister(std::ptr::null(), a), S_OK);
        assert_eq!(register(std::ptr::null(), 0x10_0000_0000, 0, &mut a), E_INVALIDARG);
        assert_eq!(register(std::ptr::null(), 0x10_0000_1000, 1, &mut a), E_INVALIDARG);
        assert_eq!(register(std::ptr::null(), 0x10_0000_0000, 1, std::ptr::null_mut()), E_INVALIDARG);
    }

    /// Each range type as the console reads it: consecutive pool pages, one page over
    /// every page, unmapped pages, pages left alone (the destination still moves on).
    #[test]
    fn ranges_become_views_in_order() {
        let pool = 0x20_0000_0000;
        let ranges = [r(INCREMENTING, 2, 3), r(SKIP, 0, 1), r(CONSTANT, 7, 2), r(NULL_PAGES, 0, 2)];
        let views = plan(&[(0x30_0000_0000, &ranges)], pool, 8, 0, |_, _| true).unwrap();
        let d = 0x30_0000_0000;
        assert_eq!(
            views,
            vec![
                (d, pool + 2 * PAGE, 3 * PAGE),
                (d + 4 * PAGE, pool + 7 * PAGE, PAGE),
                (d + 5 * PAGE, pool + 7 * PAGE, PAGE),
                (d + 6 * PAGE, 0, 2 * PAGE),
            ]
        );
        // With the 2 MiB flag every count is of 2 MiB pages.
        let views = plan(&[(0x30_0000_0000, &[r(INCREMENTING, 1, 1)])], pool, 2, COPY_2MB_PAGES, |_, _| true).unwrap();
        assert_eq!(views, vec![(d, pool + LARGE_PAGE, LARGE_PAGE)]);
    }

    /// What the console refuses: a range past the pool, an unknown type, a misaligned
    /// destination, pool pages with no pool or an unregistered one. Unmapping alone needs
    /// no pool.
    #[test]
    fn copies_the_console_refuses_change_nothing() {
        let pool = 0x20_0000_0000;
        let yes = |_: u64, _: u64| true;
        let d = 0x30_0000_0000;
        assert_eq!(plan(&[(d, &[r(INCREMENTING, 6, 3)])], pool, 8, 0, yes), Err(Refusal::PastPool { start: 6, count: 3 }));
        assert_eq!(plan(&[(d, &[r(CONSTANT, 8, 1)])], pool, 8, 0, yes), Err(Refusal::PastPool { start: 8, count: 1 }));
        assert_eq!(plan(&[(d, &[r(9, 0, 1)])], pool, 8, 0, yes), Err(Refusal::Kind(9)));
        assert_eq!(plan(&[(d + 0x1000, &[r(NULL_PAGES, 0, 1)])], 0, 0, 0, yes), Err(Refusal::Destination(d + 0x1000)));
        assert_eq!(plan(&[(d, &[r(INCREMENTING, 0, 1)])], 0, 0, 0, yes), Err(Refusal::NoPool));
        assert_eq!(plan(&[(d, &[r(INCREMENTING, 0, 1)])], pool, 8, 0, |_, _| false), Err(Refusal::NotRegistered(pool)));
        assert_eq!(plan(&[(d, &[r(NULL_PAGES, 0, 1)])], 0, 0, 0, |_, _| false), Ok(vec![(d, 0, PAGE)]));
    }

    /// A copy from a registered pool reaches the mapper; on a compute queue, or from a
    /// pool never registered, it is refused and nothing is mapped.
    #[test]
    fn copies_from_registered_pools_reach_the_mapper() {
        let pool = 0x40_0000_0000;
        let d = 0x50_0000_0000;
        let ranges = [r(INCREMENTING, 0, 2)];
        assert_eq!(copy(0, &[(d, &ranges)], pool, 4, 0), E_INVALIDARG, "not registered yet");
        let mut h = 0usize;
        assert_eq!(register(std::ptr::null(), pool, 4, &mut h), S_OK);
        assert_eq!(copy(2, &[(d, &ranges)], pool, 4, 0), E_INVALIDARG, "compute queues cannot");
        assert!(mapped().is_empty());
        assert_eq!(copy(3, &[(d, &ranges)], pool, 4, 0), S_OK);
        assert_eq!(mapped(), vec![(d, pool, 2 * PAGE)]);
        assert_eq!(unregister(std::ptr::null(), h), S_OK);
    }
}
