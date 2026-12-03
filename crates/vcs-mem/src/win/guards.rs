//! [`Guards`] on Windows: `VirtualProtect` over each view, write-watch with reset.
//!
//! - **Guards** are set per 4 KiB page (the OS's unit) over the span `mem` names. The
//!   page's own protection (the title's) is kept in the lock-free [`table`] before the
//!   guard goes on, so the fault handler can give it back without asking anyone, and so
//!   can [`Guards::set_guard`] with [`Guard::Open`]. A read-only guard keeps the page's
//!   caching and execute rights and takes only its write right; a no-access guard takes
//!   everything.
//! - **The own protection stays known while the page is open** ([`Entry::Open`]), so a
//!   guard put back is one `VirtualProtect` per run of pages alike, with no question to
//!   the OS. `VirtualQuery` walks the pages after the one asked about to report the
//!   region's size, so its cost grows with the allocation (about 200 µs a page in a
//!   256 MB one, `docs/faults-2026-12-01.md`): the OS is asked only about pages the table
//!   knows nothing of, once per region of pages alike. What is kept is forgotten when the
//!   page may show other memory ([`Guards::forget`], from `mem` when it unmaps).
//! - **The title changing a protection** (the HLE's `VirtualProtect`) replaces our guard
//!   with the title's protection. The HLE then calls [`title_protected`], which keeps the
//!   new protection as the page's own (open pages too) and puts the guard back on top.
//!   Before its call it asks [`own_protection`] for the old protection to report to the
//!   title: the OS reports our guard's.
//! - **Write-watch** works only on memory allocated with it, and only through the
//!   address it was allocated at; [`Guards::start_watch`] asks the OS once and says
//!   whether it watches there. [`Guards::take_written`] resets what it reports.
//!
//! What this does not do yet (said where it matters): our own landings written into a
//! write-watched page are reported as writes ([`super::title::ProcessTitle`]), and a
//! title that asks for its own write-watch on a range `mem` watches loses the writes
//! `mem`'s reset took (both share the OS's one record per page).

use std::ffi::c_void;

use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualProtect, VirtualQuery,
};

use super::table::{self, Entry};
use crate::guard::{Guard, Guards, OS_PAGE};
use crate::span::Span;

const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_WRITECOPY: u32 = 0x08;
const PAGE_EXECUTE: u32 = 0x10;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
const PAGE_GUARD: u32 = 0x100;
const PAGE_NOCACHE: u32 = 0x200;
const PAGE_WRITECOMBINE: u32 = 0x400;
const WRITE_WATCH_FLAG_RESET: u32 = 1;

/// An access, as an access violation names it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Access {
    Read,
    Write,
    Execute,
}

impl Access {
    /// From an access violation's first parameter (0 read, 1 write, 8 execute).
    #[must_use]
    pub const fn from_code(code: usize) -> Self {
        match code {
            1 => Self::Write,
            8 => Self::Execute,
            _ => Self::Read,
        }
    }
}

/// Whether a page protection allows `access`.
#[must_use]
pub const fn allows(protect: u32, access: Access) -> bool {
    if protect & PAGE_GUARD != 0 {
        return false;
    }
    let base = protect & 0xff;
    match access {
        Access::Read => !matches!(base, 0 | PAGE_NOACCESS),
        Access::Write => matches!(
            base,
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        ),
        Access::Execute => matches!(
            base,
            PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        ),
    }
}

/// `protect` without its write right (caching and execute kept).
#[must_use]
pub const fn without_write(protect: u32) -> u32 {
    let modifiers = protect & (PAGE_NOCACHE | PAGE_WRITECOMBINE);
    let base = match protect & 0xff {
        PAGE_READWRITE | PAGE_WRITECOPY => PAGE_READONLY,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => PAGE_EXECUTE_READ,
        other => other,
    };
    base | modifiers
}

/// The protection a guard puts over a page whose own is `own`.
const fn guarded(own: u32, guard: Guard) -> u32 {
    match guard {
        Guard::Open => own,
        Guard::ReadOnly => without_write(own),
        Guard::NoAccess => PAGE_NOACCESS,
    }
}

const fn entry(own: u32, guard: Guard, head: bool) -> Entry {
    match guard {
        Guard::Open => Entry::Open(own),
        Guard::ReadOnly => Entry::ReadOnly { own, head },
        Guard::NoAccess => Entry::NoAccess(own),
    }
}

/// The protection on a page now, as its entry says; `None` where it does not say.
const fn on_page(e: Entry) -> Option<u32> {
    match e {
        Entry::Open(own) => Some(own),
        Entry::ReadOnly { own, .. } => Some(without_write(own)),
        Entry::NoAccess(_) => Some(PAGE_NOACCESS),
        Entry::Free | Entry::Opening(_) => None,
    }
}

/// The entry of `page` once no fault handler is opening it (that takes a few µs).
fn settled(page: u64) -> Entry {
    loop {
        match table::get(page) {
            Entry::Opening(_) => std::thread::yield_now(),
            e => return e,
        }
    }
}

/// The protection of the page at `at` now (`None` if it is not committed), and the end of
/// the pages from it that are alike: one `VirtualQuery`.
fn region_now(at: u64) -> (Option<u32>, u64) {
    let start = std::time::Instant::now();
    let next = (at & !(OS_PAGE - 1)) + OS_PAGE;
    // SAFETY: plain data the query fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of its size; any address may be asked about.
    let n = unsafe { VirtualQuery(at as *const c_void, &raw mut info, size_of_val(&info)) };
    let region = if n == 0 { 0 } else { info.RegionSize as u64 };
    stats::query(start.elapsed(), region);
    if n == 0 {
        return (None, next);
    }
    let end = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64);
    ((info.State == MEM_COMMIT).then_some(info.Protect), end.max(next))
}

/// Pages from a page asked about that are noted with its protection (`Open`, nothing of
/// ours there): the OS's answer covers its whole region of pages alike, and a guard put
/// on a page next to it later then needs no question. At most this many bytes.
const SEED_BYTES: u64 = 16 << 20;

/// The protection of `page`, never seen: asked of the OS (through `asked`), and noted for
/// the rest of its region of pages alike, up to [`SEED_BYTES`], where nothing is noted
/// yet. The question costs in proportion to the region's size (a page-table walk), and
/// a block was asked about for each guard put on: thousands of questions over the same
/// large allocations held `mem`'s lock in a loading boot.
fn asked_and_seeded(page: u64, asked: &mut Asked) -> Option<u32> {
    let cached = asked.0.is_some_and(|(_, end)| page < end);
    let own = asked.at(page)?;
    if cached {
        return Some(own);
    }
    let end = asked.0.map_or(page, |(_, end)| end).min(page.saturating_add(SEED_BYTES));
    let mut seeded = 0;
    for p in (page + OS_PAGE..end).step_by(OS_PAGE as usize) {
        // Only where nothing is noted (no handler claims a page with no entry).
        if table::get(p) == Entry::Free {
            table::set(p, Entry::Open(own));
            seeded += 1;
        }
    }
    stats::seeded(seeded);
    Some(own)
}

/// What guards cost the OS, for the run's 5-second line ([`take_stats`]).
pub mod stats {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    static CALLS: AtomicU64 = AtomicU64::new(0);
    static PAGES: AtomicU64 = AtomicU64::new(0);
    static QUERIES: AtomicU64 = AtomicU64::new(0);
    static QUERY_NS: AtomicU64 = AtomicU64::new(0);
    static QUERY_LONGEST_NS: AtomicU64 = AtomicU64::new(0);
    static REGION_BYTES: AtomicU64 = AtomicU64::new(0);
    static REGION_LARGEST: AtomicU64 = AtomicU64::new(0);
    static SEEDED: AtomicU64 = AtomicU64::new(0);

    /// Since the last [`take`]: guard calls and their pages; questions to the OS about a
    /// page's protection, their time and the longest, the bytes of the regions they
    /// answered for and the largest; pages noted from an answer.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct GuardStats {
        pub calls: u64,
        pub pages: u64,
        pub queries: u64,
        pub query_ms: u64,
        pub query_longest_us: u64,
        pub region_mib: u64,
        pub region_largest_mib: u64,
        pub seeded_pages: u64,
    }

    pub(super) fn call(pages: u64) {
        CALLS.fetch_add(1, Ordering::Relaxed);
        PAGES.fetch_add(pages, Ordering::Relaxed);
    }

    pub(super) fn query(took: Duration, region: u64) {
        let ns = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        QUERIES.fetch_add(1, Ordering::Relaxed);
        QUERY_NS.fetch_add(ns, Ordering::Relaxed);
        QUERY_LONGEST_NS.fetch_max(ns, Ordering::Relaxed);
        REGION_BYTES.fetch_add(region, Ordering::Relaxed);
        REGION_LARGEST.fetch_max(region, Ordering::Relaxed);
    }

    pub(super) fn seeded(pages: u64) {
        SEEDED.fetch_add(pages, Ordering::Relaxed);
    }

    /// The counts since the last call.
    #[must_use]
    pub fn take() -> GuardStats {
        let t = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
        GuardStats {
            calls: t(&CALLS),
            pages: t(&PAGES),
            queries: t(&QUERIES),
            query_ms: t(&QUERY_NS) / 1_000_000,
            query_longest_us: t(&QUERY_LONGEST_NS) / 1_000,
            region_mib: t(&REGION_BYTES) >> 20,
            region_largest_mib: t(&REGION_LARGEST) >> 20,
            seeded_pages: t(&SEEDED),
        }
    }
}

/// The protection of the committed page at `at` now; `None` if it is not committed.
pub(super) fn protection_now(at: u64) -> Option<u32> {
    region_now(at).0
}

/// The protection now of pages walked upwards, asking the OS once per region of pages
/// alike.
#[derive(Default)]
struct Asked(Option<(Option<u32>, u64)>);

impl Asked {
    fn at(&mut self, page: u64) -> Option<u32> {
        match self.0 {
            Some((p, end)) if page < end => p,
            _ => {
                let r = region_now(page);
                self.0 = Some(r);
                r.0
            }
        }
    }
}

/// The protection of the page at `at` now: from the table where it says, else from the
/// OS (`None` if it is not committed); and whether the OS was asked.
pub(super) fn protection_of_asked(at: u64) -> (Option<u32>, bool) {
    match on_page(settled(at & !(OS_PAGE - 1))) {
        Some(p) => (Some(p), false),
        None => (protection_now(at), true),
    }
}

/// The page's own protection at `at` if a guard of ours is over it: the old protection the
/// title's `VirtualProtect` there reports, in place of our guard's (which the OS reports).
/// `None` where no guard of ours is.
#[must_use]
pub fn own_protection(at: u64) -> Option<u32> {
    let e = table::get(at & !(OS_PAGE - 1));
    if e.guarded() { e.own() } else { None }
}

/// Gives `[at, at + len)` the protection `protect`; whether the OS did.
#[track_caller]
pub(super) fn protect(at: u64, len: u64, protect: u32) -> bool {
    let mut old = 0;
    // SAFETY: changes only the protection of pages of this process that `mem` was told
    // are the title's.
    let done = unsafe { VirtualProtect(at as *const c_void, len as usize, protect, &raw mut old) != 0 };
    let kind = if done { super::ring::Kind::Protect } else { super::ring::Kind::Refused };
    super::ring::record(kind, at, len, protect, std::panic::Location::caller());
    done
}

/// Pages of `va`, rounded out to whole pages.
fn pages(va: Span) -> impl Iterator<Item = u64> {
    let start = va.start & !(OS_PAGE - 1);
    let end = va.end.div_ceil(OS_PAGE) * OS_PAGE;
    (start..end).step_by(OS_PAGE as usize)
}

/// Runs of pages to protect alike: `(first page, pages, protection)`.
#[derive(Default)]
struct Runs(Vec<(u64, u64, u32)>);

impl Runs {
    fn push(&mut self, page: u64, protect: u32) {
        if let Some((at, n, p)) = self.0.last_mut()
            && *p == protect
            && *at + *n * OS_PAGE == page
        {
            *n += 1;
            return;
        }
        self.0.push((page, 1, protect));
    }

    /// Protects each run; the pages the OS refused. A run the OS refuses whole (it may
    /// reach over two allocations) is tried again page by page.
    fn apply(self) -> u64 {
        let mut refused = 0;
        for (at, n, p) in self.0 {
            if protect(at, n * OS_PAGE, p) {
                continue;
            }
            refused += (0..n).filter(|i| n == 1 || !protect(at + i * OS_PAGE, OS_PAGE, p)).count() as u64;
        }
        refused
    }
}

/// [`Guards`] on the OS (module documentation).
#[derive(Debug, Default)]
pub struct WinGuards {
    /// Guard calls made, and pages the OS refused to protect.
    pub guard_calls: u64,
    pub refused_pages: u64,
}

/// Changes the entry of `page` from `now` (as seen once no opening was under way) to
/// what `make` says of the entry then, by compare and swap: a fault handler's claim since
/// is never overwritten; it is waited out and `make` asked again of what it left. `None`
/// from `make`: nothing to change. The entry changed from and to.
fn swap_from_seen(page: u64, mut now: Entry, mut make: impl FnMut(Entry) -> Option<Entry>) -> Option<(Entry, Entry)> {
    loop {
        let new = make(now)?;
        #[cfg(test)]
        hooks::before_swap(page);
        if now == Entry::Free {
            // No handler claims a page with no entry.
            table::set(page, new);
        } else if !table::replace(page, now, new) {
            now = settled(page);
            continue;
        }
        return Some((now, new));
    }
}

/// After a run's protection changed: each page of `changed` whose entry is no longer what
/// was noted was opened by a fault handler meanwhile, and gets its own protection back.
/// A handler claims before it changes the protection, so if its change came before the
/// run's (which then closed the page over it), its claim or what it left is seen here; if
/// after, its own protection is the last word, as its entry says.
fn reopen_opened(changed: &[(u64, Entry)]) {
    for &(page, noted) in changed {
        if table::get(page) == noted {
            continue;
        }
        if let Entry::Open(own) = settled(page) {
            protect(page, OS_PAGE, own);
        }
    }
}

/// Guard changes under way, for the fault handler: what it sees of a page (the table,
/// then the OS, then the table) is one moment of it only if no change of ours over that
/// page was under way or began meanwhile. A change can take a page's guard off and put it
/// back, or put one on and take it off, between two of the handler's looks, and the entry
/// reads the same at both ends (it has no room for a version): the handler, with no guard
/// in the table and the OS closing the page, then took the title's write for the title's
/// own fault and passed it on.
///
/// Counted per 64 KiB block, in [`STRIPES`] pairs of counts a block shares with the blocks
/// a multiple of `STRIPES` away: a fault waits only for changes over its own block (and
/// the rare one sharing its stripe), never for the core busy elsewhere. A change bumps
/// the counts of each stripe its span reaches, once per call (two atomics for one block,
/// every stripe for a span of `STRIPES` blocks or more).
pub(super) mod changes {
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::span::Span;

    /// Pairs of counts.
    pub(crate) const STRIPES: usize = 1024;
    const BLOCK_SHIFT: u32 = 16;

    static BEGUN: [AtomicU64; STRIPES] = [const { AtomicU64::new(0) }; STRIPES];
    static ENDED: [AtomicU64; STRIPES] = [const { AtomicU64::new(0) }; STRIPES];

    thread_local! {
        /// Changes under way on this thread: its own faults never wait for them.
        static MINE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    const fn stripe(block: u64) -> usize {
        (block % STRIPES as u64) as usize
    }

    /// A change of guards under way, until dropped (on the thread that began it): the
    /// stripes from `first`'s, `n` of them.
    pub(crate) struct Changing {
        first: u64,
        n: u64,
        _here: std::marker::PhantomData<*const ()>,
    }

    impl Changing {
        fn each(&self, f: impl Fn(usize)) {
            for b in self.first..self.first + self.n {
                f(stripe(b));
            }
        }
    }

    impl Drop for Changing {
        fn drop(&mut self) {
            self.each(|s| {
                ENDED[s].fetch_add(1, Ordering::SeqCst);
            });
            MINE.set(MINE.get() - 1);
        }
    }

    /// Begins a change over `va`: before the first entry or protection it changes.
    pub(crate) fn begin(va: Span) -> Changing {
        let (first, n) = if va.is_empty() {
            (0, 0)
        } else {
            let first = va.start >> BLOCK_SHIFT;
            (first, ((va.end - 1) >> BLOCK_SHIFT).saturating_sub(first).saturating_add(1).min(STRIPES as u64))
        };
        MINE.set(MINE.get() + 1);
        let c = Changing { first, n, _here: std::marker::PhantomData };
        c.each(|s| {
            BEGUN[s].fetch_add(1, Ordering::SeqCst);
        });
        c
    }

    /// Whether this thread has a change under way.
    pub(crate) fn mine() -> bool {
        MINE.get() != 0
    }

    /// The counts of `at`'s stripe now (begun, ended), read before a look.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(crate) struct Seen(u64, u64);

    pub(crate) fn seen(at: u64) -> Seen {
        let s = stripe(at >> BLOCK_SHIFT);
        // Ended first: a change ended after this read and begun before the next is seen as
        // under way (begun > ended), never as none.
        let ended = ENDED[s].load(Ordering::SeqCst);
        Seen(BEGUN[s].load(Ordering::SeqCst), ended)
    }

    /// Whether no change over `at`'s stripe was under way at `before` and none began since.
    pub(crate) fn quiet_since(at: u64, before: Seen) -> bool {
        let Seen(begun, ended) = before;
        begun == ended && seen(at) == before
    }
}

/// Test hooks: a fault handler acting between two steps of ours.
#[cfg(test)]
pub(crate) mod hooks {
    use std::cell::RefCell;

    /// What runs before a swap.
    pub(crate) type Hook = Box<dyn FnMut(u64)>;

    thread_local! {
        static BEFORE_SWAP: RefCell<Option<Hook>> = RefCell::new(None);
    }

    /// Runs `f` with the page before each compare and swap of an entry on this thread,
    /// until `None`.
    pub(crate) fn before_swap_do(f: Option<Hook>) {
        BEFORE_SWAP.with(|h| *h.borrow_mut() = f);
    }

    pub(super) fn before_swap(page: u64) {
        let taken = BEFORE_SWAP.with(|h| h.borrow_mut().take());
        if let Some(mut f) = taken {
            f(page);
            BEFORE_SWAP.with(|h| {
                let mut h = h.borrow_mut();
                if h.is_none() {
                    *h = Some(f);
                }
            });
        }
    }
}

impl WinGuards {
    /// [`Guards::set_guard`], with `between` run after the table is told and before the
    /// OS's protection changes (for tests: a fault handler opening a page there).
    ///
    /// A fault handler opens a read-only guard with no lock: it claims the entry
    /// (`ReadOnly` to `Opening`), gives the page its own protection, then notes it `Open`.
    /// Two rules keep a guard put on or lifted here from undoing that:
    /// - **An entry is only changed from what it was seen to be** (compare and swap, after
    ///   any opening under way has ended). Writing it plainly could overwrite a handler's
    ///   `Opening`; the handler would then note `Open` over whatever came next.
    /// - **After the protection changes, each page changed is looked at again**: one whose
    ///   entry is no longer the guard put here was opened by a handler meanwhile, and its
    ///   own protection is given back. A handler's claim comes before its protection
    ///   change, so if that change came before this one (which then closed the page over
    ///   it), the claim is seen here, waited out, and the page reopened; if it came after,
    ///   the handler's own protection is the last word, as its entry says.
    pub(crate) fn set_guard_between(&mut self, va: Span, guard: Guard, between: &mut dyn FnMut()) {
        let _changing = changes::begin(va);
        self.guard_calls += 1;
        stats::call(va.len().div_ceil(OS_PAGE));
        let mut runs = Runs::default();
        let mut asked = Asked::default();
        let mut opened = Vec::new();
        // Pages guarded here whose protection changes, with the entry noted: looked at again
        // once it has.
        let mut changed: Vec<(u64, Entry)> = Vec::new();
        let mut head = true;
        for page in pages(va) {
            let now = settled(page);
            let mut own = None;
            let swapped = swap_from_seen(page, now, |e| {
                own = match e.own() {
                    Some(own) => Some(own),
                    // Nothing of ours there: nothing to lift.
                    None if guard == Guard::Open => None,
                    // Never seen: its protection now is its own.
                    None => asked_and_seeded(page, &mut asked),
                };
                // A lift notes the page open after the protection changes (below).
                if guard == Guard::Open {
                    return None;
                }
                // Noted before the protection changes, so a fault right after it is known
                // as ours.
                own.map(|o| entry(o, guard, head))
            });
            let Some(own) = own else { continue };
            let seen = swapped.map_or(now, |(seen, _)| seen);
            let want = guarded(own, guard);
            if guard == Guard::Open {
                // Back to its own protection first, then noted open: a fault in between
                // finds the guard and opens the page itself.
                opened.push((page, own));
            } else {
                head = false;
            }
            if on_page(seen) != Some(want) {
                runs.push(page, want);
                if let Some((_, noted)) = swapped {
                    changed.push((page, noted));
                }
            }
        }
        between();
        self.refused_pages += runs.apply();
        reopen_opened(&changed);
        for (page, own) in opened {
            // Noted open unless a handler is opening it (it notes it open itself) or has.
            loop {
                match table::get(page) {
                    Entry::Opening(_) => std::thread::yield_now(),
                    e @ (Entry::ReadOnly { .. } | Entry::NoAccess(_)) => {
                        if table::replace(page, e, Entry::Open(own)) {
                            break;
                        }
                    }
                    Entry::Free | Entry::Open(_) => break,
                }
            }
        }
    }

    #[must_use]
    pub fn new() -> Self {
        super::handler::install();
        Self::default()
    }
}

impl Guards for WinGuards {
    fn set_guard(&mut self, va: Span, guard: Guard) {
        self.set_guard_between(va, guard, &mut || {});
    }

    fn forget(&mut self, va: Span) {
        for page in pages(va) {
            table::forget_open(page);
        }
    }

    fn opened_under_guard(&mut self, at: u64) -> bool {
        matches!(table::get(at & !(OS_PAGE - 1)), Entry::Open(_) | Entry::Opening(_))
    }

    fn explain(&mut self, at: u64) -> String {
        let page = at & !(OS_PAGE - 1);
        // SAFETY: plain data, filled by the call below.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: an out pointer of the right size; any address may be asked about.
        let n = unsafe { VirtualQuery(page as *const c_void, &raw mut info, size_of_val(&info)) };
        let os = if n == 0 {
            "the system does not say".to_owned()
        } else {
            format!("protect {:#x} state {:#x} type {:#x}", info.Protect, info.State, info.Type)
        };
        // What our code did to the page, oldest first (as far as the ring still holds it).
        super::ring::dump(page);
        format!("{os}; table {:?}", table::get(page))
    }

    fn start_watch(&mut self, va: Span) -> bool {
        if va.is_empty() {
            return false;
        }
        let mut one: *mut c_void = std::ptr::null_mut();
        let mut count: usize = 1;
        let mut granularity: u32 = 0;
        // SAFETY: out pointers of the right types; the OS refuses memory it does not watch.
        let r = unsafe {
            GetWriteWatch(
                0,
                va.start as *const c_void,
                va.len() as usize,
                &raw mut one,
                &raw mut count,
                &raw mut granularity,
            )
        };
        r == 0
    }

    fn stop_watch(&mut self, _va: Span) {
        // The OS forgets a range's watch when it is freed; nothing to undo before.
    }

    fn take_written(&mut self, va: Span) -> Vec<Span> {
        if va.is_empty() {
            return Vec::new();
        }
        let start = va.start & !(OS_PAGE - 1);
        let end = va.end.div_ceil(OS_PAGE) * OS_PAGE;
        // One slot per page: a reset applies to what was reported, so none may be left out.
        let mut found: Vec<*mut c_void> = vec![std::ptr::null_mut(); ((end - start) / OS_PAGE) as usize];
        let mut count = found.len();
        let mut granularity: u32 = 0;
        // SAFETY: `found` has room for `count` addresses.
        let r = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                start as *const c_void,
                (end - start) as usize,
                found.as_mut_ptr(),
                &raw mut count,
                &raw mut granularity,
            )
        };
        if r != 0 {
            return Vec::new();
        }
        let page = u64::from(granularity.max(OS_PAGE as u32));
        let mut out: Vec<Span> = Vec::new();
        for &p in &found[..count] {
            let s = Span::new(p as u64, p as u64 + page);
            let Some(s) = s.intersect(va) else { continue };
            match out.last_mut() {
                Some(last) if last.end == s.start => last.end = s.end,
                _ => out.push(s),
            }
        }
        out
    }
}

/// The HLE mapped a view over `[at, at + len)` with the host protection `protect`: its
/// pages with nothing noted are noted open with it, so that a guard put on them later
/// asks the OS nothing (the view is a region of its own: each view cost a question when
/// first guarded). Only where nothing is noted: an entry of ours or a fault handler's
/// claim stays, and a guard put on meanwhile keeps its entry.
pub fn title_mapped(at: u64, len: u64, protect: u32) {
    let Some(va) = Span::at(at, len) else { return };
    if protect & table::PROTECT_MASK != protect || protect == 0 {
        return;
    }
    let mut seeded = 0;
    for page in pages(va) {
        if table::note_if_free(page, Entry::Open(protect)) {
            seeded += 1;
        }
    }
    stats::seeded(seeded);
}

/// The title changed the protection of `[at, at + len)` (the HLE, after its own
/// `VirtualProtect`): the pages the table knows keep the new protection as their own,
/// and guarded ones get the guard back on top. The OS is asked once per region of pages
/// alike (after the title's call, usually one).
pub fn title_protected(at: u64, len: u64) {
    let Some(va) = Span::at(at, len) else { return };
    let _changing = changes::begin(va);
    let mut runs = Runs::default();
    let mut asked = Asked::default();
    let mut changed: Vec<(u64, Entry)> = Vec::new();
    for page in pages(va) {
        let now = settled(page);
        if now == Entry::Free {
            continue;
        }
        let own = asked.at(page);
        // From the entry seen, as `set_guard` does: a fault handler's claim since is
        // waited out, never overwritten.
        let swapped = swap_from_seen(page, now, |e| {
            let Some(own) = own else { return (e != Entry::Free).then_some(Entry::Free) };
            match e {
                Entry::Open(_) => Some(Entry::Open(own)),
                Entry::ReadOnly { head, .. } => Some(Entry::ReadOnly { own, head }),
                Entry::NoAccess(_) => Some(Entry::NoAccess(own)),
                Entry::Free | Entry::Opening(_) => None,
            }
        });
        let Some((_, noted)) = swapped else { continue };
        let want = match noted {
            Entry::ReadOnly { own, .. } => guarded(own, Guard::ReadOnly),
            Entry::NoAccess(own) => guarded(own, Guard::NoAccess),
            _ => continue,
        };
        runs.push(page, want);
        changed.push((page, noted));
    }
    runs.apply();
    reopen_opened(&changed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protections_lose_only_their_write_right() {
        assert_eq!(without_write(PAGE_READWRITE), PAGE_READONLY);
        assert_eq!(without_write(PAGE_EXECUTE_READWRITE), PAGE_EXECUTE_READ);
        assert_eq!(without_write(PAGE_READWRITE | PAGE_WRITECOMBINE), PAGE_READONLY | PAGE_WRITECOMBINE);
        assert_eq!(without_write(PAGE_READONLY), PAGE_READONLY);
        assert!(allows(PAGE_READWRITE, Access::Write));
        assert!(!allows(PAGE_READONLY, Access::Write));
        assert!(allows(PAGE_READONLY, Access::Read));
        assert!(!allows(PAGE_NOACCESS, Access::Read));
        assert!(!allows(PAGE_READWRITE | PAGE_GUARD, Access::Read));
        assert!(allows(PAGE_EXECUTE_READ, Access::Execute));
        assert!(!allows(PAGE_READWRITE, Access::Execute));
        assert_eq!(Access::from_code(1), Access::Write);
        assert_eq!(Access::from_code(8), Access::Execute);
    }

    // The tests below use fresh pages of their own and forget them before they are freed
    // (the table is the process's; the OS may give the same addresses to the next test).

    use windows_sys::Win32::System::Memory::{
        MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile,
        VirtualAlloc, VirtualFree,
    };

    const PAGE: u64 = OS_PAGE;
    const BLOCK: u64 = 16 * PAGE;

    fn alloc(len: u64) -> u64 {
        // SAFETY: fresh pages of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        at as u64
    }

    fn free(os: &mut WinGuards, at: u64, len: u64) {
        os.set_guard(Span::new(at, at + len), Guard::Open);
        os.forget(Span::new(at, at + len));
        // SAFETY: pages from `alloc`.
        unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    }

    /// The title's own `VirtualProtect` and the HLE's calls around it: the old protection
    /// it reports.
    fn title_protects(at: u64, len: u64, to: u32) -> u32 {
        let ours = own_protection(at);
        let mut old = 0;
        // SAFETY: our own committed pages.
        assert_ne!(unsafe { VirtualProtect(at as *const c_void, len as usize, to, &raw mut old) }, 0);
        title_protected(at, len);
        ours.unwrap_or(old)
    }

    fn now(at: u64) -> u32 {
        protection_now(at).unwrap()
    }

    /// A fault handler's opening as the handler does it: claim, own protection, noted open.
    fn handler_opens(page: u64) -> bool {
        let Entry::ReadOnly { own, head } = table::get(page) else { return false };
        if !table::replace(page, Entry::ReadOnly { own, head }, Entry::Opening(own)) {
            return false;
        }
        protect(page, PAGE, own);
        table::set(page, Entry::Open(own));
        true
    }

    /// A handler opens a page after the guard is noted in the table and before the run's
    /// protection changes (a boot caught it: table open, OS read-only, the title's next
    /// write passed on). The page is looked at again and given its own protection back.
    #[test]
    fn a_page_a_handler_opens_before_the_run_is_protected_stays_open() {
        let mut os = WinGuards::default();
        let base = alloc(BLOCK);
        let block = Span::new(base, base + BLOCK);
        let target = base + 13 * PAGE;
        let mut opened = false;
        os.set_guard_between(block, Guard::ReadOnly, &mut || opened = handler_opens(target));
        assert!(opened, "the handler claimed the guard noted in the table");
        assert_eq!(table::get(target), Entry::Open(PAGE_READWRITE));
        assert_eq!(now(target), PAGE_READWRITE, "the run did not close it again");
        assert_eq!(now(target - PAGE), PAGE_READONLY, "the rest of the run is guarded");
        os.set_guard(block, Guard::Open);
        free(&mut os, base, BLOCK);
    }

    /// The entry changes between our look and our swap (a handler opens the page there):
    /// the swap fails, the entry is looked at again and the change made from what the
    /// handler left, not over it.
    #[test]
    fn a_swap_that_finds_a_handler_s_opening_is_made_again_from_what_it_left() {
        let mut os = WinGuards::default();
        let base = alloc(BLOCK);
        let block = Span::new(base, base + BLOCK);
        os.set_guard(block, Guard::ReadOnly);
        // The title protects a page (read-write, as it was); a handler opens it between our
        // look at its entry and our swap.
        assert!(protect(base, PAGE, PAGE_READWRITE));
        hooks::before_swap_do(Some(Box::new(|page| {
            let _ = handler_opens(page);
        })));
        title_protected(base, PAGE);
        hooks::before_swap_do(None);
        assert_eq!(table::get(base), Entry::Open(PAGE_READWRITE), "the handler's opening kept");
        assert_eq!(now(base), PAGE_READWRITE);
        // The same in a guard put on again: the handler opens a page between our look and
        // our swap. Written plainly, the entry said guarded over an open page (the OS
        // read-write, its writes unseen); swapped from what was seen, the guard goes back
        // on from the open entry, on the OS too.
        os.set_guard(block, Guard::ReadOnly);
        let target = base + 4 * PAGE;
        hooks::before_swap_do(Some(Box::new(move |page| {
            if page == target {
                let _ = handler_opens(page);
            }
        })));
        os.set_guard(block, Guard::ReadOnly);
        hooks::before_swap_do(None);
        assert_eq!(table::get(target), Entry::ReadOnly { own: PAGE_READWRITE, head: false });
        assert_eq!(now(target), PAGE_READONLY, "the table and the OS agree");
        os.set_guard(block, Guard::Open);
        free(&mut os, base, BLOCK);
    }

    /// The look after the run's protection finds a handler still opening the page: it
    /// waits for the handler, then gives the page its own protection.
    #[test]
    fn the_look_after_the_run_waits_for_an_opening_under_way() {
        let mut os = WinGuards::default();
        let base = alloc(BLOCK);
        let block = Span::new(base, base + BLOCK);
        let target = base + 7 * PAGE;
        let mut handler = None;
        os.set_guard_between(block, Guard::ReadOnly, &mut || {
            let Entry::ReadOnly { own, head } = table::get(target) else { panic!("guarded") };
            assert!(table::replace(target, Entry::ReadOnly { own, head }, Entry::Opening(own)));
            // The handler gives the page its own protection now and notes it open later.
            protect(target, PAGE, own);
            handler = Some(std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(30));
                table::set(target, Entry::Open(own));
            }));
        });
        handler.expect("claimed").join().expect("the handler");
        assert_eq!(table::get(target), Entry::Open(PAGE_READWRITE));
        assert_eq!(now(target), PAGE_READWRITE, "reopened after the run closed it");
        os.set_guard(block, Guard::Open);
        free(&mut os, base, BLOCK);
    }

    /// The real fault handler against our guards: a thread writes 16 pages without end
    /// while another puts guards on and lifts them and protects pages as the title would.
    /// No fault is passed on (one would end the test process), and in the end the table
    /// and the OS say the same of every page.
    #[test]
    fn writes_through_the_handler_keep_the_table_and_the_os_in_step() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        // The handler and its sink are the process's: one faulting test at a time.
        let _one = crate::win::tests::faulting();
        super::super::handler::install();
        let mut os = WinGuards::default();
        let base = alloc(BLOCK);
        let block = Span::new(base, base + BLOCK);
        let stop = Arc::new(AtomicBool::new(false));
        let written = Arc::new(AtomicU64::new(0));
        let writer = {
            let (stop, written) = (Arc::clone(&stop), Arc::clone(&written));
            std::thread::spawn(move || {
                let mut i = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let at = base + (i % 16) * PAGE + 8 * (i % 64);
                    // SAFETY: a committed page of the test's; guarded pages fault into the
                    // handler, which opens them.
                    unsafe { std::ptr::write_volatile(at as *mut u64, i) };
                    i += 1;
                    written.store(i, Ordering::Relaxed);
                }
                i
            })
        };
        // At least 3000 rounds, and as many more as the writer needs for 1000 writes
        // among them (on a loaded machine it may not run for a while): the count of
        // writes, not a time, says the two raced.
        let mut round = 0u64;
        while round < 3000 || written.load(Ordering::Relaxed) < 1000 {
            os.set_guard(block, Guard::ReadOnly);
            let page = base + (round % 16) * PAGE;
            // The title's own protection call, then the HLE's word to the table.
            protect(page, PAGE, PAGE_READWRITE);
            title_protected(page, PAGE);
            os.set_guard(block, if round.is_multiple_of(3) { Guard::ReadOnly } else { Guard::Open });
            round += 1;
        }
        stop.store(true, Ordering::Relaxed);
        let writes = writer.join().expect("the writer");
        assert!(writes >= 1000, "{writes} writes");
        for k in 0..16 {
            let page = base + k * PAGE;
            let os_says = now(page);
            match table::get(page) {
                Entry::Open(own) => assert_eq!(os_says, own, "page {k}"),
                Entry::ReadOnly { own, .. } => assert_eq!(os_says, without_write(own), "page {k}"),
                e => panic!("page {k}: {e:?}"),
            }
        }
        os.set_guard(block, Guard::Open);
        free(&mut os, base, BLOCK);
    }

    /// The mirror: a handler has claimed a page (opening, not done) when its guard is
    /// lifted and put on again. The lift waits for the opening instead of noting the page
    /// open over the claim, so the guard put on after it is the last word, in the table and
    /// on the OS alike. Before, the lift overwrote the claim, the guard was noted again,
    /// and the handler's late opening left the table open over a read-only page, or the
    /// OS open under a guard.
    #[test]
    fn a_lift_waits_for_a_handler_opening_the_page() {
        let mut os = WinGuards::default();
        let base = alloc(BLOCK);
        let block = Span::new(base, base + BLOCK);
        let target = base + 2 * PAGE;
        os.set_guard(block, Guard::ReadOnly);
        // The handler claims the page once the lift has read its entry: it finishes
        // (own protection, noted open) 30 ms later, on its own thread.
        let mut handler = None;
        os.set_guard_between(block, Guard::Open, &mut || {
            let Entry::ReadOnly { own, head } = table::get(target) else { panic!("guarded") };
            assert!(table::replace(target, Entry::ReadOnly { own, head }, Entry::Opening(own)));
            handler = Some(std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(30));
                protect(target, PAGE, own);
                table::set(target, Entry::Open(own));
            }));
        });
        os.set_guard(block, Guard::ReadOnly);
        handler.expect("claimed").join().expect("the handler");
        assert_eq!(table::get(target), Entry::ReadOnly { own: PAGE_READWRITE, head: false });
        assert_eq!(now(target), PAGE_READONLY, "the table and the OS agree");
        os.set_guard(block, Guard::Open);
        free(&mut os, base, BLOCK);
    }

    /// A guard on one block of a large allocation asks the OS once and notes the answer
    /// for the pages around it: a guard on another block of it later follows the table,
    /// with no question (here the OS was changed behind the table's back to tell).
    #[test]
    fn one_question_notes_its_region_for_the_next_guards() {
        let mut os = WinGuards::default();
        let len = 16 * BLOCK;
        let base = alloc(len);
        os.set_guard(Span::new(base, base + BLOCK), Guard::ReadOnly);
        let later = base + 5 * BLOCK;
        assert_eq!(table::get(later + PAGE), Entry::Open(PAGE_READWRITE), "noted from the first answer");
        assert!(protect(later, BLOCK, PAGE_EXECUTE_READWRITE));
        os.set_guard(Span::new(later, later + BLOCK), Guard::ReadOnly);
        assert_eq!(now(later + PAGE), PAGE_READONLY, "from the table, not asked");
        os.set_guard(Span::new(base, base + len), Guard::Open);
        free(&mut os, base, len);
    }

    /// A view the HLE just mapped is noted open with the protection it was mapped with:
    /// the first guard on it asks the OS nothing (here the OS was changed behind the
    /// table's back to tell). An entry of ours already there is kept.
    #[test]
    fn a_mapped_view_is_guarded_without_a_question() {
        let mut os = WinGuards::default();
        let base = alloc(2 * BLOCK);
        let (first, second) = (Span::new(base, base + BLOCK), Span::new(base + BLOCK, base + 2 * BLOCK));
        os.set_guard(second, Guard::ReadOnly);
        title_mapped(base, 2 * BLOCK, PAGE_READWRITE);
        assert_eq!(table::get(base + PAGE), Entry::Open(PAGE_READWRITE));
        assert_eq!(
            table::get(base + BLOCK),
            Entry::ReadOnly { own: PAGE_READWRITE, head: true },
            "a guard of ours stays"
        );
        assert!(protect(base + 3 * PAGE, PAGE, PAGE_EXECUTE_READWRITE));
        os.set_guard(first, Guard::ReadOnly);
        assert_eq!(now(base + 3 * PAGE), PAGE_READONLY, "from the table, not asked");
        assert_eq!(now(base + BLOCK + PAGE), PAGE_READONLY);
        os.set_guard(Span::new(base, base + 2 * BLOCK), Guard::Open);
        assert_eq!(now(base + 3 * PAGE), PAGE_READWRITE, "the protection it was mapped with");
        free(&mut os, base, 2 * BLOCK);
    }

    #[test]
    fn a_guard_goes_back_on_from_the_table_while_open() {
        let mut os = WinGuards::default();
        let base = alloc(BLOCK);
        let block = Span::new(base, base + BLOCK);
        os.set_guard(block, Guard::ReadOnly);
        assert_eq!(table::get(base), Entry::ReadOnly { own: PAGE_READWRITE, head: true });
        assert_eq!(table::get(base + PAGE), Entry::ReadOnly { own: PAGE_READWRITE, head: false });
        assert_eq!(now(base + 5 * PAGE), PAGE_READONLY);
        os.set_guard(block, Guard::Open);
        assert_eq!(table::get(base + 5 * PAGE), Entry::Open(PAGE_READWRITE), "kept while open");
        assert_eq!(now(base + 5 * PAGE), PAGE_READWRITE);

        // Behind the table's back (never the title's way): the guard put back follows the
        // table, not the OS, so it was not asked.
        assert!(protect(base + 7 * PAGE, PAGE, PAGE_EXECUTE_READWRITE));
        os.set_guard(block, Guard::ReadOnly);
        assert_eq!(now(base + 7 * PAGE), PAGE_READONLY, "from the table");
        os.set_guard(block, Guard::Open);

        // Forgotten (the page may show other memory): the OS is asked again.
        os.forget(block);
        assert_eq!(table::get(base + 7 * PAGE), Entry::Free);
        assert!(protect(base + 7 * PAGE, PAGE, PAGE_EXECUTE_READWRITE));
        os.set_guard(block, Guard::ReadOnly);
        assert_eq!(now(base + 7 * PAGE), PAGE_EXECUTE_READ, "asked");
        assert_eq!(now(base + 6 * PAGE), PAGE_READONLY);
        os.set_guard(block, Guard::Open);
        assert_eq!(now(base + 7 * PAGE), PAGE_EXECUTE_READWRITE);
        free(&mut os, base, BLOCK);
    }

    #[test]
    fn the_title_changes_a_protection_while_the_block_is_open() {
        let mut os = WinGuards::default();
        let base = alloc(BLOCK);
        let block = Span::new(base, base + BLOCK);
        os.set_guard(block, Guard::ReadOnly);
        os.set_guard(block, Guard::Open);
        // Open: the title's call reports what the OS has, its own.
        assert_eq!(title_protects(base + 2 * PAGE, 2 * PAGE, PAGE_READONLY), PAGE_READWRITE);
        assert_eq!(title_protects(base + 9 * PAGE, PAGE, PAGE_EXECUTE_READWRITE), PAGE_READWRITE);
        assert_eq!(table::get(base + 3 * PAGE), Entry::Open(PAGE_READONLY));
        assert_eq!(table::get(base + 9 * PAGE), Entry::Open(PAGE_EXECUTE_READWRITE));

        os.set_guard(block, Guard::ReadOnly);
        assert_eq!(now(base + 2 * PAGE), PAGE_READONLY);
        assert_eq!(now(base + 9 * PAGE), PAGE_EXECUTE_READ);
        assert_eq!(now(base + 10 * PAGE), PAGE_READONLY);
        // Guarded: the title's call reports its own protection, not our guard's.
        assert_eq!(title_protects(base + 10 * PAGE, PAGE, PAGE_EXECUTE_READ), PAGE_READWRITE);
        assert_eq!(table::get(base + 10 * PAGE), Entry::ReadOnly { own: PAGE_EXECUTE_READ, head: false });
        assert_eq!(title_protects(base + 9 * PAGE, PAGE, PAGE_READWRITE), PAGE_EXECUTE_READWRITE);
        assert_eq!(now(base + 9 * PAGE), PAGE_READONLY, "the guard back on top");

        os.set_guard(block, Guard::Open);
        let wanted = [
            PAGE_READWRITE, PAGE_READWRITE, PAGE_READONLY, PAGE_READONLY, PAGE_READWRITE,
            PAGE_READWRITE, PAGE_READWRITE, PAGE_READWRITE, PAGE_READWRITE, PAGE_READWRITE,
            PAGE_EXECUTE_READ, PAGE_READWRITE, PAGE_READWRITE, PAGE_READWRITE, PAGE_READWRITE,
            PAGE_READWRITE,
        ];
        for (i, &w) in wanted.iter().enumerate() {
            assert_eq!(now(base + i as u64 * PAGE), w, "page {i}");
            assert_eq!(table::get(base + i as u64 * PAGE), Entry::Open(w), "page {i}");
        }
        free(&mut os, base, BLOCK);
    }

    #[test]
    fn nested_guards_keep_the_own_protection() {
        let mut os = WinGuards::default();
        let base = alloc(BLOCK);
        assert!(protect(base + 4 * PAGE, 4 * PAGE, PAGE_EXECUTE_READWRITE));
        let block = Span::new(base, base + BLOCK);
        for (guard, page0, page4) in [
            (Guard::ReadOnly, PAGE_READONLY, PAGE_EXECUTE_READ),
            (Guard::NoAccess, PAGE_NOACCESS, PAGE_NOACCESS),
            (Guard::ReadOnly, PAGE_READONLY, PAGE_EXECUTE_READ),
            (Guard::NoAccess, PAGE_NOACCESS, PAGE_NOACCESS),
            (Guard::Open, PAGE_READWRITE, PAGE_EXECUTE_READWRITE),
            (Guard::NoAccess, PAGE_NOACCESS, PAGE_NOACCESS),
            (Guard::Open, PAGE_READWRITE, PAGE_EXECUTE_READWRITE),
        ] {
            os.set_guard(block, guard);
            assert_eq!((now(base), now(base + 4 * PAGE)), (page0, page4), "{guard:?}");
            assert_eq!(table::get(base + 4 * PAGE).own(), Some(PAGE_EXECUTE_READWRITE));
        }
        // Guards over part of the block, inside a guard over all of it.
        os.set_guard(block, Guard::ReadOnly);
        os.set_guard(Span::new(base + 2 * PAGE, base + 6 * PAGE), Guard::NoAccess);
        assert_eq!(table::get(base + 2 * PAGE), Entry::NoAccess(PAGE_READWRITE));
        os.set_guard(Span::new(base + 2 * PAGE, base + 6 * PAGE), Guard::ReadOnly);
        assert_eq!(table::get(base + 2 * PAGE), Entry::ReadOnly { own: PAGE_READWRITE, head: true });
        assert_eq!(now(base + 5 * PAGE), PAGE_EXECUTE_READ);
        os.set_guard(block, Guard::Open);
        assert_eq!((now(base + 3 * PAGE), now(base + 5 * PAGE)), (PAGE_READWRITE, PAGE_EXECUTE_READWRITE));
        assert_eq!(os.refused_pages, 0);
        free(&mut os, base, BLOCK);
    }

    #[test]
    fn views_of_a_section_are_guarded_each_with_their_own_protection() {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateFileMappingW(
                file: *mut c_void,
                attributes: *const c_void,
                protect: u32,
                high: u32,
                low: u32,
                name: *const u16,
            ) -> *mut c_void;
            fn CloseHandle(handle: *mut c_void) -> i32;
        }
        const SEC_COMMIT: u32 = 0x800_0000;
        const FILE_MAP_ALL_ACCESS: u32 = 0xf_001f;
        // SAFETY: an anonymous pagefile-backed section of one block.
        let section =
            unsafe { CreateFileMappingW(-1isize as *mut c_void, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, BLOCK as u32, std::ptr::null()) };
        assert!(!section.is_null());
        // SAFETY: two views of the whole section.
        let views = [(); 2].map(|()| unsafe { MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, BLOCK as usize) }.Value as u64);
        assert!(views.iter().all(|&v| v != 0));
        let mut os = WinGuards::default();
        for &v in &views {
            os.set_guard(Span::new(v, v + BLOCK), Guard::ReadOnly);
        }
        // The title makes one page of the second view read-only, through that view.
        assert_eq!(title_protects(views[1] + PAGE, PAGE, PAGE_READONLY), PAGE_READWRITE);
        for &v in &views {
            os.set_guard(Span::new(v, v + BLOCK), Guard::Open);
        }
        assert_eq!((now(views[0] + PAGE), now(views[1] + PAGE)), (PAGE_READWRITE, PAGE_READONLY));
        // The title opens it again while the block is open.
        assert_eq!(title_protects(views[1] + PAGE, PAGE, PAGE_READWRITE), PAGE_READONLY);
        for &v in &views {
            os.set_guard(Span::new(v, v + BLOCK), Guard::NoAccess);
            assert_eq!(now(v + PAGE), PAGE_NOACCESS);
            os.set_guard(Span::new(v, v + BLOCK), Guard::Open);
            assert_eq!(now(v + PAGE), PAGE_READWRITE);
            os.forget(Span::new(v, v + BLOCK));
            // SAFETY: a view from above.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: v as *mut c_void }) };
        }
        // SAFETY: the section from above.
        unsafe { CloseHandle(section) };
    }

    #[test]
    fn a_run_the_os_refuses_is_tried_page_by_page() {
        let mut os = WinGuards::default();
        let base = alloc(2 * BLOCK);
        os.set_guard(Span::new(base, base + 2 * BLOCK), Guard::ReadOnly);
        // SAFETY: decommits the first block of our own pages (still reserved).
        unsafe { VirtualFree(base as *mut c_void, BLOCK as usize, MEM_DECOMMIT) };
        // One run of 32 pages, which the OS refuses whole: the committed half is opened.
        os.set_guard(Span::new(base, base + 2 * BLOCK), Guard::Open);
        assert_eq!(os.refused_pages, 16, "the decommitted pages, and only those");
        assert_eq!(now(base + BLOCK), PAGE_READWRITE);
        os.forget(Span::new(base, base + 2 * BLOCK));
        // SAFETY: the reservation from above.
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    }
}
