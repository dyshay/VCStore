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
    let next = (at & !(OS_PAGE - 1)) + OS_PAGE;
    // SAFETY: plain data the query fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of its size; any address may be asked about.
    let n = unsafe { VirtualQuery(at as *const c_void, &raw mut info, size_of_val(&info)) };
    if n == 0 {
        return (None, next);
    }
    let end = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64);
    ((info.State == MEM_COMMIT).then_some(info.Protect), end.max(next))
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
/// OS. `None` if it is not committed.
pub(super) fn protection_of(at: u64) -> Option<u32> {
    on_page(settled(at & !(OS_PAGE - 1))).or_else(|| protection_now(at))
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

    /// The pages of the runs.
    fn pages(&self) -> std::collections::HashSet<u64> {
        self.0.iter().flat_map(|&(at, n, _)| (0..n).map(move |i| at + i * OS_PAGE)).collect()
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
    pub fn set_guard_between(&mut self, va: Span, guard: Guard, between: &mut dyn FnMut()) {
        self.guard_calls += 1;
        let mut runs = Runs::default();
        let mut asked = Asked::default();
        let mut opened = Vec::new();
        let mut guarded_now: Vec<(u64, Entry)> = Vec::new();
        let mut head = true;
        for page in pages(va) {
            let mut now = settled(page);
            let own = loop {
                let own = match now.own() {
                    Some(own) => own,
                    // Nothing of ours there: nothing to lift.
                    None if guard == Guard::Open => break None,
                    // Never seen: its protection now is its own.
                    None => match asked.at(page) {
                        Some(own) => own,
                        None => break None,
                    },
                };
                if guard == Guard::Open {
                    break Some(own);
                }
                // Noted before the protection changes, so a fault right after it is known
                // as ours; from the entry seen, so a handler's claim since is not lost.
                let new = entry(own, guard, head);
                if now == Entry::Free {
                    // No handler claims a page with no entry.
                    table::set(page, new);
                } else if !table::replace(page, now, new) {
                    now = settled(page);
                    continue;
                }
                guarded_now.push((page, new));
                head = false;
                break Some(own);
            };
            let Some(own) = own else { continue };
            let want = guarded(own, guard);
            if guard == Guard::Open {
                // Back to its own protection first, then noted open: a fault in between
                // finds the guard and opens the page itself.
                opened.push((page, own));
            }
            if on_page(now) != Some(want) {
                runs.push(page, want);
            }
        }
        between();
        let changed = runs.pages();
        self.refused_pages += runs.apply();
        // A page a handler opened since the table was told: its own protection back.
        for (page, new) in guarded_now {
            if !changed.contains(&page) || table::get(page) == new {
                continue;
            }
            if let Entry::Open(own) = settled(page) {
                protect(page, OS_PAGE, own);
            }
        }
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

/// The title changed the protection of `[at, at + len)` (the HLE, after its own
/// `VirtualProtect`): the pages the table knows keep the new protection as their own,
/// and guarded ones get the guard back on top. The OS is asked once per region of pages
/// alike (after the title's call, usually one).
pub fn title_protected(at: u64, len: u64) {
    let Some(va) = Span::at(at, len) else { return };
    let mut runs = Runs::default();
    let mut asked = Asked::default();
    for page in pages(va) {
        let now = settled(page);
        if now == Entry::Free {
            continue;
        }
        let Some(own) = asked.at(page) else {
            table::set(page, Entry::Free);
            continue;
        };
        match now {
            Entry::Open(_) => table::set(page, Entry::Open(own)),
            Entry::ReadOnly { head, .. } => {
                table::set(page, Entry::ReadOnly { own, head });
                runs.push(page, guarded(own, Guard::ReadOnly));
            }
            Entry::NoAccess(_) => {
                table::set(page, Entry::NoAccess(own));
                runs.push(page, guarded(own, Guard::NoAccess));
            }
            Entry::Free | Entry::Opening(_) => {}
        }
    }
    runs.apply();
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
