//! [`Guards`] on Windows: `VirtualProtect` over each view, write-watch with reset.
//!
//! - **Guards** are set per 4 KiB page (the OS's unit) over the span `mem` names. The
//!   page's own protection (the title's) is kept in the lock-free [`table`] before the
//!   guard goes on, so the fault handler can give it back without asking anyone, and so
//!   can [`Guards::set_guard`] with [`Guard::Open`]. A read-only guard keeps the page's
//!   caching and execute rights and takes only its write right; a no-access guard takes
//!   everything.
//! - **The title changing a protection** (the HLE's `VirtualProtect` on a guarded page)
//!   replaces our guard with the title's protection. The HLE then calls
//!   [`title_protected`], which keeps the new protection as the page's own and puts the
//!   guard back on top.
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

const fn entry(own: u32, guard: Guard) -> Entry {
    match guard {
        Guard::Open => Entry::Free,
        Guard::ReadOnly => Entry::ReadOnly(own),
        Guard::NoAccess => Entry::NoAccess(own),
    }
}

/// The protection of the committed page at `at` now; `None` if it is not committed.
pub(super) fn protection_now(at: u64) -> Option<u32> {
    // SAFETY: plain data the query fills.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of its size; any address may be asked about.
    let n = unsafe { VirtualQuery(at as *const c_void, &raw mut info, size_of_val(&info)) };
    (n != 0 && info.State == MEM_COMMIT).then_some(info.Protect)
}

/// Gives `[at, at + len)` the protection `protect`; whether the OS did.
pub(super) fn protect(at: u64, len: u64, protect: u32) -> bool {
    let mut old = 0;
    // SAFETY: changes only the protection of pages of this process that `mem` was told
    // are the title's.
    unsafe { VirtualProtect(at as *const c_void, len as usize, protect, &raw mut old) != 0 }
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

    /// Protects each run; the pages the OS refused.
    fn apply(self) -> u64 {
        self.0
            .into_iter()
            .filter(|&(at, n, p)| !protect(at, n * OS_PAGE, p))
            .map(|(_, n, _)| n)
            .sum()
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
    #[must_use]
    pub fn new() -> Self {
        super::handler::install();
        Self::default()
    }
}

impl Guards for WinGuards {
    fn set_guard(&mut self, va: Span, guard: Guard) {
        self.guard_calls += 1;
        let mut runs = Runs::default();
        for page in pages(va) {
            let now = table::get(page);
            match (guard, now.own()) {
                (Guard::Open, None) => {}
                (Guard::Open, Some(own)) => {
                    // Back to its own protection first, then forgotten: a fault in between
                    // finds the guard and opens the page itself.
                    runs.push(page, own);
                }
                (_, own) => {
                    let Some(own) = own.or_else(|| protection_now(page)) else {
                        continue;
                    };
                    // Noted before the protection changes, so a fault right after it is
                    // known as ours.
                    table::set(page, entry(own, guard));
                    runs.push(page, guarded(own, guard));
                }
            }
        }
        self.refused_pages += runs.apply();
        if guard == Guard::Open {
            for page in pages(va) {
                table::set(page, Entry::Free);
            }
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
/// `VirtualProtect`): guarded pages keep the new protection as their own and get the
/// guard back on top.
pub fn title_protected(at: u64, len: u64) {
    let Some(va) = Span::at(at, len) else { return };
    let mut runs = Runs::default();
    for page in pages(va) {
        let guard = match table::get(page) {
            Entry::Free | Entry::Opening(_) => continue,
            Entry::ReadOnly(_) => Guard::ReadOnly,
            Entry::NoAccess(_) => Guard::NoAccess,
        };
        let Some(own) = protection_now(page) else {
            table::set(page, Entry::Free);
            continue;
        };
        table::set(page, entry(own, guard));
        runs.push(page, guarded(own, guard));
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
}
