//! The fault handler: one vectored exception handler for `mem`'s guards and for the gaps
//! of mapping changes.
//!
//! On an access violation at an address:
//!
//! 1. **A gap** ([`super::gap`]): a change of mapping the HLE is making covers it. The
//!    thread waits until the change has ended, then makes the access again.
//! 2. **A read-only guard, on a write the page's own protection allows**: the handler
//!    gives the page its own protection back itself (from the lock-free table), notes the
//!    fault in [`SharedMem`]'s ring and makes the access again. No lock is taken: the
//!    submitting thread may hold `mem`'s core meanwhile. With
//!    `VCSTORE_FAULT_OPENS_BLOCK=1` (off by default, being measured) it opens the rest of
//!    the guard too (the block's other pages in the same 64 KiB, as far as the table says
//!    they are one guard), so a write across the block faults once instead of once per
//!    page; the core opens the block on its other views when it takes the ring, as it
//!    does without the switch.
//! 3. **A no-access guard** (bytes left on the card): only `mem`'s core can land them, so
//!    the handler waits for it ([`SharedMem::fault_now`]); its holders never wait for a
//!    title thread. A thread that holds the core itself is not made to wait for it.
//! 4. **Anything else**: if the page allows the access now (a change ended between the
//!    fault and this look), the access is made again; otherwise the fault is the title's
//!    own and goes to the next handler (the loader's crash report).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once, OnceLock};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_POINTERS,
};

use super::gap::{self, Seen};
use super::guards::{Access, allows, protect, protection_now};
use super::table::{self, Entry};
use crate::PAGE_64K;
use crate::guard::OS_PAGE;
use crate::shared::{SharedMem, held_here};

const CONTINUE_EXECUTION: i32 = -1;
const CONTINUE_SEARCH: i32 = 0;
/// Pages of a 64 KiB block.
const BLOCK_PAGES: usize = (PAGE_64K / OS_PAGE) as usize;

static SINK: OnceLock<Arc<SharedMem>> = OnceLock::new();
/// A write fault on a read-only guard opens the whole guard (`VCSTORE_FAULT_OPENS_BLOCK`).
static OPENS_BLOCK: AtomicBool = AtomicBool::new(false);

/// Installs the handler, once, and reads `VCSTORE_FAULT_OPENS_BLOCK` (on when set and not
/// `0`).
pub fn install() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        let on = std::env::var_os("VCSTORE_FAULT_OPENS_BLOCK").is_some_and(|v| v != "0");
        OPENS_BLOCK.store(on, Ordering::Relaxed);
        // SAFETY: a handler that reads the exception record, the lock-free table, and
        // waits.
        unsafe {
            AddVectoredExceptionHandler(1, Some(handler));
        }
    });
}

/// Sets what `VCSTORE_FAULT_OPENS_BLOCK` set, for a measurement of both in one process
/// (`bench probe-faults`).
pub fn set_opens_block(on: bool) {
    install();
    OPENS_BLOCK.store(on, Ordering::Relaxed);
}

/// The front that guard faults go to; once. False if one was set.
pub fn set_sink(shared: Arc<SharedMem>) -> bool {
    install();
    SINK.set(shared).is_ok()
}

/// Takes the read-only page at `page` for opening if the table still says so: its own
/// protection and whether it is its guard's first page.
fn claim(page: u64) -> Option<(u32, bool)> {
    match table::get(page) {
        Entry::ReadOnly { own, head } if table::replace(page, Entry::ReadOnly { own, head }, Entry::Opening(own)) => {
            Some((own, head))
        }
        _ => None,
    }
}

/// Opens the pages claimed, `(page, own protection)` in address order, one
/// `VirtualProtect` per run of pages alike; then notes them open.
fn open_claimed(claimed: &[(u64, u32)]) {
    let mut i = 0;
    while i < claimed.len() {
        let (at, own) = claimed[i];
        let mut n = 1;
        while i + n < claimed.len() && claimed[i + n].1 == own {
            n += 1;
        }
        protect(at, n as u64 * OS_PAGE, own);
        i += n;
    }
    for &(page, own) in claimed {
        table::set(page, Entry::Open(own));
    }
}

/// Opens `page` (claimed, own protection `own`, its guard's first page if `head`) and,
/// with [`OPENS_BLOCK`], the rest of its guard in the same 64 KiB. No allocation.
fn open_guard(page: u64, own: u32, head: bool) {
    if !OPENS_BLOCK.load(Ordering::Relaxed) {
        open_claimed(&[(page, own)]);
        return;
    }
    let window = page & !(PAGE_64K - 1);
    let mut claimed = [(0u64, 0u32); BLOCK_PAGES];
    // Pages before, back to the guard's first page.
    let mut n = 0;
    if !head {
        let mut p = page;
        while p > window {
            p -= OS_PAGE;
            let Some((o, h)) = claim(p) else { break };
            claimed[n] = (p, o);
            n += 1;
            if h {
                break;
            }
        }
    }
    claimed[..n].reverse();
    claimed[n] = (page, own);
    n += 1;
    // Pages after, up to the next guard's first page.
    let mut p = page + OS_PAGE;
    while p < window + PAGE_64K {
        match table::get(p) {
            Entry::ReadOnly { head: false, .. } => {}
            _ => break,
        }
        let Some((o, _)) = claim(p) else { break };
        claimed[n] = (p, o);
        n += 1;
        p += OS_PAGE;
    }
    open_claimed(&claimed[..n]);
}

/// Notes a write fault, then opens its page: once the page is writable, another thread's
/// write to it does not fault, so the core must already have the note. Opened first, a
/// submission taken between the opening and the note would not count that write and
/// would leave the card's copy stale. (A note the core takes before the opening ends is
/// safe: the core re-guards a page only once no handler is opening it.) Whether the
/// note was taken.
fn note_then_open(note: impl FnOnce() -> bool, open: impl FnOnce()) -> bool {
    let noted = note();
    open();
    noted
}

/// What a guard of ours says of a fault at `at`: whether it was ours and is answered.
fn guard_fault(at: u64, access: Access) -> bool {
    let page = at & !(OS_PAGE - 1);
    loop {
        match table::get(page) {
            Entry::Free | Entry::Open(_) => return false,
            Entry::Opening(_) => std::thread::yield_now(),
            Entry::ReadOnly { own, head } => {
                if access != Access::Write || !allows(own, Access::Write) {
                    return false;
                }
                if !table::replace(page, Entry::ReadOnly { own, head }, Entry::Opening(own)) {
                    continue;
                }
                let sink = SINK.get();
                let noted = note_then_open(
                    || sink.is_some_and(|s| s.fault_seen(at, true)),
                    || open_guard(page, own, head),
                );
                // The ring was full: the core takes the fault itself, now the page is open
                // (it may re-guard the page, which waits for the opening to end).
                if let Some(sink) = sink
                    && !noted
                    && !held_here()
                {
                    sink.fault_now(at, true);
                }
                return true;
            }
            Entry::NoAccess(own) => {
                if !allows(own, access) || held_here() {
                    return false;
                }
                return SINK.get().is_some_and(|sink| sink.fault_now(at, access == Access::Write));
            }
        }
    }
}

/// Passed-on access violations said so far (the first few are).
static PASSED_SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Access violations the handler saw, by what came of them: a gap waited out, a
/// read-only guard opened for a write, a no-access guard answered, an access made again
/// (the page there again), passed on (not ours).
static FAULTS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// The access violations since the last call: (gap waited out, read-only guard opened,
/// no-access guard answered, made again, passed on).
#[must_use]
pub fn take_fault_counts() -> [u64; 5] {
    std::array::from_fn(|i| FAULTS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

fn counted(i: usize) {
    FAULTS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes a valid record for the exception.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || record.NumberParameters < 2 {
        return CONTINUE_SEARCH;
    }
    let access = Access::from_code(record.ExceptionInformation[0]);
    let at = record.ExceptionInformation[1];
    // A change of mapping that begins after the gap was looked at may take the page away
    // before the OS is asked: the page is closed and no guard of ours, though the title
    // never gave it up. Looked at again then, so its gap is waited out.
    let mut answer = Answer::NotOurs;
    for _ in 0..64 {
        let opened = gap::opened();
        if matches!(gap::wait_out(at), Seen::Waited) {
            counted(0);
            return CONTINUE_EXECUTION;
        }
        answer = respond(at as u64, access, &mut || {});
        if answer != Answer::NotOurs || gap::opened() == opened {
            break;
        }
    }
    match answer {
        Answer::Guard { read_only } => {
            counted(if read_only { 1 } else { 2 });
            CONTINUE_EXECUTION
        }
        Answer::Again => {
            counted(3);
            CONTINUE_EXECUTION
        }
        Answer::NotOurs => {
            counted(4);
            // What the table and the OS said of the page (the first few): a write the
            // page's own protection allows, refused here, is a guard of ours out of step
            // with the OS.
            if PASSED_SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let page = at as u64 & !(OS_PAGE - 1);
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    ?access,
                    entry = ?table::get(page),
                    now = ?protection_now(at as u64).map(|p| format!("{p:#x}")),
                    "an access violation passed on (not a guard of ours, as the table says)"
                );
            }
            CONTINUE_SEARCH
        }
    }
}

/// What came of an access violation ([`respond`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
    /// A guard of ours, answered (`read_only`: a read-only one opened for a write).
    Guard { read_only: bool },
    /// The page allows the access now: made again.
    Again,
    /// Not ours: to the next handler.
    NotOurs,
}

/// Looks at the table and the OS until they agree on what the fault at `at` was.
///
/// The fault was taken while the page closed the access. Between it and our looks, the
/// core may open the page and close it again (a block's guard lifted, then put back,
/// within microseconds): the table can say "open" at the first look and the OS
/// "read-only" at the next, with our guard back on. That is no fault of the title's: the
/// table is read again and a guard found there now is answered as any other. Only a page
/// that the table leaves unguarded and the OS still closes is passed on. `between`
/// runs between the looks (tests put the core's changes there).
fn respond(at: u64, access: Access, between: &mut dyn FnMut()) -> Answer {
    let page = at & !(OS_PAGE - 1);
    // Each round follows one change of the core's; a handful is plenty.
    for _ in 0..8 {
        let before = table::get(page);
        if guard_fault(at, access) {
            return Answer::Guard { read_only: matches!(before, Entry::ReadOnly { .. }) };
        }
        between();
        if protection_now(at).is_some_and(|p| allows(p, access)) {
            return Answer::Again;
        }
        // Looked at again only if a guard of ours is there now that was not at the look.
        let now = table::get(page);
        if now == before || !matches!(now, Entry::ReadOnly { .. } | Entry::NoAccess(_) | Entry::Opening(_)) {
            return Answer::NotOurs;
        }
    }
    Answer::NotOurs
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::note_then_open;

    /// Boot 76: a write faults while the page is guarded read-only; before the handler
    /// looks, the core lifts the block's guard (the table says open, the OS read-write),
    /// then, between the handler's look at the table and its look at the OS, puts it back
    /// (table read-only first, then the OS). The fault is ours and is answered: the page
    /// ends open for the write. The handler before passed it on (the table said open, the
    /// OS read-only), and the title died.
    #[test]
    fn a_guard_put_back_between_the_handlers_looks_is_still_answered() {
        use std::ffi::c_void;

        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };

        use super::{Access, Answer, OS_PAGE, protect, protection_now, respond, table, Entry};

        // Not while the test of the process-wide sink runs: an answered fault goes to it.
        let _one = crate::win::tests::faulting();
        // SAFETY: a fresh page of our own, freed at the end.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(page, 0);
        // The guard lifted: open on both sides.
        table::set(page, Entry::Open(PAGE_READWRITE));
        let mut put_back = || {
            table::set(page, Entry::ReadOnly { own: PAGE_READWRITE, head: false });
            protect(page, OS_PAGE, PAGE_READONLY);
        };
        let answer = respond(page + 0xfc0, Access::Write, &mut put_back);
        assert_eq!(answer, Answer::Guard { read_only: true }, "answered, not passed on");
        assert_eq!(table::get(page), Entry::Open(PAGE_READWRITE));
        assert_eq!(protection_now(page), Some(PAGE_READWRITE), "the write can go on");
        // A page the table leaves unguarded and the OS closes is still the title's own.
        table::set(page, Entry::Free);
        protect(page, OS_PAGE, PAGE_READONLY);
        assert_eq!(respond(page, Access::Write, &mut || {}), Answer::NotOurs);
        // SAFETY: ours, from above.
        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
    }

    /// The note is in the ring before the page is writable, taken or not.
    #[test]
    fn a_write_fault_is_noted_before_its_page_opens() {
        for taken in [true, false] {
            let order = RefCell::new(Vec::new());
            let noted = note_then_open(
                || {
                    order.borrow_mut().push("note");
                    taken
                },
                || order.borrow_mut().push("open"),
            );
            assert_eq!(noted, taken);
            assert_eq!(*order.borrow(), ["note", "open"]);
        }
    }
}
