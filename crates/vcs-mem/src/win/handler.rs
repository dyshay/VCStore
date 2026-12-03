//! The fault handler: one vectored exception handler for `mem`'s guards and for the gaps
//! of mapping changes.
//!
//! First, a fault inside `mem`'s own plain copy into title memory
//! ([`super::safecopy`], a landing with `VCSTORE_BULK_LANDING=1`) goes to the copy's
//! failing exit, whatever the page is: the landing then writes the rest the old way.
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
use super::guards::{Access, allows, changes, protect, protection_now};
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

/// What the table said of a fault ([`guard_fault`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guarded {
    /// A guard of ours, answered (`read_only`: a read-only one opened for a write).
    Answered { read_only: bool },
    /// A guard of ours that does not answer this access and never will: the title's own
    /// protection refuses it, or this thread holds the core a no-access guard needs.
    Declined,
    /// A guard of ours that did not answer though the title's protection allows the
    /// access: the OS may be closing the page for a change of guards under way (a
    /// no-access guard turned read-only: the table first, the OS after), or the core
    /// did not answer. Ours only if a change was under way.
    Unsettled,
    /// No guard of ours on the page.
    Unguarded,
}

/// What a guard of ours says of a fault at `at`.
fn guard_fault(at: u64, access: Access) -> Guarded {
    let page = at & !(OS_PAGE - 1);
    loop {
        match table::get(page) {
            Entry::Free | Entry::Open(_) => return Guarded::Unguarded,
            Entry::Opening(_) => std::thread::yield_now(),
            Entry::ReadOnly { own, head } => {
                if !allows(own, access) {
                    return Guarded::Declined;
                }
                // A read or an execute the guard allows: the OS is closing the page more
                // than the guard does, for a change under way.
                if access != Access::Write {
                    return Guarded::Unsettled;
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
                return Guarded::Answered { read_only: true };
            }
            Entry::NoAccess(own) => {
                if !allows(own, access) || held_here() {
                    return Guarded::Declined;
                }
                let answered = SINK.get().is_some_and(|sink| sink.fault_now(at, access == Access::Write));
                return if answered { Guarded::Answered { read_only: false } } else { Guarded::Unsettled };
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

/// A fault inside our own plain copy into title memory ([`super::safecopy`]) goes to its
/// failing exit, before any other look: the copy's caller then writes the rest the old
/// way, which answers the page as it always did. A guard page the copy touched (the OS
/// took its guard off to raise this) gets its guard back, so the title's own next touch
/// finds it. `false`: not a fault of the copy's.
#[cfg(target_arch = "x86_64")]
fn copy_fault(info: *mut EXCEPTION_POINTERS) -> bool {
    const GUARD_PAGE_VIOLATION: NTSTATUS = 0x8000_0001_u32 as NTSTATUS;
    const IN_PAGE_ERROR: NTSTATUS = 0xC000_0006_u32 as NTSTATUS;
    const PAGE_GUARD: u32 = 0x100;
    // SAFETY: the system passes a valid record and context for the exception.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    let Some(exit) = super::safecopy::failing_exit(record.ExceptionAddress as usize) else {
        return false;
    };
    let code = record.ExceptionCode;
    if code != EXCEPTION_ACCESS_VIOLATION && code != GUARD_PAGE_VIOLATION && code != IN_PAGE_ERROR {
        return false;
    }
    if code == GUARD_PAGE_VIOLATION && record.NumberParameters >= 2 {
        let page = record.ExceptionInformation[1] as u64 & !(OS_PAGE - 1);
        if let Some(now) = protection_now(page) {
            protect(page, OS_PAGE, now | PAGE_GUARD);
        }
    }
    context.Rip = exit as u64;
    COPY_FAULTS.fetch_add(1, Ordering::Relaxed);
    true
}

/// Faults of our plain copy sent to its failing exit, since the start.
static COPY_FAULTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Faults of our plain copy into title memory sent to its failing exit, since the start.
#[must_use]
pub fn copy_faults() -> u64 {
    COPY_FAULTS.load(Ordering::Relaxed)
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if copy_fault(info) {
        return CONTINUE_EXECUTION;
    }
    // SAFETY: the system passes a valid record for the exception.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || record.NumberParameters < 2 {
        return CONTINUE_SEARCH;
    }
    let access = Access::from_code(record.ExceptionInformation[0]);
    let at = record.ExceptionInformation[1];
    let Some(answer) = gap_then_guards(at, access, &mut |_| {}) else {
        counted(0);
        return CONTINUE_EXECUTION;
    };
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
                super::ring::dump(page);
            }
            CONTINUE_SEARCH
        }
    }
}

/// The look [`gap_then_guards`] is about to take (tests open a change of mapping there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turn {
    /// The look for a gap over the address.
    Gap,
    /// The looks at the guards ([`respond`]).
    Guards,
}

/// A fault at `at`: waited out if a change of mapping covers it (`None`: make the access
/// again), else answered by the guards ([`respond`]).
///
/// A change of mapping that begins after the gap was looked at may take the page away
/// before the OS is asked: the page is closed and no guard of ours, though the title
/// never gave it up. Looked at again then, so its gap is waited out (or the page, back,
/// lets the access be made again). `between` runs before each look (tests put the
/// change there).
fn gap_then_guards(at: usize, access: Access, between: &mut dyn FnMut(Turn)) -> Option<Answer> {
    let mut answer = Answer::NotOurs;
    for _ in 0..64 {
        let opened = gap::opened();
        between(Turn::Gap);
        if matches!(gap::wait_out(at), Seen::Waited) {
            return None;
        }
        between(Turn::Guards);
        answer = respond(at as u64, access, &mut |_| {});
        if answer != Answer::NotOurs || gap::opened() == opened {
            break;
        }
    }
    Some(answer)
}

/// The look [`respond`] is about to take (tests make the core's changes there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Look {
    /// The guard's look at the table.
    Table,
    /// The OS's protection.
    Os,
    /// The table again.
    TableAgain,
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

/// How long a fault waits for the changes of guards under way to end before it is passed
/// on all the same. A change takes microseconds; one that does not end (its thread
/// suspended or ended inside it) must not hang every fault of the title's own.
const CHANGES_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

/// Whether a fault was passed on after [`CHANGES_WAIT`] (said once).
static WAIT_SAID: AtomicBool = AtomicBool::new(false);

/// Looks at the table and the OS until they agree on what the fault at `at` was.
///
/// The fault was taken while the page closed the access. Between it and our looks, the
/// core may open the page and close it again (a block's guard lifted, then put back,
/// within microseconds), or close it and open it again: the table can say "open" at the
/// guard's look and the OS "read-only" at the next, with our guard back on, or "open"
/// again at the last look with the OS read-only between. That is no fault of the
/// title's. The looks are taken again while a guard of ours appeared at the last one, or
/// a change of guards was under way or began during them ([`changes`]; never one of this
/// thread's own); a thread that keeps losing the race yields to the core, for up to
/// [`CHANGES_WAIT`]. Passed on: a guard whose own protection refuses the access (or a
/// no-access guard on a thread holding the core), or a page unguarded or unanswered by
/// its guard, closed by the OS, seen with no change of ours under way.
/// `between` runs before each look (tests put the core's changes there).
fn respond(at: u64, access: Access, between: &mut dyn FnMut(Look)) -> Answer {
    let page = at & !(OS_PAGE - 1);
    let mut round = 0u32;
    let mut waiting_since = None;
    loop {
        let quiet = changes::seen(page);
        between(Look::Table);
        let seen = guard_fault(at, access);
        if let Guarded::Answered { read_only } = seen {
            return Answer::Guard { read_only };
        }
        between(Look::Os);
        if protection_now(at).is_some_and(|p| allows(p, access)) {
            return Answer::Again;
        }
        between(Look::TableAgain);
        let now = table::get(page);
        let settled = changes::mine() || changes::quiet_since(page, quiet);
        match seen {
            Guarded::Declined => return Answer::NotOurs,
            Guarded::Unsettled if settled => return Answer::NotOurs,
            Guarded::Unguarded
                if settled && !matches!(now, Entry::ReadOnly { .. } | Entry::NoAccess(_) | Entry::Opening(_)) =>
            {
                return Answer::NotOurs;
            }
            _ => {}
        }
        round += 1;
        if round >= 8 {
            let since = *waiting_since.get_or_insert_with(std::time::Instant::now);
            if since.elapsed() >= CHANGES_WAIT {
                if !WAIT_SAID.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        ?access,
                        "a fault waited {CHANGES_WAIT:?} for changes of guards to end; passed on"
                    );
                }
                return Answer::NotOurs;
            }
            std::thread::yield_now();
        }
    }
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

        use super::{Access, Answer, Entry, Look, OS_PAGE, protect, protection_now, respond, table};

        // Not while the test of the process-wide sink runs: an answered fault goes to it.
        let _one = crate::win::tests::faulting();
        // SAFETY: a fresh page of our own, freed at the end.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(page, 0);
        // The guard lifted: open on both sides.
        table::set(page, Entry::Open(PAGE_READWRITE));
        let mut put_back = |look| {
            if look != Look::Os {
                return;
            }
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
        assert_eq!(respond(page, Access::Write, &mut |_| {}), Answer::NotOurs);
        // SAFETY: ours, from above.
        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
    }

    /// A write faults on a read-only guard, and the core lifts the guard and puts it back
    /// around each of the handler's looks, for more rounds than the handler once allowed
    /// itself: the guard lifted as the handler looks at the table (the table says open,
    /// the OS read-write), put back before it asks the OS (read-only on both sides). The
    /// handler before compared the table with a look taken before its guard's look, saw
    /// the same read-only entry at both ends of a round and passed the fault on (the title
    /// died, 1 run in 20 of the guards' writer test); and after 8 rounds it passed it on
    /// whatever the table said. A guard of ours found after a look that saw none is
    /// always looked at again; the fault is answered once the core stops.
    #[test]
    fn a_guard_lifted_and_put_back_around_every_look_is_still_answered() {
        use std::ffi::c_void;

        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };

        use super::{Access, Answer, Entry, Look, OS_PAGE, protect, protection_now, respond, table};

        // Not while the test of the process-wide sink runs: an answered fault goes to it.
        let _one = crate::win::tests::faulting();
        // SAFETY: a fresh page of our own, freed at the end.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(page, 0);
        let ro = Entry::ReadOnly { own: PAGE_READWRITE, head: false };
        // Guarded on both sides when the write faults.
        table::set(page, ro);
        protect(page, OS_PAGE, PAGE_READONLY);
        let mut rounds = 0;
        let mut core = |look| {
            if rounds >= 20 {
                return;
            }
            match look {
                // Lifted: the OS first, then the table.
                Look::Table => {
                    protect(page, OS_PAGE, PAGE_READWRITE);
                    table::set(page, Entry::Open(PAGE_READWRITE));
                }
                // Put back: the table first, then the OS.
                Look::Os => {
                    table::set(page, ro);
                    protect(page, OS_PAGE, PAGE_READONLY);
                    rounds += 1;
                }
                Look::TableAgain => {}
            }
        };
        let answer = respond(page + 0x40, Access::Write, &mut core);
        assert_eq!(answer, Answer::Guard { read_only: true }, "answered, not passed on");
        assert_eq!(rounds, 20);
        assert_eq!(table::get(page), Entry::Open(PAGE_READWRITE));
        assert_eq!(protection_now(page), Some(PAGE_READWRITE), "the write can go on");
        // A read-only guard over a page the title made read-only itself: the title's own
        // fault, passed on at once (no round waits for a change).
        table::set(page, Entry::ReadOnly { own: PAGE_READONLY, head: false });
        protect(page, OS_PAGE, PAGE_READONLY);
        assert_eq!(respond(page, Access::Write, &mut |_| {}), Answer::NotOurs);
        table::set(page, Entry::Free);
        // SAFETY: ours, from above.
        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
    }

    /// The mirror: the page is open when the write's fault is looked at; the core puts the
    /// guard on before the handler asks the OS (read-only) and lifts it before the
    /// handler's last look at the table (open again). The table says open at both ends
    /// and the OS said read-only between: the handler before passed the write on (the
    /// other half of the guards' writer test's deaths). A change of guards under way
    /// during the looks has them taken again: the page is open, the write made again.
    #[test]
    fn a_guard_put_on_and_lifted_between_the_handlers_looks_is_not_the_title_s_fault() {
        use std::ffi::c_void;

        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        use super::{Access, Answer, Entry, Look, protection_now, respond, table};
        use crate::guard::{Guard, Guards};
        use crate::span::Span;
        use crate::win::guards::WinGuards;

        let _one = crate::win::tests::faulting();
        // SAFETY: a fresh page of our own, freed at the end.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(page, 0);
        let span = Span::new(page, page + 0x1000);
        let mut os = WinGuards::default();
        // Open, its own protection known.
        table::set(page, Entry::Open(PAGE_READWRITE));
        let mut looks = Vec::new();
        let mut core = |look| {
            looks.push(look);
            match (looks.len(), look) {
                (2, Look::Os) => os.set_guard(span, Guard::ReadOnly),
                (3, Look::TableAgain) => os.set_guard(span, Guard::Open),
                _ => {}
            }
        };
        let answer = respond(page + 0x40, Access::Write, &mut core);
        assert_eq!(answer, Answer::Again, "made again, not passed on");
        assert_eq!(looks, [Look::Table, Look::Os, Look::TableAgain, Look::Table, Look::Os]);
        assert_eq!(protection_now(page), Some(PAGE_READWRITE));
        os.forget(span);
        // SAFETY: ours, from above.
        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
    }

    /// A fresh page of our own, read-write.
    fn fresh_page() -> u64 {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh page of our own, freed by `free_page`.
        let page = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(page, 0);
        page
    }

    fn free_page(page: u64) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        super::table::set(page, super::Entry::Free);
        // SAFETY: ours, from `fresh_page`.
        unsafe { VirtualFree(page as *mut std::ffi::c_void, 0, MEM_RELEASE) };
    }

    /// A no-access guard turned read-only (the table first, the OS after) on another
    /// thread, and a read faulting between: the table says read-only, which allows the
    /// read, the OS still no-access. Before, the read-only entry declined any access but a
    /// write and the read was passed on at once (the title died); now it waits for the
    /// change, and the read is made again on the read-only page.
    #[test]
    fn a_read_between_a_no_access_guard_and_its_read_only_one_is_made_again() {
        use std::sync::mpsc;

        use super::{Access, Answer, Entry, Look, protection_now, respond, table};
        use crate::guard::{Guard, Guards};
        use crate::span::Span;
        use crate::win::guards::WinGuards;

        let _one = crate::win::tests::faulting();
        let page = fresh_page();
        let span = Span::new(page, page + 0x1000);
        let mut os = WinGuards::default();
        os.set_guard(span, Guard::NoAccess);
        let (told, go) = (mpsc::channel(), mpsc::channel::<()>());
        let core = std::thread::spawn(move || {
            os.set_guard_between(span, Guard::ReadOnly, &mut || {
                told.0.send(()).unwrap();
                go.1.recv().unwrap();
            });
            os
        });
        told.1.recv().unwrap();
        assert_eq!(table::get(page), Entry::ReadOnly { own: 0x04, head: true }, "the table told first");
        let (mut looks, mut core) = (Vec::new(), Some(core));
        let mut os = None;
        let answer = respond(page + 0x10, Access::Read, &mut |look| {
            looks.push(look);
            if look == Look::TableAgain
                && let Some(c) = core.take()
            {
                go.0.send(()).unwrap();
                os = Some(c.join().unwrap());
            }
        });
        assert_eq!(answer, Answer::Again, "made again, not passed on");
        assert_eq!(looks, [Look::Table, Look::Os, Look::TableAgain, Look::Table, Look::Os]);
        assert_eq!(protection_now(page), Some(0x02));
        let mut os = os.expect("the change ended");
        os.set_guard(span, Guard::Open);
        os.forget(span);
        free_page(page);
    }

    /// #86: a change of mapping opens on another thread after the handler looked for a
    /// gap and before it looks at the guards, and takes the page away (closed, no guard of
    /// ours). The guards say "not ours"; the change began during the looks, so they are
    /// taken again, after the change has ended and the page is back: the access is made
    /// again. Looked at once, as before #85, the fault was passed on as the title's.
    #[test]
    fn a_remap_opened_between_the_gap_and_the_guards_is_still_ours() {
        use std::sync::mpsc;

        use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE};

        use super::{Access, Answer, Turn, gap_then_guards, protect, protection_now};
        use crate::win::gap::Gap;

        let _one = crate::win::tests::faulting();
        let page = fresh_page();
        let (told, heard) = mpsc::channel();
        let (end, ended) = mpsc::channel::<()>();
        let (mut ended, mut change) = (Some(ended), None);
        let mut turns = Vec::new();
        let answer = gap_then_guards(page as usize + 0x10, Access::Write, &mut |turn| {
            turns.push(turn);
            match (turns.len(), turn) {
                // Between the two looks: the HLE's change begins and takes the page away.
                (2, Turn::Guards) => {
                    let (told, ended) = (told.clone(), ended.take().unwrap());
                    change = Some(std::thread::spawn(move || {
                        let gap = Gap::open(vec![(page as usize, 0x1000)]);
                        assert!(protect(page, 0x1000, PAGE_NOACCESS));
                        told.send(()).unwrap();
                        ended.recv().unwrap();
                        assert!(protect(page, 0x1000, PAGE_READWRITE));
                        drop(gap);
                    }));
                    heard.recv().unwrap();
                }
                // Before the gap is looked at again, the change ends with the page back.
                (3, Turn::Gap) => {
                    end.send(()).unwrap();
                    change.take().unwrap().join().unwrap();
                }
                _ => {}
            }
        });
        assert_eq!(answer, Some(Answer::Again), "made again, not passed on as the title's");
        assert_eq!(turns, [Turn::Gap, Turn::Guards, Turn::Gap, Turn::Guards]);
        assert_eq!(protection_now(page), Some(PAGE_READWRITE));
        free_page(page);
    }

    /// A change by `title_protected` under way during the looks (paused on its thread
    /// before its entry's swap): a closed page with no guard in the table is not passed on
    /// until that change has ended; the looks are taken again after it.
    #[test]
    fn a_change_by_title_protected_under_way_is_waited_for() {
        use std::sync::mpsc;

        use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};

        use super::{Access, Answer, Entry, Look, OS_PAGE, protect, respond, table};
        use crate::win::guards::{hooks, title_protected};

        let _one = crate::win::tests::faulting();
        let page = fresh_page();
        table::set(page, Entry::Open(PAGE_READWRITE));
        let (paused, go) = (mpsc::channel(), mpsc::channel::<()>());
        let title = std::thread::spawn(move || {
            let (paused, go) = (paused.0, go.1);
            hooks::before_swap_do(Some(Box::new(move |_| {
                paused.send(()).unwrap();
                go.recv().unwrap();
            })));
            title_protected(page, OS_PAGE);
            hooks::before_swap_do(None);
        });
        paused.1.recv().unwrap();
        // The page closed while the change is under way.
        assert!(protect(page, OS_PAGE, PAGE_READONLY));
        let (mut looks, mut title) = (Vec::new(), Some(title));
        let answer = respond(page, Access::Write, &mut |look| {
            looks.push(look);
            if look == Look::TableAgain
                && let Some(t) = title.take()
            {
                go.0.send(()).unwrap();
                t.join().unwrap();
            }
        });
        assert_eq!(answer, Answer::NotOurs, "the title's own once the change has ended");
        // Passed on only once no change is under way: other tests' changes may add rounds.
        assert!(looks.len() > 3, "looked at again after the change: {looks:?}");
        free_page(page);
    }

    /// A change that never ends (its thread stopped inside it): a fault of the title's own
    /// waits for it at most `CHANGES_WAIT`, then is passed on.
    #[test]
    fn a_change_that_never_ends_holds_a_fault_back_for_a_bounded_time() {
        use std::sync::mpsc;

        use windows_sys::Win32::System::Memory::PAGE_READONLY;

        use super::{Access, Answer, CHANGES_WAIT, OS_PAGE, changes, protect, respond};

        let _one = crate::win::tests::faulting();
        let page = fresh_page();
        assert!(protect(page, OS_PAGE, PAGE_READONLY));
        let (begun, end) = (mpsc::channel(), mpsc::channel::<()>());
        // A change over this page only: other tests' faults are not held back by it.
        let stuck = std::thread::spawn(move || {
            let _changing = changes::begin(crate::span::Span::new(page, page + OS_PAGE));
            begun.0.send(()).unwrap();
            end.1.recv().unwrap();
        });
        begun.1.recv().unwrap();
        let mut looks = 0;
        let start = std::time::Instant::now();
        let answer = respond(page, Access::Write, &mut |_| looks += 1);
        let waited = start.elapsed();
        end.0.send(()).unwrap();
        stuck.join().unwrap();
        assert_eq!(answer, Answer::NotOurs);
        assert!(waited >= CHANGES_WAIT, "{waited:?}");
        assert!(looks > 3, "looked at again while the change was under way: {looks}");
        protect(page, OS_PAGE, 0x04);
        free_page(page);
    }

    /// A thread never waits for its own change: a fault it takes inside one is looked at
    /// once.
    #[test]
    fn a_thread_never_waits_for_its_own_change() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;

        use super::{Access, Answer, OS_PAGE, changes, protect, respond};

        let _one = crate::win::tests::faulting();
        let page = fresh_page();
        assert!(protect(page, OS_PAGE, PAGE_READONLY));
        let changing = changes::begin(crate::span::Span::new(page, page + OS_PAGE));
        let mut looks = 0;
        assert_eq!(respond(page, Access::Write, &mut |_| looks += 1), Answer::NotOurs);
        drop(changing);
        assert_eq!(looks, 3, "one round");
        protect(page, OS_PAGE, 0x04);
        free_page(page);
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
