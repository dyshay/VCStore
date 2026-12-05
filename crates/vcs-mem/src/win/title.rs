//! [`TitleMemory`] on the process's own pages: the title's side in a run.
//!
//! The title runs in our process, so its memory is ours to read and write, but a guard of
//! `mem`'s may be over it. Reads and writes go through the OS's copy into the process
//! (`ReadProcessMemory`, and `NtWriteVirtualMemory` for writes), which fails instead of
//! faulting (`VIctory`'s `safecopy.rs` is the behavioural reference: a copy that fails,
//! never a fault on our threads). A landing into a page `mem` left no-access (bytes left
//! on the card) opens the page for the copy and puts the guard back.
//!
//! Writes do not go through `WriteProcessMemory`: before its copy it asks the OS for the
//! protection of the region written, an answer whose cost grows with the size of the
//! allocation holding it (about 3 ms per 4 KiB written into a touched gigabyte, measured),
//! and landings are many small writes into large title allocations, made while `mem`'s
//! lock is held. `NtWriteVirtualMemory` is the copy alone: it changes no protection, and
//! fails where a page is not writable, which then goes page by page ([`writable`]).
//!
//! A landing's runs into a section the HLE keeps a window on ([`super::window`]) skip all
//! of that: they are plain copies into the window, which shows the same physical bytes.
//!
//! The runs of a landing are written with plain stores that fail instead of faulting
//! ([`super::safecopy`]): a page writable as it is (no guard of ours) takes all its runs
//! with no system call, and a page opened for the landing (a read-only guard of ours, or
//! a page the title made read-only) takes them between its one opening and its one
//! closing, as before. Only the runs' bytes are written either way; a store that faults
//! (the title changed or freed the page meanwhile) leaves the rest of the page's runs to
//! the OS's copy, which fails or succeeds as it always did. Before, each run was one call
//! of the OS's copy: a retire of a million runs of three bytes made a million system
//! calls under `mem`'s lock (#152; measured on an RTX 4090 in a heavy scene, system calls
//! per 5 s went from 6.6 M to 35 k and frames from 0.40 to 0.49 a second).
//!
//! Reads are made the same way, with plain loads that fail instead of faulting
//! ([`plain_reads`]); the OS's copy reads only a page where a load faulted, and a page
//! under a no-access guard of ours, opened for it.
//!
//! **Known limit.** While a no-access page is open for a landing, a title thread may read
//! it half-landed; and on write-watched memory our landings are reported as writes (one
//! more copy to the card, never a missed one).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::guards::{Access, allows, protect, protection_now, protection_of_asked, without_write};
use super::table::{self, Entry};
use crate::card::TitleMemory;
use crate::guard::OS_PAGE;
use crate::iface::MemError;
use crate::span::{Addr, Backing, PhysSpan, Span};

/// The title's side in a run (module documentation).
#[derive(Debug, Default, Clone, Copy)]
pub struct ProcessTitle;

fn unmapped(at: Addr, len: usize) -> MemError {
    MemError::Unmapped(Span::new(at, at.saturating_add(len as u64)))
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The system's copy into a process's memory (`WriteProcessMemory` without its
    /// question about the region's protection first): an NTSTATUS, negative on failure.
    fn NtWriteVirtualMemory(
        process: HANDLE,
        base: *mut c_void,
        buffer: *const c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Reads through the OS's copy; whether all of it was read. A page that is not readable
/// fails it instead of faulting. Counted by reader ([`crate::copy_in_count`]).
fn os_read(at: Addr, out: &mut [u8]) -> bool {
    let started = std::time::Instant::now();
    let mut done = 0usize;
    // SAFETY: our own process; the OS checks the range and fails instead of faulting.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const c_void,
            out.as_mut_ptr().cast(),
            out.len(),
            &raw mut done,
        )
    };
    let read = ok != 0 && done == out.len();
    crate::copy_in_count::os_read(out.len(), started.elapsed(), read);
    read
}

/// Whether reads of title memory ([`ProcessTitle`]'s, so `mem`'s copy-in, the fills and
/// every other reader) are made with plain loads that fail instead of faulting
/// ([`super::safecopy::read`]), with no system call: wherever the copy exists. A read
/// that holds a page under a no-access guard of ours goes page by page, and that page is
/// opened for the OS's copy (no plain load touches it); a page where a plain load faults
/// is read with the OS's copy, which fails or succeeds as it always did. Measured on an
/// RTX 4090 in a heavy scene, two pairs of 300 s: the OS's copy took, per 5 s, 77 ms of
/// copy-in, 247 ms of the rest of the submitting thread and 3.5 s of the fills' checker;
/// with plain loads 1, 17 and 291 ms, and frames went from 0.88 to 0.95 and from 0.91 to
/// 1.07 a second. Tests compare with the OS's copy alone on their own thread.
fn plain_reads() -> bool {
    #[cfg(test)]
    if let Some(on) = PLAIN_READS_HERE.get() {
        return on;
    }
    cfg!(target_arch = "x86_64")
}

/// Reads with plain loads ([`plain_reads`]); whether all of it was read (a part may have
/// been). Counted by reader ([`crate::copy_in_count`]).
fn plain_read(at: Addr, out: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let started = std::time::Instant::now();
        // SAFETY: title memory, which no reference of ours covers mutably; a fault leaves
        // through the copy's failing exit.
        let read = unsafe { super::safecopy::read(out, at as *const u8) };
        crate::copy_in_count::plain_read(out.len(), started.elapsed(), read);
        read
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (at, out);
        false
    }
}

/// Writes through the OS's copy; whether all of it was written. A page that is not
/// writable fails it (a part may be written: writing it again writes the same bytes).
fn os_write(at: Addr, bytes: &[u8]) -> bool {
    OS_WRITES.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    OS_WRITES_HERE.set(OS_WRITES_HERE.get() + 1);
    let mut done = 0usize;
    // SAFETY: our own process; the OS checks the range and fails instead of faulting.
    let status = unsafe {
        NtWriteVirtualMemory(
            GetCurrentProcess(),
            at as *mut c_void,
            bytes.as_ptr().cast(),
            bytes.len(),
            &raw mut done,
        )
    };
    status >= 0 && done == bytes.len()
}

/// Writes that went page by page ([`writable`]), their pages, the questions to the OS
/// about a page's protection they needed (the table did not say), the times a claim found
/// a fault handler opening its page and the time it waited: totals since the start.
static SLOW_WRITES: AtomicU64 = AtomicU64::new(0);
static SLOW_PAGES: AtomicU64 = AtomicU64::new(0);
static SLOW_QUERIES: AtomicU64 = AtomicU64::new(0);
static OPENING_WAITS: AtomicU64 = AtomicU64::new(0);
static OPENING_NS: AtomicU64 = AtomicU64::new(0);
/// Copies by the OS into title memory (`NtWriteVirtualMemory`), and runs and bytes landed
/// through a section's own window instead ([`super::window`]): totals since the start.
static OS_WRITES: AtomicU64 = AtomicU64::new(0);
static WINDOW_RUNS: AtomicU64 = AtomicU64::new(0);
static WINDOW_BYTES: AtomicU64 = AtomicU64::new(0);
/// Pages of title memory a landing wrote runs into ([`write_page`]), runs given to
/// [`ProcessTitle::write_runs`], runs written with plain stores ([`super::safecopy`]),
/// and protection changes made to open a page for a write and close it again: totals
/// since the start.
static PAGES: AtomicU64 = AtomicU64::new(0);
static RUNS: AtomicU64 = AtomicU64::new(0);
static PLAIN_RUNS: AtomicU64 = AtomicU64::new(0);
static PROTECTS: AtomicU64 = AtomicU64::new(0);

/// Whether landings write runs with plain stores (module documentation): wherever the
/// copy exists. Tests compare with the OS's copy alone on their own thread.
fn bulk() -> bool {
    #[cfg(test)]
    if let Some(on) = BULK_HERE.get() {
        return on;
    }
    cfg!(target_arch = "x86_64")
}

/// Writes `runs`, all inside one page, in order: with plain stores while `plain` and they
/// do not fault, then with the OS's copy (the first store that faults sends it and the
/// runs after it there). The runs that could not be written.
fn copy_runs<'a>(runs: &[(Addr, &'a [u8])], mut plain: bool) -> Vec<(Addr, &'a [u8])> {
    let mut failed = Vec::new();
    let mut n = 0u64;
    for &(at, b) in runs {
        #[cfg(target_arch = "x86_64")]
        if plain {
            // SAFETY: title memory, written by no reference of ours; a fault leaves
            // through the copy's failing exit.
            if unsafe { super::safecopy::copy(at as *mut u8, b) } {
                n += 1;
                continue;
            }
            plain = false;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = &mut plain;
        if !os_write(at, b) {
            failed.push((at, b));
        }
    }
    PLAIN_RUNS.fetch_add(n, Ordering::Relaxed);
    #[cfg(test)]
    PLAIN_RUNS_HERE.set(PLAIN_RUNS_HERE.get() + n);
    failed
}

/// [`protect`], counted ([`PROTECTS`]).
#[track_caller]
fn counted_protect(at: u64, len: u64, protection: u32) -> bool {
    PROTECTS.fetch_add(1, Ordering::Relaxed);
    protect(at, len, protection)
}

#[cfg(test)]
thread_local! {
    /// The OS's copies made on this thread (tests count their own).
    static OS_WRITES_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Runs written with plain stores on this thread.
    static PLAIN_RUNS_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Plain stores for this thread's landings or the OS's copy alone (`None`: plain).
    static BULK_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Plain loads for this thread's reads or the OS's copy alone (`None`: the switch).
    static PLAIN_READS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// The first three as [`take_write_counts`] last took them.
static TAKEN: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// For the run's 5-second line: writes that went page by page, their pages, and the
/// questions to the OS they asked, since the last call.
#[must_use]
pub fn take_write_counts() -> [u64; 3] {
    let now = [&SLOW_WRITES, &SLOW_PAGES, &SLOW_QUERIES].map(|c| c.load(Ordering::Relaxed));
    std::array::from_fn(|k| now[k].saturating_sub(TAKEN[k].swap(now[k], Ordering::Relaxed)))
}

/// The totals since the start: page-by-page writes, their pages, questions to the OS,
/// waits for a fault handler opening the page, and their nanoseconds; the OS's copies;
/// runs and bytes landed through a section's window; pages landed into, runs given,
/// runs written with plain stores, and protection changes to open and close pages
/// (`crate::landing`).
#[must_use]
pub fn write_totals() -> [u64; 12] {
    [
        &SLOW_WRITES,
        &SLOW_PAGES,
        &SLOW_QUERIES,
        &OPENING_WAITS,
        &OPENING_NS,
        &OS_WRITES,
        &WINDOW_RUNS,
        &WINDOW_BYTES,
        &PAGES,
        &RUNS,
        &PLAIN_RUNS,
        &PROTECTS,
    ]
    .map(|c| c.load(Ordering::Relaxed))
}

/// Lands the runs whose bytes live in a section with a window registered
/// ([`super::window`]) through it, with plain copies; the others, returned, go through the
/// title's view. A run is landed through the window only whole (all its pages committed).
fn write_through_windows<'a>(runs: &[(Addr, PhysSpan, &'a [u8])]) -> Vec<(Addr, PhysSpan, &'a [u8])> {
    let windows = super::window::hold();
    let mut rest = Vec::new();
    let (mut n, mut bytes) = (0u64, 0u64);
    // The last section's window, looked up once for the runs into it (they come together).
    let mut last: Option<(u64, Option<&dyn super::window::SectionWindow>)> = None;
    for &(at, phys, b) in runs {
        let window = match phys.backing {
            Backing::Section(id) if !b.is_empty() => {
                let w = match last {
                    Some((l, w)) if l == id => w,
                    _ => {
                        let w = windows.window(id);
                        last = Some((id, w));
                        w
                    }
                };
                w.and_then(|w| w.at(phys.span.start, b.len() as u64))
            }
            _ => None,
        };
        let Some(to) = window else {
            rest.push((at, phys, b));
            continue;
        };
        // SAFETY: committed bytes of the section's own writable view, which stays mapped
        // while `windows` is held ([`super::window::SectionWindow::at`]); ours to write
        // as the card's write (the title's views alias them, as on the console).
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), to as *mut u8, b.len()) };
        n += 1;
        bytes += b.len() as u64;
    }
    drop(windows);
    WINDOW_RUNS.fetch_add(n, Ordering::Relaxed);
    WINDOW_BYTES.fetch_add(bytes, Ordering::Relaxed);
    rest
}

/// The protection a page whose own is `own` is opened with for a write: read-write, with
/// execute kept where it had it (code the title runs from it meanwhile still runs).
const fn opened(own: u32) -> u32 {
    const READ_WRITE: u32 = 0x04;
    const EXECUTE_READ_WRITE: u32 = 0x40;
    // PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY.
    if own & 0xf0 != 0 { EXECUTE_READ_WRITE } else { READ_WRITE }
}

/// Writes `runs`, all inside `page` ([`ProcessTitle::write_runs`]).
fn write_page(page: u64, runs: &[(Addr, &[u8])]) -> Result<(), MemError> {
    PAGES.fetch_add(1, Ordering::Relaxed);
    let entry = table::get(page);
    let bulk = bulk();
    // A read-only guard of ours is claimed and opened first; with plain stores, so is a
    // no-access one (no store could go). Others take the runs as they are.
    let open_first = matches!(entry, Entry::ReadOnly { .. } | Entry::Opening(_))
        || (bulk && matches!(entry, Entry::NoAccess(_)));
    let mut left: Vec<(Addr, &[u8])> = if open_first { runs.to_vec() } else { copy_runs(runs, bulk) };
    for ask_os in [false, true] {
        if left.is_empty() {
            return Ok(());
        }
        SLOW_WRITES.fetch_add(1, Ordering::Relaxed);
        SLOW_PAGES.fetch_add(1, Ordering::Relaxed);
        let todo = std::mem::take(&mut left);
        let opened = writable_asking(page, Access::Write, ask_os, || copy_runs(&todo, bulk));
        left = opened.unwrap_or(todo);
    }
    if left.is_empty() { Ok(()) } else { Err(unmapped(page, OS_PAGE as usize)) }
}

/// Runs `f` with `page` writable (and readable), then gives it back the protection it had;
/// `None` if the page is not there or cannot be opened. `also`: the access `f` needs
/// besides writing (a read for an update).
///
/// A read-only guard of ours is claimed in the table first, as the fault handler claims
/// it, and given back after: a title write faulting meanwhile waits, then opens it
/// itself. Opening and putting back without the claim could interleave with the handler's
/// opening and leave the OS read-only under an entry that says open. Other pages are not
/// opened by anyone else while `mem` (the caller) holds them.
fn writable<R>(page: u64, also: Access, f: impl FnOnce() -> R) -> Option<R> {
    writable_asking(page, also, false, f)
}

/// [`writable`]; with `ask_os`, a page with no guard of ours has its protection asked of
/// the OS, not taken from the table (a retry after a write the table said would go).
fn writable_asking<R>(page: u64, also: Access, ask_os: bool, f: impl FnOnce() -> R) -> Option<R> {
    let usable = |p: u32| allows(p, Access::Write) && allows(p, also);
    loop {
        match table::get(page) {
            Entry::Opening(_) => {
                // A fault handler is opening it: waited out, counted.
                let start = std::time::Instant::now();
                while matches!(table::get(page), Entry::Opening(_)) {
                    std::thread::yield_now();
                }
                OPENING_WAITS.fetch_add(1, Ordering::Relaxed);
                OPENING_NS.fetch_add(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
            }
            Entry::ReadOnly { own, head } => {
                if !table::replace(page, Entry::ReadOnly { own, head }, Entry::Opening(own)) {
                    continue;
                }
                let open = counted_protect(page, OS_PAGE, if usable(own) { own } else { opened(own) });
                let r = open.then(f);
                counted_protect(page, OS_PAGE, without_write(own));
                table::set(page, Entry::ReadOnly { own, head });
                return r;
            }
            _ => {
                // From the table where it knows (no question to the OS, whose cost grows
                // with the allocation).
                let (was, asked) = if ask_os { (protection_now(page), true) } else { protection_of_asked(page) };
                SLOW_QUERIES.fetch_add(u64::from(asked), Ordering::Relaxed);
                let was = was?;
                if usable(was) {
                    return Some(f());
                }
                if !counted_protect(page, OS_PAGE, opened(was)) {
                    return None;
                }
                let r = f();
                counted_protect(page, OS_PAGE, was);
                return Some(r);
            }
        }
    }
}

impl TitleMemory for ProcessTitle {
    fn read(&mut self, at: Addr, _phys: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        if out.is_empty() {
            return Ok(());
        }
        // A no-access guard of ours over a page of it: `mem` left bytes on the card in that
        // block, and reads the title's own bytes beside them (what the card did not
        // change). Such a page is opened for the read and closed again, as a landing opens
        // it. Refused, the read looked like memory nothing maps, and those bytes were cut
        // out of their submission. Any other page that refuses the read still does.
        let end = at + out.len() as u64;
        let first = at & !(OS_PAGE - 1);
        let ours = |page: u64| matches!(table::get(page), Entry::NoAccess(_));
        let plain = plain_reads();
        if plain {
            // Plain loads never touch a no-access guard of ours (it would fault and send
            // the read to the OS's copy anyway): such a read goes page by page.
            if !(first..end).step_by(OS_PAGE as usize).any(ours) && plain_read(at, out) {
                return Ok(());
            }
        } else if os_read(at, out) {
            return Ok(());
        } else if !(first..end).step_by(OS_PAGE as usize).any(ours) {
            return Err(unmapped(at, out.len()));
        }
        let mut page = first;
        while page < end {
            let from = page.max(at);
            let to = (page + OS_PAGE).min(end);
            let part = &mut out[(from - at) as usize..(to - at) as usize];
            let len = part.len();
            let read = if ours(page) {
                crate::copy_in_count::opened_for_read();
                writable(page, Access::Read, || os_read(from, part))
            } else if plain && plain_read(from, part) {
                Some(true)
            } else {
                // Where a plain load faulted (a page gone or not readable meanwhile, a guard
                // page, a guard of ours set since the look): the OS's copy, as without
                // the switch.
                Some(os_read(from, part))
            };
            if read != Some(true) {
                return Err(unmapped(from, len));
            }
            page += OS_PAGE;
        }
        Ok(())
    }

    fn write(&mut self, at: Addr, _phys: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let end = at + bytes.len() as u64;
        let first = at & !(OS_PAGE - 1);
        // Pages under a read-only guard of ours go one by one, claimed in the table first
        // ([`writable`]): opened without the claim, a page a title write is opening
        // meanwhile could be closed again under an entry that says open, and the title's
        // next write there would fault for nothing ours. The others go in one copy, which
        // fails where a page is not writable: a page the title itself made read-only or
        // execute-read then goes page by page too, opened for the copy and given back its
        // protection (`WriteProcessMemory`, used before, opened some such pages itself).
        let guarded = (first..end)
            .step_by(OS_PAGE as usize)
            .any(|p| matches!(table::get(p), Entry::ReadOnly { .. } | Entry::Opening(_)));
        if !guarded && os_write(at, bytes) {
            return Ok(());
        }
        SLOW_WRITES.fetch_add(1, Ordering::Relaxed);
        let mut page = first;
        while page < end {
            SLOW_PAGES.fetch_add(1, Ordering::Relaxed);
            let from = page.max(at);
            let to = (page + OS_PAGE).min(end);
            let part = &bytes[(from - at) as usize..(to - at) as usize];
            match writable(page, Access::Write, || os_write(from, part)) {
                Some(true) => {}
                _ => return Err(unmapped(from, part.len())),
            }
            page += OS_PAGE;
        }
        Ok(())
    }

    /// The runs page by page, each page opened at most once for all its runs (never two
    /// pages at a time): a page under a read-only guard of ours is claimed and opened once;
    /// another takes each run with the copy alone, and the runs that fail go through one
    /// opening of the page. A page whose runs fail even then has its protection asked of
    /// the OS (the title may have changed or freed it meanwhile: the claim does not pin a
    /// page in the OS) and is tried once more; then it is reported (the first error), and
    /// the other pages are written. The guard and the table entry are put back on every
    /// path. Each run is written with plain stores that fail instead of faulting, and
    /// where one faults with the OS's copy (module documentation); only the runs' bytes
    /// are written.
    ///
    /// Runs into a section with a window ([`super::window`]) go through it first, with plain
    /// copies: no system call, no protection changed, no page of the title opened.
    fn write_runs(&mut self, runs: &[(Addr, PhysSpan, &[u8])]) -> Result<(), MemError> {
        RUNS.fetch_add(runs.len() as u64, Ordering::Relaxed);
        let runs = write_through_windows(runs);
        let runs = runs.as_slice();
        let mut first = Ok(());
        let mut page_runs: Vec<(Addr, &[u8])> = Vec::new();
        let mut page = None;
        let flush = |page: u64, runs: &mut Vec<(Addr, &[u8])>, first: &mut Result<(), MemError>| {
            if let Err(e) = write_page(page, runs)
                && first.is_ok()
            {
                *first = Err(e);
            }
            runs.clear();
        };
        for &(at, _, bytes) in runs {
            // A run that straddles pages is cut at each page's end.
            let mut done = 0usize;
            while done < bytes.len() {
                let from = at + done as u64;
                let this = from & !(OS_PAGE - 1);
                let n = ((this + OS_PAGE - from) as usize).min(bytes.len() - done);
                if page != Some(this) {
                    if let Some(p) = page {
                        flush(p, &mut page_runs, &mut first);
                    }
                    page = Some(this);
                }
                page_runs.push((from, &bytes[done..done + n]));
                done += n;
            }
        }
        if let Some(p) = page {
            flush(p, &mut page_runs, &mut first);
        }
        first
    }

    /// Into a section with a window ([`super::window`]): the changed bytes stored through
    /// it in one pass, with plain stores (no list of runs, no system call, no protection
    /// changed). Elsewhere, by runs ([`crate::card::write_changed_by_runs`]).
    fn write_changed(&mut self, at: Addr, phys: PhysSpan, before: Option<&[u8]>, after: &[u8]) -> Result<u64, MemError> {
        if let Backing::Section(id) = phys.backing
            && !after.is_empty()
        {
            let windows = super::window::hold();
            if let Some(to) = windows.at(id, phys.span.start, after.len() as u64) {
                // SAFETY: committed bytes of the section's own writable view, which stays
                // mapped while `windows` is held ([`super::window::SectionWindow::at`]);
                // ours to write as the card's write (the title's views alias them, as on
                // the console), apart from both slices.
                let stored = unsafe { crate::merge::store_changed(to as *mut u8, before, after) };
                drop(windows);
                WINDOW_RUNS.fetch_add(1, Ordering::Relaxed);
                WINDOW_BYTES.fetch_add(stored, Ordering::Relaxed);
                return Ok(stored);
            }
        }
        crate::card::write_changed_by_runs(self, at, phys, before, after)
    }

    /// One atomic read-modify-write in place: the title's own atomics on the label see it
    /// whole. A page a guard of ours closes is opened for it, as for a landing.
    fn update(
        &mut self,
        at: Addr,
        phys: PhysSpan,
        bytes: u8,
        f: &mut dyn FnMut(u64) -> u64,
    ) -> Result<u64, MemError> {
        let aligned = matches!(bytes, 4 | 8) && at.is_multiple_of(u64::from(bytes)) && at != 0;
        if !aligned {
            return Err(MemError::BadLabel(at));
        }
        let _ = phys;
        let page = at & !(OS_PAGE - 1);
        // A label never crosses a page (aligned to its width): a guard of ours over it is
        // opened for the update and put back.
        let mut new = 0;
        let updated = writable(page, Access::Read, || {
            if bytes == 4 {
                // SAFETY: committed, readable and writable now, aligned to its width.
                let a = unsafe { AtomicU32::from_ptr(at as *mut u32) };
                let _ = a.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    new = f(u64::from(v)) & 0xFFFF_FFFF;
                    Some(new as u32)
                });
            } else {
                // SAFETY: as above.
                let a = unsafe { AtomicU64::from_ptr(at as *mut u64) };
                let _ = a.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    new = f(v);
                    Some(new)
                });
            }
        });
        if updated.is_none() {
            return Err(unmapped(at, usize::from(bytes)));
        }
        Ok(new)
    }
}

#[cfg(test)]
mod tests {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };

    use super::*;
    use crate::win::guards::protection_now;

    /// A landing into a page under a read-only guard of ours while a title write opens
    /// it (the fault handler's claim, open, note, here on another thread): whatever the
    /// order, a page the table says is open is writable on the OS. Before the landing
    /// claimed the page, the OS's copy (or our own open-and-put-back) could put the guard
    /// back over the handler's opening: the table said open, the OS read-only, and the
    /// title's next write faulted with no guard of ours to answer it.
    #[test]
    fn a_landing_never_closes_a_page_the_handler_opened() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        // SAFETY: a fresh page of our own, freed at the end.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(page, 0);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 0x1000));
        let stop = Arc::new(AtomicBool::new(false));
        // The title's writes: each finds the guard, claims, opens and notes the page open.
        let title = {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    // A write faults only where the OS has the page read-only.
                    let faults = protection_now(page).is_some_and(|p| !allows(p, Access::Write));
                    let ro = Entry::ReadOnly { own: PAGE_READWRITE, head: true };
                    if faults && table::replace(page, ro, Entry::Opening(PAGE_READWRITE)) {
                        protect(page, OS_PAGE, PAGE_READWRITE);
                        table::set(page, Entry::Open(PAGE_READWRITE));
                    }
                    std::hint::spin_loop();
                }
            })
        };
        let mut t = ProcessTitle;
        let mut closed_under_open = 0;
        for i in 0..20_000u32 {
            // `mem` guards the page again, as `set_guard` does: the entry first, then the
            // protection where the page was open (a page still guarded is left as it is)...
            let ro = Entry::ReadOnly { own: PAGE_READWRITE, head: true };
            let was = loop {
                match table::get(page) {
                    Entry::Opening(_) => std::thread::yield_now(),
                    e => break e,
                }
            };
            if was != ro {
                table::set(page, ro);
                protect(page, OS_PAGE, without_write(PAGE_READWRITE));
            }
            // ...and lands bytes into it.
            // Every other landing as a batch of runs (one opening of the page for both).
            let bytes = i.to_le_bytes();
            let landed = if i % 2 == 0 {
                t.write(page + 0x10, phys, &bytes)
            } else {
                t.write_runs(&[(page + 0x10, phys, &bytes[..2]), (page + 0x12, phys, &bytes[2..])])
            };
            if let Err(e) = landed {
                panic!("write {i}: {e:?}, entry {:?}, os {:?}", table::get(page), protection_now(page));
            }
            // Only the title's thread runs now, and it only ever opens: an open entry over
            // a page the OS has read-only is ours to blame.
            if table::get(page) == Entry::Open(PAGE_READWRITE)
                && !protection_now(page).is_some_and(|p| allows(p, Access::Write))
            {
                closed_under_open += 1;
            }
        }
        stop.store(true, Ordering::Relaxed);
        title.join().unwrap();
        table::forget_open(page);
        table::set(page, Entry::Free);
        // SAFETY: ours, from above.
        unsafe { VirtualFree(page as *mut c_void, 0, MEM_RELEASE) };
        assert_eq!(closed_under_open, 0, "pages left read-only under an open entry");
    }

    #[test]
    fn reads_fail_instead_of_faulting_and_writes_reach_closed_pages() {
        // SAFETY: two fresh pages of our own, freed at the end.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(base, 0);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 0x2000));
        let mut t = ProcessTitle;
        // Across both pages, the second closed.
        assert!(protect(base + 0x1000, 0x1000, PAGE_NOACCESS));
        let mut out = [0u8; 16];
        assert!(t.read(base + 0x1ff8, phys, &mut out).is_err(), "no fault, a refusal");
        let bytes: Vec<u8> = (0..32).collect();
        t.write(base + 0xff0, phys, &bytes).unwrap();
        assert_eq!(protection_now(base + 0x1000), Some(PAGE_NOACCESS), "closed again");
        assert!(protect(base + 0x1000, 0x1000, PAGE_READWRITE));
        let mut back = [0u8; 32];
        t.read(base + 0xff0, phys, &mut back).unwrap();
        assert_eq!(&back[..], &bytes[..]);
        // SAFETY: ours, from above.
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    }

    /// `mem` reads the title's bytes on a page it left no-access (bytes left on the card
    /// beside them): the read goes, across an open page and the guarded one, and the guard
    /// is back after. Refused, the bytes were taken for unmapped memory and cut out of
    /// their submission.
    #[test]
    fn reads_reach_pages_under_a_no_access_guard_of_ours() {
        let base = pages(2);
        let bytes: Vec<u8> = (0..32).map(|i| 0xa0 + i).collect();
        ProcessTitle.write(base + 0xff0, PhysSpan::new(Backing::Section(1), Span::new(0, 32)), &bytes).unwrap();
        // Guarded as `mem` does: the table first, then the OS.
        let guarded = base + OS_PAGE;
        table::set(guarded, Entry::NoAccess(PAGE_READWRITE));
        assert!(protect(guarded, OS_PAGE, PAGE_NOACCESS));
        assert_eq!(read_back(base + 0xff0, 32), bytes, "across the open page and the guarded one");
        assert_eq!(read_back(guarded + 4, 2), &bytes[20..22], "inside the guarded one");
        assert_eq!(protection_now(guarded), Some(PAGE_NOACCESS), "closed again");
        assert_eq!(table::get(guarded), Entry::NoAccess(PAGE_READWRITE));
        assert!(protect(guarded, OS_PAGE, PAGE_READWRITE));
        table::set(guarded, Entry::Free);
        free(base);
    }

    /// Reads with plain loads give the bytes the OS's copy gives,
    /// across an open page and one under a no-access guard of ours (that page read by the
    /// OS's copy, opened and closed again, never touched by a plain load: its guard and
    /// its entry are as they were); a page the title closed itself, or decommitted, refuses
    /// the read with no fault, as without the switch.
    #[test]
    fn plain_reads_read_the_same_bytes_and_leave_our_guards_alone() {
        use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
        let base = pages(4);
        let bytes: Vec<u8> = (0..0x2000u32).map(|i| (i * 7 + i / 97) as u8).collect();
        ProcessTitle.write(base + 0x800, PhysSpan::new(Backing::Section(1), Span::new(0, 0x2000)), &bytes).unwrap();
        let guarded = base + OS_PAGE;
        table::set(guarded, Entry::NoAccess(PAGE_READWRITE));
        assert!(protect(guarded, OS_PAGE, PAGE_NOACCESS));
        let read_both = |at: u64, n: usize| {
            let mut got = Vec::new();
            for plain in [false, true] {
                PLAIN_READS_HERE.set(Some(plain));
                let mut out = vec![0u8; n];
                let phys = PhysSpan::new(Backing::Section(1), Span::new(0, n as u64));
                got.push(ProcessTitle.read(at, phys, &mut out).map(|()| out));
            }
            PLAIN_READS_HERE.set(None);
            // The same bytes, or both refused (a refusal names the part refused, which
            // differs: the plain path goes page by page).
            assert_eq!(got[0].as_ref().ok(), got[1].as_ref().ok(), "the same with plain loads, at {:#x}", at - base);
            got.pop().unwrap()
        };
        assert_eq!(read_both(base + 0x800, 0x2000).unwrap(), bytes, "across the open page and the guarded one");
        assert_eq!(read_both(guarded + 4, 2).unwrap(), &bytes[0x804..0x806], "inside the guarded one");
        assert_eq!(read_both(base + 0x900, 0x10).unwrap(), &bytes[0x100..0x110], "in the open page alone");
        assert_eq!(protection_now(guarded), Some(PAGE_NOACCESS), "closed again");
        assert_eq!(table::get(guarded), Entry::NoAccess(PAGE_READWRITE), "its entry as it was");
        // A page the title closed itself (no entry of ours), and one decommitted.
        assert!(protect(base + 2 * OS_PAGE, OS_PAGE, PAGE_NOACCESS));
        // SAFETY: the last page of ours, from `pages`.
        assert_ne!(unsafe { VirtualFree((base + 3 * OS_PAGE) as *mut c_void, OS_PAGE as usize, MEM_DECOMMIT) }, 0);
        assert!(read_both(base + 2 * OS_PAGE - 8, 16).is_err(), "a page the title closed");
        assert!(read_both(base + 3 * OS_PAGE - 8, 16).is_err(), "a page decommitted");
        assert!(read_both(base + 3 * OS_PAGE + 8, 16).is_err());
        assert!(protect(guarded, OS_PAGE, PAGE_READWRITE));
        table::set(guarded, Entry::Free);
        free(base);
    }

    /// Fresh committed pages of our own, read-write, `n` of them.
    fn pages(n: u64) -> u64 {
        // SAFETY: fresh pages of our own, freed by the caller.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), (n * OS_PAGE) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(base, 0);
        base
    }

    fn free(base: u64) {
        // SAFETY: ours, from `pages`.
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    }

    fn read_back(at: u64, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; n];
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, n as u64));
        ProcessTitle.read(at, phys, &mut out).unwrap();
        out
    }

    /// Guards `[base, base + n pages)` read-only as `mem` does: the table first, then the OS.
    fn guard(base: u64, n: u64) {
        for k in 0..n {
            table::set(base + k * OS_PAGE, Entry::ReadOnly { own: PAGE_READWRITE, head: k == 0 });
        }
        assert!(protect(base, n * OS_PAGE, without_write(PAGE_READWRITE)));
    }

    fn unguard(base: u64, n: u64) {
        assert!(protect(base, n * OS_PAGE, PAGE_READWRITE));
        for k in 0..n {
            table::set(base + k * OS_PAGE, Entry::Free);
        }
    }

    /// The ring's records of `page` made after order number `after`, of one kind.
    fn since(page: u64, after: u64, kind: super::super::ring::Kind) -> usize {
        super::super::ring::of_page(page).iter().filter(|r| r.seq > after && r.kind == kind).count()
    }

    fn last_seq(pages: &[u64]) -> u64 {
        pages.iter().flat_map(|&p| super::super::ring::of_page(p)).map(|r| r.seq).max().unwrap_or(0)
    }

    /// Ten thousand changed runs over four guarded pages land with one claim and two
    /// protection changes a page, exactly, and a store the title made to a byte no run
    /// covers stays. One write each, before, took a claim and two protection changes per
    /// run: a million runs of two bytes held `mem`'s lock for eight seconds.
    #[test]
    fn many_runs_over_guarded_pages_open_each_page_once() {
        use super::super::ring::Kind;
        let base = pages(4);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 4 * OS_PAGE));
        let offsets: Vec<u64> = (0..10_000u64).map(|i| i * 4 * OS_PAGE / 10_000).collect();
        // The title's store before the landing, to a byte no run covers.
        let free_byte = (0..4 * OS_PAGE).find(|o| !offsets.contains(o)).expect("a byte no run covers");
        // SAFETY: our own committed page, writable before the guard goes on.
        unsafe { std::ptr::write_volatile((base + free_byte) as *mut u8, 0xEE) };
        guard(base, 4);
        let value = [0xABu8];
        let runs: Vec<(Addr, PhysSpan, &[u8])> = offsets.iter().map(|&o| (base + o, phys, &value[..])).collect();
        let pages_of: Vec<u64> = (0..4).map(|k| base + k * OS_PAGE).collect();
        let after = last_seq(&pages_of);
        ProcessTitle.write_runs(&runs).unwrap();
        for &p in &pages_of {
            assert_eq!(since(p, after, Kind::Replaced), 1, "claimed once: {p:#x}");
            assert_eq!(since(p, after, Kind::Protect), 2, "opened once, closed once: {p:#x}");
            assert_eq!(protection_now(p), Some(without_write(PAGE_READWRITE)), "the guard is back");
            assert_eq!(table::get(p), Entry::ReadOnly { own: PAGE_READWRITE, head: p == base });
        }
        let all = read_back(base, (4 * OS_PAGE) as usize);
        for &o in &offsets {
            assert_eq!(all[o as usize], 0xAB, "run at {o}");
        }
        assert_eq!(all[free_byte as usize], 0xEE, "the title's store to an unchanged byte stays");
        unguard(base, 4);
        free(base);
    }

    /// A run across a page boundary, the first page guarded, the second not: both parts
    /// land, the guard goes back on the first page only.
    #[test]
    fn a_run_straddling_two_pages_lands_whole() {
        let base = pages(2);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 2 * OS_PAGE));
        guard(base, 1);
        let bytes: Vec<u8> = (0..64).collect();
        ProcessTitle.write_runs(&[(base + OS_PAGE - 32, phys, &bytes)]).unwrap();
        assert_eq!(read_back(base + OS_PAGE - 32, 64), bytes);
        assert_eq!(protection_now(base), Some(without_write(PAGE_READWRITE)));
        assert_eq!(protection_now(base + OS_PAGE), Some(PAGE_READWRITE));
        unguard(base, 1);
        free(base);
    }

    /// A page decommitted while a landing is under way (the title freed it through the
    /// HLE, which acts on the OS whatever `mem` holds): its runs are refused, no fault, and
    /// the other page's runs land; a page the title made read-only (the table not told)
    /// takes its runs and gets its protection back.
    #[test]
    fn a_page_gone_or_made_read_only_under_a_landing() {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, PAGE_READONLY};
        let base = pages(3);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 3 * OS_PAGE));
        // The table says open, as it was before the title's calls.
        for k in 0..3 {
            table::set(base + k * OS_PAGE, Entry::Open(PAGE_READWRITE));
        }
        // SAFETY: our own page, decommitted on purpose.
        assert_ne!(unsafe { VirtualFree((base + OS_PAGE) as *mut c_void, OS_PAGE as usize, MEM_DECOMMIT) }, 0);
        assert!(protect(base + 2 * OS_PAGE, OS_PAGE, PAGE_READONLY));
        let one = [7u8; 4];
        let r = ProcessTitle.write_runs(&[(base + 8, phys, &one), (base + OS_PAGE + 8, phys, &one), (base + 2 * OS_PAGE + 8, phys, &one)]);
        assert!(matches!(r, Err(MemError::Unmapped(s)) if s.start == base + OS_PAGE), "{r:?}");
        assert_eq!(read_back(base + 8, 4), one, "the page before landed");
        assert_eq!(read_back(base + 2 * OS_PAGE + 8, 4), one, "the read-only page took its runs");
        assert_eq!(protection_now(base + 2 * OS_PAGE), Some(PAGE_READONLY), "and has its protection back");
        for k in 0..3 {
            table::set(base + k * OS_PAGE, Entry::Free);
        }
        free(base);
    }

    /// Pages the title itself made read-only or execute-read (no guard of ours): the
    /// one-copy write fails on them, and the page-by-page path opens each for its copy and
    /// gives it back its protection, execute kept; a write over a writable page and such
    /// a page lands whole.
    #[test]
    fn writes_land_in_pages_the_title_made_read_only_or_execute_read() {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_READONLY};
        let base = pages(3);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 3 * OS_PAGE));
        let mut t = ProcessTitle;
        assert!(protect(base + OS_PAGE, OS_PAGE, PAGE_READONLY));
        assert!(protect(base + 2 * OS_PAGE, OS_PAGE, PAGE_EXECUTE_READ));
        assert!(!os_write(base + OS_PAGE, &[1]), "the one copy changes no protection");
        // Within the read-only page.
        t.write(base + OS_PAGE + 8, phys, &[7; 16]).unwrap();
        assert_eq!(read_back(base + OS_PAGE + 8, 16), vec![7; 16]);
        assert_eq!(protection_now(base + OS_PAGE), Some(PAGE_READONLY));
        // Across the writable page and the read-only one.
        let bytes: Vec<u8> = (0..64).collect();
        t.write(base + OS_PAGE - 32, phys, &bytes).unwrap();
        assert_eq!(read_back(base + OS_PAGE - 32, 64), bytes);
        assert_eq!(protection_now(base), Some(PAGE_READWRITE));
        assert_eq!(protection_now(base + OS_PAGE), Some(PAGE_READONLY));
        // Into the execute-read page: opened with execute kept, and given it back.
        assert_eq!(opened(PAGE_EXECUTE_READ), 0x40, "execute-read-write while open");
        assert_eq!(opened(PAGE_READONLY), PAGE_READWRITE);
        t.write(base + 2 * OS_PAGE, phys, &[0xc3; 4]).unwrap();
        assert_eq!(read_back(base + 2 * OS_PAGE, 4), vec![0xc3; 4]);
        assert_eq!(protection_now(base + 2 * OS_PAGE), Some(PAGE_EXECUTE_READ));
        assert!(protect(base, 3 * OS_PAGE, PAGE_READWRITE));
        free(base);
    }

    /// A write into memory that is only reserved, or not there at all, is refused, never a
    /// fault.
    #[test]
    fn writes_to_unmapped_memory_are_refused() {
        // SAFETY: a fresh reservation of our own, freed at the end.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), (2 * OS_PAGE) as usize, MEM_RESERVE, PAGE_READWRITE)
        } as u64;
        assert_ne!(base, 0);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 2 * OS_PAGE));
        let mut t = ProcessTitle;
        assert!(matches!(t.write(base + 16, phys, &[1; 8]), Err(MemError::Unmapped(_))));
        assert!(t.write(base + OS_PAGE - 4, phys, &[1; 8]).is_err());
        free(base);
    }

    /// A page under a read-only guard of ours is claimed for the write (the table says
    /// opening meanwhile) and closed again after, with the entry back as it was.
    #[test]
    fn writes_into_our_read_only_guards_take_the_claim() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let base = pages(1);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, OS_PAGE));
        let ro = Entry::ReadOnly { own: PAGE_READWRITE, head: true };
        table::set(base, ro);
        assert!(protect(base, OS_PAGE, without_write(PAGE_READWRITE)));
        let mut t = ProcessTitle;
        t.write(base + 0x40, phys, &[9; 32]).unwrap();
        assert_eq!(read_back(base + 0x40, 32), vec![9; 32]);
        assert_eq!(table::get(base), ro, "the claim given back");
        assert_eq!(protection_now(base), Some(PAGE_READONLY), "the guard put back");
        table::set(base, Entry::Free);
        assert!(protect(base, OS_PAGE, PAGE_READWRITE));
        free(base);
    }

    /// The cost of a small write into a large allocation: `WriteProcessMemory` asked the
    /// OS for the region's protection first, at about 3 ms per write into a touched
    /// gigabyte. Run with `cargo test --release -p vcs-mem --lib -- --ignored
    /// small_writes_into`.
    #[test]
    #[ignore = "a timing: a gigabyte committed and touched"]
    fn small_writes_into_a_large_allocation_cost_what_their_bytes_cost() {
        const GIB: u64 = 1 << 30;
        let base = pages(GIB / OS_PAGE);
        // SAFETY: the gigabyte just committed; every page touched, as the title's are.
        unsafe { std::ptr::write_bytes(base as *mut u8, 1, GIB as usize) };
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, GIB));
        let mut t = ProcessTitle;
        let bytes = vec![5u8; OS_PAGE as usize];
        let n = 64u32;
        let start = std::time::Instant::now();
        for i in 0..n {
            t.write(base + u64::from(i) * 64 * OS_PAGE, phys, &bytes).unwrap();
        }
        let each = start.elapsed() / n;
        free(base);
        assert!(each < std::time::Duration::from_micros(50), "{each:?} a write");
    }

    #[test]
    fn labels_update_open_and_closed_pages() {
        // SAFETY: two fresh pages of our own, freed at the end.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as u64;
        assert_ne!(base, 0);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 0x2000));
        let mut t = ProcessTitle;
        t.write(base + 8, phys, &0b001u32.to_le_bytes()).unwrap();
        assert_eq!(
            t.update(base + 8, phys, 4, &mut |v| v | 0b100).unwrap(),
            0b101,
            "open: atomic"
        );
        assert!(protect(base + 0x1000, 0x1000, PAGE_NOACCESS));
        t.write(base + 0x1000, phys, &u64::MAX.to_le_bytes())
            .unwrap();
        assert_eq!(
            t.update(base + 0x1000, phys, 8, &mut |v| v.wrapping_add(2))
                .unwrap(),
            1,
            "closed: opened for it"
        );
        assert_eq!(protection_now(base + 0x1000), Some(PAGE_NOACCESS));
        assert!(
            t.update(base + 2, phys, 4, &mut |v| v).is_err(),
            "misaligned"
        );
        assert!(protect(base + 0x1000, 0x1000, PAGE_READWRITE));
        // SAFETY: ours, from above.
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    }

    /// Runs `f` with this thread's landings writing with plain stores or with the OS's
    /// copy alone (as before #152), then with plain stores again.
    fn with_bulk<R>(on: bool, f: impl FnOnce() -> R) -> R {
        BULK_HERE.set(Some(on));
        let r = f();
        BULK_HERE.set(None);
        r
    }

    /// A landing's pages, as [`same_bytes_with_and_without_bulk`] sets each up.
    #[derive(Clone, Copy, Debug)]
    enum Setup {
        /// No guard of ours, the table not told (`Free`).
        Free,
        /// No guard of ours, the table says open read-write.
        Open,
        /// A read-only guard of ours.
        Guarded,
        /// The title made it read-only (the table says open read-write).
        TitleReadOnly,
        /// Decommitted under the landing (the table says open).
        Gone,
    }

    /// Lands `runs` (offsets and bytes, into `n` pages set up as `setups`, the title's
    /// own bytes `fill` first and a title store at `free_byte`) with or without plain
    /// stores: the result, the pages' bytes after, and their protections.
    fn land_once(bulk: bool, setups: &[Setup], fill: &[u8], runs: &[(u64, Vec<u8>)]) -> (bool, Vec<u8>, Vec<Option<u32>>) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, PAGE_READONLY};
        let n = setups.len() as u64;
        let base = pages(n);
        // SAFETY: our own committed pages, writable now.
        unsafe { std::ptr::copy_nonoverlapping(fill.as_ptr(), base as *mut u8, fill.len()) };
        for (k, s) in setups.iter().enumerate() {
            let page = base + k as u64 * OS_PAGE;
            match s {
                Setup::Free => table::set(page, Entry::Free),
                Setup::Open => table::set(page, Entry::Open(PAGE_READWRITE)),
                Setup::Guarded => guard(page, 1),
                Setup::TitleReadOnly => {
                    table::set(page, Entry::Open(PAGE_READWRITE));
                    assert!(protect(page, OS_PAGE, PAGE_READONLY));
                }
                Setup::Gone => {
                    table::set(page, Entry::Open(PAGE_READWRITE));
                    // SAFETY: our own page, decommitted on purpose.
                    assert_ne!(unsafe { VirtualFree(page as *mut c_void, OS_PAGE as usize, MEM_DECOMMIT) }, 0);
                }
            }
        }
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, n * OS_PAGE));
        let r: Vec<(Addr, PhysSpan, &[u8])> = runs.iter().map(|(o, b)| (base + o, phys, &b[..])).collect();
        let ok = with_bulk(bulk, || ProcessTitle.write_runs(&r)).is_ok();
        let prot: Vec<Option<u32>> = (0..n).map(|k| protection_now(base + k * OS_PAGE)).collect();
        let mut after = Vec::new();
        for (k, s) in setups.iter().enumerate() {
            let page = base + k as u64 * OS_PAGE;
            if matches!(s, Setup::Gone) {
                after.extend(std::iter::repeat_n(0xCD, OS_PAGE as usize));
            } else {
                assert!(protect(page, OS_PAGE, PAGE_READWRITE));
                after.extend(read_back(page, OS_PAGE as usize));
            }
            table::set(page, Entry::Free);
        }
        free(base);
        (ok, after, prot)
    }

    /// Random runs over pages of every kind land the same bytes with plain stores as with
    /// the OS's copy, one by one: the same result, the same bytes everywhere (the title's
    /// bytes between the runs untouched), the same protections after.
    #[test]
    fn same_bytes_with_and_without_bulk() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let all = [Setup::Free, Setup::Open, Setup::Guarded, Setup::TitleReadOnly, Setup::Gone];
        for round in 0..20 {
            let setups: Vec<Setup> = (0..4).map(|_| all[(next() % 5) as usize]).collect();
            let len = setups.len() as u64 * OS_PAGE;
            let fill: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            // Runs sorted and disjoint, some across page edges, of 1 to 40 bytes.
            let mut runs = Vec::new();
            let mut at = next() % 16;
            while at < len {
                let n = (1 + next() % 40).min(len - at);
                runs.push((at, (0..n).map(|_| next() as u8).collect::<Vec<u8>>()));
                at += n + 1 + next() % 64;
            }
            let old = land_once(false, &setups, &fill, &runs);
            let new = land_once(true, &setups, &fill, &runs);
            assert_eq!(old.0, new.0, "round {round} {setups:?}: the result");
            assert!(old.1 == new.1, "round {round} {setups:?}: the bytes");
            assert_eq!(old.2, new.2, "round {round} {setups:?}: the protections");
            // And the bytes are the runs over the title's own.
            let mut want = fill.clone();
            for (o, b) in &runs {
                want[*o as usize..*o as usize + b.len()].copy_from_slice(b);
            }
            for (k, s) in setups.iter().enumerate() {
                let r = k * OS_PAGE as usize..(k + 1) * OS_PAGE as usize;
                if !matches!(s, Setup::Gone) {
                    assert!(new.1[r.clone()] == want[r], "round {round} page {k} {s:?}");
                }
            }
        }
    }

    /// With plain stores, ten thousand runs over unguarded pages take no system call and
    /// none over guarded ones but the claim and two protection changes a page; the guard
    /// is back, and the title's store to a byte no run covers stays.
    #[test]
    fn bulk_landing_makes_no_copy_by_the_os() {
        use super::super::ring::Kind;
        for guarded in [false, true] {
            let base = pages(4);
            let phys = PhysSpan::new(Backing::Section(1), Span::new(0, 4 * OS_PAGE));
            let (offsets, free_byte) = scattered(10_000, 4 * OS_PAGE);
            // SAFETY: our own committed page, writable before any guard goes on.
            unsafe { std::ptr::write_volatile((base + free_byte) as *mut u8, 0xEE) };
            if guarded {
                guard(base, 4);
            }
            let value = [0xABu8];
            let runs: Vec<(Addr, PhysSpan, &[u8])> = offsets.iter().map(|&o| (base + o, phys, &value[..])).collect();
            let pages_of: Vec<u64> = (0..4).map(|k| base + k * OS_PAGE).collect();
            let after = last_seq(&pages_of);
            let (os_before, plain_before) = (OS_WRITES_HERE.get(), PLAIN_RUNS_HERE.get());
            with_bulk(true, || ProcessTitle.write_runs(&runs)).unwrap();
            assert_eq!(OS_WRITES_HERE.get() - os_before, 0, "no copy by the OS (guarded {guarded})");
            assert_eq!(PLAIN_RUNS_HERE.get() - plain_before, 10_000);
            for &p in &pages_of {
                let (claims, protects) = if guarded { (1, 2) } else { (0, 0) };
                assert_eq!(since(p, after, Kind::Replaced), claims, "{p:#x}");
                assert_eq!(since(p, after, Kind::Protect), protects, "{p:#x}");
            }
            let all = read_back(base, (4 * OS_PAGE) as usize);
            assert!(offsets.iter().all(|&o| all[o as usize] == 0xAB));
            assert_eq!(all[free_byte as usize], 0xEE, "the title's store to an unchanged byte stays");
            if guarded {
                assert_eq!(protection_now(base), Some(without_write(PAGE_READWRITE)), "the guard is back");
                unguard(base, 4);
            }
            free(base);
        }
    }

    /// A title thread storing to bytes between the runs all through many landings with
    /// plain stores: its last store is there after, every time (no landing writes a byte
    /// it was not given, so none puts an old one back).
    #[test]
    fn title_stores_between_runs_survive_bulk_landings() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        let base = pages(1);
        let phys = PhysSpan::new(Backing::Section(1), Span::new(0, OS_PAGE));
        // The runs: every other 8 bytes; the title's bytes: the 8 between.
        let gap = base + 8;
        let stop = Arc::new(AtomicBool::new(false));
        let title = {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut v = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    v += 1;
                    // SAFETY: our own committed page; aligned.
                    unsafe { AtomicU64::from_ptr(gap as *mut u64) }.store(v, Ordering::Relaxed);
                }
                v
            })
        };
        let bytes = [0x11u8; 8];
        let runs: Vec<(Addr, PhysSpan, &[u8])> =
            (0..OS_PAGE / 16).map(|k| (base + k * 16, phys, &bytes[..])).collect();
        for _ in 0..2_000 {
            with_bulk(true, || ProcessTitle.write_runs(&runs)).unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        let last = title.join().unwrap();
        // SAFETY: as above.
        assert_eq!(unsafe { AtomicU64::from_ptr(gap as *mut u64) }.load(Ordering::Relaxed), last);
        assert_eq!(read_back(base, 8), bytes);
        free(base);
    }

    /// A section of our own and views of it: one for the window, the others the title's.
    struct TestSection {
        handle: *mut c_void,
        views: Vec<u64>,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(file: *mut c_void, attributes: *const c_void, protect: u32, high: u32, low: u32, name: *const u16) -> *mut c_void;
        fn MapViewOfFile(section: *mut c_void, access: u32, high: u32, low: u32, len: usize) -> *mut c_void;
        fn UnmapViewOfFile(at: *const c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    impl TestSection {
        /// `n` pages, `views` views of the whole.
        fn new(n: u64, views: usize) -> Self {
            const SEC_COMMIT: u32 = 0x800_0000;
            const FILE_MAP_ALL_ACCESS: u32 = 0xf_001f;
            let len = n * OS_PAGE;
            // SAFETY: an anonymous pagefile-backed section, committed whole.
            let handle = unsafe {
                CreateFileMappingW(-1isize as *mut c_void, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, len as u32, std::ptr::null())
            };
            assert!(!handle.is_null());
            // SAFETY: views of the whole section.
            let views: Vec<u64> =
                (0..views).map(|_| unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len as usize) } as u64).collect();
            assert!(views.iter().all(|&v| v != 0));
            Self { handle, views }
        }

        fn unmap(at: u64) {
            // SAFETY: a view of ours.
            assert_ne!(unsafe { UnmapViewOfFile(at as *const c_void) }, 0);
        }
    }

    impl Drop for TestSection {
        fn drop(&mut self) {
            for &v in &self.views {
                // SAFETY: views of ours, still mapped (a test that unmaps one takes it out
                // of `views`: its address may be another test's view by now).
                unsafe { UnmapViewOfFile(v as *const c_void) };
            }
            // SAFETY: ours.
            unsafe { CloseHandle(self.handle) };
        }
    }

    /// A window as the HLE keeps one: the first `committed` bytes can be written; the
    /// calls are counted.
    struct TestWindow {
        base: u64,
        committed: u64,
        calls: AtomicU64,
        /// Told on the given call (the section going away meanwhile).
        on_call: Option<(u64, std::sync::Mutex<std::sync::mpsc::Sender<()>>)>,
    }

    impl super::super::window::SectionWindow for TestWindow {
        fn at(&self, offset: u64, len: u64) -> Option<usize> {
            let k = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
            if let Some((when, tx)) = &self.on_call
                && *when == k
            {
                let _ = tx.lock().unwrap().send(());
                // Long enough for the other thread to be waiting in `forget`.
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            (offset + len <= self.committed).then_some((self.base + offset) as usize)
        }
    }

    fn test_window(base: u64, committed: u64) -> std::sync::Arc<TestWindow> {
        std::sync::Arc::new(TestWindow { base, committed, calls: AtomicU64::new(0), on_call: None })
    }

    /// Runs written through the title's view on this thread: the OS's copies and the runs
    /// written with plain stores.
    fn os_writes_here() -> u64 {
        OS_WRITES_HERE.get() + PLAIN_RUNS_HERE.get()
    }

    /// `n` offsets spread over `len` bytes, and a byte none of them is.
    fn scattered(n: u64, len: u64) -> (Vec<u64>, u64) {
        let offsets: Vec<u64> = (0..n).map(|i| i * len / n).collect();
        let free = (0..len).find(|o| !offsets.contains(o)).expect("a byte no run covers");
        (offsets, free)
    }

    /// One-byte runs of `value` at `offsets` of section `id`, seen at `view`.
    fn runs_at<'a>(id: u64, view: u64, offsets: &[u64], value: &'a [u8; 1]) -> Vec<(Addr, PhysSpan, &'a [u8])> {
        offsets
            .iter()
            .map(|&o| (view + o, PhysSpan::new(Backing::Section(id), Span::new(o, o + 1)), &value[..]))
            .collect()
    }

    /// Ten thousand changed runs into a section with a window land through it: no copy
    /// by the OS, no protection changed, no claim of a guarded page, the title's view
    /// still guarded; the bytes are there through the title's view, and a store the
    /// title made to a byte no run covers stays.
    #[test]
    fn runs_into_a_section_land_through_its_window() {
        use super::super::ring::Kind;
        const ID: u64 = 0x7a_0001;
        let s = TestSection::new(4, 2);
        let (window, title) = (s.views[0], s.views[1]);
        let (offsets, free_byte) = scattered(10_000, 4 * OS_PAGE);
        // SAFETY: the title's view, writable before the guard goes on.
        unsafe { std::ptr::write_volatile((title + free_byte) as *mut u8, 0xEE) };
        guard(title, 4);
        super::super::window::register(ID, test_window(window, 4 * OS_PAGE));
        let value = [0xABu8];
        let runs = runs_at(ID, title, &offsets, &value);
        let pages_of: Vec<u64> = (0..4).map(|k| title + k * OS_PAGE).collect();
        let after = last_seq(&pages_of);
        let os_before = os_writes_here();
        ProcessTitle.write_runs(&runs).unwrap();
        assert_eq!(os_writes_here() - os_before, 0, "no copy by the OS");
        for &p in &pages_of {
            assert_eq!(since(p, after, Kind::Protect), 0, "no protection changed: {p:#x}");
            assert_eq!(since(p, after, Kind::Replaced), 0, "no claim: {p:#x}");
            assert_eq!(protection_now(p), Some(without_write(PAGE_READWRITE)), "still guarded");
            assert_eq!(table::get(p), Entry::ReadOnly { own: PAGE_READWRITE, head: p == title });
        }
        let all = read_back(title, (4 * OS_PAGE) as usize);
        for &o in &offsets {
            assert_eq!(all[o as usize], 0xAB, "run at {o}");
        }
        assert_eq!(all[free_byte as usize], 0xEE, "the title's store to an unchanged byte stays");
        super::super::window::forget(ID);
        unguard(title, 4);
    }

    /// With no window registered, or past the part the window says is committed, the
    /// runs go through the title's view as before (the OS's copy), and land.
    #[test]
    fn runs_with_no_window_go_through_the_title_s_view() {
        const ID: u64 = 0x7a_0002;
        let s = TestSection::new(2, 2);
        let (window, title) = (s.views[0], s.views[1]);
        guard(title, 2);
        let value = [0x5Au8; 2];
        let run = |o: u64| (title + o, PhysSpan::new(Backing::Section(ID), Span::new(o, o + 2)), &value[..]);
        // No window.
        let before = os_writes_here();
        ProcessTitle.write_runs(&[run(0x10), run(OS_PAGE + 0x10)]).unwrap();
        assert_eq!(os_writes_here() - before, 2, "both through the title's view");
        // A window over the first page only: the second page's run goes the old way.
        super::super::window::register(ID, test_window(window, OS_PAGE));
        let before = os_writes_here();
        ProcessTitle.write_runs(&[run(0x20), run(OS_PAGE + 0x20)]).unwrap();
        assert_eq!(os_writes_here() - before, 1, "only the uncommitted part through the title's view");
        super::super::window::forget(ID);
        for o in [0x10, OS_PAGE + 0x10, 0x20, OS_PAGE + 0x20] {
            assert_eq!(read_back(title + o, 2), value, "run at {o:#x}");
        }
        assert_eq!(protection_now(title + OS_PAGE), Some(without_write(PAGE_READWRITE)), "the guard is back");
        unguard(title, 2);
    }

    /// The section goes away while a landing writes through its window (the HLE frees it
    /// on another thread): the HLE's `forget` waits for the landing's copies, then the
    /// window is unmapped; no fault. A landing after it goes through the title's view.
    #[test]
    fn a_section_freed_mid_landing_waits_for_its_copies() {
        const ID: u64 = 0x7a_0003;
        const RUNS: u64 = 4_000;
        let mut s = TestSection::new(4, 2);
        let (window, title) = (s.views[0], s.views[1]);
        let (tx, rx) = std::sync::mpsc::channel();
        let w = std::sync::Arc::new(TestWindow {
            base: window,
            committed: 4 * OS_PAGE,
            calls: AtomicU64::new(0),
            on_call: Some((RUNS / 2, std::sync::Mutex::new(tx))),
        });
        super::super::window::register(ID, w.clone());
        // The HLE's side: forget, then unmap the window.
        let freer = {
            let w = w.clone();
            std::thread::spawn(move || {
                rx.recv().unwrap();
                super::super::window::forget(ID);
                // Every copy was asked for before the registry was let go.
                let calls = w.calls.load(Ordering::Relaxed);
                TestSection::unmap(window);
                calls
            })
        };
        let (offsets, _) = scattered(RUNS, 4 * OS_PAGE);
        let value = [0x77u8];
        ProcessTitle.write_runs(&runs_at(ID, title, &offsets, &value)).unwrap();
        let calls = freer.join().unwrap();
        // Unmapped: not again when the section drops (another test may have a view there
        // by then; unmapping it took that test's memory away under it).
        s.views.retain(|&v| v != window);
        assert_eq!(calls, RUNS, "the window went only after the landing's copies");
        let all = read_back(title, (4 * OS_PAGE) as usize);
        assert!(offsets.iter().all(|&o| all[o as usize] == 0x77));
        // The window is gone: the next landing takes the title's view.
        let before = os_writes_here();
        let again = [0x78u8];
        ProcessTitle.write_runs(&runs_at(ID, title, &[8], &again)).unwrap();
        assert_eq!(os_writes_here() - before, 1);
        assert_eq!(read_back(title + 8, 1), again);
    }

    /// Two title views of one section (aliases): a run landed once, through the window,
    /// is seen through both, and neither view's guard is touched.
    #[test]
    fn aliased_views_see_a_run_landed_once_through_the_window() {
        const ID: u64 = 0x7a_0004;
        let s = TestSection::new(1, 3);
        let (window, a, b) = (s.views[0], s.views[1], s.views[2]);
        guard(a, 1);
        guard(b, 1);
        super::super::window::register(ID, test_window(window, OS_PAGE));
        let bytes: Vec<u8> = (1..=32).collect();
        let before = os_writes_here();
        ProcessTitle
            .write_runs(&[(a + 0x100, PhysSpan::new(Backing::Section(ID), Span::new(0x100, 0x120)), &bytes)])
            .unwrap();
        assert_eq!(os_writes_here() - before, 0);
        assert_eq!(read_back(a + 0x100, 32), bytes);
        assert_eq!(read_back(b + 0x100, 32), bytes, "the alias shows the same physical bytes");
        for v in [a, b] {
            assert_eq!(protection_now(v), Some(without_write(PAGE_READWRITE)));
        }
        super::super::window::forget(ID);
        unguard(a, 1);
        unguard(b, 1);
    }
}
