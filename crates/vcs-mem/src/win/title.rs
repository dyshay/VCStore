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
use crate::span::{Addr, PhysSpan, Span};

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

/// Writes through the OS's copy; whether all of it was written. A page that is not
/// writable fails it (a part may be written: writing it again writes the same bytes).
fn os_write(at: Addr, bytes: &[u8]) -> bool {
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
/// waits for a fault handler opening the page, and their nanoseconds (`crate::landing`).
#[must_use]
pub fn write_totals() -> [u64; 5] {
    [&SLOW_WRITES, &SLOW_PAGES, &SLOW_QUERIES, &OPENING_WAITS, &OPENING_NS].map(|c| c.load(Ordering::Relaxed))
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
    let guarded = matches!(table::get(page), Entry::ReadOnly { .. } | Entry::Opening(_));
    let mut left: Vec<(Addr, &[u8])> =
        if guarded { runs.to_vec() } else { runs.iter().copied().filter(|&(at, b)| !os_write(at, b)).collect() };
    for ask_os in [false, true] {
        if left.is_empty() {
            return Ok(());
        }
        SLOW_WRITES.fetch_add(1, Ordering::Relaxed);
        SLOW_PAGES.fetch_add(1, Ordering::Relaxed);
        let todo = std::mem::take(&mut left);
        let mut failed = Vec::new();
        let opened = writable_asking(page, Access::Write, ask_os, || {
            for &(at, b) in &todo {
                if !os_write(at, b) {
                    failed.push((at, b));
                }
            }
        });
        left = if opened.is_some() { failed } else { todo };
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
                let open = protect(page, OS_PAGE, if usable(own) { own } else { opened(own) });
                let r = open.then(f);
                protect(page, OS_PAGE, without_write(own));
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
                if !protect(page, OS_PAGE, opened(was)) {
                    return None;
                }
                let r = f();
                protect(page, OS_PAGE, was);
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
        if ok != 0 && done == out.len() {
            Ok(())
        } else {
            Err(unmapped(at, out.len()))
        }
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
    /// path. Each run is written with the OS's copy, never a plain store.
    fn write_runs(&mut self, runs: &[(Addr, PhysSpan, &[u8])]) -> Result<(), MemError> {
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
    use crate::span::Backing;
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
}
