//! [`TitleMemory`] on the process's own pages: the title's side in a run.
//!
//! The title runs in our process, so its memory is ours to read and write, but a guard of
//! `mem`'s may be over it. Reads and writes go through the OS's copy into the process
//! (`ReadProcessMemory`/`WriteProcessMemory`), which fails instead of faulting (`VIctory`'s
//! `safecopy.rs` is the behavioural reference: a copy that fails, never a fault on our
//! threads). A landing into a page `mem` left no-access (bytes left on the card) opens
//! the page for the copy and puts the guard back.
//!
//! **Known limit.** While a no-access page is open for a landing, a title thread may read
//! it half-landed; and on write-watched memory our landings are reported as writes (one
//! more copy to the card, never a missed one).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows_sys::Win32::System::Diagnostics::Debug::{ReadProcessMemory, WriteProcessMemory};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::guards::{Access, allows, protect, protection_of, without_write};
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

/// Writes through the OS's copy; whether all of it was written.
fn os_write(at: Addr, bytes: &[u8]) -> bool {
    let mut done = 0usize;
    // SAFETY: our own process; the OS checks the range and fails instead of faulting.
    let ok = unsafe {
        WriteProcessMemory(
            GetCurrentProcess(),
            at as *const c_void,
            bytes.as_ptr().cast(),
            bytes.len(),
            &raw mut done,
        )
    };
    ok != 0 && done == bytes.len()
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
    const READ_WRITE: u32 = 0x04;
    let usable = |p: u32| allows(p, Access::Write) && allows(p, also);
    loop {
        match table::get(page) {
            Entry::Opening(_) => std::thread::yield_now(),
            Entry::ReadOnly { own, head } => {
                if !table::replace(page, Entry::ReadOnly { own, head }, Entry::Opening(own)) {
                    continue;
                }
                let opened = protect(page, OS_PAGE, if usable(own) { own } else { READ_WRITE });
                let r = opened.then(f);
                protect(page, OS_PAGE, without_write(own));
                table::set(page, Entry::ReadOnly { own, head });
                return r;
            }
            _ => {
                // From the table where it knows (no question to the OS, whose cost grows
                // with the allocation).
                let was = protection_of(page)?;
                if usable(was) {
                    return Some(f());
                }
                if !protect(page, OS_PAGE, READ_WRITE) {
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
        // The OS's copy makes a read-only page writable for the copy and puts back the
        // protection it found: over a read-only guard of ours that a title write is opening
        // meanwhile, it would put the guard back under an entry that says open, and the
        // title's next write there would fault for nothing ours. Such pages go one by one,
        // claimed in the table first ([`writable`]); the others in one copy.
        let guarded = (first..end)
            .step_by(OS_PAGE as usize)
            .any(|p| matches!(table::get(p), Entry::ReadOnly { .. } | Entry::Opening(_)));
        if !guarded && os_write(at, bytes) {
            return Ok(());
        }
        let mut page = first;
        while page < end {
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
            if let Err(e) = t.write(page + 0x10, phys, &i.to_le_bytes()) {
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
