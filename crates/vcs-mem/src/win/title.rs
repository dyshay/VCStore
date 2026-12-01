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

use super::guards::{Access, allows, protect, protection_of};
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
        if bytes.is_empty() || os_write(at, bytes) {
            return Ok(());
        }
        // A page the OS's copy will not write (no access): open each one for the copy.
        let end = at + bytes.len() as u64;
        let mut page = at & !(OS_PAGE - 1);
        while page < end {
            // From the table where it knows (no question to the OS, whose cost grows with
            // the allocation).
            let Some(was) = protection_of(page) else {
                return Err(unmapped(at, bytes.len()));
            };
            let from = page.max(at);
            let to = (page + OS_PAGE).min(end);
            let part = &bytes[(from - at) as usize..(to - at) as usize];
            if allows(was, Access::Write) {
                if !os_write(from, part) {
                    return Err(unmapped(from, part.len()));
                }
            } else {
                if !protect(page, OS_PAGE, 0x04) {
                    return Err(unmapped(from, part.len()));
                }
                let ok = os_write(from, part);
                protect(page, OS_PAGE, was);
                if !ok {
                    return Err(unmapped(from, part.len()));
                }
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
        let Some(was) = protection_of(at) else {
            return Err(unmapped(at, usize::from(bytes)));
        };
        let page = at & !(OS_PAGE - 1);
        // A label never crosses a page (aligned to its width): a guard of ours over it is
        // opened for the update and put back.
        let open = allows(was, Access::Read) && allows(was, Access::Write);
        if !open && !protect(page, OS_PAGE, 0x04) {
            return Err(unmapped(at, usize::from(bytes)));
        }
        let mut new = 0;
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
        if !open {
            protect(page, OS_PAGE, was);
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
