// VCStore: MONITORX / MWAITX sites rewritten in place, so a spin-wait stops faulting.
// Copyright (C) 2026 the VCStore contributors
//
// This program is free software: you can redistribute it and/or modify it under the terms of
// the GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
// without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See
// the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along with this program.
// If not, see <https://www.gnu.org/licenses/>.
//
// Clean-room implementation from AMD's public manuals; written without reading VIctory's or XCL's console_insn

//! The first time a plain
//! `MONITORX` (`0F 01 FA`) or `MWAITX` (`0F 01 FB`) faults at a place, the place is rewritten
//! so it no longer faults; a title's spin-wait then runs without exceptions.
//!
//! Why that keeps the console's behaviour (APM vol. 3, "MONITORX", "MWAITX"): `MWAITX` may end
//! at once for reasons of the implementation's own, so not waiting is a valid `MWAITX`; and a
//! `MONITORX` with no `MWAITX` waiting on it changes nothing a program can see. Both change no
//! register or flag.
//!
//! What goes in their place, three bytes for three, so no other instruction moves:
//! - `MWAITX` becomes `PAUSE; NOP` (`F3 90 90`) when its bytes lie inside one aligned
//!   quadword: one atomic store then, so another thread fetching them sees the old bytes or
//!   the new, never a mix. `PAUSE` keeps the spin gentle on the shared line.
//! - Otherwise (and for `MONITORX`) only the second byte changes, `01` to `1F`: `0F 1F /r`
//!   with a register operand is a multi-byte NOP (`NOP Ev`) that reads and writes nothing.
//!   One byte is one atomic store too.
//!
//! The page is made writable for the store and given its protection back, and the processor's
//! instruction cache is flushed for the bytes. Another thread that fetched the old bytes
//! before the store faults on them once more: [`was_patched`] tells the handler to let it
//! run the place again.

use std::sync::Mutex;

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Places patched so far (and places that could not be: tried once only).
static SITES: Mutex<Vec<(u64, bool)>> = Mutex::new(Vec::new());

/// What a site became.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Patched {
    /// `F3 90 90`.
    Pause,
    /// `0F 1F` + the old ModRM.
    Nop,
}

/// Patches the `MONITORX` or `MWAITX` (`mwaitx`) whose three bytes, with no prefix, start at
/// `at`, once per place; logs it. Returns whether the place is patched now.
pub(crate) fn patch_once(at: u64, mwaitx: bool) -> bool {
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = sites.iter().find(|s| s.0 == at) {
        return ok;
    }
    let name = if mwaitx { "MWAITX" } else { "MONITORX" };
    // SAFETY: the faulting instruction's own bytes, which the handler just decoded.
    let result = unsafe { patch(at, mwaitx) };
    sites.push((at, result.is_ok()));
    drop(sites);
    let place = crate::crash::locate(at as usize);
    match result {
        Ok(p) => tracing::info!("wait site patched: {name} at {place} is now {p:?}"),
        Err(why) => tracing::warn!("wait site not patched: {name} at {place}: {why}"),
    }
    result.is_ok()
}

/// Whether `at`, whose bytes are now `now`, is a place patched here and still holds the
/// patch (a thread that fetched the old bytes may fault there once more).
pub(crate) fn was_patched(at: u64, now: [Option<u8>; 3]) -> bool {
    let patch_there = matches!(
        now,
        [Some(0xf3), Some(0x90), Some(0x90)] | [Some(0x0f), Some(0x1f), Some(_)]
    );
    patch_there && {
        let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        sites.iter().any(|&(s, ok)| ok && s == at)
    }
}

/// Rewrites the instruction at `at` as the module says.
///
/// # Safety
/// `at..at + 3` is code of this process, readable.
pub(crate) unsafe fn patch(at: u64, mwaitx: bool) -> Result<Patched, &'static str> {
    let expected = [0x0f, 0x01, if mwaitx { 0xfb } else { 0xfa }];
    let mut old = 0u32;
    // SAFETY: changes the protection of the three bytes' page(s) only, given back below.
    if unsafe { VirtualProtect(at as *const _, 3, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return Err("its page cannot be made writable");
    }
    let shift = (at & 7) * 8;
    let result = if mwaitx && at & 7 <= 5 {
        // SAFETY: an aligned quadword holding the three bytes, writable now.
        let word = unsafe { std::sync::atomic::AtomicU64::from_ptr((at & !7) as *mut u64) };
        let now = word.load(std::sync::atomic::Ordering::Acquire);
        let mask = 0xff_ffff_u64 << shift;
        let want = u64::from_le_bytes([expected[0], expected[1], expected[2], 0, 0, 0, 0, 0]);
        let pause = u64::from_le_bytes([0xf3, 0x90, 0x90, 0, 0, 0, 0, 0]);
        if now & mask != want << shift {
            Err("its bytes are not the instruction's")
        } else {
            word.compare_exchange(
                now,
                now & !mask | pause << shift,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .map(|_| Patched::Pause)
            .map_err(|_| "its bytes changed meanwhile")
        }
    } else {
        // SAFETY: the instruction's bytes, writable now.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 3) };
        if bytes != expected {
            Err("its bytes are not the instruction's")
        } else {
            // SAFETY: the second byte, writable now.
            let second = unsafe { std::sync::atomic::AtomicU8::from_ptr((at + 1) as *mut u8) };
            second
                .compare_exchange(
                    0x01,
                    0x1f,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .map(|_| Patched::Nop)
                .map_err(|_| "its bytes changed meanwhile")
        }
    };
    let mut was = 0u32;
    // SAFETY: gives the page(s) the protection they had; flushes our own code's bytes.
    unsafe {
        VirtualProtect(at as *const _, 3, old, &mut was);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, 3);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualFree,
    };

    /// A scratch code page holding `code` at `offset`, made execute-read like a title's code.
    struct CodePage(*mut u8);
    impl CodePage {
        fn new(offset: usize, code: &[u8]) -> Self {
            // SAFETY: a fresh page of ours.
            unsafe {
                let p = VirtualAlloc(
                    std::ptr::null(),
                    4096,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                ) as *mut u8;
                assert!(!p.is_null());
                p.write_bytes(0xcc, 4096);
                p.add(offset)
                    .copy_from_nonoverlapping(code.as_ptr(), code.len());
                let mut old = 0;
                assert_eq!(
                    VirtualProtect(p.cast(), 4096, PAGE_EXECUTE_READ, &mut old),
                    1
                );
                CodePage(p)
            }
        }
        fn at(&self, offset: usize) -> u64 {
            self.0 as u64 + offset as u64
        }
        fn bytes(&self, offset: usize, n: usize) -> Vec<u8> {
            // SAFETY: our page, readable.
            unsafe { std::slice::from_raw_parts(self.0.add(offset), n).to_vec() }
        }
        fn protection(&self) -> u32 {
            use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
            // SAFETY: a query about our page.
            unsafe {
                let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                VirtualQuery(self.0.cast(), &mut m, size_of::<MEMORY_BASIC_INFORMATION>());
                m.Protect
            }
        }
    }
    impl Drop for CodePage {
        fn drop(&mut self) {
            // SAFETY: ours.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn mwaitx_inside_a_quadword_becomes_pause_nop() {
        let page = CodePage::new(16 + 2, &[0x0f, 0x01, 0xfb]);
        // SAFETY: our page.
        assert_eq!(unsafe { patch(page.at(18), true) }, Ok(Patched::Pause));
        assert_eq!(
            page.bytes(16, 8),
            [0xcc, 0xcc, 0xf3, 0x90, 0x90, 0xcc, 0xcc, 0xcc]
        );
        assert_eq!(
            page.protection(),
            PAGE_EXECUTE_READ,
            "protection given back"
        );
    }

    #[test]
    fn a_site_across_a_quadword_or_monitorx_changes_one_byte() {
        let page = CodePage::new(7, &[0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb]);
        // SAFETY: our page.
        unsafe {
            assert_eq!(patch(page.at(7), false), Ok(Patched::Nop));
            assert_eq!(patch(page.at(10), true), Ok(Patched::Pause));
        }
        assert_eq!(page.bytes(7, 6), [0x0f, 0x1f, 0xfa, 0xf3, 0x90, 0x90]);
        let page = CodePage::new(6, &[0x0f, 0x01, 0xfb]);
        // SAFETY: our page.
        assert_eq!(unsafe { patch(page.at(6), true) }, Ok(Patched::Nop));
        assert_eq!(page.bytes(6, 3), [0x0f, 0x1f, 0xfb]);
    }

    #[test]
    fn other_bytes_are_left_alone() {
        let page = CodePage::new(0, &[0x0f, 0x01, 0xfc, 0x0f, 0x01, 0xfa]);
        // SAFETY: our page.
        unsafe {
            assert!(patch(page.at(0), false).is_err());
            assert!(patch(page.at(0), true).is_err());
            assert!(
                patch(page.at(3), true).is_err(),
                "a MONITORX is not an MWAITX"
            );
        }
        assert_eq!(page.bytes(0, 6), [0x0f, 0x01, 0xfc, 0x0f, 0x01, 0xfa]);
    }

    /// The patched forms run on this host as the no-ops they are said to be.
    #[test]
    fn the_patched_code_runs() {
        // monitorx; mwaitx (across a quadword); mwaitx (inside one); ret
        let code = [
            0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb, 0x90, 0x90, 0x0f, 0x01, 0xfb, 0xc3,
        ];
        let page = CodePage::new(3, &code);
        // SAFETY: our page.
        unsafe {
            assert_eq!(patch(page.at(3), false), Ok(Patched::Nop));
            assert_eq!(patch(page.at(6), true), Ok(Patched::Nop));
            assert_eq!(patch(page.at(11), true), Ok(Patched::Pause));
            let f: extern "C" fn() = std::mem::transmute(page.at(3) as *const ());
            f();
        }
    }

    #[test]
    fn a_place_is_tried_once() {
        let page = CodePage::new(32, &[0x0f, 0x01, 0xfb]);
        let now = |p: &CodePage| {
            let b = p.bytes(32, 3);
            [Some(b[0]), Some(b[1]), Some(b[2])]
        };
        assert!(!was_patched(page.at(32), now(&page)));
        assert!(patch_once(page.at(32), true));
        assert!(was_patched(page.at(32), now(&page)));
        assert!(patch_once(page.at(32), true), "known: not patched again");
        assert_eq!(page.bytes(32, 3), [0xf3, 0x90, 0x90]);
        // The place no longer holds the patch (other code mapped there): not ours.
        assert!(!was_patched(
            page.at(32),
            [Some(0x0f), Some(0x0b), Some(0xcc)]
        ));
        let other = CodePage::new(32, &[0x90, 0x90, 0x90]);
        assert!(!patch_once(other.at(32), true));
        assert!(!was_patched(other.at(32), now(&other)));
    }
}
