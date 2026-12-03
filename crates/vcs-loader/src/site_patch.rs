// VCStore: places of the console's CPU instructions rewritten in place, so they stop faulting.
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

//! The first time an instruction of the console's CPU faults at a place, the place is
//! rewritten, when it can be, so it no longer faults; a title's spin-wait or clearing loop
//! then runs without exceptions. Each place is tried once, and what became of it is counted
//! by kind ([`summary`], for the run's 5-second line).
//!
//! **Wait sites.** A plain `MONITORX` (`0F 01 FA`) or `MWAITX` (`0F 01 FB`). Why that keeps
//! the console's behaviour (APM vol. 3, "MONITORX", "MWAITX"): `MWAITX` may end at once for
//! reasons of the implementation's own, so not waiting is a valid `MWAITX`; and a `MONITORX`
//! with no `MWAITX` waiting on it changes nothing a program can see. Both change no register
//! or flag. What goes in their place, three bytes for three, so no other instruction moves:
//! - `MWAITX` becomes `PAUSE; NOP` (`F3 90 90`) when its bytes lie inside one aligned
//!   quadword: one atomic store then, so another thread fetching them sees the old bytes or
//!   the new, never a mix. `PAUSE` keeps the spin gentle on the shared line.
//! - Otherwise (and for `MONITORX`) only the second byte changes, `01` to `1F`: `0F 1F /r`
//!   with a register operand is a multi-byte NOP (`NOP Ev`) that reads and writes nothing.
//!   One byte is one atomic store too.
//!
//! **Clearing loops.** `CLZERO` (APM vol. 3, "CLZERO": zeroes the naturally aligned 64-byte
//! line holding rAX, changes no register or flag) is three bytes, and nothing of three bytes
//! zeroes 64; a lone one stays emulated. But compilers put it in a loop (`clzero; add rax,
//! step; cmp rax, limit; jb top`, see `console_insn::ClzeroLoop`), often several in a row; the
//! loop's first five bytes become a `jmp rel32` to code of ours, within reach of the place,
//! that runs the same loop with plain stores:
//!
//! ```text
//! top: push rax ; and rax, -64 ; mov qword [rax+0..56], 0 (8 stores) ; pop rax
//!      add rax, step ; cmp rax, limit (the loop's own two instructions, copied)
//!      jb top ; jmp <after the loop's jb>
//! ```
//!
//! Registers, memory and the status flags after it are those of the loop: `and` changes
//! flags the copied `cmp` writes again, all six of them, before anything reads them. The jump
//! covers `clzero` and the first bytes of `add`, which no thread runs on a host without
//! `CLZERO` (the handler takes each pass of such a loop as a whole, see
//! `console_insn::run_clzero_loop`); the `cmp` and `jb` stay where they were, so code that
//! enters the loop at its `cmp` lands on a `jb` to the jump. The five bytes are written as one
//! atomic store of their aligned quadword, so they must lie inside one: a place where they do
//! not stays emulated. A line that cannot be written faults in our code as it would at
//! `clzero` on the console.
//!
//! The page is made writable for the store and given its protection back, and the processor's
//! instruction cache is flushed for the bytes. Another thread that fetched the old bytes
//! before the store faults on them once more: [`was_patched`] tells the handler to let it
//! run the place again.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// What became of a place, decided the first time it faults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// A wait site, rewritten ([`Patched`]).
    Wait,
    /// A clearing loop, now a jump to our loop.
    ClzeroLoop,
    /// No form that fits: a lone `CLZERO`, an SSE4a instruction, a wait with a prefix.
    NoShortForm,
    /// A clearing loop whose first five bytes cross an aligned quadword.
    CrossesQuadword,
    /// A clearing loop with no free memory for our loop within `rel32` reach.
    NoRoomInReach,
    /// The page could not be made writable.
    NotWritable,
    /// The bytes were not the instruction's, or changed while being rewritten.
    BytesChanged,
}

impl Outcome {
    const ALL: [Outcome; 7] = [
        Outcome::Wait,
        Outcome::ClzeroLoop,
        Outcome::NoShortForm,
        Outcome::CrossesQuadword,
        Outcome::NoRoomInReach,
        Outcome::NotWritable,
        Outcome::BytesChanged,
    ];

    fn patched(self) -> bool {
        matches!(self, Outcome::Wait | Outcome::ClzeroLoop)
    }

    fn name(self) -> &'static str {
        match self {
            Outcome::Wait => "wait",
            Outcome::ClzeroLoop => "clzero_loop",
            Outcome::NoShortForm => "no_short_form",
            Outcome::CrossesQuadword => "crosses_quadword",
            Outcome::NoRoomInReach => "no_room_in_reach",
            Outcome::NotWritable => "not_writable",
            Outcome::BytesChanged => "bytes_changed",
        }
    }
}

/// Places tried so far, and what became of each (tried once only).
static SITES: LazyLock<Mutex<HashMap<u64, Outcome>>> = LazyLock::new(Default::default);

/// Places by [`Outcome`] (in [`Outcome::ALL`]'s order), since the start.
static COUNTS: [AtomicU32; 7] = [const { AtomicU32::new(0) }; 7];

fn sites() -> std::sync::MutexGuard<'static, HashMap<u64, Outcome>> {
    SITES.lock().unwrap_or_else(|e| e.into_inner())
}

fn record(sites: &mut HashMap<u64, Outcome>, at: u64, outcome: Outcome) {
    sites.insert(at, outcome);
    let i = Outcome::ALL.iter().position(|&o| o == outcome).unwrap_or(0);
    COUNTS[i].fetch_add(1, Ordering::Relaxed);
}

/// The places tried since the start, by what became of them, for a log line:
/// `patched clzero_loop 5, wait 2; skipped no_short_form 1`, or empty when none was.
pub fn summary() -> String {
    let part = |patched: bool| {
        Outcome::ALL
            .iter()
            .zip(&COUNTS)
            .filter(|(o, _)| o.patched() == patched)
            .filter_map(|(o, n)| {
                let n = n.load(Ordering::Relaxed);
                (n > 0).then(|| format!("{} {n}", o.name()))
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let (done, skipped) = (part(true), part(false));
    match (done.is_empty(), skipped.is_empty()) {
        (true, true) => String::new(),
        (false, true) => format!("patched {done}"),
        (true, false) => format!("skipped {skipped}"),
        (false, false) => format!("patched {done}; skipped {skipped}"),
    }
}

/// What became of the place `at`, if it was tried.
#[cfg(test)]
pub(crate) fn outcome(at: u64) -> Option<Outcome> {
    sites().get(&at).copied()
}

/// What a wait site became.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Patched {
    /// `F3 90 90`.
    Pause,
    /// `0F 1F` + the old ModRM.
    Nop,
}

/// Whether the page holding `at` is committed code: only the title's code is rewritten (a
/// fault is always raised from code; the module's tests also hand the handler plain data).
fn is_code(at: u64) -> bool {
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid and VirtualQuery only writes it.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: VirtualQuery accepts any address and fills at most `size` bytes.
    let got = unsafe { VirtualQuery(at as *const _, &mut m, size) };
    got == size
        && m.State == MEM_COMMIT
        && matches!(
            m.Protect & 0xff,
            PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        )
}

/// Patches the `MONITORX` or `MWAITX` (`mwaitx`) whose three bytes, with no prefix, start at
/// `at`, once per place; logs it. Returns whether the place is patched now.
pub(crate) fn patch_once(at: u64, mwaitx: bool) -> bool {
    let mut sites = sites();
    if let Some(&o) = sites.get(&at) {
        return o.patched();
    }
    let name = if mwaitx { "MWAITX" } else { "MONITORX" };
    // SAFETY: the faulting instruction's own bytes, which the handler just decoded.
    let result = unsafe { patch(at, mwaitx) };
    record(&mut sites, at, result.err().unwrap_or(Outcome::Wait));
    drop(sites);
    let place = crate::crash::locate(at as usize);
    match result {
        Ok(p) => tracing::info!("wait site patched: {name} at {place} is now {p:?}"),
        Err(why) => tracing::warn!("wait site not patched: {name} at {place}: {why:?}"),
    }
    result.is_ok()
}

/// Counts the place `at` of an instruction no rewrite fits (once per place).
pub(crate) fn no_short_form(at: u64) {
    let mut sites = sites();
    if !sites.contains_key(&at) && is_code(at) {
        record(&mut sites, at, Outcome::NoShortForm);
    }
}

/// Whether `at`, whose bytes are now `now`, is a place patched here and still holds the
/// patch (a thread that fetched the old bytes may fault there once more).
pub(crate) fn was_patched(at: u64, now: [Option<u8>; 3]) -> bool {
    let Some(o) = sites().get(&at).copied() else {
        return false;
    };
    match o {
        Outcome::Wait => matches!(
            now,
            [Some(0xf3), Some(0x90), Some(0x90)] | [Some(0x0f), Some(0x1f), Some(_)]
        ),
        Outcome::ClzeroLoop => now[0] == Some(0xe9),
        _ => false,
    }
}

/// Rewrites the instruction at `at` as the module says.
///
/// # Safety
/// `at..at + 3` is code of this process, readable.
pub(crate) unsafe fn patch(at: u64, mwaitx: bool) -> Result<Patched, Outcome> {
    let expected = [0x0f, 0x01, if mwaitx { 0xfb } else { 0xfa }];
    let mut old = 0u32;
    // SAFETY: changes the protection of the three bytes' page(s) only, given back below.
    if unsafe { VirtualProtect(at as *const _, 3, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return Err(Outcome::NotWritable);
    }
    let shift = (at & 7) * 8;
    let result = if mwaitx && at & 7 <= 5 {
        // SAFETY: an aligned quadword holding the three bytes, writable now.
        let word = unsafe { AtomicU64::from_ptr((at & !7) as *mut u64) };
        let now = word.load(Ordering::Acquire);
        let mask = 0xff_ffff_u64 << shift;
        let want = u64::from_le_bytes([expected[0], expected[1], expected[2], 0, 0, 0, 0, 0]);
        let pause = u64::from_le_bytes([0xf3, 0x90, 0x90, 0, 0, 0, 0, 0]);
        if now & mask != want << shift {
            Err(Outcome::BytesChanged)
        } else {
            word.compare_exchange(
                now,
                now & !mask | pause << shift,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map(|_| Patched::Pause)
            .map_err(|_| Outcome::BytesChanged)
        }
    } else {
        // SAFETY: the instruction's bytes, writable now.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 3) };
        if bytes != expected {
            Err(Outcome::BytesChanged)
        } else {
            // SAFETY: the second byte, writable now.
            let second = unsafe { std::sync::atomic::AtomicU8::from_ptr((at + 1) as *mut u8) };
            second
                .compare_exchange(0x01, 0x1f, Ordering::AcqRel, Ordering::Acquire)
                .map(|_| Patched::Nop)
                .map_err(|_| Outcome::BytesChanged)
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

/// Bytes our loop for one clearing loop takes in a block (84, rounded up).
const LOOP_STUB: usize = 96;

/// Blocks of code memory handed out by `code_place::near`: start, bytes used.
static BLOCKS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// [`LOOP_STUB`] bytes of code memory from which a jump reaches `back` and to which one from
/// `at` reaches.
fn stub_room(at: usize, back: usize) -> Option<usize> {
    use crate::code_place::{STUBS_LEN, jump, near};
    let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let fits = |&(start, used): &(usize, usize)| {
        used + LOOP_STUB <= STUBS_LEN
            && jump(at, start).is_some()
            && jump(start + STUBS_LEN, back).is_some()
    };
    let i = match blocks.iter().position(fits) {
        Some(i) => i,
        None => {
            blocks.push((near(at)?, 0));
            blocks.len() - 1
        }
    };
    let (start, used) = &mut blocks[i];
    let to = *start + *used;
    *used += LOOP_STUB;
    Some(to)
}

/// Our loop, at `to`, for the clearing loop `code` (its bytes from `clzero` to the end of
/// `jb`; `clzero` takes `clzero_len` of them) at `at`.
fn loop_stub(code: &[u8], clzero_len: usize, at: usize, to: usize) -> Option<Vec<u8>> {
    let mut out = vec![0x50, 0x48, 0x83, 0xe0, 0xc0]; // push rax; and rax, -64
    for i in 0..8u8 {
        out.extend([0x48, 0xc7, 0x40, i * 8, 0, 0, 0, 0]); // mov qword [rax+8i], 0
    }
    out.push(0x58); // pop rax
    out.extend(&code[clzero_len..clzero_len + 7]); // add rax, step; cmp rax, limit
    let back = i8::try_from(-(out.len() as isize + 2)).ok()?;
    out.extend([0x72, back as u8]); // jb top
    out.extend(crate::code_place::jump(to + out.len(), at + code.len())?);
    debug_assert!(out.len() <= LOOP_STUB);
    Some(out)
}

/// Rewrites the clearing loop at `at` once per place, as the module says; logs it. `code`:
/// its bytes from `clzero` to the end of `jb`, as the handler decoded them (`clzero` takes
/// `clzero_len` of them). Returns whether the place is a jump to our loop now: the thread
/// may then run it again.
pub(crate) fn patch_clzero_loop_once(at: u64, code: &[u8], clzero_len: usize) -> bool {
    let mut sites = sites();
    if let Some(&o) = sites.get(&at) {
        // The caller decoded the loop there: the jump is gone (other code mapped there) unless
        // another thread's rewrite landed meanwhile.
        // SAFETY: the faulting instruction's first byte, readable.
        return o.patched() && unsafe { (at as *const u8).read_volatile() } == 0xe9;
    }
    if !is_code(at) {
        return false;
    }
    // SAFETY: the faulting loop's own bytes, which the handler just decoded.
    let result = unsafe { patch_clzero_loop(at, code, clzero_len) };
    record(&mut sites, at, result.err().unwrap_or(Outcome::ClzeroLoop));
    drop(sites);
    let place = crate::crash::locate(at as usize);
    match result {
        Ok(to) => tracing::info!("clearing loop patched: CLZERO loop at {place} now runs at {to:#x}"),
        Err(why) => tracing::warn!("clearing loop not patched: CLZERO loop at {place}: {why:?}"),
    }
    result.is_ok()
}

/// Rewrites the clearing loop at `at` (see [`patch_clzero_loop_once`]); returns where our loop
/// is.
///
/// # Safety
/// `at..at + code.len()` is code of this process, readable.
unsafe fn patch_clzero_loop(at: u64, code: &[u8], clzero_len: usize) -> Result<usize, Outcome> {
    if at & 7 > 3 {
        return Err(Outcome::CrossesQuadword);
    }
    let a = at as usize;
    let to = stub_room(a, a + code.len()).ok_or(Outcome::NoRoomInReach)?;
    let stub = loop_stub(code, clzero_len, a, to).ok_or(Outcome::NoRoomInReach)?;
    let jump = crate::code_place::jump(a, to).ok_or(Outcome::NoRoomInReach)?;
    // SAFETY: our own code memory (read, write, execute), which nothing runs yet.
    unsafe {
        std::ptr::copy_nonoverlapping(stub.as_ptr(), to as *mut u8, stub.len());
        FlushInstructionCache(GetCurrentProcess(), to as *const _, stub.len());
    }
    let mut old = 0u32;
    // SAFETY: changes the protection of the five bytes' page only (inside one quadword).
    if unsafe { VirtualProtect(at as *const _, 5, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return Err(Outcome::NotWritable);
    }
    let shift = (at & 7) * 8;
    let mask = 0xff_ffff_ffff_u64 << shift;
    let five = |b: &[u8]| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]) << shift;
    // SAFETY: the aligned quadword holding the five bytes, writable now.
    let word = unsafe { AtomicU64::from_ptr((at & !7) as *mut u64) };
    let now = word.load(Ordering::Acquire);
    let result = if now & mask != five(code) {
        Err(Outcome::BytesChanged)
    } else {
        word.compare_exchange(now, now & !mask | five(&jump), Ordering::AcqRel, Ordering::Acquire)
            .map(|_| to)
            .map_err(|_| Outcome::BytesChanged)
    };
    let mut was = 0u32;
    // SAFETY: gives the page the protection it had; flushes our own code's bytes.
    unsafe {
        VirtualProtect(at as *const _, 5, old, &mut was);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, 5);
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
