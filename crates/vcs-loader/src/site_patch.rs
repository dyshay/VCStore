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
//! **SSE4a places.** `EXTRQ` and `INSERTQ` (four to seven bytes) have no short equivalent
//! either: the first five bytes become a `jmp rel32` to an SSE2 sequence of ours that computes
//! the same result ([`sse4a_sequence`]), then runs the instructions the jump covered after it,
//! moved with the `x86_len` decoder, and jumps back ([`patch_sse4a_once`]). The same
//! one-store rule applies; a place where the jump would cross a quadword, or would cover a
//! branch or an instruction the decoder does not move, stays emulated.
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
    /// An SSE4a instruction, now a jump to our SSE2 sequence.
    Sse4a,
    /// No form that fits: a lone `CLZERO`, a wait with a prefix.
    NoShortForm,
    /// A place whose jump's five bytes would cross an aligned quadword.
    CrossesQuadword,
    /// No free memory for our code within `rel32` reach, or a moved `RIP`-relative operand
    /// out of reach from there.
    NoRoomInReach,
    /// An instruction the jump covers is a branch, a call, or a return before its end.
    NeighbourBranch,
    /// An instruction the jump covers could not be decoded or is not moved (see `x86_len`).
    NeighbourUnknown,
    /// The page could not be made writable.
    NotWritable,
    /// The bytes were not the instruction's, or changed while being rewritten.
    BytesChanged,
}

impl Outcome {
    const ALL: [Outcome; 10] = [
        Outcome::Wait,
        Outcome::ClzeroLoop,
        Outcome::Sse4a,
        Outcome::NoShortForm,
        Outcome::CrossesQuadword,
        Outcome::NoRoomInReach,
        Outcome::NeighbourBranch,
        Outcome::NeighbourUnknown,
        Outcome::NotWritable,
        Outcome::BytesChanged,
    ];

    fn patched(self) -> bool {
        matches!(self, Outcome::Wait | Outcome::ClzeroLoop | Outcome::Sse4a)
    }

    fn name(self) -> &'static str {
        match self {
            Outcome::Wait => "wait",
            Outcome::ClzeroLoop => "clzero_loop",
            Outcome::Sse4a => "sse4a",
            Outcome::NoShortForm => "no_short_form",
            Outcome::CrossesQuadword => "crosses_quadword",
            Outcome::NoRoomInReach => "no_room_in_reach",
            Outcome::NeighbourBranch => "neighbour_branch",
            Outcome::NeighbourUnknown => "neighbour_unknown",
            Outcome::NotWritable => "not_writable",
            Outcome::BytesChanged => "bytes_changed",
        }
    }
}

/// Places tried so far, and what became of each (tried once only).
static SITES: LazyLock<Mutex<HashMap<u64, Outcome>>> = LazyLock::new(Default::default);

/// Places by [`Outcome`] (in [`Outcome::ALL`]'s order), since the start.
static COUNTS: [AtomicU32; Outcome::ALL.len()] = [const { AtomicU32::new(0) }; Outcome::ALL.len()];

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
        Outcome::ClzeroLoop | Outcome::Sse4a => now[0] == Some(0xe9),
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

/// Bytes our code for one SSE4a place takes in a block, at most: the sequence (up to 153
/// bytes, `INSERTQ` with fields in a register and registers above `xmm7`), one moved
/// instruction (up to 15) and the jump back, rounded up.
const SSE4A_STUB: usize = 192;

/// Blocks of code memory handed out by `code_place::near`: start, bytes used.
static BLOCKS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// `size` bytes of code memory from which a jump reaches `back` and to which one from `at`
/// reaches.
fn stub_room(at: usize, back: usize, size: usize) -> Option<usize> {
    use crate::code_place::{STUBS_LEN, jump, near};
    let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let fits = |&(start, used): &(usize, usize)| {
        used + size <= STUBS_LEN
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
    *used += size;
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
    let to = stub_room(a, a + code.len(), LOOP_STUB).ok_or(Outcome::NoRoomInReach)?;
    let stub = loop_stub(code, clzero_len, a, to).ok_or(Outcome::NoRoomInReach)?;
    // SAFETY: the caller's code; ours at `to`.
    unsafe { place_and_jump(at, &code[..5], &stub, to) }.map(|()| to)
}

/// Copies `stub` to `to` (our code memory, which nothing runs yet), then turns the five bytes
/// at `at`, which must still be `old`, into a `jmp rel32` to it with one atomic store of
/// their aligned quadword (`at & 7 <= 3`).
///
/// # Safety
/// `at..at + 5` is code of this process, readable; `to..to + stub.len()` is ours, from
/// [`stub_room`].
unsafe fn place_and_jump(at: u64, old: &[u8], stub: &[u8], to: usize) -> Result<(), Outcome> {
    debug_assert!(at & 7 <= 3 && old.len() == 5);
    let jump = crate::code_place::jump(at as usize, to).ok_or(Outcome::NoRoomInReach)?;
    // SAFETY: our own code memory (read, write, execute), which nothing runs yet.
    unsafe {
        std::ptr::copy_nonoverlapping(stub.as_ptr(), to as *mut u8, stub.len());
        FlushInstructionCache(GetCurrentProcess(), to as *const _, stub.len());
    }
    let mut prot = 0u32;
    // SAFETY: changes the protection of the five bytes' page only (inside one quadword).
    if unsafe { VirtualProtect(at as *const _, 5, PAGE_EXECUTE_READWRITE, &mut prot) } == 0 {
        return Err(Outcome::NotWritable);
    }
    let shift = (at & 7) * 8;
    let mask = 0xff_ffff_ffff_u64 << shift;
    let five = |b: &[u8]| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]) << shift;
    // SAFETY: the aligned quadword holding the five bytes, writable now.
    let word = unsafe { AtomicU64::from_ptr((at & !7) as *mut u64) };
    let now = word.load(Ordering::Acquire);
    let result = if now & mask != five(old) {
        Err(Outcome::BytesChanged)
    } else {
        word.compare_exchange(
            now,
            now & !mask | five(&jump),
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .map(|_| ())
        .map_err(|_| Outcome::BytesChanged)
    };
    let mut was = 0u32;
    // SAFETY: gives the page the protection it had; flushes our own code's bytes.
    unsafe {
        VirtualProtect(at as *const _, 5, prot, &mut was);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, 5);
    }
    result
}

/// An SSE4a instruction (APM vol. 4, "EXTRQ", "INSERTQ"), registers by number. `len` and
/// `idx` are the immediates as encoded (bits 5:0 are used; a length of 0 means 64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sse4a {
    /// `EXTRQ xmm{dst}, len, idx`.
    ExtrqImm { dst: u8, len: u8, idx: u8 },
    /// `EXTRQ xmm{dst}, xmm{src}`: length in `src[5:0]`, index in `src[13:8]`.
    ExtrqReg { dst: u8, src: u8 },
    /// `INSERTQ xmm{dst}, xmm{src}, len, idx`.
    InsertqImm { dst: u8, src: u8, len: u8, idx: u8 },
    /// `INSERTQ xmm{dst}, xmm{src}`: length in `src[69:64]`, index in `src[77:72]`.
    InsertqReg { dst: u8, src: u8 },
}

/// Emits legacy-SSE instructions with XMM register operands (`66`/`F2`/`F3`, REX, `0F`).
struct Sse(Vec<u8>);

impl Sse {
    /// `prefix [REX] 0F op ModRM(11, reg, rm)`.
    fn rr(&mut self, prefix: u8, op: u8, reg: u8, rm: u8) -> &mut Self {
        self.0.push(prefix);
        let rex = 0x40 | (reg & 8) >> 1 | (rm & 8) >> 3;
        if rex != 0x40 {
            self.0.push(rex);
        }
        self.0.extend([0x0f, op, 0xc0 | (reg & 7) << 3 | rm & 7]);
        self
    }
    /// `movdqa x, y`.
    fn mov(&mut self, x: u8, y: u8) -> &mut Self {
        self.rr(0x66, 0x6f, x, y)
    }
    /// `psllq x, n` (`left`) or `psrlq x, n`, for 0 < n < 64; nothing for n = 0.
    fn shift(&mut self, left: bool, x: u8, n: u8) -> &mut Self {
        if n != 0 {
            self.rr(0x66, 0x73, if left { 6 } else { 2 }, x);
            self.0.push(n);
        }
        self
    }
    /// `x &= (1 << l) - 1` for a length `l` of 1 to 63 (0 means 64: nothing to do).
    fn low_bits(&mut self, x: u8, l: u8) -> &mut Self {
        self.shift(true, x, (64 - l) & 63)
            .shift(false, x, (64 - l) & 63)
    }
    /// `psllq x, y` (`left`) or `psrlq x, y`: by the count in `y`'s low quadword.
    fn shift_by(&mut self, left: bool, x: u8, y: u8) -> &mut Self {
        self.rr(0x66, if left { 0xf3 } else { 0xd3 }, x, y)
    }
    /// `x = (x >> at) & 63`: the six bits of `x` at bit `at` (`psllq` then `psrlq`), how the
    /// register forms' length and index are taken.
    fn six_bits_at(&mut self, x: u8, at: u8) -> &mut Self {
        self.shift(true, x, 58 - at).shift(false, x, 58)
    }
    /// `x = (64 - y) & 63` from `y` holding a length 0..=63: the shift count that keeps the
    /// field's bits (0 for a length of 0, which means 64).
    fn keep_count(&mut self, x: u8, y: u8) -> &mut Self {
        self.rr(0x66, 0xef, x, x) // pxor x, x
            .rr(0x66, 0xfb, x, y) // psubq x, y
            .six_bits_at(x, 0)
    }
}

/// The registers our sequence for `form` uses as scratch: the first four of `xmm0`–`xmm7`
/// that are not its operands.
fn scratch(form: Sse4a) -> [u8; 4] {
    let (a, b) = match form {
        Sse4a::ExtrqImm { dst, .. } => (dst, dst),
        Sse4a::ExtrqReg { dst, src }
        | Sse4a::InsertqImm { dst, src, .. }
        | Sse4a::InsertqReg { dst, src } => (dst, src),
    };
    let mut out = [0u8; 4];
    let mut free = (0..8).filter(|&r| r != a && r != b);
    for r in &mut out {
        *r = free.next().expect("six registers free");
    }
    out
}

/// The SSE2 sequence that does what `form` does: the destination's low quadword becomes the
/// instruction's result and its high quadword is kept (as [`console_insn`]'s emulation does:
/// the manual leaves it undefined); every other register, the flags and the memory above
/// `rsp` are left as they were. Scratch registers are saved in the 64 bytes below `rsp`
/// (Windows x64 code keeps nothing there) and given back.
///
/// The result is built in a scratch register and merged with `movsd dst, t` (`F2 0F 10`,
/// register form: moves the low quadword and keeps the high one). Field masks come from shift
/// pairs: `(x << (64 - l)) >> (64 - l)` keeps the low `l` bits, and a count of 0 keeps all
/// 64 (length 0). `psllq`/`psrlq` shift in zeroes and drop what passes bit 63, as the
/// emulation does when `idx + len > 64` (left undefined by the manual).
///
/// [`console_insn`]: crate::console_insn
pub(crate) fn sse4a_sequence(form: Sse4a) -> Vec<u8> {
    let [t, c, k, f] = scratch(form);
    let saved: &[u8] = match form {
        Sse4a::ExtrqImm { .. } => &[t],
        Sse4a::InsertqImm { .. } => &[t, k],
        Sse4a::ExtrqReg { .. } => &[t, c, k],
        Sse4a::InsertqReg { .. } => &[t, c, k, f],
    };
    let mut e = Sse(vec![0x48, 0x8d, 0x64, 0x24, 0xc0]); // lea rsp, [rsp - 64]
    for (i, &r) in saved.iter().enumerate() {
        e.0.extend([0xf3, 0x0f, 0x7f, 0x44 | r << 3, 0x24, 16 * i as u8]); // movdqu [rsp+16i], r
    }
    match form {
        Sse4a::ExtrqImm { dst, len, idx } => {
            e.mov(t, dst)
                .shift(false, t, idx & 63)
                .low_bits(t, len & 63);
        }
        Sse4a::InsertqImm { dst, src, len, idx } => {
            let (l, i) = (len & 63, idx & 63);
            // t = (src & field) << idx; k = field << idx
            e.mov(t, src).low_bits(t, l).shift(true, t, i);
            e.rr(0x66, 0x76, k, k).low_bits(k, l).shift(true, k, i); // pcmpeqd k, k
            e.rr(0x66, 0xdf, k, dst).rr(0x66, 0xeb, t, k); // pandn k, dst ; por t, k
        }
        Sse4a::ExtrqReg { dst, src } => {
            e.mov(c, src).six_bits_at(c, 8); // c = idx
            e.mov(t, dst).shift_by(false, t, c); // t = dst >> idx
            e.mov(k, src).six_bits_at(k, 0); // k = len
            e.keep_count(c, k)
                .shift_by(true, t, c)
                .shift_by(false, t, c);
        }
        Sse4a::InsertqReg { dst, src } => {
            e.rr(0x66, 0x70, f, src).0.push(0xee); // pshufd f, src, 0xee: f.low = src.high
            e.mov(c, f).six_bits_at(c, 8); // c = idx
            e.six_bits_at(f, 0); // f = len
            e.keep_count(k, f); // k = keep count
            e.mov(t, src)
                .shift_by(true, t, k)
                .shift_by(false, t, k)
                .shift_by(true, t, c);
            e.rr(0x66, 0x76, f, f)
                .shift_by(true, f, k)
                .shift_by(false, f, k); // f = field
            e.shift_by(true, f, c); // f = field << idx
            e.rr(0x66, 0xdf, f, dst).rr(0x66, 0xeb, t, f); // pandn f, dst ; por t, f
        }
    }
    let dst = match form {
        Sse4a::ExtrqImm { dst, .. }
        | Sse4a::ExtrqReg { dst, .. }
        | Sse4a::InsertqImm { dst, .. }
        | Sse4a::InsertqReg { dst, .. } => dst,
    };
    e.rr(0xf2, 0x10, dst, t); // movsd dst, t
    for (i, &r) in saved.iter().enumerate() {
        e.0.extend([0xf3, 0x0f, 0x6f, 0x44 | r << 3, 0x24, 16 * i as u8]); // movdqu r, [rsp+16i]
    }
    e.0.extend([0x48, 0x8d, 0x64, 0x24, 0x40]); // lea rsp, [rsp + 64]
    e.0
}

/// Rewrites the SSE4a instruction `form` at `at` once per place; logs it. `code`: the bytes
/// readable from `at` (the instruction takes `len` of them, the rest are the instructions a
/// five-byte jump would cover). Returns whether the place is a jump to our code now: the
/// thread may then run it again.
///
/// What goes there: a `jmp rel32` to [`sse4a_sequence`], followed by the instructions the
/// jump's five bytes cover after the SSE4a one, moved (`x86_len::relocate`: `RIP`-relative
/// operands keep their targets; a branch, a call or a return before the end is not moved),
/// then a jump back to the first instruction the five bytes do not touch. Leftover bytes of
/// the last moved instruction stay where they were, never run.
///
/// Nothing runs between the instruction and its next neighbour on a host that traps on it:
/// each thread that faults here waits for this rewrite (under the places' lock) and then runs
/// the place again, as the jump. Only code that jumps into the covered neighbours from
/// elsewhere would land inside the jump; compilers do not put a branch target right behind
/// an instruction of four bytes or less often, and longer forms move nothing.
pub(crate) fn patch_sse4a_once(at: u64, form: Sse4a, code: &[u8], len: usize) -> bool {
    let mut sites = sites();
    if let Some(&o) = sites.get(&at) {
        // SAFETY: the faulting instruction's first byte, readable.
        return o.patched() && unsafe { (at as *const u8).read_volatile() } == 0xe9;
    }
    if !is_code(at) {
        return false;
    }
    // SAFETY: the faulting instruction's own bytes and those after it, readable.
    let result = unsafe { patch_sse4a(at, form, code, len) };
    record(&mut sites, at, result.err().unwrap_or(Outcome::Sse4a));
    drop(sites);
    let place = crate::crash::locate(at as usize);
    match result {
        Ok(to) => tracing::info!("SSE4a place patched: {form:?} at {place} now runs at {to:#x}"),
        Err(why) => tracing::warn!("SSE4a place not patched: {form:?} at {place}: {why:?}"),
    }
    result.is_ok()
}

/// See [`patch_sse4a_once`]; returns where our code is.
///
/// # Safety
/// `at..at + code.len()` is code of this process, readable.
unsafe fn patch_sse4a(at: u64, form: Sse4a, code: &[u8], len: usize) -> Result<usize, Outcome> {
    use crate::x86_len::{Flow, NotMoved, decode, relocate};
    if at & 7 > 3 {
        return Err(Outcome::CrossesQuadword);
    }
    // The neighbours the jump covers.
    let mut cover = len;
    while cover < 5 {
        let rest = &code[cover.min(code.len())..];
        let insn = decode(|i| rest.get(i).copied()).ok_or(Outcome::NeighbourUnknown)?;
        // One of ours (MONITORX, MWAITX, CLZERO) would fault again in our code.
        if crate::console_insn::is_emulated(&rest[..insn.len]) {
            return Err(Outcome::NeighbourUnknown);
        }
        if insn.flow == Flow::Branch || (insn.flow == Flow::Return && cover + insn.len < 5) {
            return Err(Outcome::NeighbourBranch);
        }
        cover += insn.len;
    }
    let a = at as usize;
    let to = stub_room(a, a + cover, SSE4A_STUB).ok_or(Outcome::NoRoomInReach)?;
    let mut stub = sse4a_sequence(form);
    let moved = relocate(&code[len..cover], a + len, to + stub.len()).map_err(|e| match e {
        NotMoved::Unknown => Outcome::NeighbourUnknown,
        NotMoved::Branch => Outcome::NeighbourBranch,
        NotMoved::OutOfReach => Outcome::NoRoomInReach,
    })?;
    stub.extend(moved);
    let back = crate::code_place::jump(to + stub.len(), a + cover).ok_or(Outcome::NoRoomInReach)?;
    stub.extend(back);
    if stub.len() > SSE4A_STUB {
        return Err(Outcome::NoRoomInReach);
    }
    // SAFETY: the caller's code; ours at `to`.
    unsafe { place_and_jump(at, &code[..5], &stub, to) }.map(|()| to)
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

    /// Our code for every form and register pair, with the longest moved instruction and the
    /// jump back, fits the room taken for it.
    #[test]
    fn sse4a_code_fits_its_room() {
        let mut longest = 0;
        for d in 0..16 {
            for s in 0..16 {
                for form in [
                    Sse4a::ExtrqImm {
                        dst: d,
                        len: 5,
                        idx: 7,
                    },
                    Sse4a::ExtrqReg { dst: d, src: s },
                    Sse4a::InsertqImm {
                        dst: d,
                        src: s,
                        len: 5,
                        idx: 7,
                    },
                    Sse4a::InsertqReg { dst: d, src: s },
                ] {
                    let code = sse4a_sequence(form);
                    let ops = if matches!(form, Sse4a::ExtrqImm { .. }) {
                        [d, d]
                    } else {
                        [d, s]
                    };
                    assert!(!scratch(form).iter().any(|r| ops.contains(r)), "{form:?}");
                    longest = longest.max(code.len());
                }
            }
        }
        assert!(longest + 15 + 5 <= SSE4A_STUB, "{longest}");
    }
}
