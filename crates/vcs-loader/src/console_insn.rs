// VCStore: instructions of the console's CPU that the host's CPU may lack.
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

//! Instructions the console's CPU (AMD Zen 2) has and an Intel host lacks, stepped over by the
//! vectored exception handler (`crash.rs`) when they raise `#UD`
//! (`EXCEPTION_ILLEGAL_INSTRUCTION`).
//!
//! Sources: *AMD64 Architecture Programmer's Manual* (APM), publication 24594 (volume 3,
//! general-purpose and system instructions) and 26568 (volume 4, 128-bit and 256-bit media
//! instructions); instruction-encoding rules from volume 3, chapter 1 ("Instruction Encoding")
//! and appendix A ("Opcode and Operand Encodings").
//!
//! | Instruction | Encoding | APM | Emulation |
//! |---|---|---|---|
//! | `MONITORX` | `0F 01 FA` | vol. 3, ch. 3 "MONITORX" | arms a per-thread monitor on the line at rAX ([`monitor_wait`]) |
//! | `MWAITX`   | `0F 01 FB` | vol. 3, ch. 3 "MWAITX"   | waits for the line to change, the timer, or an early end ([`monitor_wait`]) |
//! | `CLZERO`   | `0F 01 FC` | vol. 3, ch. 3 "CLZERO"   | zeroes the 64-byte line at rAX; a whole clearing loop in one exception ([`ClzeroLoop`]) |
//! | `EXTRQ`    | `66 0F 78 /0 ib ib`, `66 0F 79 /r` | vol. 4, "EXTRQ" | exact; the place becomes a jump to SSE2 code ([`site_patch`]) |
//! | `INSERTQ`  | `F2 0F 78 /r ib ib`, `F2 0F 79 /r` | vol. 4, "INSERTQ" | exact; the place becomes a jump to SSE2 code ([`site_patch`]) |
//!
//! Anything else (including `RDPRU`, `MCOMMIT`, which is `F3 0F 01 FA`, and any VEX/XOP
//! encoding) is declined, and the handler goes on to its other paths. None of these
//! instructions has a VEX or XOP form, so a `C4`/`C5`/`8F` lead byte is never one of ours.
//!
//! The module assumes the faulting code runs in 64-bit mode, as every title's code does.

use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, M128A};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
    PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_BLOCK, PSAPI_WORKING_SET_EX_INFORMATION,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use crate::{monitor_wait, site_patch, write_watch};

/// What a vectored exception handler returns when it does not handle the exception
/// (`EXCEPTION_CONTINUE_SEARCH`).
const NOT_EMULATED: i32 = 0;
/// What it returns when the thread may go on with the updated context
/// (`EXCEPTION_CONTINUE_EXECUTION`).
const EMULATED: i32 = -1;

/// The longest x86 instruction (APM vol. 3, §1.1 "Instruction Byte Order").
const MAX_LEN: usize = 15;

/// Size of the cache line `CLZERO` clears. The APM (vol. 3, "CLZERO") gives the size in
/// `CPUID Fn8000_0005_ECX[L1DcLineSize]`, which is 64 on Zen 2.
const LINE: u64 = 64;

/// The host's page, the unit of protection.
const PAGE: u64 = 4096;

/// Code bytes looked at from `Rip`: the longest instruction and the rest of a
/// [`ClzeroLoop`] (`add` 4, `cmp` 3, `jb` 2 bytes).
const WINDOW: usize = 32;

/// Lines one exception clears at most in a [`ClzeroLoop`] (4 MiB), so the handler holds the
/// thread for a bounded time; the loop's next pass faults again and goes on.
const LOOP_LINES_MAX: u64 = 1 << 16;

/// `EFLAGS.TF`: a debugger is single-stepping the thread, so each instruction must trap.
const TRAP_FLAG: u32 = 1 << 8;

/// Steps over the console-only instruction at the faulting thread's `Rip`, if it is one this
/// module emulates, and returns [`EMULATED`] (`EXCEPTION_CONTINUE_EXECUTION`); otherwise
/// leaves `context` as it was and returns [`NOT_EMULATED`] (`EXCEPTION_CONTINUE_SEARCH`).
///
/// Called for `EXCEPTION_ILLEGAL_INSTRUCTION` only, on the faulting thread.
pub fn emulate(context: &mut CONTEXT) -> i32 {
    let code = HostCode::at(context.Rip);
    let Some(decoded) = decode(|i| code.byte(i)) else {
        // A wait site patched by another thread while this one had fetched the old bytes:
        // the place runs again, now as the patch.
        let now = [code.byte(0), code.byte(1), code.byte(2)];
        if site_patch::was_patched(context.Rip, now) {
            return EMULATED;
        }
        return NOT_EMULATED;
    };
    match decoded.insn {
        Insn::Monitorx { .. } if decoded.len == 3 => {
            site_patch::patch_once(context.Rip, false);
        }
        Insn::Mwaitx if decoded.len == 3 => {
            site_patch::patch_once(context.Rip, true);
        }
        Insn::Clzero { addr32: false } => {}
        Insn::Extrq { .. } | Insn::Insertq { .. } => {
            // The place becomes a jump to an SSE2 sequence of ours (see `site_patch`), and the
            // thread runs it again, as the jump.
            let mut bytes = [0u8; WINDOW];
            let mut readable = 0;
            while readable < WINDOW
                && let Some(b) = code.byte(readable)
            {
                bytes[readable] = b;
                readable += 1;
            }
            let form = sse4a_form(decoded.insn).expect("an SSE4a instruction");
            if site_patch::patch_sse4a_once(context.Rip, form, &bytes[..readable], decoded.len) {
                return EMULATED;
            }
        }
        _ => site_patch::no_short_form(context.Rip),
    }
    if decoded.insn == (Insn::Clzero { addr32: false }) && context.EFlags & TRAP_FLAG == 0 {
        if let Some(pass) = clzero_loop(|i| code.byte(i), decoded.len) {
            // The loop becomes a jump to a copy of it that stores instead of `clzero`: the
            // thread runs the place again, now as the patch (see `site_patch`).
            let mut bytes = [0u8; WINDOW];
            for (i, b) in bytes.iter_mut().enumerate().take(pass.len) {
                *b = code.byte(i).unwrap_or(0);
            }
            if site_patch::patch_clzero_loop_once(context.Rip, &bytes[..pass.len], decoded.len) {
                return EMULATED;
            }
            if run_clzero_loop(&pass, context) {
                return EMULATED;
            }
        } else {
            site_patch::no_short_form(context.Rip);
        }
    }
    // Not a loop, or not even one pass of it done: the instruction alone, which declines a
    // line it may not write.
    if !execute(decoded.insn, context) {
        return NOT_EMULATED;
    }
    context.Rip = context.Rip.wrapping_add(decoded.len as u64);
    EMULATED
}

/// An instruction this module emulates, with its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Insn {
    /// `addr32`: the address is `EAX`; `fs_gs`: an FS/GS override moves it by a segment base
    /// the CONTEXT does not hold, so nothing is armed (the wait after it then does not wait).
    Monitorx {
        addr32: bool,
        fs_gs: bool,
    },
    Mwaitx,
    /// `addr32`: a `67` prefix, so the address is `EAX` instead of `RAX`.
    Clzero {
        addr32: bool,
    },
    /// `EXTRQ xmm{dst}, …`: fields from immediates or from `xmm{src}`'s low quadword.
    Extrq {
        dst: u8,
        fields: Fields,
    },
    /// `INSERTQ xmm{dst}, xmm{src}, …`: fields from immediates or from `xmm{src}`'s high
    /// quadword.
    Insertq {
        dst: u8,
        src: u8,
        fields: Fields,
    },
}

/// Where an SSE4a instruction takes its length and index from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fields {
    /// Two immediate bytes: length, then index (6 bits each are used).
    Imm { len: u8, idx: u8 },
    /// Register form: the fields are in the source register (see [`Insn`]).
    Reg { src: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decoded {
    insn: Insn,
    /// Bytes from the first prefix to the end of the instruction.
    len: usize,
}

/// Decodes the instruction whose bytes `byte(0)`, `byte(1)`, … gives (`None` past what can be
/// read). Reads only as far as the encoding says the instruction goes, so a decline never reads
/// beyond the bytes the CPU itself looked at.
///
/// Prefix rules (APM vol. 3, §1.2 "Instruction Prefixes", §1.2.7 "REX Prefix"):
/// - legacy prefixes in any order; `F0` (LOCK) makes these instructions `#UD`, so we decline;
/// - of `F2`/`F3`, the last one is the one that counts; `66` is a mandatory prefix only when no
///   `F2`/`F3` is present (vol. 4, §"Instruction Prefixes" for media instructions);
/// - a REX byte counts only when it comes right before the opcode; one followed by a legacy
///   prefix is ignored;
/// - `C4`/`C5` (VEX) and `8F` (XOP) in 64-bit mode start encodings we do not emulate.
fn decode(byte: impl Fn(usize) -> Option<u8>) -> Option<Decoded> {
    let mut at = 0usize;
    let mut rep: Option<u8> = None; // last of F2/F3
    let mut opsize = false; // 66
    let mut addr32 = false; // 67
    let mut fs_gs = false; // 64/65
    let mut rex = 0u8;
    let first = loop {
        if at >= MAX_LEN {
            return None;
        }
        let b = byte(at)?;
        at += 1;
        match b {
            0xf0 => return None,
            0xf2 | 0xf3 => rep = Some(b),
            0x66 => opsize = true,
            0x67 => addr32 = true,
            0x64 | 0x65 => fs_gs = true,
            0x26 | 0x2e | 0x36 | 0x3e => {} // ignored in 64-bit mode
            0x40..=0x4f => {
                rex = b;
                continue;
            }
            _ => break b,
        }
        rex = 0; // a legacy prefix after a REX voids it
    };
    if first != 0x0f {
        return None; // includes VEX (C4/C5) and XOP (8F)
    }
    let mut next = || {
        if at >= MAX_LEN {
            return None;
        }
        let b = byte(at)?;
        at += 1;
        Some(b)
    };
    let mandatory = rep.or(opsize.then_some(0x66));
    let insn = match next()? {
        // Group 7 with ModRM 0xFA..0xFC (APM vol. 3, appendix A, table A-8 "Group 7"). These
        // take no mandatory prefix: F3 0F 01 FA is MCOMMIT, which we leave alone.
        0x01 => {
            if mandatory.is_some() {
                return None;
            }
            match next()? {
                0xfa => Insn::Monitorx { addr32, fs_gs },
                0xfb => Insn::Mwaitx,
                // An FS/GS override would move the address by a segment base the CONTEXT does
                // not hold: declined.
                0xfc if !fs_gs => Insn::Clzero { addr32 },
                _ => return None,
            }
        }
        op @ (0x78 | 0x79) => {
            let modrm = next()?;
            // Both operands are XMM registers: a memory form (mod != 11b) is #UD on AMD too.
            if modrm >> 6 != 3 {
                return None;
            }
            let reg = (modrm >> 3) & 7 | (rex & 4) << 1; // REX.R
            let rm = modrm & 7 | (rex & 1) << 3; // REX.B
            let imm = |next: &mut dyn FnMut() -> Option<u8>| {
                Some(Fields::Imm {
                    len: next()?,
                    idx: next()?,
                })
            };
            match (mandatory, op) {
                // EXTRQ xmm, imm8, imm8: ModRM.reg is an opcode extension, 0.
                (Some(0x66), 0x78) if reg & 7 == 0 => Insn::Extrq {
                    dst: rm,
                    fields: imm(&mut next)?,
                },
                (Some(0x66), 0x79) => Insn::Extrq {
                    dst: reg,
                    fields: Fields::Reg { src: rm },
                },
                (Some(0xf2), 0x78) => Insn::Insertq {
                    dst: reg,
                    src: rm,
                    fields: imm(&mut next)?,
                },
                (Some(0xf2), 0x79) => Insn::Insertq {
                    dst: reg,
                    src: rm,
                    fields: Fields::Reg { src: rm },
                },
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(Decoded { insn, len: at })
}

/// `insn` as `site_patch` rewrites it, if it is an SSE4a instruction.
fn sse4a_form(insn: Insn) -> Option<site_patch::Sse4a> {
    use site_patch::Sse4a;
    Some(match insn {
        Insn::Extrq {
            dst,
            fields: Fields::Imm { len, idx },
        } => Sse4a::ExtrqImm { dst, len, idx },
        Insn::Extrq {
            dst,
            fields: Fields::Reg { src },
        } => Sse4a::ExtrqReg { dst, src },
        Insn::Insertq {
            dst,
            src,
            fields: Fields::Imm { len, idx },
        } => Sse4a::InsertqImm { dst, src, len, idx },
        Insn::Insertq {
            dst,
            src,
            fields: Fields::Reg { .. },
        } => Sse4a::InsertqReg { dst, src },
        _ => return None,
    })
}

/// Whether `code` starts with an instruction this module emulates.
pub(crate) fn is_emulated(code: &[u8]) -> bool {
    decode(|i| code.get(i).copied()).is_some()
}

/// Carries `insn` out on `context`. Returns `false`, with `context` and memory untouched, when
/// it cannot be done the way the console would (see [`clzero`]).
fn execute(insn: Insn, context: &mut CONTEXT) -> bool {
    match insn {
        // APM vol. 3, "MONITORX": arms the address-range monitor at rAX for a following
        // MWAITX (see `monitor_wait`).
        Insn::Monitorx { addr32, fs_gs } => {
            let addr = if addr32 {
                context.Rax & 0xffff_ffff
            } else {
                context.Rax
            };
            if fs_gs {
                monitor_wait::monitor(addr, |_| false);
            } else {
                monitor_wait::monitor(addr, readable);
                write_watch::on_monitor(addr, context);
            }
            true
        }
        // APM vol. 3, "MWAITX": waits until a store to the monitored line, the optional timer
        // (ECX[1], EBX) or an early end the manual allows (see `monitor_wait`).
        Insn::Mwaitx => {
            monitor_wait::mwaitx(context.Rcx as u32, context.Rbx as u32, readable);
            true
        }
        Insn::Clzero { addr32 } => {
            let addr = if addr32 {
                context.Rax & 0xffff_ffff
            } else {
                context.Rax
            };
            clzero(addr)
        }
        Insn::Extrq { dst, fields } => {
            let xmm = xmm_mut(context);
            let (len, idx) = match fields {
                Fields::Imm { len, idx } => (len, idx),
                // Register form: length in xmm2[5:0], index in xmm2[13:8].
                Fields::Reg { src } => {
                    let f = xmm[usize::from(src)].Low;
                    (f as u8, (f >> 8) as u8)
                }
            };
            let d = &mut xmm[usize::from(dst)];
            d.Low = extrq(d.Low, len, idx);
            true
        }
        Insn::Insertq { dst, src, fields } => {
            let xmm = xmm_mut(context);
            let (len, idx) = match fields {
                Fields::Imm { len, idx } => (len, idx),
                // Register form: length in xmm2[69:64], index in xmm2[77:72].
                Fields::Reg { src } => {
                    let f = xmm[usize::from(src)].High as u64;
                    (f as u8, (f >> 8) as u8)
                }
            };
            let value = xmm[usize::from(src)].Low;
            let d = &mut xmm[usize::from(dst)];
            d.Low = insertq(d.Low, value, len, idx);
            true
        }
    }
}

/// The saved XMM0–XMM15 of the faulting thread.
///
/// Only the low 128 bits of each register live here; the upper YMM/ZMM bits sit in the
/// extended (XSAVE) part of the context. EXTRQ and INSERTQ are legacy-SSE encodings, which
/// leave bits 255:128 as they were (APM vol. 4, §"Legacy SSE instructions and YMM"), so not
/// touching the XSAVE area is the right behaviour, not a shortcut.
fn xmm_mut(context: &mut CONTEXT) -> &mut [M128A; 16] {
    // SAFETY: on x64 the union holds the legacy FXSAVE area in either view; an exception
    // context always carries the floating-point state (CONTEXT_FLOATING_POINT).
    unsafe { &mut context.Anonymous.FltSave.XmmRegisters }
}

/// The field mask for an SSE4a length: bits 5:0 of the length byte, 0 meaning 64.
fn field_mask(len: u8) -> u64 {
    match len & 63 {
        0 => u64::MAX,
        n => (1u64 << n) - 1,
    }
}

/// `EXTRQ` (APM vol. 4, "EXTRQ"): the `len`-bit field at bit `idx` of `src`, zero-extended.
/// Only bits 5:0 of `len` and `idx` are used; a length of 0 means 64.
///
/// The bits of the destination above 63 are left as they were (the manual leaves them
/// undefined; this is the caller's job, as only the low quadword is passed here). When
/// `idx + len > 64` the manual leaves the result undefined; this implementation reads bits
/// past 63 as 0.
fn extrq(src: u64, len: u8, idx: u8) -> u64 {
    let idx = u32::from(idx & 63);
    (src >> idx) & field_mask(len)
}

/// `INSERTQ` (APM vol. 4, "INSERTQ"): `dst` with its `len`-bit field at bit `idx` replaced by
/// the low `len` bits of `src`. Only bits 5:0 of `len` and `idx` are used; a length of 0 means
/// 64.
///
/// As for [`extrq`], the destination's upper quadword is kept, and when `idx + len > 64`
/// (undefined in the manual) the field bits that would land past bit 63 are dropped.
fn insertq(dst: u64, src: u64, len: u8, idx: u8) -> u64 {
    let idx = u32::from(idx & 63);
    let mask = field_mask(len) << idx;
    (dst & !mask) | ((src << idx) & mask)
}

/// `CLZERO` (APM vol. 3, "CLZERO"): zeroes the whole cache line holding `addr`, aligned down
/// to its size. The manual says the store is treated like a write for paging and protection
/// (it raises `#PF` on a page that cannot be written) and is weakly ordered.
///
/// A line never spans two pages, so one look at its page covers it ([`writable_from`]). When
/// the page is not committed and writable we cannot raise the console's page fault from
/// here, so we decline: the original `#UD` goes on to the rest of the handler and, failing
/// that, to the crash report, which names this instruction — a loud failure in the place the
/// console would fail.
fn clzero(addr: u64) -> bool {
    let line = addr & !(LINE - 1);
    if writable_from(line).is_none() {
        return false;
    }
    // SAFETY: the line is inside one committed, writable page (checked above).
    unsafe { zero_line(line) };
    true
}

/// Writes zeroes over the 64-byte line at `line` (aligned) as eight volatile quadword
/// stores, so other threads see zeroes or old values, never torn bytes inside a quadword;
/// the console promises no more.
///
/// # Safety
/// The line is committed and writable.
unsafe fn zero_line(line: u64) {
    let p = line as *mut u64;
    for i in 0..(LINE / 8) as usize {
        // SAFETY: the caller's line.
        unsafe { p.add(i).write_volatile(0) };
    }
}

/// The loop compilers build around `CLZERO` to clear a buffer a line per pass:
///
/// ```text
/// top: clzero              ; 0F 01 FC (a REX byte allowed, no 67/64/65)
///      add  rax, step      ; REX.W 83 /0 ib, 0 < step < 128
///      cmp  rax, limit     ; REX.W 39 /r or REX.W 3B /r, limit any register but rAX
///      jb   top            ; 72 rel8, landing on the first byte of `clzero`
/// ```
///
/// One exception does the passes the thread would fault on one by one, and leaves rAX,
/// `Rip` and the status flags as the last pass done leaves them (see [`run_clzero_loop`]).
/// The `add`'s flags are not kept: `cmp` writes all six status flags (APM vol. 3, "CMP")
/// before anything reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClzeroLoop {
    step: u64,
    /// The register `cmp` compares rAX with (instruction numbering).
    limit: u8,
    /// Bytes from `clzero` to the instruction after `jb`.
    len: usize,
}

/// Reads a [`ClzeroLoop`] whose `clzero` takes `at` bytes, from `byte(0)`, `byte(1)`, …
fn clzero_loop(byte: impl Fn(usize) -> Option<u8>, at: usize) -> Option<ClzeroLoop> {
    let b = |i: usize| byte(at + i);
    // add rax, imm8 (APM vol. 3, "ADD": 83 /0 ib, sign-extended; REX.W for 64 bits, no REX.B).
    if (b(0)?, b(1)?, b(2)?) != (0x48, 0x83, 0xc0) {
        return None;
    }
    let step = b(3)?;
    if step == 0 || step >= 0x80 {
        return None;
    }
    // cmp rax, limit (APM vol. 3, "CMP": 39 /r is cmp r/m64, r64; 3B /r is cmp r64, r/m64;
    // either way rAX - limit). REX.W is needed; mod must be 11b (a register).
    let (rex, op, modrm) = (b(4)?, b(5)?, b(6)?);
    if rex & 0xf8 != 0x48 || modrm >> 6 != 3 {
        return None;
    }
    let reg = (modrm >> 3) & 7 | (rex & 4) << 1;
    let rm = modrm & 7 | (rex & 1) << 3;
    let limit = match op {
        0x39 if rm == 0 => reg,
        0x3b if reg == 0 => rm,
        _ => return None,
    };
    if limit == 0 {
        return None;
    }
    // jb rel8 back to the first byte of clzero (APM vol. 3, "Jcc": 72 cb, taken when CF = 1).
    let len = at + 9;
    if b(7)? != 0x72 || i64::from(b(8)? as i8) != -(len as i64) {
        return None;
    }
    Some(ClzeroLoop {
        step: u64::from(step),
        limit,
        len,
    })
}

/// Runs the [`ClzeroLoop`] at `context.Rip` for as many passes as can be done here: until
/// `rAX >= limit` (the thread then goes on after `jb`), a line whose page cannot be written
/// (the thread is left at `clzero` for that line, which faults again and is declined alone,
/// see [`clzero`]), a line over the loop's own code, or [`LOOP_LINES_MAX`] lines (left at
/// `clzero` again). Returns `false`, with nothing done, when not even the first line can be
/// cleared.
///
/// Each stopping point is an instruction boundary the real loop passes through with the same
/// registers, memory and flags, so the thread cannot tell this from the CPU's own run: rAX
/// is the next line to clear, the flags are those of the last `cmp` (rAX below the limit,
/// or not when the loop is over).
///
/// Pages are looked at once each (cheaply, see [`writable_from`]), and an answer covers the
/// range it was given for, for the rest of this exception: the same window between look and
/// write that a single `CLZERO` has.
fn run_clzero_loop(pass: &ClzeroLoop, context: &mut CONTEXT) -> bool {
    let limit = *gpr(context, pass.limit);
    let code = context.Rip;
    let code_end = code.wrapping_add(pass.len as u64);
    let mut rax = context.Rax;
    // Lines in [known.0, known.1) are known writable in this exception.
    let mut known = (0u64, 0u64);
    let mut lines = 0u64;
    let mut done = false;
    while lines < LOOP_LINES_MAX {
        let line = rax & !(LINE - 1);
        if line < code_end && code < line.saturating_add(LINE) {
            break; // the line holds the loop's own code
        }
        if !(known.0 <= line && line < known.1) {
            match writable_from(line) {
                Some(end) => known = (line, end),
                None => break,
            }
        }
        // SAFETY: the line's page is committed and writable (checked above).
        unsafe { zero_line(line) };
        lines += 1;
        rax = rax.wrapping_add(pass.step);
        if rax >= limit {
            done = true;
            break;
        }
    }
    if lines == 0 {
        return false;
    }
    context.Rax = rax;
    context.EFlags = context.EFlags & !CMP_FLAGS | cmp_flags(rax, limit);
    if done {
        context.Rip = code_end;
    }
    true
}

/// The general register numbered `n` as instructions encode it (APM vol. 3, "Register
/// encodings": 0 rAX, 1 rCX, 2 rDX, 3 rBX, 4 rSP, 5 rBP, 6 rSI, 7 rDI, 8–15 r8–r15).
fn gpr(context: &mut CONTEXT, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut context.Rax,
        1 => &mut context.Rcx,
        2 => &mut context.Rdx,
        3 => &mut context.Rbx,
        4 => &mut context.Rsp,
        5 => &mut context.Rbp,
        6 => &mut context.Rsi,
        7 => &mut context.Rdi,
        8 => &mut context.R8,
        9 => &mut context.R9,
        10 => &mut context.R10,
        11 => &mut context.R11,
        12 => &mut context.R12,
        13 => &mut context.R13,
        14 => &mut context.R14,
        _ => &mut context.R15,
    }
}

/// The six status flags `CMP` writes: CF (bit 0), PF (2), AF (4), ZF (6), SF (7), OF (11).
const CMP_FLAGS: u32 = 1 | 1 << 2 | 1 << 4 | 1 << 6 | 1 << 7 | 1 << 11;

/// The status flags of `cmp a, b` on 64-bit operands (APM vol. 3, "CMP": the flags of
/// `a - b`; the flags register in vol. 1, "Flags Register", for each flag): CF on a borrow,
/// PF when the low byte of the result has an even number of ones, AF on a borrow out of
/// bit 3, ZF on zero, SF from bit 63, OF when `a` and `b` differ in sign and the result's
/// sign differs from `a`'s.
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    let cf = u32::from(a < b);
    let pf = u32::from(r as u8).count_ones() & 1 ^ 1;
    let af = u32::from((a & 0xf) < (b & 0xf));
    let zf = u32::from(r == 0);
    let sf = (r >> 63) as u32;
    let of = (((a ^ b) & (a ^ r)) >> 63) as u32;
    cf | pf << 2 | af << 4 | zf << 6 | sf << 7 | of << 11
}

/// `VirtualQuery`'s answer for `addr`, if any.
///
/// Slow in a process with large reservations: to report `RegionSize` the system walks the
/// pages after `addr` until one differs, milliseconds a call in a title's process (tens of
/// GiB reserved). [`page_protection`] asks it only about pages that are not resident.
fn query(addr: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid and VirtualQuery only writes it.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: VirtualQuery accepts any address and fills at most `size` bytes.
    let got = unsafe { VirtualQuery(addr as *const _, &mut info, size) };
    (got == size).then_some(info)
}

/// What is known of the page holding an address, now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageState {
    /// Its protection (`PAGE_*`, with `PAGE_GUARD` and the caching bits), if committed.
    protect: Option<u32>,
    /// Where the answer stops holding: the page's end, or the end of the region of pages
    /// alike when `VirtualQuery` was asked.
    end: u64,
}

/// The page holding `addr`, asked about without walking its region.
///
/// The working-set query (`QueryWorkingSetEx`) looks at that one page: when it is resident
/// (valid) it reports its protection as a `PAGE_*` value. A page that is not resident
/// (committed but never touched, paged out, reserved, free, or a guard page) says nothing
/// of its protection there, so `VirtualQuery` is asked instead; for a line to clear that
/// happens about once per page, since the write that follows makes it resident.
fn page_protection(addr: u64) -> PageState {
    let page = addr & !(PAGE - 1);
    let page_end = page.wrapping_add(PAGE);
    let mut info = PSAPI_WORKING_SET_EX_INFORMATION {
        VirtualAddress: page as *mut _,
        VirtualAttributes: PSAPI_WORKING_SET_EX_BLOCK { Flags: 0 },
    };
    let size = std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>() as u32;
    // SAFETY: one entry of ours, filled in by the call; any address may be asked about.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), (&raw mut info).cast(), size) };
    if ok != 0 {
        // SAFETY: every bit pattern is a valid usize.
        let flags = unsafe { info.VirtualAttributes.Flags };
        // Valid in bit 0, the share count in bits 3:1, the protection in bits 14:4.
        if flags & 1 != 0 {
            return PageState {
                protect: Some(((flags >> 4) & 0x7ff) as u32),
                end: page_end,
            };
        }
    }
    match query(page) {
        Some(m) => PageState {
            protect: (m.State == MEM_COMMIT).then_some(m.Protect),
            end: (m.BaseAddress as u64).wrapping_add(m.RegionSize as u64),
        },
        None => PageState {
            protect: None,
            end: page_end,
        },
    }
}

/// Whether a protection lets the thread write without an exception.
fn allows_write(protect: u32) -> bool {
    protect & PAGE_GUARD == 0
        && matches!(
            protect & 0xff,
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        )
}

/// Whether a protection lets the thread read without an exception.
fn allows_read(protect: u32) -> bool {
    protect & (PAGE_GUARD | PAGE_NOACCESS) == 0 && protect & 0xff != 0
}

/// Whether the page holding `addr` can be read now without an exception.
fn readable(addr: u64) -> bool {
    page_protection(addr).protect.is_some_and(allows_read)
}

/// If the page holding `addr` can be written now without an exception: the end of the range
/// that answer covers (past `addr`'s page at least).
fn writable_from(addr: u64) -> Option<u64> {
    let state = page_protection(addr);
    let page_end = (addr & !(PAGE - 1)).wrapping_add(PAGE);
    state.protect.is_some_and(allows_write).then(|| {
        if state.end > addr {
            state.end.max(page_end)
        } else {
            page_end
        }
    })
}

/// The faulting instruction's bytes and those after it (at most [`WINDOW`]), readable as far
/// as they lie in readable memory, so the decoder never faults inside the handler, even when
/// the bytes run up to an unreadable page.
///
/// The bytes on `Rip`'s own page are read without asking: the CPU has just fetched the
/// faulting instruction from it, so it is committed and readable (only a change of mapping
/// made by another thread between the fault and this read could make it fault, and a title
/// does not unmap the code it runs). The next page is asked about cheaply
/// ([`page_protection`]).
struct HostCode {
    start: u64,
    readable: usize,
}

impl HostCode {
    fn at(start: u64) -> Self {
        let page_end = (start & !(PAGE - 1)).wrapping_add(PAGE);
        let on_page = page_end.wrapping_sub(start) as usize;
        let mut readable = WINDOW.min(on_page);
        if readable < WINDOW
            && page_end != 0
            && page_protection(page_end).protect.is_some_and(allows_read)
        {
            readable = WINDOW;
        }
        HostCode { start, readable }
    }

    fn byte(&self, i: usize) -> Option<u8> {
        // SAFETY: bytes below `readable` are in committed, readable pages (checked in `at`).
        (i < self.readable).then(|| unsafe { (self.start as *const u8).add(i).read_volatile() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (SplitMix64) for the property tests.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    /// The manual's EXTRQ, bit by bit: dest[i] = src[index + i] for i < length, 0 above.
    /// Defined only for index + length <= 64.
    fn ref_extrq(src: u64, len: u8, idx: u8) -> u64 {
        let n = if len & 63 == 0 {
            64
        } else {
            u32::from(len & 63)
        };
        let k = u32::from(idx & 63);
        assert!(n + k <= 64);
        let mut out = 0u64;
        for i in 0..n {
            out |= ((src >> (k + i)) & 1) << i;
        }
        out
    }

    /// The manual's INSERTQ, bit by bit: dest[index + i] = src[i] for i < length, other bits
    /// of dest unchanged. Defined only for index + length <= 64.
    fn ref_insertq(dst: u64, src: u64, len: u8, idx: u8) -> u64 {
        let n = if len & 63 == 0 {
            64
        } else {
            u32::from(len & 63)
        };
        let k = u32::from(idx & 63);
        assert!(n + k <= 64);
        let mut out = dst;
        for i in 0..n {
            out &= !(1u64 << (k + i));
            out |= ((src >> i) & 1) << (k + i);
        }
        out
    }

    fn reg(low: u64, high: u64) -> M128A {
        M128A {
            Low: low,
            High: high as i64,
        }
    }

    fn context() -> Box<CONTEXT> {
        // SAFETY: an all-zero CONTEXT is valid.
        Box::new(unsafe { std::mem::zeroed() })
    }

    /// Runs `code` through [`emulate`] as if it faulted at its first byte. Returns the bytes
    /// skipped, or `None` if declined (then checks the context did not move).
    fn run(code: &[u8], context: &mut CONTEXT) -> Option<u64> {
        // INT3 after the instruction, so reading too far shows.
        let mut bytes = [0xcc_u8; 32];
        bytes[..code.len()].copy_from_slice(code);
        let start = bytes.as_ptr() as u64;
        context.Rip = start;
        let r = emulate(context);
        let skipped = context.Rip - start;
        if r == NOT_EMULATED {
            assert_eq!(skipped, 0);
            None
        } else {
            assert_eq!(r, EMULATED);
            Some(skipped)
        }
    }

    fn xmm(c: &mut CONTEXT) -> &mut [M128A; 16] {
        xmm_mut(c)
    }

    fn decode_bytes(code: &[u8]) -> Option<Decoded> {
        decode(|i| code.get(i).copied())
    }

    #[test]
    fn decodes_the_group7_forms() {
        let d = |c: &[u8]| decode_bytes(c).map(|d| (d.insn, d.len));
        assert_eq!(
            d(&[0x0f, 0x01, 0xfa]),
            Some((
                Insn::Monitorx {
                    addr32: false,
                    fs_gs: false
                },
                3
            ))
        );
        assert_eq!(d(&[0x0f, 0x01, 0xfb]), Some((Insn::Mwaitx, 3)));
        assert_eq!(
            d(&[0x0f, 0x01, 0xfc]),
            Some((Insn::Clzero { addr32: false }, 3))
        );
        assert_eq!(
            d(&[0x67, 0x0f, 0x01, 0xfc]),
            Some((Insn::Clzero { addr32: true }, 4))
        );
        assert_eq!(
            d(&[0x48, 0x0f, 0x01, 0xfc]),
            Some((Insn::Clzero { addr32: false }, 4))
        );
        assert_eq!(
            d(&[0x2e, 0x0f, 0x01, 0xfc]),
            Some((Insn::Clzero { addr32: false }, 4))
        );
        // MCOMMIT, RDPRU, MONITOR (Intel's), a prefixed form and FS/GS-relative CLZERO: ours
        // to decline.
        assert_eq!(d(&[0xf3, 0x0f, 0x01, 0xfa]), None);
        assert_eq!(d(&[0x0f, 0x01, 0xfd]), None);
        assert_eq!(d(&[0x0f, 0x01, 0xc8]), None);
        assert_eq!(d(&[0x66, 0x0f, 0x01, 0xfc]), None);
        assert_eq!(d(&[0x65, 0x0f, 0x01, 0xfc]), None);
        assert_eq!(d(&[0xf0, 0x0f, 0x01, 0xfc]), None);
    }

    #[test]
    fn decodes_the_sse4a_forms() {
        let d = |c: &[u8]| decode_bytes(c).map(|d| (d.insn, d.len));
        // extrq xmm2, 5, 7
        assert_eq!(
            d(&[0x66, 0x0f, 0x78, 0xc2, 0x05, 0x07]),
            Some((
                Insn::Extrq {
                    dst: 2,
                    fields: Fields::Imm { len: 5, idx: 7 }
                },
                6
            ))
        );
        // extrq xmm1, xmm3
        assert_eq!(
            d(&[0x66, 0x0f, 0x79, 0xcb]),
            Some((
                Insn::Extrq {
                    dst: 1,
                    fields: Fields::Reg { src: 3 }
                },
                4
            ))
        );
        // insertq xmm10, xmm4, 3, 9 (REX.R)
        assert_eq!(
            d(&[0xf2, 0x44, 0x0f, 0x78, 0xd4, 0x03, 0x09]),
            Some((
                Insn::Insertq {
                    dst: 10,
                    src: 4,
                    fields: Fields::Imm { len: 3, idx: 9 }
                },
                7
            ))
        );
        // insertq xmm0, xmm15 (REX.B)
        assert_eq!(
            d(&[0xf2, 0x41, 0x0f, 0x79, 0xc7]),
            Some((
                Insn::Insertq {
                    dst: 0,
                    src: 15,
                    fields: Fields::Reg { src: 15 }
                },
                5
            ))
        );
        // F2 wins over 66; the last of F2/F3 counts.
        assert!(matches!(
            d(&[0x66, 0xf2, 0x0f, 0x79, 0xc1]),
            Some((Insn::Insertq { .. }, 5))
        ));
        assert!(matches!(
            d(&[0xf3, 0xf2, 0x0f, 0x79, 0xc1]),
            Some((Insn::Insertq { .. }, 5))
        ));
        assert_eq!(d(&[0xf2, 0xf3, 0x0f, 0x79, 0xc1]), None);
        // REX.R does not extend an opcode-extension field (/0): still extrq xmm0, imm, imm.
        assert_eq!(
            d(&[0x66, 0x44, 0x0f, 0x78, 0xc0, 0x01, 0x02]),
            Some((
                Insn::Extrq {
                    dst: 0,
                    fields: Fields::Imm { len: 1, idx: 2 }
                },
                7
            ))
        );
        // A REX followed by a legacy prefix is void: this is xmm0, not xmm8.
        assert_eq!(
            d(&[0x44, 0x66, 0x0f, 0x79, 0xc1]),
            Some((
                Insn::Extrq {
                    dst: 0,
                    fields: Fields::Reg { src: 1 }
                },
                5
            ))
        );
    }

    #[test]
    fn declines_what_is_not_ours() {
        for code in [
            &[0x0f, 0x0b][..],                           // ud2
            &[0x0f, 0x78, 0xc1],                         // vmread, no prefix
            &[0x66, 0x0f, 0x79, 0x01],                   // extrq with a memory operand
            &[0xf2, 0x0f, 0x78, 0x04, 0x24, 0x01, 0x02], // insertq with a memory operand
            &[0x66, 0x0f, 0x78, 0xc8, 0x01, 0x02],       // extrq imm needs ModRM.reg 0
            &[0xc5, 0xf9, 0x79, 0xc1],                   // VEX
            &[0x8f, 0xe8, 0x78, 0xc0],                   // XOP
            &[0xf0, 0x66, 0x0f, 0x79, 0xc1],             // LOCK
            &[0x66; 15],                                 // only prefixes
        ] {
            assert_eq!(decode_bytes(code), None, "{code:02x?}");
        }
        // Truncated: the decoder stops at the last readable byte.
        assert_eq!(decode_bytes(&[0x66, 0x0f, 0x78, 0xc0, 0x01]), None);
        assert_eq!(decode_bytes(&[0x0f, 0x01]), None);
        // 15 bytes is the limit: 11 prefixes + 4 is fine, 12 + 4 is not.
        let mut long = vec![0x2e; 11];
        long.extend([0x66, 0x0f, 0x79, 0xc1]);
        assert_eq!(decode_bytes(&long).map(|d| d.len), Some(15));
        long.insert(0, 0x2e);
        assert_eq!(decode_bytes(&long), None);
    }

    #[test]
    fn decoder_reads_no_further_than_the_instruction() {
        let code = [0x66, 0x0f, 0x78, 0xc0, 0x01, 0x02];
        let max = std::cell::Cell::new(0);
        let d = decode(|i| {
            max.set(max.get().max(i));
            code.get(i).copied()
        });
        assert_eq!(d.map(|d| d.len), Some(6));
        assert_eq!(max.get(), 5);
    }

    #[test]
    fn extrq_with_immediates() {
        let mut c = context();
        xmm(&mut c)[3] = reg(0x0123_4567_89ab_cdef, 0x5555);
        // extrq xmm3, length 12, index 8: bits 19:8 = 0xbcd
        assert_eq!(run(&[0x66, 0x0f, 0x78, 0xc3, 0x0c, 0x08], &mut c), Some(6));
        assert_eq!(xmm(&mut c)[3].Low, 0xbcd);
        assert_eq!(xmm(&mut c)[3].High, 0x5555, "upper quadword kept");
        // length 0 means 64: the whole quadword, index 0
        xmm(&mut c)[3] = reg(0xfedc_ba98_7654_3210, 0);
        assert_eq!(run(&[0x66, 0x0f, 0x78, 0xc3, 0x00, 0x00], &mut c), Some(6));
        assert_eq!(xmm(&mut c)[3].Low, 0xfedc_ba98_7654_3210);
        // only 6 bits of each byte count: 0xc4 is 4, 0x7c is 60
        xmm(&mut c)[3] = reg(0xa000_0000_0000_0000, 0);
        assert_eq!(run(&[0x66, 0x0f, 0x78, 0xc3, 0xc4, 0x7c], &mut c), Some(6));
        assert_eq!(xmm(&mut c)[3].Low, 0xa);
    }

    #[test]
    fn extrq_with_fields_in_a_register() {
        let mut c = context();
        xmm(&mut c)[0] = reg(0x0123_4567_89ab_cdef, 7);
        // length 16 in bits 5:0, index 32 in bits 13:8, junk elsewhere is ignored
        xmm(&mut c)[1] = reg(0xffff_0000_ffff_e0d0, 0x1234);
        assert_eq!(run(&[0x66, 0x0f, 0x79, 0xc1], &mut c), Some(4));
        assert_eq!(xmm(&mut c)[0].Low, 0x4567);
        assert_eq!(xmm(&mut c)[0].High, 7);
        assert_eq!(
            xmm(&mut c)[1].Low,
            0xffff_0000_ffff_e0d0,
            "source untouched"
        );
        // extrq xmm9, xmm12 (REX.R, REX.B)
        xmm(&mut c)[9] = reg(0xf0, 0);
        xmm(&mut c)[12] = reg(0x04_04, 0);
        assert_eq!(run(&[0x66, 0x45, 0x0f, 0x79, 0xcc], &mut c), Some(5));
        assert_eq!(xmm(&mut c)[9].Low, 0xf);
    }

    #[test]
    fn insertq_with_immediates() {
        let mut c = context();
        xmm(&mut c)[0] = reg(0x1111_2222_3333_4444, 0x9999);
        xmm(&mut c)[1] = reg(0xffff_ffff_ffff_abcd, 0x8888);
        // insertq xmm0, xmm1, length 16, index 32
        assert_eq!(run(&[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x20], &mut c), Some(6));
        assert_eq!(xmm(&mut c)[0].Low, 0x1111_abcd_3333_4444);
        assert_eq!(xmm(&mut c)[0].High, 0x9999);
        assert_eq!(xmm(&mut c)[1].Low, 0xffff_ffff_ffff_abcd);
        // length 0 means 64, index 0: a full copy of the low quadword
        assert_eq!(run(&[0xf2, 0x0f, 0x78, 0xc1, 0x00, 0x00], &mut c), Some(6));
        assert_eq!(xmm(&mut c)[0].Low, 0xffff_ffff_ffff_abcd);
        // insertq xmm15, xmm8, length 1, index 63 (REX.R and REX.B)
        xmm(&mut c)[15] = reg(0, 0);
        xmm(&mut c)[8] = reg(1, 0);
        assert_eq!(
            run(&[0xf2, 0x45, 0x0f, 0x78, 0xf8, 0x01, 0x3f], &mut c),
            Some(7)
        );
        assert_eq!(xmm(&mut c)[15].Low, 1 << 63);
    }

    #[test]
    fn insertq_with_fields_in_a_register() {
        let mut c = context();
        xmm(&mut c)[2] = reg(0, 0x77);
        // length 8 in bits 69:64, index 4 in bits 77:72
        xmm(&mut c)[5] = reg(0x1ab, 0x04_08);
        assert_eq!(run(&[0xf2, 0x0f, 0x79, 0xd5], &mut c), Some(4));
        assert_eq!(xmm(&mut c)[2].Low, 0xab0);
        assert_eq!(xmm(&mut c)[2].High, 0x77);
    }

    #[test]
    fn undefined_overflow_reads_and_drops_past_bit_63() {
        // idx + len > 64: the manual leaves it undefined; our choice is documented on
        // `extrq` and `insertq`.
        assert_eq!(extrq(0xf000_0000_0000_0000, 8, 60), 0xf);
        assert_eq!(insertq(0, 0xff, 8, 60), 0xf000_0000_0000_0000);
        assert_eq!(insertq(0, u64::MAX, 0, 4), u64::MAX << 4);
    }

    #[test]
    fn extrq_and_insertq_match_the_manual_on_random_fields() {
        let mut rng = Rng(0x5eed);
        for _ in 0..200_000 {
            let (a, b, r) = (rng.next(), rng.next(), rng.next());
            // Any length 0..=63 (0 = 64), and an index that keeps the field in range; the
            // bytes' upper two bits are random too, as the instruction ignores them.
            let len = (r & 0xff) as u8;
            let n = if len & 63 == 0 {
                64
            } else {
                u64::from(len & 63)
            };
            let idx_low = ((r >> 8) % (65 - n)) as u8;
            let idx = idx_low | ((r >> 16) as u8 & 0xc0);
            assert_eq!(
                extrq(a, len, idx),
                ref_extrq(a, len, idx),
                "{a:#x} {len} {idx}"
            );
            assert_eq!(
                insertq(a, b, len, idx),
                ref_insertq(a, b, len, idx),
                "{a:#x} {b:#x} {len} {idx}"
            );
        }
    }

    #[test]
    fn whole_path_matches_the_manual_on_random_encodings() {
        let mut rng = Rng(0xc0de);
        for _ in 0..20_000 {
            let mut c = context();
            let regs: Vec<(u64, u64)> = (0..16).map(|_| (rng.next(), rng.next())).collect();
            for (i, &(lo, hi)) in regs.iter().enumerate() {
                xmm(&mut c)[i] = reg(lo, hi);
            }
            let r = rng.next();
            let (reg_f, rm) = ((r & 15) as u8, ((r >> 4) & 15) as u8);
            let insert = r >> 8 & 1 == 1;
            let immediate = r >> 9 & 1 == 1;
            let len = (r >> 16) as u8;
            let n = if len & 63 == 0 {
                64
            } else {
                u64::from(len & 63)
            };
            let idx = ((r >> 24) % (65 - n)) as u8;
            let mut code = vec![if insert { 0xf2 } else { 0x66 }];
            // extrq imm takes its one operand in rm; ModRM.reg is 0 there.
            let reg_f = if !insert && immediate { 0 } else { reg_f };
            let rex = 0x40 | (reg_f >> 3) << 2 | rm >> 3;
            if rex != 0x40 || r >> 10 & 1 == 1 {
                code.push(rex);
            }
            code.extend([0x0f, if immediate { 0x78 } else { 0x79 }]);
            code.push(0xc0 | (reg_f & 7) << 3 | rm & 7);
            let (len, idx) = if immediate {
                code.extend([len, idx]);
                (len, idx)
            } else {
                // Put the fields where the register form reads them, in the source.
                let src = usize::from(rm);
                if insert {
                    xmm(&mut c)[src].High = (u64::from(idx) << 8 | u64::from(len)) as i64;
                } else {
                    xmm(&mut c)[src].Low = u64::from(idx) << 8 | u64::from(len);
                }
                (len, idx)
            };
            let before: Vec<M128A> = xmm(&mut c).to_vec();
            assert_eq!(run(&code, &mut c), Some(code.len() as u64), "{code:02x?}");
            let (dst, expected) = if insert {
                let d = usize::from(reg_f);
                (
                    d,
                    ref_insertq(before[d].Low, before[usize::from(rm)].Low, len, idx),
                )
            } else {
                let d = usize::from(if immediate { rm } else { reg_f });
                (d, ref_extrq(before[d].Low, len, idx))
            };
            for (i, after) in xmm(&mut c).iter().enumerate() {
                if i == dst {
                    assert_eq!(after.Low, expected, "{code:02x?}");
                } else {
                    assert_eq!(after.Low, before[i].Low, "{code:02x?} xmm{i}");
                }
                assert_eq!(after.High, before[i].High, "{code:02x?} xmm{i} high");
            }
        }
    }

    /// On an AMD host with SSE4a, the real instructions (register forms) agree with ours.
    #[test]
    fn matches_the_host_when_it_has_sse4a() {
        if !std::arch::is_x86_feature_detected!("sse4a") {
            return;
        }
        #[target_feature(enable = "sse4a")]
        fn native(a: u64, b: u64, fields: u64) -> (u64, u64) {
            use std::arch::x86_64::{
                _mm_cvtsi128_si64, _mm_extract_si64, _mm_insert_si64, _mm_set_epi64x,
            };
            let x = _mm_set_epi64x(0, a as i64);
            let e = _mm_extract_si64(x, _mm_set_epi64x(0, fields as i64));
            let i = _mm_insert_si64(x, _mm_set_epi64x(fields as i64, b as i64));
            (_mm_cvtsi128_si64(e) as u64, _mm_cvtsi128_si64(i) as u64)
        }
        let mut rng = Rng(0xa3d);
        for _ in 0..100_000 {
            let (a, b, r) = (rng.next(), rng.next(), rng.next());
            let len = (r & 63) as u8;
            let n = if len == 0 { 64 } else { u64::from(len) };
            let idx = ((r >> 8) % (65 - n)) as u8;
            let fields = u64::from(idx) << 8 | u64::from(len);
            // SAFETY: SSE4a is present (checked above).
            let (e, i) = unsafe { native(a, b, fields) };
            assert_eq!((e, i), (extrq(a, len, idx), insertq(a, b, len, idx)));
        }
    }

    #[test]
    fn monitorx_and_mwaitx_are_stepped_over() {
        let mut c = context();
        c.Rax = 0x1234;
        c.Rcx = 2;
        c.Rbx = 1000;
        c.EFlags = 0x246;
        xmm(&mut c)[0] = reg(1, 2);
        assert_eq!(run(&[0x0f, 0x01, 0xfa], &mut c), Some(3));
        assert_eq!(run(&[0x0f, 0x01, 0xfb], &mut c), Some(3));
        assert_eq!((c.Rax, c.Rcx, c.Rbx, c.EFlags), (0x1234, 2, 1000, 0x246));
        assert_eq!((xmm(&mut c)[0].Low, xmm(&mut c)[0].High), (1, 2));
    }

    #[test]
    fn mwaitx_after_monitorx_waits_for_its_timer() {
        let mem = Pages::new(1);
        let mut c = context();
        c.Rax = mem.addr(200);
        assert_eq!(run(&[0x0f, 0x01, 0xfa], &mut c), Some(3));
        // Timer on, 30 million counts (several milliseconds on any host's counter).
        c.Rcx = 2;
        c.Rbx = 30_000_000;
        // SAFETY: RDTSC has no side effects.
        let t = unsafe { std::arch::x86_64::_rdtsc() };
        assert_eq!(run(&[0x0f, 0x01, 0xfb], &mut c), Some(3));
        // SAFETY: as above.
        let took = unsafe { std::arch::x86_64::_rdtsc() } - t;
        // Ended by the timer or by the cap (2 ms), whichever first: it waited.
        assert!(took > 1_000_000, "{took}");
    }

    #[repr(align(64))]
    struct Lines([u8; 192]);

    #[test]
    fn clzero_zeroes_the_aligned_line_only() {
        for offset in [64, 64 + 1, 64 + 37, 64 + 63] {
            let mut mem = Lines([0xff; 192]);
            let mut c = context();
            c.Rax = mem.0.as_mut_ptr() as u64 + offset;
            assert_eq!(run(&[0x0f, 0x01, 0xfc], &mut c), Some(3));
            assert!(mem.0[..64].iter().all(|&b| b == 0xff));
            assert!(mem.0[64..128].iter().all(|&b| b == 0));
            assert!(mem.0[128..].iter().all(|&b| b == 0xff));
            assert_eq!(c.Rax, mem.0.as_ptr() as u64 + offset, "rAX unchanged");
        }
    }

    #[test]
    fn clzero_declines_a_line_it_may_not_write() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, VirtualAlloc, VirtualFree,
        };
        let mut c = context();
        // Unmapped: address 64 is never mapped in a Windows process.
        c.Rax = 64;
        assert_eq!(run(&[0x0f, 0x01, 0xfc], &mut c), None);
        // Read-only.
        // SAFETY: a fresh page of ours, freed below.
        unsafe {
            let p = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READONLY,
            );
            assert!(!p.is_null());
            c.Rax = p as u64 + 128;
            assert_eq!(run(&[0x0f, 0x01, 0xfc], &mut c), None);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn clzero_with_address_size_prefix_uses_eax() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree,
        };
        // A page below 4 GiB, so EAX can address it; skipped if the place is taken.
        let mut low = std::ptr::null_mut();
        for want in (0x1000_0000u64..0x8000_0000).step_by(0x1000_0000) {
            // SAFETY: asks for a fresh page at a hint; fails harmlessly if taken.
            low = unsafe {
                VirtualAlloc(
                    want as *const _,
                    4096,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if !low.is_null() {
                break;
            }
        }
        if low.is_null() {
            return;
        }
        let line = low as *mut u8;
        // SAFETY: our committed page.
        unsafe { line.write_bytes(0xff, 4096) };
        let mut c = context();
        // RAX's upper half is junk (non-canonical): only EAX names our page.
        c.Rax = (low as u64 + 64 + 9) | 0xdead_0000_0000_0000;
        assert_eq!(
            run(&[0x0f, 0x01, 0xfc], &mut c),
            None,
            "without 67, RAX is unmapped"
        );
        assert_eq!(run(&[0x67, 0x0f, 0x01, 0xfc], &mut c), Some(4));
        // SAFETY: our committed page.
        let page = unsafe { std::slice::from_raw_parts(line, 4096) };
        assert!(page[..64].iter().all(|&b| b == 0xff));
        assert!(page[64..128].iter().all(|&b| b == 0));
        assert!(page[128..].iter().all(|&b| b == 0xff));
        // SAFETY: our page, no longer used.
        assert_eq!(unsafe { VirtualFree(low, 0, MEM_RELEASE) }, 1);
    }

    /// Fresh read-write pages of ours, filled with 0xff, freed on drop.
    struct Pages {
        at: *mut u8,
        len: usize,
    }
    impl Pages {
        fn new(pages: usize) -> Self {
            use windows_sys::Win32::System::Memory::{MEM_RESERVE, VirtualAlloc};
            let len = pages * 4096;
            // SAFETY: a fresh allocation of ours.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            } as *mut u8;
            assert!(!at.is_null());
            // SAFETY: our committed pages.
            unsafe { at.write_bytes(0xff, len) };
            Pages { at, len }
        }
        fn addr(&self, offset: usize) -> u64 {
            self.at as u64 + offset as u64
        }
        fn protect(&self, page: usize, protect: u32) {
            use windows_sys::Win32::System::Memory::VirtualProtect;
            let mut old = 0;
            // SAFETY: a page of ours.
            let ok =
                unsafe { VirtualProtect(self.at.add(page * 4096).cast(), 4096, protect, &mut old) };
            assert_eq!(ok, 1);
        }
        fn bytes(&self) -> &[u8] {
            // SAFETY: our committed pages (read only while readable in the tests).
            unsafe { std::slice::from_raw_parts(self.at, self.len) }
        }
    }
    impl Drop for Pages {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
        }
    }

    /// `clzero; add rax, 0x40; cmp rax, r11; jb top` (cmp r/m64, r64 with REX.R).
    const LOOP_R11: [u8; 12] = [
        0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd8, 0x72, 0xf4,
    ];

    /// Runs `code` (followed by INT3s) through [`emulate`] from its first byte; returns the
    /// handler's answer and how far `Rip` moved.
    fn emulate_code(code: &[u8], context: &mut CONTEXT) -> (i32, u64) {
        let mut bytes = [0xcc_u8; 64];
        bytes[..code.len()].copy_from_slice(code);
        let start = bytes.as_ptr() as u64;
        context.Rip = start;
        let r = emulate(context);
        (r, context.Rip - start)
    }

    #[test]
    fn decodes_clzero_loops() {
        let l = |c: &[u8]| {
            let d = decode_bytes(c)?;
            clzero_loop(|i| c.get(i).copied(), d.len)
        };
        assert_eq!(
            l(&LOOP_R11),
            Some(ClzeroLoop {
                step: 0x40,
                limit: 11,
                len: 12
            })
        );
        // cmp rax, rdx as 3B /r (cmp r64, r/m64), and a REX byte on clzero (rel8 -13).
        assert_eq!(
            l(&[
                0x48, 0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x20, 0x48, 0x3b, 0xc2, 0x72, 0xf3
            ]),
            Some(ClzeroLoop {
                step: 0x20,
                limit: 2,
                len: 13
            })
        );
        // cmp rax, r9 as 3B /r with REX.B.
        assert_eq!(
            l(&[
                0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x49, 0x3b, 0xc1, 0x72, 0xf4
            ])
            .map(|p| p.limit),
            Some(9)
        );
        let not = |c: &[u8]| assert_eq!(l(c), None, "{c:02x?}");
        // jb to elsewhere, jae, jbe; add of 0, of a negative step, without REX.W, to rcx.
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd8, 0x72, 0xf3,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd8, 0x73, 0xf4,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd8, 0x76, 0xf4,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x00, 0x4c, 0x39, 0xd8, 0x72, 0xf4,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0xc0, 0x4c, 0x39, 0xd8, 0x72, 0xf4,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x40, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd8, 0x72, 0xf4,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc1, 0x40, 0x4c, 0x39, 0xd8, 0x72, 0xf4,
        ]);
        // cmp r11, rax (the other way round), cmp rax, rax, a 32-bit cmp, a memory cmp.
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x49, 0x39, 0xc3, 0x72, 0xf4,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc0, 0x72, 0xf4,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x44, 0x39, 0xd8, 0x72, 0xf4,
        ]);
        not(&[
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0x10, 0x72, 0xf4,
        ]);
        // Cut short.
        not(&LOOP_R11[..11]);
    }

    /// The loop one pass at a time, as the CPU runs it: the reference for the batched run.
    fn reference_loop(
        mem: &mut [u8],
        base: u64,
        mut rax: u64,
        limit: u64,
        step: u64,
    ) -> (u64, u32) {
        loop {
            let line = (rax & !63) - base;
            mem[line as usize..line as usize + 64].fill(0);
            rax = rax.wrapping_add(step);
            let flags = cmp_flags(rax, limit);
            if flags & 1 == 0 {
                return (rax, flags);
            }
        }
    }

    #[test]
    fn a_clzero_loop_is_done_in_one_exception_as_the_cpu_would() {
        let mut rng = Rng(0x10c);
        for round in 0..200 {
            let mem = Pages::new(5);
            let start = rng.next() % 4096;
            let lines = 1 + rng.next() % 100;
            let step = [0x40, 0x40, 0x20, 0x7f][round % 4];
            let mut c = context();
            c.Rax = mem.addr(start as usize);
            c.R11 = c.Rax + lines * step - rng.next() % step;
            c.EFlags = 0x202 | 0x8d5; // all status flags set before
            let limit = c.R11;
            let mut expected = vec![0xff_u8; mem.len];
            let (rax, flags) = reference_loop(&mut expected, mem.addr(0), c.Rax, limit, step);
            let mut code = LOOP_R11;
            code[6] = step as u8;
            assert_eq!(emulate_code(&code, &mut c), (EMULATED, 12), "round {round}");
            assert_eq!(c.Rax, rax);
            assert_eq!(c.R11, limit, "limit untouched");
            assert_eq!(c.EFlags, 0x202 | flags);
            assert!(mem.bytes() == expected.as_slice(), "round {round}");
        }
    }

    #[test]
    fn a_clzero_loop_stops_where_a_page_cannot_be_written() {
        let mem = Pages::new(3);
        mem.protect(1, windows_sys::Win32::System::Memory::PAGE_READONLY);
        let mut c = context();
        c.Rax = mem.addr(4096 - 128 + 3);
        c.R11 = mem.addr(4096 + 512);
        c.EFlags = 0x202;
        // Two lines done, then the thread is back at clzero for the line on page 1.
        assert_eq!(emulate_code(&LOOP_R11, &mut c), (EMULATED, 0));
        assert_eq!(c.Rax, mem.addr(4096 + 3));
        assert_eq!(c.EFlags, 0x202 | cmp_flags(c.Rax, c.R11));
        assert_eq!(
            c.EFlags & 1,
            1,
            "CF: rAX below the limit, as after the last cmp"
        );
        let bytes = mem.bytes();
        assert!(bytes[..4096 - 128].iter().all(|&b| b == 0xff));
        assert!(bytes[4096 - 128..4096].iter().all(|&b| b == 0));
        assert!(bytes[4096..].iter().all(|&b| b == 0xff));
        // That line, faulting again: declined, nothing moved.
        assert_eq!(emulate_code(&LOOP_R11, &mut c), (NOT_EMULATED, 0));
        assert_eq!(c.Rax, mem.addr(4096 + 3));
        // Made writable again: the loop goes on to its end.
        mem.protect(1, PAGE_READWRITE);
        assert_eq!(emulate_code(&LOOP_R11, &mut c), (EMULATED, 12));
        assert_eq!(c.Rax, mem.addr(4096 + 512 + 3));
        assert!(mem.bytes()[4096..4096 + 512].iter().all(|&b| b == 0));
        assert!(mem.bytes()[4096 + 512..].iter().all(|&b| b == 0xff));
    }

    #[test]
    fn a_clzero_loop_is_not_batched_when_single_stepped_or_over_its_code() {
        let mem = Pages::new(1);
        let mut c = context();
        c.Rax = mem.addr(256);
        c.R11 = mem.addr(1024);
        c.EFlags = 0x202 | TRAP_FLAG;
        assert_eq!(
            emulate_code(&LOOP_R11, &mut c),
            (EMULATED, 3),
            "one clzero only"
        );
        assert_eq!(c.Rax, mem.addr(256));
        assert!(mem.bytes()[256..320].iter().all(|&b| b == 0));
        assert!(mem.bytes()[320..].iter().all(|&b| b == 0xff));
        // The loop's own code inside the range it clears: stops before that line.
        let code_at = 640 + 10;
        // SAFETY: our page.
        unsafe {
            mem.at
                .add(code_at)
                .copy_from_nonoverlapping(LOOP_R11.as_ptr(), 12)
        };
        c.EFlags = 0x202;
        c.Rip = mem.addr(code_at);
        assert_eq!(emulate(&mut c), EMULATED);
        assert_eq!((c.Rip, c.Rax), (mem.addr(code_at), mem.addr(640)));
        assert_eq!(emulate(&mut c), EMULATED, "the line alone, as one clzero");
        assert_eq!(c.Rip, mem.addr(code_at + 3));
    }

    #[test]
    fn a_long_clzero_loop_takes_several_exceptions() {
        let lines = LOOP_LINES_MAX + 10;
        let mem = Pages::new((lines * 64 / 4096 + 1) as usize);
        let mut c = context();
        c.Rax = mem.addr(0);
        c.R11 = mem.addr((lines * 64) as usize);
        assert_eq!(emulate_code(&LOOP_R11, &mut c), (EMULATED, 0));
        assert_eq!(c.Rax, mem.addr((LOOP_LINES_MAX * 64) as usize));
        assert_eq!(emulate_code(&LOOP_R11, &mut c), (EMULATED, 12));
        assert_eq!(c.Rax, c.R11);
        assert!(mem.bytes()[..(lines * 64) as usize].iter().all(|&b| b == 0));
    }

    /// The answer about a page is asked again each time: a protection changed between two
    /// `CLZERO`s is seen, whether the page is resident (the cheap query) or not (the slow
    /// one), and a guard page is declined.
    #[test]
    fn clzero_sees_protection_changes() {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_READONLY};
        let mem = Pages::new(2);
        let one = [0x0f, 0x01, 0xfc];
        let mut c = context();
        c.Rax = mem.addr(64);
        assert_eq!(emulate_code(&one, &mut c), (EMULATED, 3));
        for (protect, writes) in [
            (PAGE_READONLY, false),
            (PAGE_READWRITE, true),
            (PAGE_EXECUTE_READ, false),
            (PAGE_EXECUTE_READWRITE, true),
            (PAGE_READWRITE | PAGE_GUARD, false),
            (PAGE_NOACCESS, false),
            (PAGE_READWRITE, true),
        ] {
            mem.protect(0, protect);
            let state = page_protection(mem.addr(64));
            assert_eq!(
                state.protect.map(allows_write),
                Some(writes),
                "{protect:#x}"
            );
            let r = emulate_code(&one, &mut c);
            assert_eq!(
                r,
                if writes {
                    (EMULATED, 3)
                } else {
                    (NOT_EMULATED, 0)
                },
                "{protect:#x}"
            );
        }
        // A committed page never touched (not resident): asked the slow way, still writable.
        let fresh = {
            use windows_sys::Win32::System::Memory::{MEM_RESERVE, VirtualAlloc};
            // SAFETY: a fresh allocation, freed below.
            unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    4096,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
        };
        assert!(!fresh.is_null());
        c.Rax = fresh as u64 + 128;
        assert_eq!(emulate_code(&one, &mut c), (EMULATED, 3));
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: ours.
        assert_eq!(unsafe { VirtualFree(fresh, 0, MEM_RELEASE) }, 1);
        // Freed: declined.
        assert_eq!(emulate_code(&one, &mut c), (NOT_EMULATED, 0));
    }

    /// `cmp_flags` against the host's own `cmp`.
    #[test]
    fn cmp_flags_match_the_host() {
        fn host(a: u64, b: u64) -> u32 {
            let flags: u64;
            // SAFETY: a compare and a read of the flags through the stack.
            unsafe {
                std::arch::asm!(
                    "cmp {a}, {b}",
                    "pushfq",
                    "pop {f}",
                    a = in(reg) a,
                    b = in(reg) b,
                    f = out(reg) flags,
                );
            }
            flags as u32 & CMP_FLAGS
        }
        let mut rng = Rng(0xf1a6);
        let edges = [
            0,
            1,
            0x7f,
            0x80,
            0xf,
            0x10,
            i64::MAX as u64,
            1 << 63,
            u64::MAX,
            u64::MAX - 1,
        ];
        for &a in &edges {
            for &b in &edges {
                assert_eq!(cmp_flags(a, b), host(a, b), "{a:#x} {b:#x}");
            }
        }
        for _ in 0..100_000 {
            let (a, b) = (rng.next(), rng.next());
            let b = if a & 1 == 0 {
                b
            } else {
                a.wrapping_add(b & 0xff)
            };
            assert_eq!(cmp_flags(a, b), host(a, b), "{a:#x} {b:#x}");
        }
    }

    /// Cost of an emulated `CLZERO` in a process with a large reservation, the shape the
    /// title's process has: 32 GiB reserved, 1 GiB of it committed in one piece (the lines
    /// cleared lie at its start, the code at the start of a second committed piece), and
    /// 4096 scattered single pages committed in the rest. Prints µs per line for the lone
    /// instruction and for the `clzero; add rax, 0x40; cmp rax, r11; jb` loop.
    ///
    /// `cargo test -p vcs-loader --release -- --ignored --nocapture clzero_cost`
    #[test]
    #[ignore = "a measurement; run by hand"]
    fn clzero_cost_with_a_large_reservation() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree,
        };
        const GIB: usize = 1 << 30;
        const LINES: u64 = 10_000;
        // SAFETY: a fresh reservation of ours, committed in parts and freed below.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 32 * GIB, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null());
            let b = base as usize;
            let mut rng = Rng(0xb16);
            for _ in 0..4096 {
                let page = (rng.next() as usize % (32 * GIB)) & !0xfff;
                if (8 * GIB..11 * GIB).contains(&page) {
                    continue;
                }
                let p = VirtualAlloc((b + page) as *const _, 4096, MEM_COMMIT, PAGE_READWRITE);
                assert!(!p.is_null());
                (p as *mut u8).write(1);
            }
            let data = VirtualAlloc((b + 8 * GIB) as *const _, GIB, MEM_COMMIT, PAGE_READWRITE);
            let code = VirtualAlloc(
                (b + 9 * GIB) as *const _,
                GIB / 4,
                MEM_COMMIT,
                PAGE_READWRITE,
            );
            assert!(!data.is_null() && !code.is_null());
            // Touch the whole first piece, so its pages are resident as a title's would be.
            for at in (0..GIB).step_by(4096) {
                (data as *mut u8).add(at).write(0xff);
            }
            let code = code as *mut u8;
            let clzero_loop = [
                0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd8, 0x72, 0xf4,
            ];
            code.copy_from_nonoverlapping(clzero_loop.as_ptr(), clzero_loop.len());
            code.add(clzero_loop.len()).write_bytes(0xcc, 16);

            let mut c = context();
            // The lone instruction: the next bytes are not a loop (INT3s after CLZERO).
            let lone = code.add(64);
            lone.copy_from_nonoverlapping([0x0f, 0x01, 0xfc, 0xcc].as_ptr(), 4);
            let t = std::time::Instant::now();
            for i in 0..LINES {
                c.Rip = lone as u64;
                c.Rax = data as u64 + i * 64;
                assert_eq!(emulate(&mut c), EMULATED);
            }
            let lone_us = t.elapsed().as_secs_f64() * 1e6 / LINES as f64;
            // The loop, as many times as one exception takes it.
            (data as *mut u8).write_bytes(0xff, (LINES * 64) as usize);
            let t = std::time::Instant::now();
            let mut exceptions = 0u64;
            c.Rip = code as u64;
            c.Rax = data as u64;
            c.R11 = data as u64 + LINES * 64;
            while c.Rip == code as u64 {
                assert_eq!(emulate(&mut c), EMULATED);
                exceptions += 1;
                // Not batched: the thread would run add/cmp/jb itself and fault again.
                if c.Rip == code as u64 + 3 {
                    c.Rax += 64;
                    c.Rip = if c.Rax < c.R11 {
                        code as u64
                    } else {
                        code as u64 + 12
                    };
                }
            }
            let loop_us = t.elapsed().as_secs_f64() * 1e6 / LINES as f64;
            let cleared = std::slice::from_raw_parts(data as *const u8, (LINES * 64) as usize);
            assert!(cleared.iter().all(|&x| x == 0));
            // Lines on committed pages never touched (not resident): the slow query, once a
            // page for the lone instruction, once for the loop.
            let fresh = VirtualAlloc(
                (b + 10 * GIB) as *const _,
                GIB / 2,
                MEM_COMMIT,
                PAGE_READWRITE,
            );
            assert!(!fresh.is_null());
            let t = std::time::Instant::now();
            for i in 0..LINES {
                c.Rip = lone as u64;
                c.Rax = fresh as u64 + i * 64;
                assert_eq!(emulate(&mut c), EMULATED);
            }
            let fresh_lone_us = t.elapsed().as_secs_f64() * 1e6 / LINES as f64;
            let t = std::time::Instant::now();
            c.Rip = code as u64;
            c.Rax = fresh as u64 + LINES * 64;
            c.R11 = c.Rax + LINES * 64;
            assert_eq!(emulate(&mut c), EMULATED);
            assert_eq!(c.Rip, code as u64 + 12);
            let fresh_loop_us = t.elapsed().as_secs_f64() * 1e6 / LINES as f64;
            println!(
                "clzero cost, 32 GiB reserved: lone {lone_us:.3} us/line; \
                 loop {loop_us:.3} us/line in {exceptions} exception(s); \
                 pages never touched: lone {fresh_lone_us:.3} us/line, \
                 loop {fresh_loop_us:.3} us/line"
            );
            assert_eq!(VirtualFree(base, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn instruction_bytes_stop_at_an_unreadable_page() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree, VirtualProtect,
        };
        // SAFETY: two fresh pages of ours, the second made unreadable, freed below.
        unsafe {
            let p = VirtualAlloc(
                std::ptr::null(),
                8192,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            ) as *mut u8;
            assert!(!p.is_null());
            let mut old = 0;
            assert_eq!(
                VirtualProtect(p.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old),
                1
            );
            let mut c = context();
            // A whole extrq ending at the page's last byte: emulated.
            let code = [0x66, 0x0f, 0x79, 0xc1];
            let at = p.add(4096 - code.len());
            at.copy_from_nonoverlapping(code.as_ptr(), code.len());
            c.Rip = at as u64;
            xmm(&mut c)[1] = reg(0x08, 0);
            xmm(&mut c)[0] = reg(0x1ff, 0);
            assert_eq!(emulate(&mut c), EMULATED);
            assert_eq!(c.Rip, p as u64 + 4096);
            assert_eq!(xmm(&mut c)[0].Low, 0xff);
            // An extrq whose immediates would lie on the next page: declined, no fault.
            let code = [0x66, 0x0f, 0x78, 0xc0];
            let at = p.add(4096 - code.len());
            at.copy_from_nonoverlapping(code.as_ptr(), code.len());
            c.Rip = at as u64;
            assert_eq!(emulate(&mut c), NOT_EMULATED);
            assert_eq!(c.Rip, at as u64);
            assert_eq!(VirtualFree(p.cast(), 0, MEM_RELEASE), 1);
        }
    }

    /// Code of a test's on a fresh execute-read page, never freed: the places it holds stay
    /// known to `site_patch`, so the address is never handed out again in this process.
    fn code_page(code: &[(usize, &[u8])]) -> u64 {
        use windows_sys::Win32::System::Memory::{
            MEM_RESERVE, PAGE_EXECUTE_READ, VirtualAlloc, VirtualProtect,
        };
        // SAFETY: a fresh page of ours, filled, then made execute-read like a title's code.
        unsafe {
            let p = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            ) as *mut u8;
            assert!(!p.is_null());
            p.write_bytes(0xcc, 4096);
            for (at, bytes) in code {
                p.add(*at).copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
            }
            let mut old = 0;
            assert_eq!(VirtualProtect(p.cast(), 4096, PAGE_EXECUTE_READ, &mut old), 1);
            p as u64
        }
    }

    /// Whether this CPU has `CLZERO` (APM vol. 3, CPUID `Fn8000_0008_EBX[0]`).
    fn host_has_clzero() -> bool {
        use std::arch::x86_64::__cpuid;
        // The leaf is asked about first.
        __cpuid(0x8000_0000).eax >= 0x8000_0008 && __cpuid(0x8000_0008).ebx & 1 != 0
    }

    /// Illegal instructions raised in the code page under test, and that page.
    static TRAPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static TRAP_PAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    unsafe extern "system" fn count_and_emulate(
        info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
    ) -> i32 {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::Foundation::EXCEPTION_ILLEGAL_INSTRUCTION;
        // SAFETY: the system passes valid exception pointers.
        unsafe {
            let context = &mut *(*info).ContextRecord;
            if (*(*info).ExceptionRecord).ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION
                || context.Rip & !(PAGE - 1) != TRAP_PAGE.load(Ordering::Relaxed)
            {
                return NOT_EMULATED;
            }
            TRAPS.fetch_add(1, Ordering::Relaxed);
            emulate(context)
        }
    }

    /// Unrolled clearing loops of the kind compilers make: five loops 0x20 bytes apart, each
    /// clearing four lines of a region and leaving the region's first line, from a start inside
    /// a line. `extern "C" fn(buffer) -> rax`.
    ///
    /// ```text
    ///      mov r11, rcx
    /// k:   lea rax, [r11+0x48] ; add r11, 0x140 ; nops to 0x20(k+1)
    ///      clzero ; add rax, 0x40 ; cmp rax, r11 ; jb (k) ; ...
    ///      ret
    /// ```
    fn unrolled() -> (Vec<u8>, Vec<usize>) {
        let mut code = vec![0x49, 0x89, 0xcb];
        let mut sites = Vec::new();
        for k in 0..5 {
            code.extend([0x49, 0x8d, 0x43, 0x48]);
            code.extend([0x49, 0x81, 0xc3, 0x40, 0x01, 0, 0]);
            code.resize(0x20 * (k + 1), 0x90);
            sites.push(code.len());
            code.extend(LOOP_R11);
        }
        code.push(0xc3);
        (code, sites)
    }

    /// What [`unrolled`] leaves in a buffer of 0xaa bytes, and its rax.
    fn unrolled_expected(base: u64, len: usize) -> (Vec<u8>, u64) {
        let mut mem = vec![0xaa_u8; len];
        let mut r11 = base;
        let mut rax = 0;
        for _ in 0..5 {
            let start = r11 + 0x48;
            r11 += 0x140;
            rax = reference_loop(&mut mem, base, start, r11, 0x40).0;
        }
        (mem, rax)
    }

    /// Issue #116: five clearing loops 0x20 apart trapped on every call on a host without
    /// `CLZERO`. Each is rewritten at its first trap; then the code runs without one, and
    /// clears exactly what the CPU's own loops clear.
    #[test]
    fn unrolled_clearing_loops_stop_trapping_after_their_first_hits() {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, RemoveVectoredExceptionHandler,
        };
        let (code, sites) = unrolled();
        let page = code_page(&[(0, &code)]);
        let mem = Pages::new(1);
        let base = mem.addr(0);
        let (expected, rax_end) = unrolled_expected(base, 0x700);
        // SAFETY: the code above, a function of the C calling convention on our page.
        let f: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(page as *const ()) };
        let fill = || {
            // SAFETY: our pages.
            unsafe { (base as *mut u8).write_bytes(0xaa, 0x700) };
        };
        let check = |what: &str| assert!(mem.bytes()[..0x700] == expected[..], "{what}");
        TRAP_PAGE.store(page, Ordering::Relaxed);
        // SAFETY: our handler, removed below.
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(count_and_emulate)) };
        assert!(!handler.is_null());
        if host_has_clzero() {
            // This CPU never traps: each loop's first hit, as the handler gets it elsewhere.
            for (k, &site) in sites.iter().enumerate() {
                let mut c = context();
                c.Rip = page + site as u64;
                c.R11 = base + 0x140 * (k as u64 + 1);
                c.Rax = c.R11 - 0x140 + 0x48;
                fill();
                assert_eq!(emulate(&mut c), EMULATED);
                assert_eq!(c.Rip, page + site as u64, "runs the place again, as the patch");
                assert!(mem.bytes()[..0x700].iter().all(|&b| b == 0xaa), "nothing done here");
            }
        } else {
            fill();
            TRAPS.store(0, Ordering::Relaxed);
            assert_eq!(f(base), rax_end);
            assert_eq!(TRAPS.load(Ordering::Relaxed), 5, "one first hit per loop");
            check("first call");
        }
        for &site in &sites {
            let at = page + site as u64;
            assert_eq!(
                site_patch::outcome(at),
                Some(site_patch::Outcome::ClzeroLoop)
            );
            // SAFETY: our page.
            assert_eq!(unsafe { *(at as *const u8) }, 0xe9, "a jump at {site:#x}");
        }
        for call in 0..3 {
            fill();
            TRAPS.store(0, Ordering::Relaxed);
            assert_eq!(f(base), rax_end);
            assert_eq!(TRAPS.load(Ordering::Relaxed), 0, "call {call}: no trap");
            check("patched");
        }
        // SAFETY: ours, added above.
        unsafe { RemoveVectoredExceptionHandler(handler) };
        assert!(site_patch::summary().contains("clzero_loop"));
    }

    /// The rewritten loop against the CPU's, pass by pass: rax, the limit, the flags and the
    /// memory, for random starts, lengths and steps.
    #[test]
    fn a_rewritten_clearing_loop_does_what_the_loop_did() {
        let mut rng = Rng(0x116);
        for round in 0..64 {
            let step = [0x40, 0x40, 0x20, 0x7f][round % 4];
            let mut lp = LOOP_R11;
            lp[6] = step as u8;
            // mov rax, rcx ; mov r11, rdx ; (loop at 8) ; pushfq ; pop rcx ; mov [r8], rcx ; ret
            let head = [0x48, 0x89, 0xc8, 0x49, 0x89, 0xd3, 0x90, 0x90];
            let tail = [0x9c, 0x59, 0x49, 0x89, 0x08, 0xc3];
            let page = code_page(&[(0, &head), (8, &lp), (20, &tail)]);
            let mem = Pages::new(5);
            let start = mem.addr((rng.next() % 4096) as usize);
            let lines = 1 + rng.next() % 100;
            let limit = start + lines * step - rng.next() % step;
            // The first hit: rewritten, nothing done.
            let mut c = context();
            c.Rip = page + 8;
            c.Rax = start;
            c.R11 = limit;
            assert_eq!(emulate(&mut c), EMULATED);
            assert_eq!(c.Rip, page + 8);
            let mut expected = vec![0xff_u8; mem.len];
            let (rax, flags) = reference_loop(&mut expected, mem.addr(0), start, limit, step);
            // SAFETY: the code above, of the C calling convention.
            let f: extern "C" fn(u64, u64, *mut u64) -> u64 =
                unsafe { std::mem::transmute(page as *const ()) };
            let mut got_flags = 0u64;
            assert_eq!(f(start, limit, &mut got_flags), rax, "round {round}");
            assert_eq!(got_flags as u32 & CMP_FLAGS, flags, "round {round}");
            assert!(mem.bytes() == expected.as_slice(), "round {round}");
        }
    }

    /// Where the jump cannot be written in one store, or the instruction has no loop around
    /// it, the place stays emulated, and the reason is counted.
    #[test]
    fn what_cannot_be_rewritten_stays_emulated() {
        // The loop at an offset whose five bytes cross a quadword.
        let page = code_page(&[(0x45, &LOOP_R11)]);
        let mem = Pages::new(1);
        let mut c = context();
        c.Rip = page + 0x45;
        c.Rax = mem.addr(0);
        c.R11 = mem.addr(0x100);
        assert_eq!(emulate(&mut c), EMULATED);
        assert_eq!(c.Rip, page + 0x45 + 12, "the whole loop emulated");
        assert!(mem.bytes()[..0x100].iter().all(|&b| b == 0));
        assert_eq!(
            site_patch::outcome(page + 0x45),
            Some(site_patch::Outcome::CrossesQuadword)
        );
        // A lone clzero.
        let page = code_page(&[(0, &[0x0f, 0x01, 0xfc, 0xc3])]);
        let mut c = context();
        c.Rip = page;
        c.Rax = mem.addr(0x200);
        assert_eq!(emulate(&mut c), EMULATED);
        assert_eq!(c.Rip, page + 3);
        assert_eq!(site_patch::outcome(page), Some(site_patch::Outcome::NoShortForm));
        // SAFETY: our page.
        assert_eq!(unsafe { *(page as *const u8) }, 0x0f, "left as it was");
        assert!(site_patch::summary().contains("crosses_quadword"));
    }

    // ---- SSE4a places (#135) ----

    /// The bytes of an SSE4a instruction: `kind` 0 `extrq imm`, 1 `extrq reg`, 2 `insertq
    /// imm`, 3 `insertq reg`, on `xmm{d}` and `xmm{s}` (`s` unused by `extrq imm`).
    fn sse4a_bytes(kind: u8, d: u8, s: u8, len: u8, idx: u8) -> Vec<u8> {
        let (reg, rm) = if kind == 0 { (0, d) } else { (d, s) };
        let mut code = vec![if kind < 2 { 0x66 } else { 0xf2 }];
        let rex = 0x40 | (reg & 8) >> 1 | (rm & 8) >> 3;
        if rex != 0x40 {
            code.push(rex);
        }
        code.extend([0x0f, if kind.is_multiple_of(2) { 0x78 } else { 0x79 }]);
        code.push(0xc0 | (reg & 7) << 3 | rm & 7);
        if kind.is_multiple_of(2) {
            code.extend([len, idx]);
        }
        code
    }

    /// Offsets in a [`Block`] the harness reads and writes.
    const X_IN: u32 = 0;
    const X_OUT: u32 = 0x100;
    const FLAGS_IN: u32 = 0x200;
    const FLAGS_OUT: u32 = 0x208;
    const RSP_IN: u32 = 0x210;
    const RSP_OUT: u32 = 0x218;
    const RAX_OUT: u32 = 0x220;
    const G_IN: u32 = 0x228;
    const G_OUT: u32 = 0x250;
    /// rdx, r8–r11: registers loaded before the place and stored after it.
    const GPRS: [u8; 5] = [2, 8, 9, 10, 11];

    #[repr(C, align(16))]
    struct Block([u64; 0x80]);

    impl Block {
        fn at(&self, off: u32) -> u64 {
            self.0[off as usize / 8]
        }
        fn set(&mut self, off: u32, v: u64) {
            self.0[off as usize / 8] = v;
        }
    }

    /// `movdqu` between `xmm{x}` and `[rcx + disp]` (or `[rsp + disp]`).
    fn movdqu(code: &mut Vec<u8>, store: bool, x: u8, rsp: bool, disp: u32) {
        code.push(0xf3);
        if x >= 8 {
            code.push(0x44);
        }
        code.extend([0x0f, if store { 0x7f } else { 0x6f }]);
        if rsp {
            code.extend([0x84 | (x & 7) << 3, 0x24]);
        } else {
            code.push(0x81 | (x & 7) << 3);
        }
        code.extend(disp.to_le_bytes());
    }

    /// `mov` between a 64-bit register and `[rcx + disp]`.
    fn mov_gpr(code: &mut Vec<u8>, store: bool, r: u8, disp: u32) {
        code.extend([
            0x48 | (r & 8) >> 1,
            if store { 0x89 } else { 0x8b },
            0x81 | (r & 7) << 3,
        ]);
        code.extend(disp.to_le_bytes());
    }

    /// `extern "C" fn(*mut Block)`: loads xmm0–15, rdx, r8–r11 and the flags from the block,
    /// runs `site` (placed at an offset `align` mod 8), and stores them back, with rsp before
    /// and after and rax. Returns the code and the site's offset.
    fn harness(site: &[u8], align: usize) -> (Vec<u8>, usize) {
        let mut c = vec![0x48, 0x81, 0xec, 0xa8, 0, 0, 0]; // sub rsp, 0xa8
        for i in 0..10u8 {
            movdqu(&mut c, true, 6 + i, true, 16 * u32::from(i));
        }
        for i in 0..16u8 {
            movdqu(&mut c, false, i, false, X_IN + 16 * u32::from(i));
        }
        for (j, &r) in GPRS.iter().enumerate() {
            mov_gpr(&mut c, false, r, G_IN + 8 * j as u32);
        }
        c.extend([0xff, 0xb1]); // push qword [rcx + FLAGS_IN] ; popfq
        c.extend(FLAGS_IN.to_le_bytes());
        c.push(0x9d);
        mov_gpr(&mut c, true, 4, RSP_IN);
        while c.len() % 8 != align {
            c.push(0x90);
        }
        let at = c.len();
        c.extend(site);
        mov_gpr(&mut c, true, 4, RSP_OUT);
        c.extend([0x9c, 0x8f, 0x81]); // pushfq ; pop qword [rcx + FLAGS_OUT]
        c.extend(FLAGS_OUT.to_le_bytes());
        mov_gpr(&mut c, true, 0, RAX_OUT);
        for (j, &r) in GPRS.iter().enumerate() {
            mov_gpr(&mut c, true, r, G_OUT + 8 * j as u32);
        }
        for i in 0..16u8 {
            movdqu(&mut c, true, i, false, X_OUT + 16 * u32::from(i));
        }
        for i in 0..10u8 {
            movdqu(&mut c, false, 6 + i, true, 16 * u32::from(i));
        }
        c.extend([0x48, 0x81, 0xc4, 0xa8, 0, 0, 0, 0xc3]); // add rsp, 0xa8 ; ret
        (c, at)
    }

    /// `lea rax, [rip + 0x1234]`, put after the SSE4a instruction: moved with it when the
    /// instruction is shorter than the jump, so its displacement must be moved right.
    const LEA_RAX: [u8; 7] = [0x48, 0x8d, 0x05, 0x34, 0x12, 0, 0];

    /// Random inputs for the harness; for the register forms, the source's fields are made
    /// valid half the time (random bits elsewhere test that only bits 5:0 and 13:8 count).
    fn random_block(rng: &mut Rng, kind: u8, s: u8) -> Block {
        let mut b = Block([0; 0x80]);
        for i in 0..32 {
            b.0[i] = rng.next();
        }
        if kind % 2 == 1 && rng.next() & 1 == 0 {
            let len = rng.next() % 64;
            let n = if len == 0 { 64 } else { len };
            let idx = rng.next() % (65 - n);
            let word = usize::from(s) * 2 + usize::from(kind == 3);
            b.0[word] = b.0[word] & !0x3f3f | idx << 8 | len;
        }
        b.set(FLAGS_IN, 0x202 | rng.next() & u64::from(CMP_FLAGS));
        for j in 0..GPRS.len() {
            b.set(G_IN + 8 * j as u32, rng.next());
        }
        b
    }

    /// What the emulation leaves in xmm0–15 for `site` from the block's inputs.
    fn emulated(site: &[u8], b: &Block) -> Vec<(u64, u64)> {
        let mut c = context();
        for i in 0..16 {
            xmm(&mut c)[i] = reg(b.0[2 * i], b.0[2 * i + 1]);
        }
        let d = decode_bytes(site).expect("an SSE4a instruction");
        assert!(execute(d.insn, &mut c));
        xmm(&mut c).iter().map(|x| (x.Low, x.High as u64)).collect()
    }

    /// Checks one run of the harness against the emulation.
    fn check_run(b: &Block, before: &Block, sse4a: &[u8], rax: u64, what: &str) {
        let want = emulated(sse4a, before);
        for (i, &(lo, hi)) in want.iter().enumerate() {
            let off = (X_OUT / 8) as usize + 2 * i;
            assert_eq!((b.0[off], b.0[off + 1]), (lo, hi), "{what}: xmm{i}");
        }
        let flags = u64::from(CMP_FLAGS) | 0x400;
        assert_eq!(
            b.at(FLAGS_OUT) & flags,
            before.at(FLAGS_IN) & flags,
            "{what}: flags"
        );
        assert_eq!(b.at(RSP_OUT), b.at(RSP_IN), "{what}: rsp");
        assert_eq!(b.at(RAX_OUT), rax, "{what}: rax");
        for j in 0..GPRS.len() as u32 {
            assert_eq!(
                b.at(G_OUT + 8 * j),
                before.at(G_IN + 8 * j),
                "{what}: gpr {j}"
            );
        }
    }

    /// Issue #135: each SSE4a place, rewritten at its first hit, then run as code: every form,
    /// random registers, fields and inputs, against the emulation (all sixteen registers, both
    /// quadwords), with the flags, rsp and other registers kept, and the `lea` moved with
    /// the short forms still reaching its target.
    #[test]
    fn sse4a_places_run_our_code_as_the_emulation_would() {
        let mut rng = Rng(0x135);
        for kind in 0..4u8 {
            for site_no in 0..24 {
                let r = rng.next();
                let (d, s) = ((r & 15) as u8, (r >> 4 & 15) as u8);
                let (len, idx) = ((r >> 8) as u8, (r >> 16) as u8);
                let insn = sse4a_bytes(kind, d, s, len, idx);
                let mut site = insn.clone();
                site.extend(LEA_RAX);
                let (code, off) = harness(&site, (r >> 24) as usize % 4);
                let page = code_page(&[(0, &code)]);
                let at = page + off as u64;
                let what = format!("{insn:02x?} at {:#x}", at & 7);
                // The first hit: rewritten, nothing done; the thread runs the place again.
                let mut c = context();
                c.Rip = at;
                xmm(&mut c)[usize::from(d)] = reg(1, 2);
                assert_eq!(emulate(&mut c), EMULATED, "{what}");
                assert_eq!(c.Rip, at, "{what}");
                assert_eq!(xmm(&mut c)[usize::from(d)].Low, 1, "{what}: nothing done");
                assert_eq!(
                    site_patch::outcome(at),
                    Some(site_patch::Outcome::Sse4a),
                    "{what}"
                );
                // SAFETY: our page.
                assert_eq!(unsafe { *(at as *const u8) }, 0xe9, "{what}: a jump");
                // SAFETY: the harness, a function of the C calling convention.
                let f: extern "C" fn(*mut Block) =
                    unsafe { std::mem::transmute(page as *const ()) };
                let rax = at + site.len() as u64 + 0x1234;
                for run in 0..32 {
                    let before = random_block(&mut rng, kind, s);
                    let mut b = Block(before.0);
                    f(&mut b);
                    check_run(&b, &before, &insn, rax, &format!("{what} #{site_no}.{run}"));
                }
            }
        }
        assert!(site_patch::summary().contains("sse4a"));
    }

    /// Places that cannot be rewritten stay emulated, with their reason counted; the
    /// emulation path still gives the instruction's result each time it is taken.
    #[test]
    fn sse4a_places_that_cannot_be_rewritten_stay_emulated() {
        use site_patch::Outcome;
        let short = sse4a_bytes(1, 0, 1, 0, 0); // extrq xmm0, xmm1: four bytes
        let cases: [(usize, Vec<u8>, Outcome); 5] = [
            (5, [&short[..], &LEA_RAX].concat(), Outcome::CrossesQuadword),
            (
                0,
                [&short[..], &[0x74, 0x00]].concat(),
                Outcome::NeighbourBranch,
            ),
            (
                0,
                [&short[..], &[0xe8, 0, 0, 0, 0]].concat(),
                Outcome::NeighbourBranch,
            ),
            (
                0,
                [&short[..], &[0x62, 0xf1, 0x7c, 0x48, 0x28, 0xc1]].concat(),
                Outcome::NeighbourUnknown,
            ),
            (
                0,
                [&short[..], &[0x0f, 0x01, 0xfc]].concat(),
                Outcome::NeighbourUnknown,
            ),
        ];
        let mut rng = Rng(0x0e);
        for (off, code, why) in cases {
            let page = code_page(&[(off, &code)]);
            let at = page + off as u64;
            for hit in 0..3 {
                let mut c = context();
                for i in 0..16 {
                    xmm(&mut c)[i] = reg(rng.next(), rng.next());
                }
                xmm(&mut c)[1].Low = 4 << 8 | 12; // index 4, length 12
                let want = extrq(xmm(&mut c)[0].Low, 12, 4);
                c.Rip = at;
                assert_eq!(emulate(&mut c), EMULATED, "{why:?} hit {hit}");
                assert_eq!(c.Rip, at + 4, "{why:?}: stepped over");
                assert_eq!(xmm(&mut c)[0].Low, want, "{why:?}");
            }
            assert_eq!(site_patch::outcome(at), Some(why));
            // SAFETY: our page.
            let now = unsafe { std::slice::from_raw_parts(at as *const u8, code.len()) };
            assert_eq!(now, &code[..], "{why:?}: left as it was");
        }
        // A return that ends the five bytes is moved: the place is rewritten.
        let page = code_page(&[(0, &[&short[..], &[0xc3]].concat())]);
        let mut c = context();
        c.Rip = page;
        assert_eq!(emulate(&mut c), EMULATED);
        assert_eq!(
            (c.Rip, site_patch::outcome(page)),
            (page, Some(Outcome::Sse4a))
        );
        let s = site_patch::summary();
        for name in ["crosses_quadword", "neighbour_branch", "neighbour_unknown"] {
            assert!(s.contains(name), "{s}");
        }
    }

    static SSE4A_TRAPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static SSE4A_PAGES: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

    unsafe extern "system" fn count_and_emulate_sse4a(
        info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
    ) -> i32 {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::Foundation::EXCEPTION_ILLEGAL_INSTRUCTION;
        // SAFETY: the system passes valid exception pointers.
        unsafe {
            let context = &mut *(*info).ContextRecord;
            let page = context.Rip & !(PAGE - 1);
            if (*(*info).ExceptionRecord).ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION
                || !SSE4A_PAGES.lock().unwrap().contains(&page)
            {
                return NOT_EMULATED;
            }
            SSE4A_TRAPS.fetch_add(1, Ordering::Relaxed);
            emulate(context)
        }
    }

    /// On a host without SSE4a, real traps: a place that can be rewritten traps once, then
    /// runs as our code; one that cannot traps at every call and is emulated each time. Both
    /// give the emulation's results. (An AMD host runs the instructions itself: nothing to
    /// count; the tests above drive the handler instead.)
    #[test]
    fn sse4a_places_trap_once_on_a_host_without_sse4a() {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, RemoveVectoredExceptionHandler,
        };
        if std::arch::is_x86_feature_detected!("sse4a") {
            return;
        }
        let insn = sse4a_bytes(3, 2, 9, 0, 0); // insertq xmm2, xmm9
        let site = [&insn[..], &LEA_RAX].concat();
        let mut rng = Rng(0x4a);
        // SAFETY: our handler, removed below.
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(count_and_emulate_sse4a)) };
        assert!(!handler.is_null());
        for (align, traps_after_first) in [(1, 0), (6, 1)] {
            let (code, off) = harness(&site, align);
            let page = code_page(&[(0, &code)]);
            SSE4A_PAGES.lock().unwrap().push(page);
            // SAFETY: the harness, a function of the C calling convention.
            let f: extern "C" fn(*mut Block) = unsafe { std::mem::transmute(page as *const ()) };
            let rax = page + (off + site.len()) as u64 + 0x1234;
            for call in 0..4 {
                let before = random_block(&mut rng, 3, 9);
                let mut b = Block(before.0);
                SSE4A_TRAPS.store(0, Ordering::Relaxed);
                f(&mut b);
                let want = if call == 0 { 1 } else { traps_after_first };
                assert_eq!(
                    SSE4A_TRAPS.load(Ordering::Relaxed),
                    want,
                    "align {align} call {call}"
                );
                check_run(
                    &b,
                    &before,
                    &insn,
                    rax,
                    &format!("align {align} call {call}"),
                );
            }
        }
        // SAFETY: ours, added above.
        unsafe { RemoveVectoredExceptionHandler(handler) };
    }
}
