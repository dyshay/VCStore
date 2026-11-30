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
//! | `MONITORX` | `0F 01 FA` | vol. 3, ch. 3 "MONITORX" | no-op |
//! | `MWAITX`   | `0F 01 FB` | vol. 3, ch. 3 "MWAITX"   | one `PAUSE` (an early wake-up) |
//! | `CLZERO`   | `0F 01 FC` | vol. 3, ch. 3 "CLZERO"   | zeroes the 64-byte line at rAX |
//! | `EXTRQ`    | `66 0F 78 /0 ib ib`, `66 0F 79 /r` | vol. 4, "EXTRQ" | exact |
//! | `INSERTQ`  | `F2 0F 78 /r ib ib`, `F2 0F 79 /r` | vol. 4, "INSERTQ" | exact |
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

/// Steps over the console-only instruction at the faulting thread's `Rip`, if it is one this
/// module emulates, and returns [`EMULATED`] (`EXCEPTION_CONTINUE_EXECUTION`); otherwise
/// leaves `context` as it was and returns [`NOT_EMULATED`] (`EXCEPTION_CONTINUE_SEARCH`).
///
/// Called for `EXCEPTION_ILLEGAL_INSTRUCTION` only, on the faulting thread.
pub fn emulate(context: &mut CONTEXT) -> i32 {
    let code = HostCode::at(context.Rip);
    let Some(decoded) = decode(|i| code.byte(i)) else {
        return NOT_EMULATED;
    };
    if !execute(decoded.insn, context) {
        return NOT_EMULATED;
    }
    context.Rip = context.Rip.wrapping_add(decoded.len as u64);
    EMULATED
}

/// An instruction this module emulates, with its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Insn {
    Monitorx,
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
                0xfa => Insn::Monitorx,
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

/// Carries `insn` out on `context`. Returns `false`, with `context` and memory untouched, when
/// it cannot be done the way the console would (see [`clzero`]).
fn execute(insn: Insn, context: &mut CONTEXT) -> bool {
    match insn {
        // APM vol. 3, "MONITORX": arms the address-range monitor at rAX for a following
        // MWAITX. With MWAITX below waking at once there is nothing to arm, so a no-op.
        Insn::Monitorx => true,
        // APM vol. 3, "MWAITX": waits until a write to the monitored range, an interrupt, the
        // optional timer (ECX[1], EBX) or another implementation-specific event. The manual
        // lets it end early for such events, and code around it re-checks its condition in a
        // loop, so returning at once is a valid MWAITX. One PAUSE keeps a spinning caller from
        // hammering the shared cache line; sleeping here would hold the handler (and the
        // thread) for a time the title did not ask for.
        Insn::Mwaitx => {
            std::hint::spin_loop();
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
/// A line never spans two pages, so one query covers it. When the page is not committed and
/// writable we cannot raise the console's page fault from here, so we decline: the original
/// `#UD` goes on to the rest of the handler and, failing that, to the crash report, which
/// names this instruction — a loud failure in the place the console would fail. The write is
/// eight volatile quadword stores, so other threads see zeroes or old values, never torn
/// bytes inside a quadword; the console promises no more.
fn clzero(addr: u64) -> bool {
    let line = addr & !(LINE - 1);
    if !writable(line) {
        return false;
    }
    let p = line as *mut u64;
    for i in 0..(LINE / 8) as usize {
        // SAFETY: the line is inside one committed, writable page (checked above).
        unsafe { p.add(i).write_volatile(0) };
    }
    true
}

/// The region `VirtualQuery` reports for `addr`, if any.
fn query(addr: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid and VirtualQuery only writes it.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: VirtualQuery accepts any address and fills at most `size` bytes.
    let got = unsafe { VirtualQuery(addr as *const _, &mut info, size) };
    (got == size).then_some(info)
}

/// Whether the page holding `addr` can be written now without an exception.
fn writable(addr: u64) -> bool {
    query(addr).is_some_and(|m| {
        m.State == MEM_COMMIT
            && m.Protect & PAGE_GUARD == 0
            && matches!(
                m.Protect & 0xff,
                PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
            )
    })
}

/// The faulting instruction's bytes, readable as far as they lie in committed, readable
/// memory (at most [`MAX_LEN`] bytes), so the decoder never faults inside the handler, even
/// when the bytes run up to an unreadable page.
struct HostCode {
    start: u64,
    readable: usize,
}

impl HostCode {
    fn at(start: u64) -> Self {
        let mut readable = 0usize;
        while readable < MAX_LEN {
            let addr = start.wrapping_add(readable as u64);
            let Some(m) = query(addr) else { break };
            let ok = m.State == MEM_COMMIT
                && m.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0
                && m.Protect != 0;
            if !ok {
                break;
            }
            let end = (m.BaseAddress as u64).wrapping_add(m.RegionSize as u64);
            readable = MAX_LEN.min(end.wrapping_sub(start) as usize);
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
        assert_eq!(d(&[0x0f, 0x01, 0xfa]), Some((Insn::Monitorx, 3)));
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
}
