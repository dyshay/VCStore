// VCStore: the length of an x86-64 instruction, for code moved out of the way of a jump.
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
// Clean-room implementation from AMD's public manuals (APM vol. 3, chapter 1 "Instruction
// Encoding" and appendix A "Opcode and Operand Encodings").

//! How long a 64-bit-mode instruction is, whether it addresses memory relative to `RIP`, and
//! whether it moves control elsewhere: what is needed to copy the instructions a `jmp rel32`
//! covers to another place and run them there ([`relocate`]).
//!
//! The decoder knows the legacy prefixes, REX, the one-byte map, the `0F`, `0F 38` and
//! `0F 3A` maps and VEX (`C4`/`C5`). It declines (returns `None`) what it does not need to
//! move and cannot be sure of: EVEX (`62`), XOP (`8F` with `ModRM.reg` ≠ 0), 3DNow!
//! (`0F 0F`), `0F 78`/`0F 79` (SSE4a and VMX), opcodes invalid in 64-bit mode, and anything
//! longer than 15 bytes.

/// The longest x86 instruction (APM vol. 3, §1.1).
const MAX_LEN: usize = 15;

/// Where control goes after an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Flow {
    /// To the next instruction (or to an exception handler).
    Next,
    /// A near return (`C3`, `C2 iw`): control leaves; the code after it is not this code's.
    Return,
    /// A jump, call, loop, conditional branch or far transfer: its target or its pushed
    /// return address depends on where it is.
    Branch,
}

/// A decoded instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Insn {
    /// Bytes, prefixes included.
    pub len: usize,
    /// Offset of the 32-bit displacement of a `RIP`-relative memory operand.
    pub rip_disp: Option<usize>,
    pub flow: Flow,
}

#[derive(Clone, Copy)]
enum Imm {
    None,
    /// 1 byte.
    B,
    /// 2 bytes.
    W,
    /// 2 bytes with `66`, else 4.
    Z,
    /// 8 bytes with REX.W, 2 with `66`, else 4 (`B8+r`).
    V,
    /// An address: 4 bytes with `67`, else 8 (`A0`–`A3`).
    Moffs,
    /// `ENTER`: 2 + 1 bytes.
    Enter,
}

/// Decodes the instruction whose bytes `byte(0)`, `byte(1)`, … gives (`None` past what can be
/// read); reads no further than the instruction.
pub(crate) fn decode(byte: impl Fn(usize) -> Option<u8>) -> Option<Insn> {
    let mut at = 0usize;
    let mut opsize = false;
    let mut addr32 = false;
    let mut rep = false;
    let mut rex = 0u8;
    let first = loop {
        if at >= MAX_LEN {
            return None;
        }
        let b = byte(at)?;
        at += 1;
        match b {
            0x66 => opsize = true,
            0x67 => addr32 = true,
            0xf2 | 0xf3 => rep = true,
            0xf0 | 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 => {}
            0x40..=0x4f => {
                rex = b;
                continue;
            }
            _ => break b,
        }
        rex = 0; // a legacy prefix after a REX voids it
    };
    let rex_w = rex & 8 != 0;
    let next = |at: &mut usize| {
        if *at >= MAX_LEN {
            return None;
        }
        let b = byte(*at)?;
        *at += 1;
        Some(b)
    };

    // (has ModRM, immediate, flow); a few opcodes look at ModRM below.
    let (modrm, mut imm, mut flow, op_map) = match first {
        0x0f => {
            let op = next(&mut at)?;
            let (m, i, f) = match op {
                0x38 => {
                    next(&mut at)?;
                    (true, Imm::None, Flow::Next)
                }
                0x3a => {
                    next(&mut at)?;
                    (true, Imm::B, Flow::Next)
                }
                0x00..=0x03 | 0x0d | 0x10..=0x23 | 0x28..=0x2f | 0x40..=0x6f => {
                    (true, Imm::None, Flow::Next)
                }
                0x05..=0x09 | 0x0b | 0x0e | 0x30..=0x35 | 0x37 | 0x77 => {
                    (false, Imm::None, Flow::Next)
                }
                0x70..=0x73 => (true, Imm::B, Flow::Next),
                0x74..=0x76 | 0x7c..=0x7f | 0x90..=0x9f => (true, Imm::None, Flow::Next),
                0x80..=0x8f => (false, Imm::Z, Flow::Branch),
                0xa0..=0xa2 | 0xa8..=0xaa | 0xc8..=0xcf => (false, Imm::None, Flow::Next),
                0xa3 | 0xa5 | 0xab | 0xad..=0xb9 | 0xbb..=0xc1 | 0xc3 | 0xc7 | 0xd0..=0xff => {
                    (true, Imm::None, Flow::Next)
                }
                0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6 => (true, Imm::B, Flow::Next),
                _ => return None,
            };
            (m, i, f, 1)
        }
        0xc4 | 0xc5 => {
            // VEX: no 66/F2/F3/REX may come before it (#UD otherwise).
            if opsize || rep || rex != 0 {
                return None;
            }
            let map = if first == 0xc5 {
                next(&mut at)?;
                1
            } else {
                let m = next(&mut at)? & 0x1f;
                next(&mut at)?;
                m
            };
            let op = next(&mut at)?;
            let (m, i) = match (map, op) {
                (1, 0x77) => (false, Imm::None), // VZEROUPPER, VZEROALL
                (1, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6) | (3, _) => (true, Imm::B),
                (1 | 2, _) => (true, Imm::None),
                _ => return None,
            };
            (m, i, Flow::Next, 2)
        }
        0x00..=0x3f => match first & 7 {
            _ if matches!(first, 0x06 | 0x07 | 0x0e | 0x16 | 0x17 | 0x1e | 0x1f)
                || matches!(first, 0x27 | 0x2f | 0x37 | 0x3f) =>
            {
                return None;
            }
            0..=3 => (true, Imm::None, Flow::Next, 0),
            4 => (false, Imm::B, Flow::Next, 0),
            _ => (false, Imm::Z, Flow::Next, 0),
        },
        0x50..=0x5f | 0x6c..=0x6f | 0x90..=0x99 | 0x9b..=0x9f | 0xa4..=0xa7 | 0xaa..=0xaf => {
            (false, Imm::None, Flow::Next, 0)
        }
        0xc9 | 0xcc | 0xd7 | 0xec..=0xef | 0xf1 | 0xf4 | 0xf5 | 0xf8..=0xfd => {
            (false, Imm::None, Flow::Next, 0)
        }
        0x63 | 0x84..=0x8f | 0xd0..=0xd3 | 0xd8..=0xdf | 0xfe | 0xff | 0xf6 | 0xf7 => {
            (true, Imm::None, Flow::Next, 0)
        }
        0x68 | 0xa9 => (false, Imm::Z, Flow::Next, 0),
        0x6a | 0xa8 | 0xb0..=0xb7 | 0xcd | 0xe4..=0xe7 => (false, Imm::B, Flow::Next, 0),
        0x69 | 0x81 | 0xc7 => (true, Imm::Z, Flow::Next, 0),
        0x6b | 0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => (true, Imm::B, Flow::Next, 0),
        0x70..=0x7f | 0xe0..=0xe3 | 0xeb => (false, Imm::B, Flow::Branch, 0),
        0xe8 | 0xe9 => (false, Imm::Z, Flow::Branch, 0),
        0xa0..=0xa3 => (false, Imm::Moffs, Flow::Next, 0),
        0xb8..=0xbf => (false, Imm::V, Flow::Next, 0),
        0xc2 => (false, Imm::W, Flow::Return, 0),
        0xc3 => (false, Imm::None, Flow::Return, 0),
        0xc8 => (false, Imm::Enter, Flow::Next, 0),
        0xca => (false, Imm::W, Flow::Branch, 0),
        0xcb | 0xcf => (false, Imm::None, Flow::Branch, 0),
        // 60 61 62(EVEX) 82 9A CE D4 D5 D6 EA: invalid in 64-bit mode or not decoded.
        _ => return None,
    };

    let mut rip_disp = None;
    if modrm {
        let m = next(&mut at)?;
        let (md, reg, rm) = (m >> 6, (m >> 3) & 7, m & 7);
        if op_map == 0 {
            match first {
                0x8f if reg != 0 => return None, // XOP
                0xf6 if reg < 2 => imm = Imm::B,
                0xf7 if reg < 2 => imm = Imm::Z,
                0xff if (2..=5).contains(&reg) => flow = Flow::Branch,
                0xff if reg == 7 => return None,
                0xc7 if m == 0xf8 => flow = Flow::Branch, // XBEGIN rel
                _ => {}
            }
        }
        if md != 3 {
            let mut disp = match md {
                1 => 1,
                2 => 4,
                _ => 0,
            };
            if rm == 4 {
                let sib = next(&mut at)?;
                if md == 0 && sib & 7 == 5 {
                    disp = 4;
                }
            } else if md == 0 && rm == 5 {
                // RIP-relative (EIP-relative with 67, which is not moved).
                if addr32 {
                    return None;
                }
                rip_disp = Some(at);
                disp = 4;
            }
            for _ in 0..disp {
                next(&mut at)?;
            }
        }
    }
    let imm_len = match imm {
        Imm::None => 0,
        Imm::B => 1,
        Imm::W => 2,
        Imm::Z if opsize => 2,
        Imm::Z => 4,
        Imm::V if rex_w => 8,
        Imm::V if opsize => 2,
        Imm::V => 4,
        Imm::Moffs if addr32 => 4,
        Imm::Moffs => 8,
        Imm::Enter => 3,
    };
    for _ in 0..imm_len {
        next(&mut at)?;
    }
    Some(Insn {
        len: at,
        rip_disp,
        flow,
    })
}

/// Why code could not be moved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NotMoved {
    /// An instruction the decoder declines, or the bytes end inside one.
    Unknown,
    /// A branch, call or far transfer, or a return before the end.
    Branch,
    /// A `RIP`-relative operand whose target the new place cannot reach with 32 bits.
    OutOfReach,
}

/// The instructions `code` holds (whole, ending exactly at its end), which run at `from`,
/// rewritten to run at `to` with the same effect: `RIP`-relative displacements are moved by
/// the distance. A return may end the code; any other control transfer is declined.
pub(crate) fn relocate(code: &[u8], from: usize, to: usize) -> Result<Vec<u8>, NotMoved> {
    let mut out = Vec::with_capacity(code.len());
    let mut at = 0;
    while at < code.len() {
        let rest = &code[at..];
        let insn = decode(|i| rest.get(i).copied()).ok_or(NotMoved::Unknown)?;
        let bytes = &rest[..insn.len];
        match insn.flow {
            Flow::Next => {}
            Flow::Return if at + insn.len == code.len() => {}
            Flow::Return | Flow::Branch => return Err(NotMoved::Branch),
        }
        let start = out.len();
        out.extend_from_slice(bytes);
        if let Some(d) = insn.rip_disp {
            let disp = i32::from_le_bytes(bytes[d..d + 4].try_into().expect("4 bytes"));
            let target = (from + at + insn.len) as i128 + i128::from(disp);
            let new = i32::try_from(target - (to + start + insn.len) as i128)
                .map_err(|_| NotMoved::OutOfReach)?;
            out[start + d..start + d + 4].copy_from_slice(&new.to_le_bytes());
        }
        at += insn.len;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn len(code: &[u8]) -> Option<usize> {
        decode(|i| code.get(i).copied()).map(|d| d.len)
    }

    // Instructions assembled by the toolchain's own assembler, with each one's length in a
    // table beside them: the decoder walks the code and must land on every boundary.
    macro_rules! assembled {
        ($($i:literal),* $(,)?) => {
            core::arch::global_asm!(
                ".pushsection .rdata$vcslen,\"dr\"",
                ".globl vcs_x86len_table",
                "vcs_x86len_table:",
                ".popsection",
                ".pushsection .text$vcslen,\"xr\"",
                ".globl vcs_x86len_code",
                "vcs_x86len_code:",
                $(
                    "7:", $i, "8:",
                    ".pushsection .rdata$vcslen,\"dr\"",
                    ".byte 8b-7b",
                    ".popsection",
                )*
                ".popsection",
                ".pushsection .rdata$vcslen,\"dr\"",
                ".globl vcs_x86len_table_end",
                "vcs_x86len_table_end:",
                ".popsection",
            );
        };
    }

    assembled!(
        "nop",
        "ret",
        "ret 8",
        "int3",
        "push rbx",
        "push r12",
        "pop r15",
        "mov rax, rbx",
        "mov eax, 0x12345678",
        "mov ax, 0x1234",
        "mov rax, 0x123456789abcdef0",
        "mov r10b, 7",
        "mov qword ptr [rsp + 8], rcx",
        "mov qword ptr [rsp + 0x400], rcx",
        "mov rax, qword ptr [rbp - 8]",
        "mov rax, qword ptr [r13]",
        "mov rax, qword ptr [r12 + rax*8 + 0x10]",
        "mov rax, qword ptr [rax*4 + 0x1000]",
        "mov eax, dword ptr [rip + 0x100]",
        "lea rcx, [rip + 0x1234]",
        "lea rsp, [rsp - 64]",
        "add rax, 0x7f",
        "add rax, 0x1000",
        "add al, 1",
        "add eax, 0x10000",
        "add ax, 0x100",
        "and qword ptr [rip + 0x10], 0xff",
        "cmp byte ptr [rcx], 0",
        "test al, 1",
        "test eax, 0x100",
        "test byte ptr [rdx + 4], 0x80",
        "test dword ptr [rdx], 0x10000",
        "test word ptr [rdx], 0x1000",
        "not qword ptr [rax]",
        "imul eax, ecx, 100",
        "imul eax, ecx, 1000",
        "imul rax, qword ptr [rcx]",
        "shl rax, 3",
        "shr rax, cl",
        "sar dword ptr [rax], 1",
        "movsxd rax, ecx",
        "movzx eax, byte ptr [rcx]",
        "xchg rax, rcx",
        "cqo",
        "pushfq",
        "popfq",
        "lock cmpxchg qword ptr [rcx], rdx",
        "lock xadd dword ptr [rcx], eax",
        "rep movsb",
        "rep stosq",
        "mov rax, qword ptr gs:[0x30]",
        "mov eax, dword ptr fs:[rcx]",
        "movabs rax, qword ptr [0x123456789]",
        "enter 16, 0",
        "leave",
        "cpuid",
        "rdtsc",
        "pause",
        "bswap r9",
        "bt eax, 3",
        "bts qword ptr [rcx], rax",
        "shld rax, rcx, 4",
        "shrd rax, rcx, cl",
        "cmovne rax, rcx",
        "sete al",
        "popcnt rax, rcx",
        "tzcnt eax, ecx",
        "lzcnt rax, qword ptr [rip + 8]",
        "crc32 eax, byte ptr [rcx]",
        "movbe eax, dword ptr [rcx]",
        "prefetcht0 byte ptr [rax]",
        "nop dword ptr [rax + rax]",
        "nop word ptr [rax + rax + 0x100]",
        "lfence",
        "mfence",
        "xorps xmm0, xmm0",
        "movaps xmm8, xmmword ptr [rsp + 0x20]",
        "movdqu xmmword ptr [rcx], xmm15",
        "movsd xmm1, qword ptr [rip + 0x40]",
        "pshufd xmm0, xmm1, 0x1b",
        "psrlq xmm2, 5",
        "pslldq xmm3, 8",
        "pextrw eax, xmm1, 3",
        "pinsrw xmm1, eax, 2",
        "shufps xmm0, xmm1, 0x44",
        "cmpps xmm0, xmm1, 2",
        "pshufb xmm0, xmm1",
        "pmulld xmm0, xmmword ptr [rcx]",
        "palignr xmm0, xmm1, 4",
        "roundss xmm0, xmm1, 1",
        "pextrq rax, xmm0, 1",
        "insertps xmm0, xmm1, 0x10",
        "cvtsi2sd xmm0, rax",
        "cvttss2si eax, xmm3",
        "ldmxcsr dword ptr [rsp]",
        "fld qword ptr [rax]",
        "fstp st(1)",
        "vzeroupper",
        "vmovaps ymm0, ymmword ptr [rcx]",
        "vaddps ymm1, ymm2, ymm3",
        "vmovdqu ymm8, ymmword ptr [rip + 0x80]",
        "vpermq ymm0, ymm1, 0x4e",
        "vpshufb ymm0, ymm1, ymm2",
        "vfmadd231ps ymm0, ymm1, ymm2",
        "vbroadcastss ymm0, dword ptr [rax]",
        "vpshufd xmm0, xmm1, 0x1b",
        "vcmpps ymm0, ymm1, ymm2, 1",
        "vinsertf128 ymm0, ymm0, xmm1, 1",
        "vmovq xmm0, rax",
        "andn rax, rbx, rcx",
        "shlx rax, rbx, rcx",
        "rorx eax, ecx, 3",
        "bzhi rax, rbx, rcx",
        "vgatherdps ymm0, dword ptr [rax + ymm1*4], ymm2",
        "xabort 1",
        "xend",
        "syscall",
        "ud2",
        "hlt",
        "in al, 0x60",
        "out dx, al",
        "int 0x2e",
    );

    unsafe extern "C" {
        static vcs_x86len_code: u8;
        static vcs_x86len_table: u8;
        static vcs_x86len_table_end: u8;
    }

    #[test]
    fn lengths_agree_with_the_assembler() {
        // SAFETY: the symbols above, a table of lengths and the code they measure.
        let (code, table) = unsafe {
            let t = &raw const vcs_x86len_table;
            let n = (&raw const vcs_x86len_table_end).offset_from(t) as usize;
            let table = std::slice::from_raw_parts(t, n);
            let total = table.iter().map(|&l| usize::from(l)).sum();
            (
                std::slice::from_raw_parts(&raw const vcs_x86len_code, total),
                table,
            )
        };
        assert!(table.len() > 100, "{} instructions", table.len());
        let mut at = 0;
        for (k, &want) in table.iter().enumerate() {
            let one = &code[at..at + usize::from(want)];
            assert_eq!(
                len(one),
                Some(usize::from(want)),
                "instruction {k}: {one:02x?}"
            );
            at += usize::from(want);
        }
    }

    #[test]
    fn branches_and_rip_operands_are_marked() {
        let d = |c: &[u8]| decode(|i| c.get(i).copied()).unwrap();
        for c in [
            &[0x74, 0x00][..],
            &[0xe8, 0, 0, 0, 0],
            &[0xe9, 0, 0, 0, 0],
            &[0xeb, 0xfe],
            &[0x0f, 0x84, 0, 0, 0, 0],
            &[0xe2, 0x00],
            &[0xe3, 0x00],
            &[0xff, 0xd0],             // call rax
            &[0xff, 0x25, 0, 0, 0, 0], // jmp [rip]
            &[0xc7, 0xf8, 0, 0, 0, 0], // xbegin
            &[0xcb],
        ] {
            assert_eq!(d(c).flow, Flow::Branch, "{c:02x?}");
            assert_eq!(d(c).len, c.len(), "{c:02x?}");
        }
        assert_eq!(d(&[0xc3]).flow, Flow::Return);
        // lea rax, [rip + 0x10]: displacement at 3.
        assert_eq!(d(&[0x48, 0x8d, 0x05, 0x10, 0, 0, 0]).rip_disp, Some(3));
        // mov dword [rip + 0], 1: displacement at 2, immediate after it.
        let i = d(&[0xc7, 0x05, 0, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!((i.len, i.rip_disp), (10, Some(2)));
        // [rbp + 0] (mod 01) and a SIB with no base are not RIP-relative.
        assert_eq!(d(&[0x8b, 0x45, 0x00]).rip_disp, None);
        assert_eq!(d(&[0x8b, 0x04, 0x25, 0, 0, 0, 0]).rip_disp, None);
    }

    #[test]
    fn declines_what_it_does_not_move() {
        for c in [
            &[0x62, 0xf1, 0x7c, 0x48, 0x28, 0xc1][..], // EVEX
            &[0x8f, 0xe8, 0x78, 0xc0, 0x01],           // XOP
            &[0x0f, 0x0f, 0xc1, 0x9e],                 // 3DNow!
            &[0x66, 0x0f, 0x79, 0xc1],                 // extrq
            &[0xf2, 0x0f, 0x78, 0xc1, 1, 2],           // insertq
            &[0x06],                                   // push es
            &[0x67, 0x8b, 0x05, 0, 0, 0, 0],           // EIP-relative
            &[0x66, 0xc5, 0xf8, 0x77],                 // 66 before VEX
            &[0x48, 0x8b],                             // cut short
            &[0x66; 16],                               // too long
        ] {
            assert_eq!(len(c), None, "{c:02x?}");
        }
    }

    #[test]
    fn relocated_code_reaches_the_same_targets() {
        // lea rax, [rip + 0x10] ; nop ; mov ecx, [rip - 0x20] ; ret
        let code = [
            0x48, 0x8d, 0x05, 0x10, 0, 0, 0, 0x90, 0x8b, 0x0d, 0xe0, 0xff, 0xff, 0xff, 0xc3,
        ];
        let (from, to) = (0x1_0000_0000, 0x1_4000_0000);
        let out = relocate(&code, from, to).unwrap();
        assert_eq!(out.len(), code.len());
        let disp = |b: &[u8], at: usize| i32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!(
            to as i64 + 7 + i64::from(disp(&out, 3)),
            from as i64 + 7 + 0x10
        );
        assert_eq!(
            to as i64 + 14 + i64::from(disp(&out, 10)),
            from as i64 + 14 - 0x20
        );
        assert_eq!(out[..3], code[..3]);
        assert_eq!(out[7..10], code[7..10]);
        assert_eq!(relocate(&code, from, from), Ok(code.to_vec()));
        assert_eq!(
            relocate(&code, from, from + (3 << 30)),
            Err(NotMoved::OutOfReach)
        );
        assert_eq!(relocate(&[0xc3, 0x90], 0, 0), Err(NotMoved::Branch));
        assert_eq!(relocate(&[0x90, 0x74, 0x00], 0, 0), Err(NotMoved::Branch));
        assert_eq!(relocate(&[0x48, 0x8b], 0, 0), Err(NotMoved::Unknown));
    }
}
