//! Instructions the console's CPU (Zen 2) has and the host CPU may lack: **not emulated** in
//! VCStore yet.
//!
//! VIctory's module of this name (and its decoder, `console_insn_decode.rs`) is ported from a
//! GPL-2.0-only project and is not taken (CLAUDE.md, rule 2). Only its interface is kept, as
//! read from its callers: [`emulate`] declines every exception, so an illegal instruction
//! reaches the crash report instead of being stepped over.
//!
//! TODO(clean-room): rewrite the decoder and the emulation from AMD's public manuals (AMD64
//! Architecture Programmer's Manual, volumes 3 and 4) — CLZERO, RDPRU, MONITORX/MWAITX, SSE4a
//! EXTRQ/INSERTQ, CLWB and SHA where the host lacks them. The rewrite must be done by someone who
//! has not read VIctory's `console_insn.rs` or `console_insn_decode.rs`, nor their GPL-2.0-only
//! source.

use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

/// What a vectored exception handler returns when it does not handle the exception
/// (`EXCEPTION_CONTINUE_SEARCH`).
const NOT_EMULATED: i32 = 0;

/// Steps over the console-only instruction at the faulting thread's `Rip`, if it is one this
/// module emulates. Emulates nothing yet: always [`NOT_EMULATED`].
pub fn emulate(_context: &mut CONTEXT) -> i32 {
    NOT_EMULATED
}
