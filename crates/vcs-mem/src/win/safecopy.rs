// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/safecopy.rs at 3126bff1, adapted for VCStore.
//! A copy into title memory that fails instead of faulting, with plain stores; and the
//! same copy out of title memory ([`read`], with plain loads).
//!
//! [`copy`] is one routine in assembly: SSE2 and 8-byte moves under 1 KiB, `rep movsb`
//! from there. A fault inside it (the page was decommitted, made read-only or given a
//! guard by the title meanwhile) is taken by `mem`'s fault handler before anything else
//! it does ([`failing_exit`]): the copy goes on at its failing exit and returns false, and
//! the caller writes the rest the old way (`NtWriteVirtualMemory`), which fails or
//! succeeds as it did before. A part of the copy may have been made then: the same bytes
//! the caller writes again.
//!
//! The routine is a leaf that leaves the stack alone (the two registers it must give back
//! are kept in volatile ones), so a stack walk through it works and the handler only moves
//! its instruction pointer.

std::arch::global_asm!(
    ".globl vcs_safe_copy",
    ".globl vcs_safe_copy_at",
    ".globl vcs_safe_copy_after",
    ".globl vcs_safe_copy_failed",
    // rcx destination, rdx source, r8 bytes; eax: whether all were copied.
    "vcs_safe_copy:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "vcs_safe_copy_at:",
    // Under 1 KiB: 32-byte SSE2 moves, then 8-byte ones and single bytes, all inside the
    // fault range. From 1 KiB `rep movsb` (it starts slowly on small copies).
    "cmp rcx, 1024",
    "jae 17f",
    "cmp rcx, 32",
    "jb 13f",
    "12:",
    "movdqu xmm0, xmmword ptr [rsi]",
    "movdqu xmm1, xmmword ptr [rsi + 16]",
    "movdqu xmmword ptr [rdi], xmm0",
    "movdqu xmmword ptr [rdi + 16], xmm1",
    "add rsi, 32",
    "add rdi, 32",
    "sub rcx, 32",
    "cmp rcx, 32",
    "jae 12b",
    "13:",
    "cmp rcx, 8",
    "jb 15f",
    "14:",
    "mov rax, qword ptr [rsi]",
    "mov qword ptr [rdi], rax",
    "add rsi, 8",
    "add rdi, 8",
    "sub rcx, 8",
    "cmp rcx, 8",
    "jae 14b",
    "15:",
    "test rcx, rcx",
    "jz vcs_safe_copy_after",
    "16:",
    "mov al, byte ptr [rsi]",
    "mov byte ptr [rdi], al",
    "inc rsi",
    "inc rdi",
    "dec rcx",
    "jnz 16b",
    "jmp vcs_safe_copy_after",
    "17:",
    "rep movsb",
    "vcs_safe_copy_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "vcs_safe_copy_failed:",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
);

unsafe extern "system" {
    fn vcs_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn vcs_safe_copy_at();
    fn vcs_safe_copy_after();
    fn vcs_safe_copy_failed();
}

/// Copies `src` to `dst` with plain stores; false if a fault stopped it (a part may have
/// been copied).
///
/// # Safety
/// `src` is valid for reads of `src.len()` bytes; `dst` is title memory (a fault writing
/// it leaves through the failing exit) that no Rust reference covers.
pub(super) unsafe fn copy(dst: *mut u8, src: &[u8]) -> bool {
    super::handler::install();
    // SAFETY: a fault on the title's side leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    unsafe { vcs_safe_copy(dst, src.as_ptr(), src.len()) != 0 }
}

/// Copies title memory at `src` into `out` with plain loads; false if a fault stopped it
/// (a part of `out` may have been written). The same routine as [`copy`]: a fault on its
/// loads leaves through the failing exit as one on its stores does, before the fault
/// handler looks at anything else, so a guard of `mem`'s over the bytes is never opened
/// by it (`VCSTORE_COPY_IN_PLAIN`, [`super::title`]).
///
/// # Safety
/// `src` is title memory (a fault reading it leaves through the failing exit) that no
/// Rust reference covers mutably.
pub(super) unsafe fn read(out: &mut [u8], src: *const u8) -> bool {
    super::handler::install();
    // SAFETY: `out` is ours to write; a fault on the title's side leaves through the
    // failing exit ([`failing_exit`]).
    unsafe { vcs_safe_copy(out.as_mut_ptr(), src, out.len()) != 0 }
}

/// For the fault handler: where a fault at instruction `at` is to go on, if it is
/// [`copy`]'s (or [`read`]'s).
pub(super) fn failing_exit(at: usize) -> Option<usize> {
    let (from, to) = (vcs_safe_copy_at as *const () as usize, vcs_safe_copy_after as *const () as usize);
    (from..to).contains(&at).then_some(vcs_safe_copy_failed as *const () as usize)
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        VirtualAlloc, VirtualFree,
    };

    use super::*;
    use crate::win::guards::{protect, protection_now};

    struct Pages(*mut u8, usize);

    impl Pages {
        fn new(len: usize) -> Self {
            // SAFETY: plain allocation.
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!at.is_null());
            Self(at.cast(), len)
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0.cast::<c_void>(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn copies_every_length_and_alignment() {
        let to = Pages::new(1 << 16);
        let from: Vec<u8> = (0..1usize << 16).map(|i| (i * 31 + 7) as u8).collect();
        for len in [0usize, 1, 3, 7, 8, 9, 31, 32, 33, 100, 1023, 1024, 1025, 4097, 60_000] {
            for (da, sa) in [(0usize, 0usize), (1, 0), (0, 3), (5, 2)] {
                // SAFETY: inside the allocation, nothing else refers to it.
                unsafe {
                    std::ptr::write_bytes(to.0, 0xEE, to.1);
                    assert!(copy(to.0.add(da), &from[sa..sa + len]));
                    let t = std::slice::from_raw_parts(to.0, to.1);
                    assert_eq!(t[da..da + len], from[sa..sa + len]);
                    assert!(t[..da].iter().chain(&t[da + len..]).all(|&x| x == 0xEE));
                }
            }
        }
    }

    /// Into a page decommitted, read-only or with a guard: false, never a fault; the
    /// guard is given back (the title's next touch still finds it).
    #[test]
    fn a_page_gone_read_only_or_guarded_fails_the_copy() {
        let p = Pages::new(4 << 12);
        let base = p.0 as u64;
        // SAFETY: a page of our allocation.
        assert_ne!(unsafe { VirtualFree(p.0.add(4096).cast(), 4096, MEM_DECOMMIT) }, 0);
        assert!(protect(base + 0x2000, 0x1000, PAGE_READONLY));
        assert!(protect(base + 0x3000, 0x1000, PAGE_READWRITE | PAGE_GUARD));
        let bytes = [9u8; 64];
        for (page, len) in [(1u64, 64usize), (2, 64), (3, 8), (1, 3000)] {
            // SAFETY: title-like memory of ours, written only through the copy.
            let ok = unsafe { copy((base + page * 0x1000 + 16) as *mut u8, &bytes[..len.min(64)]) };
            assert!(!ok, "page {page}");
        }
        // Across a page boundary: the first part lands, then the copy fails.
        // SAFETY: as above.
        assert!(!unsafe { copy((base + 0x1000 - 8) as *mut u8, &bytes[..16]) });
        // SAFETY: the first page is ours and committed.
        assert_eq!(unsafe { std::slice::from_raw_parts((base + 0x1000 - 8) as *const u8, 8) }, &[9u8; 8]);
        assert_eq!(protection_now(base + 0x3000), Some(PAGE_READWRITE | PAGE_GUARD), "the guard given back");
        assert!(protect(base + 0x3000, 0x1000, PAGE_READWRITE));
    }

    /// Reads: every length and alignment from a readable page; from a page decommitted,
    /// no-access or with a guard, false and never a fault, the guard given back; across a
    /// page boundary, the first part read, then false.
    #[test]
    fn a_read_copies_readable_bytes_and_fails_on_the_others() {
        let p = Pages::new(5 << 12);
        let base = p.0 as u64;
        let first: Vec<u8> = (0..4096usize).map(|at| (at * 13 + 1) as u8).collect();
        // SAFETY: the first page of our allocation, nothing else refers to it.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr(), p.0, first.len()) };
        let mut out = vec![0u8; 4096];
        for len in [0usize, 1, 7, 8, 9, 33, 1023, 1024, 1025, 4000] {
            for from in [0usize, 3, 64] {
                let len = len.min(4096 - from);
                out.fill(0xEE);
                // SAFETY: readable memory of ours.
                assert!(unsafe { read(&mut out[..len], p.0.add(from)) });
                assert_eq!(out[..len], first[from..from + len]);
            }
        }
        // SAFETY: a page of our allocation.
        assert_ne!(unsafe { VirtualFree(p.0.add(0x1000).cast(), 4096, MEM_DECOMMIT) }, 0);
        assert!(protect(base + 0x2000, 0x1000, PAGE_NOACCESS));
        assert!(protect(base + 0x3000, 0x1000, PAGE_READWRITE | PAGE_GUARD));
        for page in 1..=3u64 {
            for len in [8usize, 3000] {
                // SAFETY: title-like memory of ours, read only through the copy.
                assert!(!unsafe { read(&mut out[..len], (base + page * 0x1000 + 16) as *const u8) }, "page {page}");
            }
        }
        assert_eq!(protection_now(base + 0x3000), Some(PAGE_READWRITE | PAGE_GUARD), "the guard given back");
        out.fill(0);
        // SAFETY: as above.
        assert!(!unsafe { read(&mut out[..16], (base + 0x1000 - 8) as *const u8) });
        assert_eq!(out[..8], first[4088..]);
        assert!(protect(base + 0x2000, 0x1000, PAGE_READWRITE));
        assert!(protect(base + 0x3000, 0x1000, PAGE_READWRITE));
    }
}
