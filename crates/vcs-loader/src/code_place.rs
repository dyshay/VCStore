//! Places for code of ours that title code jumps to: a `jmp rel32` between two addresses, and a
//! block of executable memory within `rel32` reach of a place in an image. Written for VCStore
//! (VIctory kept these helpers in a GPL-2.0-only module that is not taken).

use std::ffi::c_void;

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
};

/// Bytes of the block [`near`] hands out.
pub const STUBS_LEN: usize = 0x1_0000;

/// A `jmp rel32` placed at `from` that lands on `to`, or `None` when `to` is out of reach.
pub fn jump(from: usize, to: usize) -> Option<[u8; 5]> {
    let next = i128::try_from(from).ok()? + 5;
    let rel = i32::try_from(i128::try_from(to).ok()? - next).ok()?;
    let r = rel.to_le_bytes();
    Some([0xe9, r[0], r[1], r[2], r[3]])
}

/// [`STUBS_LEN`] bytes of readable, writable and executable memory within `rel32` reach of `at`
/// (1 GiB each side at most), or `None` when none is free. Leaked: title code jumps into it for
/// the life of the process.
pub fn near(at: usize) -> Option<usize> {
    const GRANULE: usize = 0x1_0000;
    let below = at - at % GRANULE;
    for k in 1..(1usize << 14) {
        for hint in [below.checked_sub(k * GRANULE), below.checked_add(k * GRANULE)] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    STUBS_LEN,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            };
            if !p.is_null() {
                return Some(p as usize);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_jump_lands_where_it_is_asked_to() {
        assert_eq!(jump(0x1000, 0x1005), Some([0xe9, 0, 0, 0, 0]));
        assert_eq!(jump(0x1000, 0x1000), Some([0xe9, 0xfb, 0xff, 0xff, 0xff]));
        assert_eq!(jump(0x1000, 0x1000 + (1 << 32)), None);
    }

    #[test]
    fn a_block_near_a_place_is_in_reach() {
        let at = a_block_near_a_place_is_in_reach as fn() as usize;
        let block = near(at).expect("a free block");
        assert!(jump(at, block).is_some() && jump(block + STUBS_LEN, at).is_some());
    }
}
