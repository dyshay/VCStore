//! Finding and storing the bytes a card write changed, in one pass and with no list of
//! runs: what a landing by 64 KiB piece (`crate::classed::ClassMem`, by default) uses.
//!
//! Two copies of the same bytes, before and after a submission, are compared 32 bytes at
//! a time; a block that differs is looked at word by word, and a word that differs by
//! byte. A changed byte is stored exactly: a word that changed in part has only its
//! changed bytes stored, so the title's own stores to the others, made while the card
//! ran, stay (what the runs-based landing gives, byte for byte).

/// Calls `emit(start, end)` for each run of bytes where `before` and `after` differ, in
/// order, runs that touch given as one. Both are compared over the shorter length.
pub fn for_each_changed(before: &[u8], after: &[u8], mut emit: impl FnMut(usize, usize)) {
    const BLOCK: usize = 32;
    const WORD: usize = 8;
    let len = before.len().min(after.len());
    let (before, after) = (&before[..len], &after[..len]);
    let mut run: Option<(usize, usize)> = None;
    let mut add = |start: usize, end: usize, run: &mut Option<(usize, usize)>| match run {
        Some((_, last)) if *last == start => *last = end,
        _ => {
            if let Some((from, to)) = run.replace((start, end)) {
                emit(from, to);
            }
        }
    };
    let word = |bytes: &[u8], at: usize| u64::from_le_bytes(bytes[at..at + WORD].try_into().expect("eight bytes"));
    let mut at = 0;
    while at + BLOCK <= len {
        if before[at..at + BLOCK] != after[at..at + BLOCK] {
            for w in (at..at + BLOCK).step_by(WORD) {
                word_runs(w, word(before, w) ^ word(after, w), &mut |from, to| add(from, to, &mut run));
            }
        }
        at += BLOCK;
    }
    while at + WORD <= len {
        word_runs(at, word(before, at) ^ word(after, at), &mut |from, to| add(from, to, &mut run));
        at += WORD;
    }
    while at < len {
        if before[at] != after[at] {
            add(at, at + 1, &mut run);
        }
        at += 1;
    }
    if let Some((from, to)) = run {
        emit(from, to);
    }
}

/// The runs of changed bytes of the word at byte `at` whose two copies differ by `diff`
/// (little-endian: byte `k` is bits `8k..8k + 8`).
fn word_runs(at: usize, diff: u64, add: &mut impl FnMut(usize, usize)) {
    const LOW: u64 = 0x0101_0101_0101_0101;
    if diff == 0 {
        return;
    }
    // Bit 0 of each byte: whether that byte differs.
    let mut bits = diff | (diff >> 4);
    bits |= bits >> 2;
    bits |= bits >> 1;
    let changed = bits & LOW;
    if changed == LOW {
        add(at, at + 8);
        return;
    }
    let is = |byte: usize| (changed >> (8 * byte)) & 1 == 1;
    let mut byte = 0;
    while byte < 8 {
        if !is(byte) {
            byte += 1;
            continue;
        }
        let first = byte;
        while byte < 8 && is(byte) {
            byte += 1;
        }
        add(at + first, at + byte);
    }
}

/// Calls `emit(start, end)` for the bytes a part of a card write changed: where `before`
/// and `after` differ, or all of `after` when `before` is not known.
pub fn for_each_landed(before: Option<&[u8]>, after: &[u8], mut emit: impl FnMut(usize, usize)) {
    match before {
        Some(before) => for_each_changed(before, after, emit),
        None if !after.is_empty() => emit(0, after.len()),
        None => {}
    }
}

/// Stores into `to` the bytes of `after` that differ from `before` (all of them when
/// `before` is `None`); the number of bytes stored. The others of `to` are not touched.
///
/// # Safety
///
/// `to` is valid for writes of `after.len()` bytes and overlaps neither slice.
pub unsafe fn store_changed(to: *mut u8, before: Option<&[u8]>, after: &[u8]) -> u64 {
    let mut stored = 0u64;
    for_each_landed(before, after, |start, end| {
        // SAFETY: `start..end` lies inside `after`, and `to` is valid for `after.len()`
        // bytes (the caller's contract).
        unsafe { std::ptr::copy_nonoverlapping(after.as_ptr().add(start), to.add(start), end - start) };
        stored += (end - start) as u64;
    });
    stored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(before: &[u8], after: &[u8]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for_each_changed(before, after, |start, end| out.push((start, end)));
        out
    }

    /// Byte by byte, for comparison.
    fn runs_bytewise(before: &[u8], after: &[u8]) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (i, _) in before.iter().zip(after).enumerate().filter(|(_, (was, now))| was != now) {
            match out.last_mut() {
                Some((_, end)) if *end == i => *end = i + 1,
                _ => out.push((i, i + 1)),
            }
        }
        out
    }

    #[test]
    fn the_runs_are_the_byte_by_byte_comparisons() {
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        for len in [0usize, 1, 7, 8, 9, 31, 32, 33, 100, 4096 + 13] {
            for density in [1u64, 3, 16, 200] {
                let before: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
                let mut after = before.clone();
                for byte in &mut after {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    if rng % 256 < density {
                        *byte = byte.wrapping_add(1 + (rng >> 40) as u8 % 255);
                    }
                }
                assert_eq!(runs(&before, &after), runs_bytewise(&before, &after), "len {len} density {density}");
            }
        }
    }

    #[test]
    fn only_the_changed_bytes_are_stored() {
        let before = [0u8; 40];
        let mut after = [0u8; 40];
        after[3] = 1;
        after[8..16].fill(2);
        after[39] = 3;
        let mut to = [0xAAu8; 40];
        // SAFETY: `to` is 40 bytes, apart from both slices.
        let n = unsafe { store_changed(to.as_mut_ptr(), Some(&before), &after) };
        assert_eq!(n, 1 + 8 + 1);
        let mut want = [0xAAu8; 40];
        want[3] = 1;
        want[8..16].fill(2);
        want[39] = 3;
        assert_eq!(to, want);
        // Not known before: all of it.
        // SAFETY: as above.
        let n = unsafe { store_changed(to.as_mut_ptr(), None, &after) };
        assert_eq!((n, to), (40, after));
    }
}
