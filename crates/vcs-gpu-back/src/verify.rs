//! For `VCSTORE_TRACE_ADDR` (a diagnostic): whether the table entries a traced work's
//! programs write through still hold, when the work's submission has passed on the
//! card, the words they held when the work was encoded.
//!
//! The title may rewrite a descriptor only once the work that uses it is done. A table
//! past the title heap's direct region is made on the host from the title's words as
//! they are when the work is recorded; one in the direct region is placed by the check
//! before its submission. If an entry's words have changed by the time the submission
//! passes, the title wrote them while the work was still to run: it took the work for
//! done earlier than we ran it (or reuses the table by a count of frames), and the work
//! may have run through other views than the title meant.
//!
//! The encoder notes the entries of a segment's traced works ([`note`]), the backend
//! gives them their submission ([`submitted`]), the lander compares when it passes
//! ([`passed`]). Words are the title's data: they go to the run's log only.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use vcs_graph::SegmentId;

/// Bytes of a table entry.
pub const ENTRY: usize = 32;
/// Entries kept at most (encoded and not yet passed).
const KEPT: usize = 1 << 16;
/// Lines logged over a run.
const LINES: u64 = 2000;

type Entries = Vec<(u64, [u8; ENTRY])>;

#[derive(Default)]
struct State {
    encoded: HashMap<SegmentId, Entries>,
    submitted: HashMap<u64, Entries>,
    kept: usize,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
static SAME: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);
static UNREAD: AtomicU64 = AtomicU64::new(0);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    f(STATE.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_with(State::default))
}

/// A traced work of `segment` writes through the table entry at title address `at`,
/// which holds `words` now.
pub fn note(segment: SegmentId, at: u64, words: [u8; ENTRY]) {
    with(|s| {
        if s.kept < KEPT {
            s.kept += 1;
            s.encoded.entry(segment).or_default().push((at, words));
        }
    });
}

/// `segment` goes to the card as submission `seq`.
pub fn submitted(segment: SegmentId, seq: u64) {
    with(|s| {
        if let Some(e) = s.encoded.remove(&segment) {
            s.submitted.entry(seq).or_default().extend(e);
        }
    });
}

/// Submission `seq` passed: its entries are read again (`read`: the title's bytes at an
/// address now, false if it cannot) and compared.
pub fn passed(seq: u64, read: impl Fn(u64, &mut [u8]) -> bool) {
    let Some(entries) = with(|s| {
        let e = s.submitted.remove(&seq);
        if let Some(e) = &e {
            s.kept = s.kept.saturating_sub(e.len());
        }
        e
    }) else {
        return;
    };
    for (at, then) in entries {
        let mut now = [0u8; ENTRY];
        if !read(at, &mut now) {
            UNREAD.fetch_add(1, Ordering::Relaxed);
        } else if now == then {
            SAME.fetch_add(1, Ordering::Relaxed);
        } else if CHANGED.fetch_add(1, Ordering::Relaxed) < LINES {
            tracing::warn!(
                seq,
                entry = format_args!("{at:#x}"),
                encoded = format_args!("{:08x?}", dwords(&then)),
                passed = format_args!("{:08x?}", dwords(&now)),
                "table verify: a table entry a traced work writes through changed between its encoding and its submission's pass"
            );
        }
    }
}

/// Entries compared at their submission's pass, over the run: (same, changed, unreadable).
#[must_use]
pub fn counts() -> [u64; 3] {
    [SAME.load(Ordering::Relaxed), CHANGED.load(Ordering::Relaxed), UNREAD.load(Ordering::Relaxed)]
}

fn dwords(b: &[u8; ENTRY]) -> [u32; 8] {
    std::array::from_fn(|i| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_are_compared_when_their_submission_passes() {
        let seg = SegmentId { submission: 900_001, position: 0, part: 0 };
        let before = counts();
        note(seg, 0x1000, [1; ENTRY]);
        note(seg, 0x1020, [2; ENTRY]);
        note(seg, 0x1040, [3; ENTRY]);
        submitted(seg, 900_001);
        // Not this submission: nothing compared.
        passed(900_002, |_, _| panic!("no entry of that submission"));
        passed(900_001, |at, out| match at {
            0x1000 => {
                out.fill(1);
                true
            }
            0x1020 => {
                out.fill(9);
                true
            }
            _ => false,
        });
        let now = counts();
        // (Counted over the process.)
        assert!(now[0] > before[0] && now[1] > before[1] && now[2] > before[2]);
        passed(900_001, |_, _| panic!("taken once"));
    }
}
