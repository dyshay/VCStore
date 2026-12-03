//! `VCSTORE_TABLE_WORDS=1` (off by default; a diagnostic): whether the words of a
//! descriptor-table entry are the same when the encoder reads them as when the title
//! set the table.
//!
//! The title sets a table by its handle; the words of its entries are read later, on a
//! worker, when the work that uses them is encoded. With the switch on, the list call
//! that sets a table keeps the words of the table's first [`SLOTS`] entries (the last
//! [`KEPT`] different values of each), and the encoder asks [`compare`] for each entry a
//! program writes through: the same as at the last set, as at an earlier one only, or
//! unlike any. The run's 5-second line counts them ([`counts`]). Words are the title's
//! data: they go to the run's log, never into the repository.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

/// The switch's name.
pub const SWITCH: &str = "VCSTORE_TABLE_WORDS";
/// Bytes of a table entry.
pub const SLOT: usize = 32;
/// Entries kept from a table's start at each set.
pub const SLOTS: usize = 16;
/// Different values kept per entry.
pub const KEPT: usize = 4;
/// Entries tracked before the store starts over (a bound on its memory).
const TRACKED: usize = 1 << 20;
/// Lines [`tell`] allows per entry.
const TOLD: u8 = 4;

/// Whether the switch is on.
#[must_use]
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var(SWITCH).is_ok_and(|v| v == "1");
        if on {
            tracing::info!("table words: kept at each table set, compared when encoded ({SWITCH})");
        }
        on
    })
}

/// What [`compare`] found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    /// The words the entry had when a table over it was last set.
    Latest,
    /// The words of an earlier set only: the entry was set again since with others.
    Older,
    /// Unlike any kept value: written after the last set (or more than [`KEPT`] ago).
    Unlike,
    /// No table over the entry was set while the switch was on (or past [`SLOTS`]).
    Unrecorded,
}

#[derive(Default)]
struct Entry {
    /// Oldest first.
    kept: Vec<[u8; SLOT]>,
    told: u8,
    last_told: Option<[u8; SLOT]>,
}

/// Entries by their address in title memory.
#[derive(Default)]
pub struct Store {
    entries: HashMap<u64, Entry>,
}

impl Store {
    /// A table was set at `handle`; `words` holds its first entries (whole ones).
    pub fn set(&mut self, handle: u64, words: &[u8]) {
        if self.entries.len() > TRACKED {
            self.entries.clear();
        }
        for (i, slot) in words.as_chunks::<SLOT>().0.iter().enumerate() {
            let e = self.entries.entry(handle + (i * SLOT) as u64).or_default();
            if e.kept.last() == Some(slot) {
                continue;
            }
            if e.kept.len() == KEPT {
                e.kept.remove(0);
            }
            e.kept.push(*slot);
        }
    }

    /// How the entry at `at`, read as `now`, compares with what was kept.
    #[must_use]
    pub fn compare(&self, at: u64, now: &[u8; SLOT]) -> Verdict {
        match self.entries.get(&at).map(|e| e.kept.as_slice()) {
            None | Some([]) => Verdict::Unrecorded,
            Some([.., last]) if last == now => Verdict::Latest,
            Some(kept) if kept.contains(now) => Verdict::Older,
            Some(_) => Verdict::Unlike,
        }
    }

    /// Whether to log the entry at `at` holding `now`: the first [`TOLD`] different
    /// values of each entry.
    pub fn tell(&mut self, at: u64, now: &[u8; SLOT]) -> bool {
        let e = self.entries.entry(at).or_default();
        if e.told >= TOLD || e.last_told.as_ref() == Some(now) {
            return false;
        }
        e.told += 1;
        e.last_told = Some(*now);
        true
    }
}

static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
static COUNTS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

fn store() -> std::sync::MutexGuard<'static, Store> {
    STORE.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

/// The list call's side: a table was set at `handle` with these first entries.
pub fn set(handle: u64, words: &[u8]) {
    store().set(handle, words);
}

/// The encoder's side: compares, counts, and says whether to log this entry's words.
#[must_use]
pub fn compare(at: u64, now: &[u8; SLOT]) -> (Verdict, bool) {
    let mut s = store();
    let v = s.compare(at, now);
    COUNTS[v as usize].fetch_add(1, Ordering::Relaxed);
    let tell = s.tell(at, now);
    (v, tell)
}

/// Entries compared so far: as at the last set, as at an earlier one only, unlike any,
/// never recorded.
#[must_use]
pub fn counts() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| COUNTS[i].load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(n: u8) -> [u8; SLOT] {
        [n; SLOT]
    }

    #[test]
    fn an_entry_compares_with_what_its_sets_kept() {
        let mut s = Store::default();
        assert_eq!(s.compare(0x1000, &words(1)), Verdict::Unrecorded);
        let mut table = Vec::new();
        table.extend_from_slice(&words(1));
        table.extend_from_slice(&words(2));
        s.set(0x1000, &table);
        assert_eq!(s.compare(0x1000, &words(1)), Verdict::Latest);
        assert_eq!(s.compare(0x1020, &words(2)), Verdict::Latest);
        assert_eq!(s.compare(0x1020, &words(9)), Verdict::Unlike, "written after its set");
        assert_eq!(s.compare(0x1040, &words(1)), Verdict::Unrecorded, "past the words kept");
        // A table set one entry further on shows the same entry with other words.
        s.set(0x1020, &words(3));
        assert_eq!(s.compare(0x1020, &words(3)), Verdict::Latest);
        assert_eq!(s.compare(0x1020, &words(2)), Verdict::Older);
        // The same words set again are kept once; only the last few values stay.
        s.set(0x1020, &words(3));
        for n in 4..4 + KEPT as u8 {
            s.set(0x1020, &words(n));
        }
        assert_eq!(s.compare(0x1020, &words(3)), Verdict::Unlike, "dropped: too old");
        assert_eq!(s.compare(0x1020, &words(4)), Verdict::Older);
    }

    #[test]
    fn an_entry_is_told_for_its_first_different_values() {
        let mut s = Store::default();
        assert!(s.tell(0x40, &words(1)));
        assert!(!s.tell(0x40, &words(1)), "the same words again");
        for n in 2..=TOLD {
            assert!(s.tell(0x40, &words(n)));
        }
        assert!(!s.tell(0x40, &words(99)), "enough said of this entry");
        assert!(s.tell(0x60, &words(1)), "another entry");
    }
}
