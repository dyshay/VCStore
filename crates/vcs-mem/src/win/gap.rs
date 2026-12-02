// Moved from vcs-hle, src/modules/xmem.rs (taken from VIctory (GPL-3.0),
// crates/victory-hle/src/modules/xmem.rs at 3126bff1, adapted for VCStore), where it stood
// in until `mem` had a fault handler.
//! The gap of a change of mapping, for the title's other threads.
//!
//! The HLE's `unmap` takes a whole view away and maps what stays of it again, so for that
//! moment pages the title never gave up are not there; on the console they always are. A
//! title thread that touches one then faults: the fault handler ([`super::handler`])
//! makes it wait until the change has ended, and the access is made again. Faults outside
//! a range being changed, and faults of the thread making the change, are not waited out.
//!
//! The lock here is taken by the threads changing mappings (the HLE's) and by the fault
//! handler, never by the submitting thread.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

/// Changes under way.
static OPEN: AtomicUsize = AtomicUsize::new(0);
/// A change's number and the ranges it reaches (`(at, len)` each).
type Open = Vec<(u64, Vec<(usize, usize)>)>;
static RANGES: Mutex<Open> = Mutex::new(Vec::new());
static ENDED: Condvar = Condvar::new();
static NEXT: AtomicUsize = AtomicUsize::new(1);
/// Changes begun so far, counted once each is in [`RANGES`] and [`OPEN`] ([`opened`]).
static BEGUN: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// This thread is making a change: its own faults are not waited out.
    static MINE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A change of `ranges` under way, until dropped.
pub struct Gap(u64);

impl Gap {
    /// Opens a gap over `ranges` (`(at, len)` each) and makes sure the fault handler is
    /// there.
    #[must_use = "the gap closes when this is dropped"]
    pub fn open(ranges: Vec<(usize, usize)>) -> Self {
        super::handler::install();
        let id = NEXT.fetch_add(1, Ordering::Relaxed) as u64;
        RANGES.lock().unwrap_or_else(PoisonError::into_inner).push((id, ranges));
        OPEN.fetch_add(1, Ordering::SeqCst);
        // Counted once the change can be seen, before anything is unmapped: for a fault
        // handler that reads the same [`opened`] before and after its looks, every change
        // begun earlier was there for `wait_out` to see (or had ended with its pages
        // back), and every later one unmaps after the handler asked the OS.
        BEGUN.fetch_add(1, Ordering::SeqCst);
        MINE.set(MINE.get() + 1);
        Self(id)
    }
}

impl Drop for Gap {
    fn drop(&mut self) {
        let mut ranges = RANGES.lock().unwrap_or_else(PoisonError::into_inner);
        ranges.retain(|(id, _)| *id != self.0);
        OPEN.fetch_sub(1, Ordering::SeqCst);
        MINE.set(MINE.get() - 1);
        drop(ranges);
        ENDED.notify_all();
    }
}

fn in_a_gap(ranges: &[(u64, Vec<(usize, usize)>)], at: usize) -> bool {
    ranges
        .iter()
        .flat_map(|(_, r)| r)
        .any(|&(base, len)| (base..base + len).contains(&at))
}

/// How many changes have been opened so far (fault handler: whether one began while it
/// looked).
pub(super) fn opened() -> usize {
    BEGUN.load(Ordering::SeqCst)
}

/// What the handler does with a fault at `at`.
pub(super) enum Seen {
    /// Not in a gap (or this thread's own change).
    Outside,
    /// It was in a gap, which has ended: make the access again.
    Waited,
}

/// Waits out a gap over `at`, if there is one (fault handler).
pub(super) fn wait_out(at: usize) -> Seen {
    if MINE.get() != 0 || OPEN.load(Ordering::SeqCst) == 0 {
        return Seen::Outside;
    }
    let mut ranges = RANGES.lock().unwrap_or_else(PoisonError::into_inner);
    if !in_a_gap(&ranges, at) {
        return Seen::Outside;
    }
    // A change takes milliseconds; the bound only keeps a lost wake-up from hanging the
    // thread.
    while in_a_gap(&ranges, at) {
        ranges = ENDED
            .wait_timeout(ranges, Duration::from_millis(5))
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
    Seen::Waited
}
