//! What landings cost: card bytes written into title memory after a submission passes
//! ([`crate::ClassMem`]'s landing), counted with no lock, for the lander's own log.
//!
//! A landing holds `mem`'s lock, so while one runs, the submitting thread and the
//! title's faults wait. A boot hung on a burst of landings that went page by page (a page
//! under a read-only guard of ours is claimed and opened alone): this says how many
//! landings there were, how many bytes and pages, how many of those pages went one by
//! one, how long the claims waited for a fault handler opening the same page, and how
//! long it all took. One landing over [`SLOW`] is logged at once, with its submission
//! and its range; the lander also logs these totals for each slow retire and each busy
//! second (`vcs_gpu_back::mem_bridge`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::iface::Fence;
use crate::span::PhysSpan;

/// A landing that takes longer is logged on its own.
pub const SLOW: Duration = Duration::from_millis(100);

static LANDS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static NS: AtomicU64 = AtomicU64::new(0);

/// Totals since the process began; differences of two give what happened between.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    /// Landings, their bytes and their time.
    pub lands: u64,
    pub bytes: u64,
    pub ns: u64,
    /// Title writes of ours that went page by page, their pages, the questions to the OS
    /// they asked, the times a claim found a fault handler opening the page, and the time
    /// it waited for it (Windows only; zeros elsewhere).
    pub slow_writes: u64,
    pub slow_pages: u64,
    pub slow_queries: u64,
    pub opening_waits: u64,
    pub opening_ns: u64,
    /// The OS's copies into title memory, and runs and bytes landed through a section's
    /// own window instead (Windows only; zeros elsewhere).
    pub os_writes: u64,
    pub window_runs: u64,
    pub window_bytes: u64,
    /// Pages of title memory landed into, runs given to the title's side, runs written
    /// there with plain stores (`VCSTORE_BULK_LANDING`), and protection changes to open
    /// pages for a landing and close them again (Windows only; zeros elsewhere).
    pub pages: u64,
    pub runs: u64,
    pub plain_runs: u64,
    pub protects: u64,
}

impl Totals {
    /// `self` less `earlier`, field by field.
    #[must_use]
    pub const fn since(&self, earlier: &Self) -> Self {
        Self {
            lands: self.lands.saturating_sub(earlier.lands),
            bytes: self.bytes.saturating_sub(earlier.bytes),
            ns: self.ns.saturating_sub(earlier.ns),
            slow_writes: self.slow_writes.saturating_sub(earlier.slow_writes),
            slow_pages: self.slow_pages.saturating_sub(earlier.slow_pages),
            slow_queries: self.slow_queries.saturating_sub(earlier.slow_queries),
            opening_waits: self.opening_waits.saturating_sub(earlier.opening_waits),
            opening_ns: self.opening_ns.saturating_sub(earlier.opening_ns),
            os_writes: self.os_writes.saturating_sub(earlier.os_writes),
            window_runs: self.window_runs.saturating_sub(earlier.window_runs),
            window_bytes: self.window_bytes.saturating_sub(earlier.window_bytes),
            pages: self.pages.saturating_sub(earlier.pages),
            runs: self.runs.saturating_sub(earlier.runs),
            plain_runs: self.plain_runs.saturating_sub(earlier.plain_runs),
            protects: self.protects.saturating_sub(earlier.protects),
        }
    }

    /// The system calls landings made into title memory: the OS's copies, protection
    /// changes, and questions about a page's protection.
    #[must_use]
    pub const fn syscalls(&self) -> u64 {
        self.os_writes + self.protects + self.slow_queries
    }
}

/// The totals now.
#[must_use]
pub fn totals() -> Totals {
    #[cfg(windows)]
    let [
        slow_writes,
        slow_pages,
        slow_queries,
        opening_waits,
        opening_ns,
        os_writes,
        window_runs,
        window_bytes,
        pages,
        runs,
        plain_runs,
        protects,
    ] = crate::win::title::write_totals();
    #[cfg(not(windows))]
    let [
        slow_writes,
        slow_pages,
        slow_queries,
        opening_waits,
        opening_ns,
        os_writes,
        window_runs,
        window_bytes,
        pages,
        runs,
        plain_runs,
        protects,
    ] = [0u64; 12];
    Totals {
        lands: LANDS.load(Ordering::Relaxed),
        bytes: BYTES.load(Ordering::Relaxed),
        ns: NS.load(Ordering::Relaxed),
        slow_writes,
        slow_pages,
        slow_queries,
        opening_waits,
        opening_ns,
        os_writes,
        window_runs,
        window_bytes,
        pages,
        runs,
        plain_runs,
        protects,
    }
}

/// The totals as the last call took them.
static TAKEN: std::sync::Mutex<Totals> = std::sync::Mutex::new(Totals {
    lands: 0,
    bytes: 0,
    ns: 0,
    slow_writes: 0,
    slow_pages: 0,
    slow_queries: 0,
    opening_waits: 0,
    opening_ns: 0,
    os_writes: 0,
    window_runs: 0,
    window_bytes: 0,
    pages: 0,
    runs: 0,
    plain_runs: 0,
    protects: 0,
});

/// What landed since the last call (the run's 5-second line).
#[must_use]
pub fn take() -> Totals {
    let now = totals();
    let mut taken = TAKEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let d = now.since(&taken);
    *taken = now;
    d
}

/// One landing of `bytes` within `phys` for `fence` is done: `before` are the totals
/// taken as it began.
pub fn landed(fence: Fence, phys: PhysSpan, bytes: u64, before: &Totals, took: Duration) {
    let ns = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
    LANDS.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(bytes, Ordering::Relaxed);
    NS.fetch_add(ns, Ordering::Relaxed);
    if took >= SLOW {
        let d = totals().since(before);
        tracing::warn!(
            fence = fence.0,
            backing = ?phys.backing,
            range = format_args!("{:#x}..{:#x}", phys.span.start, phys.span.end),
            bytes,
            pages = phys.span.len().div_ceil(crate::guard::OS_PAGE),
            page_by_page = d.slow_pages,
            os_questions = d.slow_queries,
            opening_waits = d.opening_waits,
            opening_ms = d.opening_ns / 1_000_000,
            os_writes = d.os_writes,
            window_runs = d.window_runs,
            runs = d.runs,
            plain_runs = d.plain_runs,
            syscalls = d.syscalls(),
            ms = took.as_millis(),
            "a slow landing (mem's lock held throughout)"
        );
    }
}

/// What one target of a retired submission changed: its range, how many changed runs and
/// bytes the card left there, how many of them landed, stayed on the card, and in which
/// class, and whether the encoder named the write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetNote {
    pub fence: u64,
    pub phys: PhysSpan,
    pub named: bool,
    pub runs: u64,
    pub bytes: u64,
    /// Runs landed, by class (`C`, `G`, `S`, ...: [`crate::Class`]'s `Debug`), and runs
    /// left on the card.
    pub landed: Vec<(String, u64)>,
    pub left: u64,
    /// Microseconds for the target: all of it, sorting its runs by class, and landing
    /// them; runs landed through a section's window, the OS's copies, and inserts into
    /// the fresh map, while landing them.
    pub us: u64,
    pub sort_us: u64,
    pub land_us: u64,
    pub window_runs: u64,
    pub os_writes: u64,
    pub fresh_inserts: u64,
}

static NOTES: std::sync::Mutex<Vec<TargetNote>> = std::sync::Mutex::new(Vec::new());

/// A retire begins: the notes of the last one are dropped.
pub fn begin_retire() {
    NOTES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
}

/// A target of the retire being landed changed `note.runs` runs.
pub fn note_target(note: TargetNote) {
    NOTES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(note);
}

/// The retire's targets that took the longest (then with the most runs), most first
/// (`most` of them), for the log of a slow retire.
#[must_use]
pub fn top_targets(most: usize) -> Vec<TargetNote> {
    let mut v = std::mem::take(&mut *NOTES.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    v.sort_by_key(|n| std::cmp::Reverse((n.us, n.runs)));
    v.truncate(most);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::span::{Backing, Span};

    #[test]
    fn landings_are_counted_and_differences_of_totals_say_what_came_between() {
        let before = totals();
        let phys = PhysSpan::new(Backing::Section(9), Span::new(0x1000, 0x3000));
        landed(Fence(7), phys, 0x2000, &before, Duration::from_millis(3));
        landed(Fence(8), phys, 0x2000, &before, SLOW);
        let d = totals().since(&before);
        // Other tests land meanwhile: at least ours.
        assert!(d.lands >= 2 && d.bytes >= 0x4000 && d.ns >= 103_000_000, "{d:?}");
        assert_eq!(Totals::default().since(&d), Totals::default(), "never below zero");
    }
}
