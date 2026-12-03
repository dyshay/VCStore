//! A census of the GPU events `mem` does not model yet (issue #175): how often the title
//! uses each and when it first did, for the run's log. Log-only: nothing reads these
//! counts to decide anything.
//!
//! - **GPU-only page remaps**: a queue's page-mapping copies, clears and batches (the
//!   console changes the GPU's page tables at the copy's place on the queue and leaves the
//!   CPU's as they are), and the queue's tile-mapping updates and copies of reserved
//!   resources. `vcs-device` notes them as the title calls them.
//! - **Labels inside a segment**: value writes followed, in their list, by more work
//!   before the next memory wait. The graph lands every label at the end of its segment,
//!   later than the console would write such a label.
//! - **Top-of-pipe and end-of-stage writes, and clock values**: value writes by timing,
//!   and those whose value is a GPU or system clock reading; timestamp queries ended and
//!   resolved.
//!
//! Label counts are taken when a list is built, which is at each submission of it (a list
//! executed again counts again; one executed before its close counts what it held each
//! time). Every count is for the whole run.

use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// What the census counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Event {
    /// A queue's page-mapping copy (one destination).
    PageCopy,
    /// A queue's page-mapping copy of several destinations at once.
    PageBatch,
    /// A queue's page-mapping clear (one range unmapped).
    PageClear,
    /// Ranges of the copies above (a clear is one).
    PageRange,
    /// 64 KiB pages the copies above changed (unmapped ones included, skipped ones not).
    PageChanged,
    /// Copies the console would refuse (nothing changed).
    PageRefused,
    /// A queue's tile-mapping update of a reserved resource.
    TileUpdate,
    /// A queue's tile-mapping copy between reserved resources.
    TileCopy,
    /// Bottom-of-pipe value writes.
    LabelBottom,
    /// Top-of-pipe value writes.
    LabelTop,
    /// End-of-stage value writes.
    LabelEndOfStage,
    /// Value writes with more work after them in their segment.
    LabelInside,
    /// Value writes of the GPU's clock (resolved timestamp queries among them).
    ClockGpu,
    /// Value writes of the system clock.
    ClockSystem,
    /// Timestamp queries ended (the title asks for a clock reading there).
    TimestampEnded,
    /// Timestamp queries resolved into a buffer.
    TimestampResolved,
}

impl Event {
    pub const ALL: [Self; 16] = [
        Self::PageCopy,
        Self::PageBatch,
        Self::PageClear,
        Self::PageRange,
        Self::PageChanged,
        Self::PageRefused,
        Self::TileUpdate,
        Self::TileCopy,
        Self::LabelBottom,
        Self::LabelTop,
        Self::LabelEndOfStage,
        Self::LabelInside,
        Self::ClockGpu,
        Self::ClockSystem,
        Self::TimestampEnded,
        Self::TimestampResolved,
    ];

    /// The name in the log line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PageCopy => "page_copies",
            Self::PageBatch => "page_batches",
            Self::PageClear => "page_clears",
            Self::PageRange => "page_ranges",
            Self::PageChanged => "pages_changed",
            Self::PageRefused => "page_copies_refused",
            Self::TileUpdate => "tile_updates",
            Self::TileCopy => "tile_copies",
            Self::LabelBottom => "labels_bottom",
            Self::LabelTop => "labels_top",
            Self::LabelEndOfStage => "labels_end_of_stage",
            Self::LabelInside => "labels_inside_segment",
            Self::ClockGpu => "clocks_gpu",
            Self::ClockSystem => "clocks_system",
            Self::TimestampEnded => "timestamp_queries_ended",
            Self::TimestampResolved => "timestamps_resolved",
        }
    }
}

const N: usize = Event::ALL.len();

/// Counts and first-seen times of each [`Event`].
pub struct Tally {
    counts: [AtomicU64; N],
    /// Milliseconds from the epoch to the first event, plus one (0: none yet).
    first: [AtomicU64; N],
}

impl Default for Tally {
    fn default() -> Self {
        Self::new()
    }
}

impl Tally {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; N],
            first: [const { AtomicU64::new(0) }; N],
        }
    }

    /// Adds `n` events of `event`, `at_ms` after the epoch.
    pub fn add_at(&self, event: Event, n: u64, at_ms: u64) {
        if n == 0 {
            return;
        }
        let i = event as usize;
        self.counts[i].fetch_add(n, Ordering::Relaxed);
        if self.first[i].load(Ordering::Relaxed) == 0 {
            let _ = self.first[i].compare_exchange(0, at_ms.saturating_add(1), Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    /// What was counted so far.
    #[must_use]
    pub fn snapshot(&self) -> Census {
        let mut c = Census::default();
        for i in 0..N {
            c.counts[i] = self.counts[i].load(Ordering::Relaxed);
            c.first_ms[i] = self.first[i].load(Ordering::Relaxed).checked_sub(1);
        }
        c
    }
}

/// The census at one time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    counts: [u64; N],
    /// Milliseconds from the epoch to the first of each.
    first_ms: [Option<u64>; N],
}

impl Census {
    #[must_use]
    pub const fn count(&self, event: Event) -> u64 {
        self.counts[event as usize]
    }

    #[must_use]
    pub const fn first_ms(&self, event: Event) -> Option<u64> {
        self.first_ms[event as usize]
    }

    /// Nothing counted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.counts.iter().all(|&n| n == 0)
    }
}

/// `name=count (first at s)` for each event seen, `none` when there is none.
impl fmt::Display for Census {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut any = false;
        for e in Event::ALL {
            let n = self.count(e);
            if n == 0 {
                continue;
            }
            if any {
                f.write_str(", ")?;
            }
            any = true;
            write!(f, "{}={n}", e.name())?;
            if let Some(ms) = self.first_ms(e) {
                write!(f, " (first at {}.{:01} s)", ms / 1000, (ms % 1000) / 100)?;
            }
        }
        if !any {
            f.write_str("none")?;
        }
        Ok(())
    }
}

static EPOCH: OnceLock<Instant> = OnceLock::new();
static RUN: Tally = Tally::new();

/// Starts the run's clock for first-seen times (the first event starts it otherwise).
pub fn start() {
    let _ = EPOCH.get_or_init(Instant::now);
}

fn now_ms() -> u64 {
    u64::try_from(EPOCH.get_or_init(Instant::now).elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Adds `n` events of `event` to the run's census.
pub fn note(event: Event, n: u64) {
    if n > 0 {
        RUN.add_at(event, n, now_ms());
    }
}

/// The run's census so far.
#[must_use]
pub fn census() -> Census {
    RUN.snapshot()
}

/// The label counts of one built list into the run's census.
pub fn note_build(c: &crate::build::Counters) {
    note(Event::LabelBottom, u64::from(c.labels_bottom));
    note(Event::LabelTop, u64::from(c.labels_top));
    note(Event::LabelEndOfStage, u64::from(c.labels_end_of_stage));
    note(Event::LabelInside, u64::from(c.labels_inside));
    note(Event::ClockGpu, u64::from(c.clocks_gpu));
    note(Event::ClockSystem, u64::from(c.clocks_system));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_add_up_and_the_first_time_stays() {
        let t = Tally::new();
        assert!(t.snapshot().is_empty());
        assert_eq!(t.snapshot().to_string(), "none");
        t.add_at(Event::LabelTop, 2, 1500);
        t.add_at(Event::LabelTop, 3, 9000);
        t.add_at(Event::PageCopy, 0, 10);
        let c = t.snapshot();
        assert_eq!(c.count(Event::LabelTop), 5);
        assert_eq!(c.first_ms(Event::LabelTop), Some(1500));
        assert_eq!(c.count(Event::PageCopy), 0, "no events, no first time");
        assert_eq!(c.first_ms(Event::PageCopy), None);
        assert_eq!(c.to_string(), "labels_top=5 (first at 1.5 s)");
    }

    #[test]
    fn a_first_event_at_the_epoch_is_kept() {
        let t = Tally::new();
        t.add_at(Event::ClockGpu, 1, 0);
        t.add_at(Event::PageClear, 1, 61_234);
        assert_eq!(t.snapshot().first_ms(Event::ClockGpu), Some(0));
        assert_eq!(t.snapshot().to_string(), "page_clears=1 (first at 61.2 s), clocks_gpu=1 (first at 0.0 s)");
    }

    #[test]
    fn names_are_distinct() {
        let mut names: Vec<_> = Event::ALL.iter().map(|e| e.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), N);
        assert!(Event::ALL.iter().enumerate().all(|(i, e)| *e as usize == i));
    }
}
