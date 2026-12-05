//! How much of a submission's memory work is done again for memory that did not change,
//! counted with no lock for the run's 5-second line. It changes nothing.
//!
//! Every submission resolves its spans to the memory behind them, tells the card of their
//! views, has the bridge cut them to what `mem` maps, and brings each 64 KiB block they
//! touch up to date ([`ClassMem`]'s block sync). This sorts that work by why it was needed:
//!
//! - **Blocks looked at**, by the first reason that holds: the block's first look; a block
//!   with no write-watch (made stale whole, looked at as now whatever else is done); a
//!   write seen since its last look (write-watch found one, or a fault or the kernel told
//!   of one); one of our guards faulted on it; something landed in it; its look changes
//!   its phase, its guard or its streak; or **none of these**: a look that changed
//!   nothing and that a per-block stamp of "written since" could have skipped.
//! - **Spans resolved, views shown, spans cut to mapped memory**, by whether the same
//!   addresses were resolved (shown) before with no change of mapping, protection,
//!   attributes or lock over them since (**unchanged**), were seen before but such a
//!   change touched them or the span grew (**changed**), or never (**first time**).
//!   The bridge's cut also counts the spans its epoch memo set apart without asking.
//! - **Blocks skipped as steady** ([`crate::Config::block_stamps`]): not looked at, as a
//!   look would have changed nothing.
//! - **Changes of mapping** (each raises `mem`'s map generation, which drops what the
//!   epoch found and the bridge's memo of mapped ranges), by cause, and how many of them
//!   dropped findings of the epoch.
//!
//! [`ClassMem`]: crate::ClassMem

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Why a block was looked at (the first that holds, in this order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookReason {
    /// The block's first look (or its first since its memory was forgotten).
    First,
    /// No write-watch there, or copied at every use: made stale whole.
    Unwatched,
    /// A write since its last look: write-watch found one, or a fault or the kernel told.
    Written,
    /// One of our guards on it faulted since its last look.
    Faulted,
    /// Something landed in it since its last look.
    LandedIn,
    /// Its look changed its phase, its guard or its streak.
    PhaseDue,
    /// None of these: the look changed nothing.
    Nothing,
}

impl LookReason {
    pub const COUNT: usize = 7;
}

const LOOK_NAMES: [&str; LookReason::COUNT] =
    ["first look", "no write-watch", "written since", "faulted", "landed in", "phase due", "none of these"];

/// Whether a span (or view) was seen before, unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanSeen {
    /// Never seen.
    First,
    /// Seen, but a change of mapping, protection, attributes or lock touched it since, or
    /// it grew.
    Changed,
    /// Seen whole, nothing changed over it since.
    Unchanged,
}

impl SpanSeen {
    pub const COUNT: usize = 3;
}

/// Which work a span is counted for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanUse {
    /// Resolved to the memory behind it (`mem`'s submit).
    Resolved,
    /// A view the card was told of (`mem`'s submit, after the epoch's own memo).
    Shown,
    /// Asked whether `mem` maps it (the bridge's cut, after its epoch memo).
    Cut,
}

impl SpanUse {
    pub const COUNT: usize = 3;
}

const USE_NAMES: [&str; SpanUse::COUNT] = ["spans resolved", "views shown", "spans cut to mapped memory"];

/// What raised `mem`'s map generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// Pages or a view mapped.
    Map,
    /// Unmapped, freed or released.
    Unmap,
    /// Private memory allocated.
    Allocate,
    /// The title's protection changed.
    Protect,
    /// Attributes set.
    Attributes,
    /// The HLE took a lock.
    Lock,
    /// Memory forgotten (its blocks or its whole backing).
    Forget,
}

impl Change {
    pub const COUNT: usize = 7;
}

const CHANGE_NAMES: [&str; Change::COUNT] = ["map", "unmap", "allocate", "protection", "attributes", "lock", "forget"];

/// [`LookReason`] × (count, ns).
static LOOKS: [[AtomicU64; 2]; LookReason::COUNT] = [const { [const { AtomicU64::new(0) }; 2] }; LookReason::COUNT];
/// [`SpanUse`] × [`SpanSeen`].
static SPANS: [[AtomicU64; SpanSeen::COUNT]; SpanUse::COUNT] =
    [const { [const { AtomicU64::new(0) }; SpanSeen::COUNT] }; SpanUse::COUNT];
/// Steady blocks not looked at.
static SKIPPED: AtomicU64 = AtomicU64::new(0);
/// Spans the bridge's epoch memo set apart, not asked.
static SET_APART: AtomicU64 = AtomicU64::new(0);
/// [`Change`] counts, and the changes that dropped findings of the epoch.
static CHANGES: [AtomicU64; Change::COUNT] = [const { AtomicU64::new(0) }; Change::COUNT];
static DROPPED: AtomicU64 = AtomicU64::new(0);

fn ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// A block was looked at for `reason`, taking `took`.
pub fn look(reason: LookReason, took: Duration) {
    let l = &LOOKS[reason as usize];
    l[0].fetch_add(1, Ordering::Relaxed);
    l[1].fetch_add(ns(took), Ordering::Relaxed);
}

/// `n` steady blocks were not looked at.
pub fn skipped_steady(n: u64) {
    SKIPPED.fetch_add(n, Ordering::Relaxed);
}

/// Spans counted for `work`, by [`SpanSeen`].
pub fn spans(work: SpanUse, by_seen: [u64; SpanSeen::COUNT]) {
    for (a, n) in SPANS[work as usize].iter().zip(by_seen) {
        if n > 0 {
            a.fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// `n` spans the bridge's epoch memo set apart.
pub fn set_apart(n: u64) {
    if n > 0 {
        SET_APART.fetch_add(n, Ordering::Relaxed);
    }
}

/// The map generation was raised by `cause`; `dropped`: the epoch had findings then.
pub fn change(cause: Change, dropped: bool) {
    CHANGES[cause as usize].fetch_add(1, Ordering::Relaxed);
    if dropped {
        DROPPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// The counts since the last [`take`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnchangedCounts {
    /// Blocks looked at and their time, by [`LookReason`].
    pub looks: [(u64, Duration); LookReason::COUNT],
    /// Steady blocks not looked at.
    pub skipped: u64,
    /// By [`SpanUse`], then [`SpanSeen`].
    pub spans: [[u64; SpanSeen::COUNT]; SpanUse::COUNT],
    pub set_apart: u64,
    /// By [`Change`].
    pub changes: [u64; Change::COUNT],
    pub dropped: u64,
}

/// The counts since the last call, reset.
#[must_use]
pub fn take() -> UnchangedCounts {
    let n = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    UnchangedCounts {
        looks: std::array::from_fn(|i| (n(&LOOKS[i][0]), Duration::from_nanos(n(&LOOKS[i][1])))),
        skipped: n(&SKIPPED),
        spans: std::array::from_fn(|u| std::array::from_fn(|s| n(&SPANS[u][s]))),
        set_apart: n(&SET_APART),
        changes: std::array::from_fn(|i| n(&CHANGES[i])),
        dropped: n(&DROPPED),
    }
}

impl UnchangedCounts {
    /// The plain-words line for the run's log.
    #[must_use]
    pub fn line(&self) -> String {
        use std::fmt::Write as _;
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let looked: u64 = self.looks.iter().map(|l| l.0).sum();
        let took: Duration = self.looks.iter().map(|l| l.1).sum();
        let mut out = format!("unchanged memory in the last 5 s: 64 KiB blocks looked at {looked} ({:.0} ms):", ms(took));
        for (i, (name, (n, d))) in LOOK_NAMES.iter().zip(self.looks).enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            let _ = write!(out, "{sep}{name} {n} ({:.0} ms)", ms(d));
        }
        let _ = write!(out, "; skipped as steady {}", self.skipped);
        for (name, [first, changed, unchanged]) in USE_NAMES.iter().zip(self.spans) {
            let _ = write!(out, "; {name}: first time {first}, changed {changed}, unchanged {unchanged}");
        }
        let _ = write!(out, ", set apart by the epoch's memo {}", self.set_apart);
        let changes: u64 = self.changes.iter().sum();
        let _ = write!(out, "; mapping changes {changes} (");
        for (i, (name, n)) in CHANGE_NAMES.iter().zip(self.changes).enumerate() {
            let sep = if i == 0 { "" } else { ", " };
            let _ = write!(out, "{sep}{name} {n}");
        }
        let _ = write!(out, "), {} of them dropping the epoch's findings", self.dropped);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_each_reason_apart() {
        let mut c = UnchangedCounts::default();
        c.looks[LookReason::Written as usize] = (2, Duration::from_millis(3));
        c.looks[LookReason::Nothing as usize] = (100, Duration::from_millis(40));
        c.spans[SpanUse::Resolved as usize] = [1, 2, 3];
        c.spans[SpanUse::Shown as usize] = [4, 5, 6];
        c.spans[SpanUse::Cut as usize] = [7, 8, 9];
        c.set_apart = 10;
        c.skipped = 11;
        c.changes[Change::Protect as usize] = 4;
        c.changes[Change::Lock as usize] = 1;
        c.dropped = 2;
        assert_eq!(
            c.line(),
            concat!(
                "unchanged memory in the last 5 s: 64 KiB blocks looked at 102 (43 ms): ",
                "first look 0 (0 ms), no write-watch 0 (0 ms), written since 2 (3 ms), faulted 0 (0 ms), ",
                "landed in 0 (0 ms), phase due 0 (0 ms), none of these 100 (40 ms); skipped as steady 11; ",
                "spans resolved: first time 1, changed 2, unchanged 3; ",
                "views shown: first time 4, changed 5, unchanged 6; ",
                "spans cut to mapped memory: first time 7, changed 8, unchanged 9, set apart by the epoch's memo 10; ",
                "mapping changes 5 (map 0, unmap 0, allocate 0, protection 4, attributes 0, lock 1, forget 0), ",
                "2 of them dropping the epoch's findings"
            )
        );
    }
}
