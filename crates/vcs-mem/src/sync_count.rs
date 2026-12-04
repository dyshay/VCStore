//! How often `mem` brings its view of title memory up to date for the card, and what that
//! costs, counted with no lock for the run's 5-second line.
//!
//! Every submission to `mem` is a memory synchronisation: its spans resolved, the card told
//! of their views, every 64 KiB block they touch brought up to date ([`ClassMem`]'s block
//! sync: a write-watch question, a guard, or the block made stale whole), then what is not
//! fresh copied in. The back end makes one per segment of the title's work and one per
//! label alone. This counts both kinds apart, with the time each holds `mem`'s core lock
//! and the time the back end's bridge spends on it (which holds its own lock over the core
//! calls), and the blocks looked at: how many were found written, how many were made stale
//! without knowing (no write-watch there), and how many were left to the look their epoch
//! already made (`VCSTORE_EPOCH_SYNC`, [`crate::Config::epoch_sync`]).
//!
//! [`ClassMem`]: crate::ClassMem

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// What a submission to `mem` carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitKind {
    /// It names title memory: reads, writes, or ranges a shader may write.
    Work,
    /// It names none: labels alone (or nothing but its fence).
    LabelsOnly,
}

impl SubmitKind {
    /// The kind of a submission with these spans.
    #[must_use]
    pub const fn of(names_memory: bool) -> Self {
        if names_memory { Self::Work } else { Self::LabelsOnly }
    }
}

/// [`SubmitKind`] × (count, core ns, bridge ns).
static SUBMITS: [[AtomicU64; 3]; 2] = [const { [const { AtomicU64::new(0) }; 3] }; 2];
/// Blocks looked at, found written, made stale unread, left to their epoch's look.
static BLOCKS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Epochs `mem` was told of.
static EPOCHS: AtomicU64 = AtomicU64::new(0);

fn ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// A submission of `kind` held `mem`'s core lock for `took` (counted once per submission).
pub fn core(kind: SubmitKind, took: Duration) {
    let s = &SUBMITS[kind as usize];
    s[0].fetch_add(1, Ordering::Relaxed);
    s[1].fetch_add(ns(took), Ordering::Relaxed);
}

/// The back end's bridge spent `took` on a submission of `kind` (its cuts and the core call).
pub fn bridge(kind: SubmitKind, took: Duration) {
    SUBMITS[kind as usize][2].fetch_add(ns(took), Ordering::Relaxed);
}

/// What one block sync found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockLook {
    /// Looked at; no write found (or none to look for: guarded, cold).
    Clean,
    /// Write-watch found a write since the last look.
    Written,
    /// Made stale whole without asking (no write-watch there, or copied at every use).
    StaleUnread,
}

/// A block sync was made.
pub fn block(look: BlockLook) {
    BLOCKS[0].fetch_add(1, Ordering::Relaxed);
    match look {
        BlockLook::Clean => {}
        BlockLook::Written => {
            BLOCKS[1].fetch_add(1, Ordering::Relaxed);
        }
        BlockLook::StaleUnread => {
            BLOCKS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// `n` blocks a submission touches were not looked at again: their epoch looked already.
pub fn blocks_left(n: u64) {
    BLOCKS[3].fetch_add(n, Ordering::Relaxed);
}

/// `mem` was told an epoch began.
pub fn epoch() {
    EPOCHS.fetch_add(1, Ordering::Relaxed);
}

/// The counts since the last [`take`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncCounts {
    /// Submissions naming title memory, their core-lock time and their bridge time.
    pub work: u64,
    pub work_core: Duration,
    pub work_bridge: Duration,
    /// Submissions naming none (labels alone), the same.
    pub labels: u64,
    pub labels_core: Duration,
    pub labels_bridge: Duration,
    /// 64 KiB blocks looked at, of which found written and made stale unread.
    pub blocks: u64,
    pub blocks_written: u64,
    pub blocks_stale_unread: u64,
    /// Blocks named again in an epoch that already looked at them, not looked at again.
    pub blocks_left: u64,
    /// Epochs begun.
    pub epochs: u64,
}

/// The counts since the last call, reset.
#[must_use]
pub fn take() -> SyncCounts {
    let d = |a: &AtomicU64| Duration::from_nanos(a.swap(0, Ordering::Relaxed));
    let n = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let [w, l] = &SUBMITS;
    SyncCounts {
        work: n(&w[0]),
        work_core: d(&w[1]),
        work_bridge: d(&w[2]),
        labels: n(&l[0]),
        labels_core: d(&l[1]),
        labels_bridge: d(&l[2]),
        blocks: n(&BLOCKS[0]),
        blocks_written: n(&BLOCKS[1]),
        blocks_stale_unread: n(&BLOCKS[2]),
        blocks_left: n(&BLOCKS[3]),
        epochs: n(&EPOCHS),
    }
}

impl SyncCounts {
    /// The plain-words line for the run's log; `epoch_sync`: whether the switch is on.
    #[must_use]
    pub fn line(&self, epoch_sync: bool) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        format!(
            "mem synchronisations in the last 5 s: {} submissions with work ({:.0} ms under mem's lock, {:.0} ms in the bridge), {} labels alone ({:.0} ms under mem's lock, {:.0} ms in the bridge); 64 KiB blocks looked at {}, found written {}, made stale unread {}, left to their epoch's look {}; epochs {}{}",
            self.work,
            ms(self.work_core),
            ms(self.work_bridge),
            self.labels,
            ms(self.labels_core),
            ms(self.labels_bridge),
            self.blocks,
            self.blocks_written,
            self.blocks_stale_unread,
            self.blocks_left,
            self.epochs,
            if epoch_sync { " (one synchronisation per epoch, VCSTORE_EPOCH_SYNC=1)" } else { " (VCSTORE_EPOCH_SYNC off: one per submission)" }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_each_kind_apart() {
        let c = SyncCounts {
            work: 3,
            work_core: Duration::from_millis(4),
            work_bridge: Duration::from_millis(6),
            labels: 2,
            blocks: 10,
            blocks_written: 1,
            blocks_stale_unread: 2,
            epochs: 1,
            ..SyncCounts::default()
        };
        assert_eq!(
            c.line(false),
            "mem synchronisations in the last 5 s: 3 submissions with work (4 ms under mem's lock, 6 ms in the bridge), 2 labels alone (0 ms under mem's lock, 0 ms in the bridge); 64 KiB blocks looked at 10, found written 1, made stale unread 2, left to their epoch's look 0; epochs 1 (VCSTORE_EPOCH_SYNC off: one per submission)"
        );
    }
}
