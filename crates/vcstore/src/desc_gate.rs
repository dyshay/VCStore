//! Which submissions `desc` checks the title's view heaps for ([`crate::descs`]).
//!
//! The console's rule: what a submitted work's descriptors hold is written before its
//! submission and left alone until the work has run. A check reads what was written
//! since the last check (not since the last submission), so a check before a work's
//! host submission (which is after the title's own submission of it) sees what it reads.
//!
//! **Labels are never checked.** A label submission (a label, or a title fence the title
//! reads in memory) carries no list: it draws nothing and reads no view, so the views a
//! check would place are read by no work of it. The next submission with work checks
//! before it goes to the card and sees every write made since. A label goes to `mem` as
//! before: its fence and the value it lands are all it needs.
//!
//! **One check per epoch** (`VCSTORE_DESC_EPOCH=1`, off by default; being measured).
//! The graph begins an epoch when the title's calls are pushed and when a memory wait
//! the CPU path follows is met (`vcs_graph::Queues::epoch`): every work submitted in an
//! epoch was submitted by the title before the epoch began and is behind no CPU wait met
//! since, so its descriptors were written when the epoch began. The first submission
//! with work in an epoch checks; the others do not. Our own changes a check must place
//! before a later work of the same epoch (a slot found written through by a shader while
//! that work was recorded, a heap made or released) make the next submission check
//! again ([`CheckGate::again`]). Off, every submission with work checks.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use vcs_gpu_back::MemUse;
use vcs_graph::WriteLabel;

/// Whether a submission is a label alone: labels and no work (no list, no memory, no
/// tables). Segments and compositions are submitted with no labels.
#[must_use]
pub fn label_only(memory: &MemUse, labels: &[WriteLabel]) -> bool {
    !labels.is_empty() && memory.is_empty() && memory.tables.is_empty()
}

/// `VCSTORE_DESC_EPOCH=1`: one check per epoch (module documentation). Off by default;
/// being measured.
fn epochs_on() -> bool {
    std::env::var_os("VCSTORE_DESC_EPOCH").is_some_and(|v| v == "1")
}

/// The gate before `desc`'s check, with its counters for the 5-second line.
pub struct CheckGate {
    /// One check per epoch.
    epochs: bool,
    /// A check is due at the next submission with work (epochs on).
    due: AtomicBool,
    /// Label submissions, not checked.
    labels: AtomicU64,
    /// Submissions with work: checked, and left to their epoch's check.
    checked: AtomicU64,
    skipped: AtomicU64,
    /// Epochs begun.
    begun: AtomicU64,
}

impl Default for CheckGate {
    fn default() -> Self {
        Self::new(epochs_on())
    }
}

impl CheckGate {
    #[must_use]
    pub fn new(epochs: bool) -> Self {
        if epochs {
            tracing::info!("desc: one check per epoch (VCSTORE_DESC_EPOCH=1)");
        }
        Self {
            epochs,
            due: AtomicBool::new(true),
            labels: AtomicU64::new(0),
            checked: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            begun: AtomicU64::new(0),
        }
    }

    /// Whether the submission (`label_only`: a label alone) is checked; counted.
    pub fn should_check(&self, label_only: bool) -> bool {
        if label_only {
            self.labels.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if !self.epochs || self.due.swap(false, Ordering::AcqRel) {
            self.checked.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            self.skipped.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// An epoch begins: the next submission with work checks.
    pub fn epoch(&self) {
        self.begun.fetch_add(1, Ordering::Relaxed);
        self.due.store(true, Ordering::Release);
    }

    /// Something of ours a check must place changed (after it was made): the next
    /// submission with work checks.
    pub fn again(&self) {
        self.due.store(true, Ordering::Release);
    }

    /// The counters since the last call, for the 5-second line.
    pub fn take_line(&self) -> String {
        let labels = self.labels.swap(0, Ordering::Relaxed);
        let checked = self.checked.swap(0, Ordering::Relaxed);
        let skipped = self.skipped.swap(0, Ordering::Relaxed);
        let begun = self.begun.swap(0, Ordering::Relaxed);
        let per = if checked == 0 { 0.0 } else { (checked + skipped) as f64 / checked as f64 };
        format!(
            "submissions in the last 5 s: labels {labels} (not checked), with work {} (checked {checked}, left to their epoch's check {skipped}; {per:.1} per check), epochs {begun}{}",
            checked + skipped,
            if self.epochs { "" } else { " (VCSTORE_DESC_EPOCH off: every one checked)" }
        )
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Width;
    use vcs_mem::Span;

    use super::*;

    fn label() -> WriteLabel {
        WriteLabel::set(0x1000, Width::W64, 7)
    }

    #[test]
    fn a_label_alone_is_label_only_and_work_is_not() {
        assert!(label_only(&MemUse::default(), &[label()]));
        // A segment: no labels.
        assert!(!label_only(&MemUse::default(), &[]));
        let reads = MemUse { reads: vec![Span::new(0, 16)], ..MemUse::default() };
        assert!(!label_only(&reads, &[]));
        // Labels with memory or tables (never made today) are checked, to be safe.
        assert!(!label_only(&reads, &[label()]));
        let tables = MemUse { tables: vec![3], ..MemUse::default() };
        assert!(!label_only(&tables, &[label()]));
    }

    #[test]
    fn labels_are_not_checked_and_without_epochs_all_work_is() {
        let g = CheckGate::new(false);
        assert!(!g.should_check(true));
        assert!(!g.should_check(true));
        assert!(g.should_check(false));
        g.epoch();
        assert!(g.should_check(false));
        assert!(g.should_check(false));
        assert_eq!(
            g.take_line(),
            "submissions in the last 5 s: labels 2 (not checked), with work 3 (checked 3, left to their epoch's check 0; 1.0 per check), epochs 1 (VCSTORE_DESC_EPOCH off: every one checked)"
        );
        assert!(g.take_line().starts_with("submissions in the last 5 s: labels 0 (not checked), with work 0"));
    }

    #[test]
    fn with_epochs_the_first_work_of_each_epoch_checks() {
        let g = CheckGate::new(true);
        // The first submission ever checks.
        assert!(g.should_check(false));
        assert!(!g.should_check(false));
        assert!(!g.should_check(true));
        g.epoch();
        // A label does not use up the epoch's check.
        assert!(!g.should_check(true));
        assert!(g.should_check(false));
        assert!(!g.should_check(false));
        // A change of ours: the next one checks again, once.
        g.again();
        assert!(g.should_check(false));
        assert!(!g.should_check(false));
        assert_eq!(
            g.take_line(),
            "submissions in the last 5 s: labels 2 (not checked), with work 6 (checked 3, left to their epoch's check 3; 2.0 per check), epochs 1"
        );
    }
}
