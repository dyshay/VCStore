//! Which submissions `desc` checks the title's view heaps for ([`crate::descs`]).
//!
//! **Labels are never checked.** A label submission (a label, or a title fence the title
//! reads in memory) carries no list: it draws nothing and reads no view, so the views a
//! check would place are read by no work of it. The next submission that has work checks
//! before it goes to the card, and sees every write made since (the check reads what was
//! written since the last check, not since the last submission), so leaving labels out
//! changes what no work reads. A label goes to `mem` as before: its fence and the value it
//! lands are all it needs.
//!
//! The console's rule: what a submitted work's descriptors hold is written before its
//! submission and left alone until the work has run. So a check before a work's
//! host submission (which is after the title's own submission of it) sees what it reads.

use std::sync::atomic::{AtomicU64, Ordering};

use vcs_gpu_back::MemUse;
use vcs_graph::WriteLabel;

/// Whether a submission is a label alone: labels and no work (no list, no memory, no
/// tables). Segments and compositions are submitted with no labels.
#[must_use]
pub fn label_only(memory: &MemUse, labels: &[WriteLabel]) -> bool {
    !labels.is_empty() && memory.is_empty() && memory.tables.is_empty()
}

/// The gate before `desc`'s check, with its counters for the 5-second line.
#[derive(Default)]
pub struct CheckGate {
    /// Label submissions, not checked.
    labels: AtomicU64,
    /// Submissions with work, checked.
    checked: AtomicU64,
}

impl CheckGate {
    /// Whether the submission (`label_only`: a label alone) is checked; counted.
    pub fn should_check(&self, label_only: bool) -> bool {
        if label_only {
            self.labels.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.checked.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// The counters since the last call, for the 5-second line.
    pub fn take_line(&self) -> String {
        let labels = self.labels.swap(0, Ordering::Relaxed);
        let checked = self.checked.swap(0, Ordering::Relaxed);
        format!("submissions in the last 5 s: labels {labels} (not checked), with work {checked} (checked)")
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
    fn labels_are_not_checked_and_counted() {
        let g = CheckGate::default();
        assert!(!g.should_check(true));
        assert!(!g.should_check(true));
        assert!(g.should_check(false));
        assert_eq!(g.take_line(), "submissions in the last 5 s: labels 2 (not checked), with work 1 (checked)");
        assert_eq!(g.take_line(), "submissions in the last 5 s: labels 0 (not checked), with work 0 (checked)");
    }
}
