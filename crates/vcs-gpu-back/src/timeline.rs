//! One order over every host queue, for `mem` and `desc`.
//!
//! `mem` numbers submissions on one timeline: a fence passed means every submission up to
//! it has finished (`vcs_mem::Fence`). The graph runs several host queues that finish out
//! of order, so each submission (a segment, a label, a fence the title placed in memory)
//! gets a sequence number in submission order and the host point it waits behind (a
//! queue's fence value). The **passed prefix** is the last number whose submissions have
//! all finished: what `mem` may retire.

use std::collections::{BTreeMap, VecDeque};

use vcs_graph::WriteLabel;

use crate::host::HostFenceId;

/// One submission on the timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub seq: u64,
    /// Done once this fence reaches this value; `None` until its lists are executed
    /// (batching), or when nothing came before it (done at once).
    pub at: Option<(HostFenceId, u64)>,
    /// Whether `at` is known.
    pub placed: bool,
    /// Labels it writes (also the values of fences the title placed in memory).
    pub labels: Vec<WriteLabel>,
}

/// Submissions not landed yet, in sequence order.
#[derive(Debug, Default)]
pub struct Timeline {
    entries: VecDeque<Entry>,
    next: u64,
    landed: u64,
}

impl Timeline {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A new submission; its number.
    pub fn push(&mut self, labels: Vec<WriteLabel>) -> u64 {
        self.next += 1;
        self.entries.push_back(Entry {
            seq: self.next,
            at: None,
            placed: false,
            labels,
        });
        self.next
    }

    /// The last number given.
    #[must_use]
    pub const fn last(&self) -> u64 {
        self.next
    }

    /// The last number landed.
    #[must_use]
    pub const fn landed(&self) -> u64 {
        self.landed
    }

    /// Submission `seq` is done once `at` passes (`None`: at once).
    pub fn place(&mut self, seq: u64, at: Option<(HostFenceId, u64)>) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.seq == seq) {
            e.at = at.filter(|&(_, v)| v > 0);
            e.placed = true;
        }
    }

    /// Submissions not landed.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.entries.len()
    }

    /// For each fence, the lowest value an unlanded, placed submission waits for: what to
    /// wait on next.
    #[must_use]
    pub fn next_targets(&self) -> Vec<(HostFenceId, u64)> {
        let mut out: BTreeMap<HostFenceId, u64> = BTreeMap::new();
        for e in &self.entries {
            if !e.placed {
                break;
            }
            if let Some((f, v)) = e.at {
                let x = out.entry(f).or_insert(v);
                *x = (*x).min(v);
            }
        }
        out.into_iter().collect()
    }

    /// Takes the passed prefix: its last number and its labels in order. `completed`
    /// gives each fence's value; a lost device's (`u64::MAX`) passes everything, which is
    /// what lets a run end with its labels landed.
    pub fn take_passed(&mut self, completed: impl Fn(HostFenceId) -> u64) -> Option<(u64, Vec<WriteLabel>)> {
        let mut upto = None;
        let mut labels = Vec::new();
        while let Some(e) = self.entries.front() {
            let done = e.placed && e.at.is_none_or(|(f, v)| completed(f) >= v);
            if !done {
                break;
            }
            let e = self.entries.pop_front().expect("front");
            labels.extend(e.labels);
            upto = Some(e.seq);
        }
        let upto = upto?;
        self.landed = upto;
        Some((upto, labels))
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Width;

    use super::*;

    #[test]
    fn the_prefix_waits_for_the_slowest_queue() {
        let (a, b) = (HostFenceId(0), HostFenceId(1));
        let mut t = Timeline::new();
        let s1 = t.push(Vec::new());
        let s2 = t.push(vec![WriteLabel::set(0x100, Width::W32, 7)]);
        let s3 = t.push(Vec::new());
        t.place(s1, Some((a, 1)));
        t.place(s2, Some((b, 1)));
        t.place(s3, Some((a, 2)));
        assert_eq!(t.next_targets(), vec![(a, 1), (b, 1)]);
        let done = |va: u64, vb: u64| move |f: HostFenceId| if f == a { va } else { vb };
        // Queue a ran both of its submissions; b has not: only s1 lands.
        assert_eq!(t.take_passed(done(2, 0)), Some((1, Vec::new())));
        assert_eq!(t.take_passed(done(2, 0)), None);
        let (upto, labels) = t.take_passed(done(2, 1)).unwrap();
        assert_eq!((upto, labels.len()), (3, 1));
        assert_eq!(t.landed(), 3);
    }

    #[test]
    fn unplaced_entries_hold_the_prefix_and_nothing_before_passes_at_once() {
        let a = HostFenceId(0);
        let mut t = Timeline::new();
        let s1 = t.push(Vec::new());
        let s2 = t.push(Vec::new());
        t.place(s2, Some((a, 1)));
        assert_eq!(t.take_passed(|_| 5), None, "s1 is not placed");
        t.place(s1, None);
        assert_eq!(t.take_passed(|_| 0), Some((1, Vec::new())));
        assert_eq!(t.take_passed(|_| u64::MAX), Some((2, Vec::new())));
    }
}
