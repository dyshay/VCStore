//! Submissions in flight on every host queue, for `mem` and `desc`.
//!
//! Each submission (a segment, a label, a fence the title placed in memory) gets a
//! sequence number in submission order and the host point it waits behind (its queue's
//! fence value). The console's queues are ordered only by fences and labels, so a
//! submission is done when **its own** queue passes it, whatever runs before it on
//! other queues: a label one queue wrote is visible then, even while a queue submitted
//! earlier waits on a fence the CPU signals only after it has seen that label. Landing
//! a prefix across all queues instead would hold that label behind the waiting queue,
//! and the title would never signal: a deadlock.
//!
//! [`Timeline::take_passed`] gives every submission whose fence has passed, in sequence
//! order (on one queue, sequence order is the queue's order); [`Timeline::landed`] is
//! the prefix all of whose submissions are done, for what frees by prefix (the
//! descriptor ring).

use std::collections::{BTreeMap, VecDeque};
use std::time::Instant;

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
    /// When its fence was first seen passed, if it was seen before it was taken
    /// ([`Timeline::stamp_passed`]); for the run's log only.
    pub seen: Option<Instant>,
}

/// A submission whose own fence has passed ([`Timeline::take_passed_entries`]).
#[derive(Clone, Debug)]
pub struct Passed {
    pub seq: u64,
    pub labels: Vec<WriteLabel>,
    /// The fence it stood behind (its host queue's), `None` if it was done at once.
    pub fence: Option<HostFenceId>,
    /// When its fence was first seen passed.
    pub seen: Instant,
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
            seen: None,
        });
        self.next
    }

    /// The last number given.
    #[must_use]
    pub const fn last(&self) -> u64 {
        self.next
    }

    /// The last number below which every submission has landed.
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

    /// For each fence, the lowest value a placed submission not landed waits for: what
    /// to wait on next.
    #[must_use]
    pub fn next_targets(&self) -> Vec<(HostFenceId, u64)> {
        let mut out: BTreeMap<HostFenceId, u64> = BTreeMap::new();
        for e in &self.entries {
            if !e.placed {
                continue;
            }
            if let Some((f, v)) = e.at {
                let x = out.entry(f).or_insert(v);
                *x = (*x).min(v);
            }
        }
        out.into_iter().collect()
    }

    /// Takes every submission whose own fence has passed, in sequence order, with its
    /// labels. `completed` gives each fence's value; a lost device's (`u64::MAX`)
    /// passes everything, which is what lets a run end with its labels landed. Updates
    /// [`landed`](Self::landed).
    pub fn take_passed(
        &mut self,
        completed: impl Fn(HostFenceId) -> u64,
    ) -> Vec<(u64, Vec<WriteLabel>)> {
        self.take_passed_entries(completed, Instant::now())
            .into_iter()
            .map(|p| (p.seq, p.labels))
            .collect()
    }

    /// [`take_passed`](Self::take_passed), with each submission's fence and when it was
    /// first seen passed (`now` if not before).
    pub fn take_passed_entries(
        &mut self,
        completed: impl Fn(HostFenceId) -> u64,
        now: Instant,
    ) -> Vec<Passed> {
        let mut out = Vec::new();
        let mut i = 0;
        while let Some(e) = self.entries.get(i) {
            let done = e.seen.is_some() || (e.placed && e.at.is_none_or(|(f, v)| completed(f) >= v));
            if !done {
                i += 1;
                continue;
            }
            let e = self.entries.remove(i).expect("present");
            out.push(Passed {
                seq: e.seq,
                labels: e.labels,
                fence: e.at.map(|(f, _)| f),
                seen: e.seen.unwrap_or(now),
            });
        }
        self.landed = self.entries.front().map_or(self.next, |e| e.seq - 1);
        out
    }

    /// Notes `now` on each submission whose own fence has passed and that was not seen
    /// passed before, without taking any; how many passed submissions wait to be taken.
    /// For the run's log: when the card passed a submission the lander was busy landing
    /// others.
    pub fn stamp_passed(&mut self, completed: impl Fn(HostFenceId) -> u64, now: Instant) -> usize {
        let mut values: BTreeMap<HostFenceId, u64> = BTreeMap::new();
        let mut waiting = 0;
        for e in &mut self.entries {
            if e.seen.is_none() {
                let done = e.placed
                    && e.at.is_none_or(|(f, v)| *values.entry(f).or_insert_with(|| completed(f)) >= v);
                if !done {
                    continue;
                }
                e.seen = Some(now);
            }
            waiting += 1;
        }
        waiting
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Width;

    use super::*;

    #[test]
    fn each_submission_passes_with_its_own_queue() {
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
        // Queue a ran both of its submissions; b has not: s1 and s3 pass, the prefix
        // stops at s1.
        let passed = t.take_passed(done(2, 0));
        assert_eq!(passed.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(t.landed(), 1);
        assert!(t.take_passed(done(2, 0)).is_empty());
        let passed = t.take_passed(done(2, 1));
        assert_eq!((passed[0].0, passed[0].1.len()), (2, 1));
        assert_eq!(t.landed(), 3);
    }

    #[test]
    fn a_label_passes_while_an_earlier_queue_waits() {
        // Queue a stands at a wait (its fence never moves); queue b's label passes.
        let (a, b) = (HostFenceId(0), HostFenceId(1));
        let mut t = Timeline::new();
        let s1 = t.push(Vec::new());
        let s2 = t.push(vec![WriteLabel::set(0x100, Width::W32, 1)]);
        t.place(s1, Some((a, 1)));
        t.place(s2, Some((b, 1)));
        let passed = t.take_passed(|f| u64::from(f == b));
        assert_eq!(passed.len(), 1);
        assert_eq!(passed[0].1[0].value, 1);
        assert_eq!(t.landed(), 0, "nothing frees by prefix yet");
    }

    #[test]
    fn unplaced_entries_hold_only_themselves_and_nothing_before_passes_at_once() {
        let a = HostFenceId(0);
        let mut t = Timeline::new();
        let s1 = t.push(Vec::new());
        let s2 = t.push(Vec::new());
        t.place(s2, Some((a, 1)));
        assert_eq!(t.take_passed(|_| 5).len(), 1, "s2 passed; s1 is not placed");
        assert_eq!(t.landed(), 0);
        t.place(s1, None);
        assert_eq!(t.take_passed(|_| 0).len(), 1);
        assert_eq!(t.landed(), 2);
    }

    /// A submission seen passed while the lander was busy keeps that time, and is taken
    /// with it, in sequence order, with its fence.
    #[test]
    fn a_stamp_keeps_when_a_submission_was_first_seen_passed() {
        let (a, b) = (HostFenceId(0), HostFenceId(1));
        let mut t = Timeline::new();
        let s1 = t.push(Vec::new());
        let s2 = t.push(Vec::new());
        let s3 = t.push(Vec::new());
        t.place(s1, Some((a, 1)));
        t.place(s2, Some((b, 1)));
        t.place(s3, None);
        let early = Instant::now();
        let done = |f: HostFenceId| u64::from(f == a);
        assert_eq!(t.stamp_passed(done, early), 2, "s1 and s3 passed, not taken");
        assert_eq!(t.pending(), 3, "nothing taken");
        let later = early + std::time::Duration::from_millis(5);
        // Queue b passes too: seen now, the other two keep their stamps.
        let passed = t.take_passed_entries(|_| 1, later);
        let got: Vec<(u64, Option<HostFenceId>, bool)> = passed.iter().map(|p| (p.seq, p.fence, p.seen == early)).collect();
        assert_eq!(got, [(1, Some(a), true), (2, Some(b), false), (3, None, true)]);
        assert_eq!(t.landed(), 3);
    }
}
