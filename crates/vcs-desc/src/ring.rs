//! The ring of the visible heap: runs of slots for tables made per frame.
//!
//! Each run is one table, contiguous as a host descriptor table must be. Runs are
//! given out in order and freed in order, each when the fence of the **last**
//! submission that used it has passed (lifetime by fence, not by
//! list). A run reused by a later submission ([`Ring::touch`]) lives until that one's
//! fence: runs behind it wait for it too, which costs space, never correctness.
//!
//! When no contiguous run of the size asked is free, [`Ring::alloc`] answers with the
//! fence to wait for ([`RingError::Full`]): the oldest run's. It never hands out a slot
//! a live run holds.
//!
//! **Held runs.** A run made for a list recorded before its submission has no fence yet:
//! it is held ([`Ring::hold`]) until the submission is known ([`Ring::release`] with its
//! fence). A held run is never freed, whatever fence has passed; a full ring whose oldest
//! run is held answers [`RingError::Held`] (no fence to wait for yet).

use std::collections::VecDeque;

/// A point on the card's timeline: submissions carry increasing fences, and a fence
/// passed means every submission up to it has finished. The same type as `vcs-mem`'s.
pub use vcs_mem::Fence;

/// A run's number: increasing, never reused.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RunId(pub u64);

/// Why no run was given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RingError {
    /// No contiguous room now: once `wait_for` has passed and is retired, the oldest
    /// run is freed.
    Full {
        /// The fence to wait for.
        wait_for: Fence,
    },
    /// Longer than the whole ring: no wait helps.
    TooLarge,
    /// No contiguous room now, and the oldest run is held by work not submitted yet
    /// ([`Ring::hold`]): there is no fence to wait for until it is.
    Held,
}

struct Run<T> {
    at: u32,
    len: u32,
    /// Slots skipped at the ring's end before it (when it wrapped).
    pad: u32,
    last_use: Fence,
    /// Holders not submitted yet ([`Ring::hold`]).
    held: u32,
    owner: T,
}

/// Runs of `[start, end)`, each with an owner `T` given back when it is freed.
pub struct Ring<T> {
    start: u32,
    end: u32,
    /// First slot of the oldest live run (or of its padding).
    head: u32,
    /// One past the newest live run.
    tail: u32,
    /// Slots held, padding included.
    used: u32,
    runs: VecDeque<Run<T>>,
    first_id: u64,
    /// Runs placed at the ring's start because the end had no room.
    wraps: u64,
}

impl<T> Ring<T> {
    /// A ring over slots `[start, end)`.
    ///
    /// # Panics
    /// If `end < start`.
    #[must_use]
    pub fn new(start: u32, end: u32) -> Self {
        assert!(start <= end, "a ring cannot end before it starts");
        Self {
            start,
            end,
            head: start,
            tail: start,
            used: 0,
            runs: VecDeque::new(),
            first_id: 0,
            wraps: 0,
        }
    }

    /// Runs placed at the ring's start because its end had no room, since the start.
    #[must_use]
    pub fn wraps(&self) -> u64 {
        self.wraps
    }

    /// Slots in all.
    #[must_use]
    pub fn capacity(&self) -> u32 {
        self.end - self.start
    }

    /// Slots held, padding included.
    #[must_use]
    pub fn used(&self) -> u32 {
        self.used
    }

    /// Live runs.
    #[must_use]
    pub fn runs(&self) -> usize {
        self.runs.len()
    }

    /// `len` contiguous slots for a run used by the submission of `fence`.
    pub fn alloc(&mut self, len: u32, fence: Fence, owner: T) -> Result<(RunId, u32), RingError> {
        if len == 0 || len > self.capacity() {
            return Err(RingError::TooLarge);
        }
        if self.runs.is_empty() {
            self.head = self.start;
            self.tail = self.start;
            self.used = 0;
        }
        let (at, pad, wrapped) = if self.runs.is_empty() || self.head < self.tail {
            // Live slots are [head, tail): room after the tail, else from the start.
            if self.end - self.tail >= len {
                (self.tail, 0, false)
            } else if self.head - self.start >= len {
                (self.start, self.end - self.tail, true)
            } else {
                return Err(self.full());
            }
        } else if self.head - self.tail >= len {
            // Live slots wrap: room between the tail and the head only.
            (self.tail, 0, false)
        } else {
            return Err(self.full());
        };
        self.tail = at + len;
        self.used += pad + len;
        self.wraps += u64::from(wrapped);
        let id = RunId(self.first_id + self.runs.len() as u64);
        self.runs.push_back(Run {
            at,
            len,
            pad,
            last_use: fence,
            held: 0,
            owner,
        });
        Ok((id, at))
    }

    fn full(&self) -> RingError {
        match self.runs.front() {
            Some(r) if r.held > 0 => RingError::Held,
            r => RingError::Full {
                wait_for: r.map_or(Fence(0), |r| r.last_use),
            },
        }
    }

    /// Where run `id` starts, if it is live.
    #[must_use]
    pub fn at(&self, id: RunId) -> Option<u32> {
        self.run(id).map(|r| r.at)
    }

    fn run(&self, id: RunId) -> Option<&Run<T>> {
        let k = id.0.checked_sub(self.first_id)?;
        self.runs.get(usize::try_from(k).ok()?)
    }

    /// Run `id` is used again by the submission of `fence`; false if it is not live.
    pub fn touch(&mut self, id: RunId, fence: Fence) -> bool {
        let Some(k) = id.0.checked_sub(self.first_id) else {
            return false;
        };
        let Some(run) = usize::try_from(k).ok().and_then(|k| self.runs.get_mut(k)) else {
            return false;
        };
        run.last_use = run.last_use.max(fence);
        true
    }

    fn run_mut(&mut self, id: RunId) -> Option<&mut Run<T>> {
        let k = id.0.checked_sub(self.first_id)?;
        self.runs.get_mut(usize::try_from(k).ok()?)
    }

    /// Run `id` is used by a list not submitted yet: it is not freed, whatever fence
    /// passes, until as many [`release`](Self::release)s as holds. False if it is not
    /// live.
    pub fn hold(&mut self, id: RunId) -> bool {
        let Some(run) = self.run_mut(id) else {
            return false;
        };
        run.held += 1;
        true
    }

    /// A holder of run `id` was submitted with `fence`: the run lives until it has passed
    /// (and until its other holders are submitted). False if it is not live or not held.
    pub fn release(&mut self, id: RunId, fence: Fence) -> bool {
        let Some(run) = self.run_mut(id).filter(|r| r.held > 0) else {
            return false;
        };
        run.held -= 1;
        run.last_use = run.last_use.max(fence);
        true
    }

    /// The card has passed `done`: frees the oldest runs whose last use it covers, in
    /// order (none held), and gives back their owners.
    pub fn retire(&mut self, done: Fence) -> Vec<T> {
        let mut freed = Vec::new();
        while self
            .runs
            .front()
            .is_some_and(|r| r.held == 0 && r.last_use <= done)
        {
            let Some(run) = self.runs.pop_front() else {
                break;
            };
            self.first_id += 1;
            self.used -= run.pad + run.len;
            self.head = run.at + run.len;
            freed.push(run.owner);
        }
        if self.runs.is_empty() {
            self.head = self.start;
            self.tail = self.start;
            self.used = 0;
        }
        freed
    }

    /// Every live run as `(start, len)`, oldest first.
    pub fn live(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.runs.iter().map(|r| (r.at, r.len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_disjoint(ring: &Ring<u32>) {
        let mut live: Vec<(u32, u32)> = ring.live().collect();
        live.sort_unstable();
        for w in live.windows(2) {
            assert!(
                w[0].0 + w[0].1 <= w[1].0,
                "runs {:?} and {:?} overlap",
                w[0],
                w[1]
            );
        }
        for (at, len) in live {
            assert!(at >= ring.start && at + len <= ring.end);
        }
    }

    #[test]
    fn gives_runs_in_order_and_frees_them_by_fence() {
        let mut ring = Ring::new(100, 110);
        let (a, at_a) = ring.alloc(4, Fence(1), 0).unwrap();
        let (_, at_b) = ring.alloc(4, Fence(2), 1).unwrap();
        assert_eq!((at_a, at_b), (100, 104));
        assert_eq!(
            ring.alloc(4, Fence(3), 2),
            Err(RingError::Full { wait_for: Fence(1) })
        );
        assert_eq!(ring.retire(Fence(1)), vec![0]);
        assert_eq!(ring.at(a), None);
        // Wraps to the start; the two slots left at the end are padding.
        let (_, at_c) = ring.alloc(4, Fence(3), 2).unwrap();
        assert_eq!(at_c, 100);
        assert_eq!(ring.used(), 10);
        assert_eq!(ring.retire(Fence(3)), vec![1, 2]);
        assert_eq!(ring.used(), 0);
    }

    #[test]
    fn a_reused_run_lives_until_its_last_use() {
        let mut ring = Ring::new(0, 8);
        let (a, _) = ring.alloc(4, Fence(1), 0).unwrap();
        assert!(ring.touch(a, Fence(5)));
        ring.alloc(4, Fence(2), 1).unwrap();
        assert!(ring.retire(Fence(4)).is_empty());
        assert_eq!(
            ring.alloc(1, Fence(6), 2),
            Err(RingError::Full { wait_for: Fence(5) })
        );
        assert_eq!(ring.retire(Fence(5)), vec![0, 1]);
        assert!(!ring.touch(a, Fence(7)));
    }

    #[test]
    fn too_large_is_said_apart() {
        let mut ring: Ring<()> = Ring::new(0, 8);
        assert_eq!(ring.alloc(9, Fence(1), ()), Err(RingError::TooLarge));
        assert!(ring.alloc(8, Fence(1), ()).is_ok());
    }

    #[test]
    fn runs_never_overlap_under_a_random_load() {
        let mut ring = Ring::new(1000, 1600);
        let mut x = 99u64;
        let mut fence = 0u64;
        let mut done = 0u64;
        let mut ids = Vec::new();
        for step in 0..20_000u32 {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            match x >> 62 {
                0 | 1 => {
                    fence += 1;
                    let len = 1 + (x >> 32) as u32 % 90;
                    match ring.alloc(len, Fence(fence), step) {
                        Ok((id, _)) => ids.push(id),
                        Err(RingError::Full { wait_for }) => {
                            assert!(
                                wait_for.0 <= fence,
                                "waits for a fence no submission carried"
                            );
                            done = done.max(wait_for.0);
                            ring.retire(Fence(done));
                        }
                        Err(RingError::TooLarge | RingError::Held) => unreachable!(),
                    }
                }
                2 => {
                    if let Some(&id) = ids.get((x >> 20) as usize % ids.len().max(1)) {
                        ring.touch(id, Fence(fence));
                    }
                }
                _ => {
                    done = done.max(fence.saturating_sub((x >> 40) % 4));
                    ring.retire(Fence(done));
                }
            }
            check_disjoint(&ring);
            assert!(ring.used() <= ring.capacity());
        }
    }

    #[test]
    fn a_held_run_is_never_freed_until_released() {
        let mut ring = Ring::new(0, 8);
        let (a, _) = ring.alloc(4, Fence(0), 0).unwrap();
        assert!(ring.hold(a));
        let (b, _) = ring.alloc(4, Fence(2), 1).unwrap();
        // Every fence passed, the held run (and the one behind it) stays.
        assert!(ring.retire(Fence(100)).is_empty());
        assert_eq!(ring.alloc(1, Fence(3), 2), Err(RingError::Held));
        // Two holders: freed once both are submitted and their fences passed.
        assert!(ring.hold(a));
        assert!(ring.release(a, Fence(5)));
        assert!(ring.retire(Fence(100)).is_empty());
        assert!(ring.release(a, Fence(7)));
        assert!(!ring.release(a, Fence(8)), "no holder left");
        assert!(ring.retire(Fence(6)).is_empty());
        assert_eq!(ring.alloc(1, Fence(8), 2), Err(RingError::Full { wait_for: Fence(7) }));
        assert_eq!(ring.retire(Fence(7)), vec![0, 1]);
        assert!(!ring.hold(b), "freed runs cannot be held");
    }

    #[test]
    fn wraps_are_counted() {
        let mut ring = Ring::new(0, 10);
        ring.alloc(6, Fence(1), 0).unwrap();
        ring.retire(Fence(1));
        ring.alloc(3, Fence(2), 1).unwrap();
        ring.alloc(3, Fence(2), 2).unwrap();
        assert_eq!(ring.wraps(), 0);
        ring.retire(Fence(2));
        assert_eq!(ring.wraps(), 0);
        let (_, a) = ring.alloc(2, Fence(3), 3).unwrap();
        assert_eq!(a, 0, "the ring emptied: it starts again from its start");
        ring.alloc(7, Fence(3), 4).unwrap();
        let (_, c) = ring.alloc(1, Fence(4), 5).unwrap();
        assert_eq!(c, 9);
        ring.retire(Fence(3));
        let (_, d) = ring.alloc(4, Fence(5), 6).unwrap();
        assert_eq!((d, ring.wraps()), (0, 1));
    }
}
