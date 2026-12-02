//! The upload ring: space in one upload buffer for the bytes of `mem`'s stagings, freed
//! in order once the queue fence of the submission that copied them has passed.
//!
//! Space is taken while the copy list is recorded, before the list is executed, so a
//! region is first **open** (no fence yet), then **tagged** with the fence value its
//! list was executed at, then free once that value has passed.

use std::collections::VecDeque;

use crate::host::HostFenceId;

/// A region of the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub id: u64,
    pub offset: u64,
    pub len: u64,
}

#[derive(Clone, Copy, Debug)]
struct Held {
    id: u64,
    start: u64,
    end: u64,
    at: Option<(HostFenceId, u64)>,
}

/// Why no space was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingFull {
    /// Wait for this fence value, then free and ask again.
    WaitFor(HostFenceId, u64),
    /// The oldest region is not executed yet: run what is recorded first.
    Untagged,
    /// Larger than the ring.
    TooLarge,
}

/// Offsets in a buffer of `size` bytes.
#[derive(Debug)]
pub struct Ring {
    size: u64,
    head: u64,
    held: VecDeque<Held>,
    next_id: u64,
}

impl Ring {
    #[must_use]
    pub fn new(size: u64) -> Self {
        Self {
            size,
            head: 0,
            held: VecDeque::new(),
            next_id: 0,
        }
    }

    fn tail(&self) -> Option<u64> {
        self.held.front().map(|h| h.start)
    }

    /// Bytes of the ring.
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// `len` bytes aligned to `align` (a power of two).
    pub fn alloc(&mut self, len: u64, align: u64) -> Result<Region, RingFull> {
        let len = len.max(1);
        if len > self.size {
            return Err(RingFull::TooLarge);
        }
        let up = |x: u64| (x + align - 1) & !(align - 1);
        let start = up(self.head);
        let fits = match self.tail() {
            None => {
                // Empty: start over at 0 if the end is too near.
                if start + len <= self.size {
                    Some(start)
                } else {
                    Some(0)
                }
            }
            Some(tail) if tail < self.head => {
                // Used space is [tail, head): free is [head, size) then [0, tail).
                if start + len <= self.size {
                    Some(start)
                } else if len <= tail {
                    Some(0)
                } else {
                    None
                }
            }
            Some(tail) => {
                // Wrapped: free is [head, tail).
                (start + len <= tail).then_some(start)
            }
        };
        let Some(offset) = fits else {
            let oldest = self.held.front().expect("full means something is held");
            return Err(match oldest.at {
                Some((f, v)) => RingFull::WaitFor(f, v),
                None => RingFull::Untagged,
            });
        };
        self.next_id += 1;
        self.held.push_back(Held {
            id: self.next_id,
            start: offset,
            end: offset + len,
            at: None,
        });
        self.head = offset + len;
        Ok(Region {
            id: self.next_id,
            offset,
            len,
        })
    }

    /// Region `id` is copied by work done once `at` passes.
    ///
    /// Regions are held in the order of their ids, so it is found by halving: a linear
    /// search made each submission's tagging quadratic in the regions held (thousands while
    /// a world loads), 40 % of the submitting thread.
    pub fn tag(&mut self, id: u64, at: (HostFenceId, u64)) {
        if let Ok(i) = self.held.binary_search_by_key(&id, |h| h.id) {
            self.held[i].at = Some(at);
        }
    }

    /// Frees, in order, the regions whose fence has passed.
    pub fn free(&mut self, completed: impl Fn(HostFenceId) -> u64) -> usize {
        let mut n = 0;
        while let Some(h) = self.held.front() {
            match h.at {
                Some((f, v)) if completed(f) >= v => {
                    self.held.pop_front();
                    n += 1;
                }
                _ => break,
            }
        }
        if self.held.is_empty() {
            self.head = 0;
        }
        n
    }

    /// Bytes held.
    #[must_use]
    pub fn used(&self) -> u64 {
        self.held.iter().map(|h| h.end - h.start).sum()
    }
}

#[cfg(test)]
#[allow(clippy::many_single_char_names)]
mod tests {
    use super::*;

    /// Many regions held at once are each tagged (found by their id among thousands), and
    /// freed in order as their fences pass.
    #[test]
    fn thousands_of_held_regions_are_tagged_and_freed() {
        let f = HostFenceId(0);
        let mut r = Ring::new(1 << 20);
        let ids: Vec<u64> = (0..4000).map(|_| r.alloc(16, 16).unwrap().id).collect();
        for (k, &id) in ids.iter().enumerate().rev() {
            r.tag(id, (f, k as u64 + 1));
        }
        r.tag(999_999, (f, 1));
        assert_eq!(r.free(|_| 2000), 2000);
        assert_eq!(r.used(), 2000 * 16);
        assert_eq!(r.free(|_| 4000), 2000);
        assert_eq!(r.used(), 0);
    }

    #[test]
    fn regions_wrap_and_free_in_order() {
        let f = HostFenceId(0);
        let mut r = Ring::new(100);
        let a = r.alloc(40, 4).unwrap();
        let b = r.alloc(40, 4).unwrap();
        assert_eq!((a.offset, b.offset), (0, 40));
        assert_eq!(r.alloc(40, 4), Err(RingFull::Untagged));
        r.tag(a.id, (f, 1));
        r.tag(b.id, (f, 2));
        assert_eq!(r.alloc(40, 4), Err(RingFull::WaitFor(f, 1)));
        assert_eq!(r.free(|_| 1), 1);
        let c = r.alloc(30, 4).unwrap();
        assert_eq!(c.offset, 0, "wraps to the start");
        assert_eq!(r.alloc(20, 4), Err(RingFull::WaitFor(f, 2)));
        r.tag(c.id, (f, 3));
        assert_eq!(r.free(|_| 3), 2);
        assert_eq!(r.used(), 0);
        assert_eq!(r.alloc(101, 4), Err(RingFull::TooLarge));
        assert_eq!(r.alloc(100, 4).unwrap().offset, 0);
    }

    #[test]
    fn alignment_is_kept() {
        let mut r = Ring::new(1024);
        r.alloc(3, 1).unwrap();
        assert_eq!(r.alloc(8, 256).unwrap().offset, 256);
    }
}
