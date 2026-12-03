//! Addresses, spans and physical spans.
//!
//! The title maps the same physical pages at several addresses (census: most pool blocks
//! have 2 to 12 views), so `mem` names memory two ways: by the address a view shows it at
//! ([`Span`] of [`Addr`]), and by where it lives ([`PhysSpan`]: a backing and offsets in
//! it). Classes, the card's copy and GPU writes in flight are kept by physical span, so a
//! write through one view is seen through every other.

use std::fmt;

/// A title virtual address. The console's CPU and GPU share one address space, so this
/// is also the address a GPU command names.
pub type Addr = u64;

/// A half-open range `[start, end)`: addresses, or offsets in a backing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct Span {
    /// First byte.
    pub start: u64,
    /// One past the last byte.
    pub end: u64,
}

impl Span {
    /// `[start, end)`.
    ///
    /// # Panics
    /// If `end < start`.
    #[must_use]
    pub const fn new(start: u64, end: u64) -> Self {
        assert!(start <= end, "a span cannot end before it starts");
        Self { start, end }
    }

    /// `[start, start + len)`, or `None` if it would pass the end of the address space.
    #[must_use]
    pub const fn at(start: u64, len: u64) -> Option<Self> {
        match start.checked_add(len) {
            Some(end) => Some(Self { start, end }),
            None => None,
        }
    }

    /// Bytes in the span.
    #[must_use]
    pub const fn len(self) -> u64 {
        self.end - self.start
    }

    /// Whether it holds no byte.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// Whether the two share a byte.
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    /// Whether every byte of `other` is in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.start <= other.start && other.end <= self.end
    }

    /// The bytes both hold, if any.
    #[must_use]
    pub fn intersect(self, other: Self) -> Option<Self> {
        let start = self.start.max(other.start);
        let end = self.end.min(other.end);
        (start < end).then_some(Self { start, end })
    }
}

impl fmt::Debug for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}..{:#x}", self.start, self.end)
    }
}

/// `spans` as the fewest disjoint spans holding the same bytes: sorted, with overlapping
/// and touching spans merged and empty ones dropped.
///
/// What a submission reads or writes is a set of bytes; an encoder finds it one command
/// at a time (one span per draw's constants, the same target once per draw). `mem` does
/// the same for a set however it is cut, and its cost grows with the number of spans.
#[must_use]
pub fn merged(spans: &[Span]) -> Vec<Span> {
    let mut v: Vec<Span> = spans.iter().copied().filter(|s| !s.is_empty()).collect();
    v.sort_unstable();
    let mut out: Vec<Span> = Vec::with_capacity(v.len());
    for s in v {
        match out.last_mut() {
            Some(l) if s.start <= l.end => l.end = l.end.max(s.end),
            _ => out.push(s),
        }
    }
    out
}

/// The parts of `span` that no span of `cover` holds, in order. `cover` is sorted in
/// place; its spans may overlap, touch or reach past `span`.
///
/// The same answer as inserting every span of `cover` into a [`RangeMap`] and asking
/// for its gaps, without building the map: a submission's copy asks this once per range
/// it reads, against thousands of pieces kept on the card, in flight or fresh.
///
/// [`RangeMap`]: crate::range_map::RangeMap
#[must_use]
pub fn uncovered(span: Span, cover: &mut [Span]) -> Vec<Span> {
    cover.sort_unstable();
    let mut out = Vec::new();
    let mut at = span.start;
    for c in cover.iter() {
        if c.is_empty() || c.end <= at {
            continue;
        }
        if c.start >= span.end {
            break;
        }
        if c.start > at {
            out.push(Span::new(at, c.start));
        }
        at = c.end;
        if at >= span.end {
            break;
        }
    }
    if at < span.end {
        out.push(Span::new(at, span.end));
    }
    out
}

/// The console's physical page: titles allocate and map memory by 64 KiB pages.
pub const PAGE_64K: u64 = 0x1_0000;

/// What holds physical pages.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum Backing {
    /// The title's physical pages, allocated by number and mapped anywhere: offset
    /// `n * PAGE_64K` is page `n`. One backing for all, so two mappings of a page meet.
    Pages,
    /// A section the title created (physical memory it maps with views); the number is
    /// the handle the HLE gave it.
    Section(u64),
    /// Private memory committed at one address (`mem` numbers these itself).
    Private(u64),
}

/// A range of offsets inside one backing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PhysSpan {
    /// Where the bytes live.
    pub backing: Backing,
    /// Offsets in it.
    pub span: Span,
}

impl PhysSpan {
    /// `span` in `backing`.
    #[must_use]
    pub const fn new(backing: Backing, span: Span) -> Self {
        Self { backing, span }
    }

    /// Whether the two share a byte.
    #[must_use]
    pub fn overlaps(self, other: Self) -> bool {
        self.backing == other.backing && self.span.overlaps(other.span)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_arithmetic() {
        let a = Span::new(0x1000, 0x3000);
        let b = Span::new(0x2000, 0x4000);
        assert_eq!(a.len(), 0x2000);
        assert!(a.overlaps(b) && b.overlaps(a));
        assert_eq!(a.intersect(b), Some(Span::new(0x2000, 0x3000)));
        assert!(
            !a.overlaps(Span::new(0x3000, 0x3001)),
            "half-open: end is outside"
        );
        assert!(a.contains(Span::new(0x1000, 0x1001)));
        assert_eq!(Span::at(u64::MAX, 1), None);
        assert!(Span::new(5, 5).is_empty());
    }

    #[test]
    fn merged_spans_hold_the_same_bytes_disjoint_and_sorted() {
        let s = Span::new;
        assert_eq!(
            merged(&[s(0x30, 0x40), s(0x10, 0x20), s(0x20, 0x28), s(0x18, 0x1c), s(0x50, 0x50)]),
            vec![s(0x10, 0x28), s(0x30, 0x40)]
        );
        assert_eq!(merged(&[s(8, 16), s(8, 16), s(0, 4)]), vec![s(0, 4), s(8, 16)]);
        assert!(merged(&[s(3, 3)]).is_empty());
        // Every byte of the input, and only those, once.
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..200 {
            let spans: Vec<Span> = (0..next() % 40)
                .map(|_| {
                    let a = next() % 512;
                    s(a, a + next() % 24)
                })
                .collect();
            let m = merged(&spans);
            assert!(m.windows(2).all(|w| w[0].end < w[1].start));
            for b in 0..540 {
                let one = Span::new(b, b + 1);
                assert_eq!(
                    spans.iter().any(|x| x.contains(one)),
                    m.iter().any(|x| x.contains(one))
                );
            }
        }
    }
    #[test]
    fn uncovered_parts_are_the_range_maps_gaps() {
        let s = Span::new;
        assert_eq!(uncovered(s(0, 100), &mut []), vec![s(0, 100)]);
        assert_eq!(
            uncovered(s(10, 100), &mut [s(50, 60), s(0, 20), s(55, 70), s(70, 80), s(90, 200)]),
            vec![s(20, 50), s(80, 90)]
        );
        assert!(uncovered(s(10, 20), &mut [s(0, 30)]).is_empty());
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..500 {
            let a = next() % 256;
            let span = s(a, a + next() % 300);
            let mut cover: Vec<Span> = (0..next() % 30)
                .map(|_| {
                    let a = next() % 600;
                    s(a, a + next() % 64)
                })
                .collect();
            let mut map: crate::range_map::RangeMap<()> = crate::range_map::RangeMap::new();
            for &c in &cover {
                map.insert(c, ());
            }
            assert_eq!(uncovered(span, &mut cover), map.gaps(span), "{span:?} {cover:?}");
        }
    }
}
