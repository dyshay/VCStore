//! Disjoint ranges with a value each, split and merged as they change.
//!
//! Everything `mem` keeps is per range, not per page: the title's mappings, attributes,
//! classes and GPU writes in flight. A 174 MB buffer can hold both a constant ring and a
//! skinning output, and a class change can cover a few bytes of a label or gigabytes of
//! a pool, so ranges are split where a change starts or ends and merged back when two
//! neighbours become the same again (the census saw 42,892 class changes in 10 minutes;
//! without merging, records would only grow).

use std::collections::BTreeMap;

use crate::span::Span;

/// A value kept for a range.
///
/// [`skip`](Piece::skip) gives the value of the part that starts `by` bytes further: the
/// same value for most kinds, an advanced offset for a mapping. Two neighbours merge when
/// the second equals the first skipped by the first's length.
pub trait Piece: Clone + PartialEq {
    /// The value for the part of the range that starts `by` bytes after its start.
    #[must_use]
    fn skip(&self, by: u64) -> Self {
        let _ = by;
        self.clone()
    }
}

impl Piece for () {}

/// Disjoint ranges of `u64`, each with a value.
#[derive(Clone, Debug)]
pub struct RangeMap<V> {
    /// Start → (end, value). Pieces never overlap and are never empty.
    pieces: BTreeMap<u64, (u64, V)>,
}

impl<V> Default for RangeMap<V> {
    fn default() -> Self {
        Self {
            pieces: BTreeMap::new(),
        }
    }
}

impl<V: Piece> RangeMap<V> {
    /// An empty map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether no range is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// How many pieces are held (after merging).
    #[must_use]
    pub fn piece_count(&self) -> usize {
        self.pieces.len()
    }

    /// Every piece, in address order.
    pub fn pieces(&self) -> impl Iterator<Item = (Span, &V)> + '_ {
        self.pieces
            .iter()
            .map(|(&start, (end, v))| (Span::new(start, *end), v))
    }

    /// The piece holding `at`.
    #[must_use]
    pub fn get(&self, at: u64) -> Option<(Span, &V)> {
        let (&start, (end, v)) = self.pieces.range(..=at).next_back()?;
        (at < *end).then(|| (Span::new(start, *end), v))
    }

    /// Whether any piece overlaps `span` (without collecting them).
    #[must_use]
    pub fn overlaps(&self, span: Span) -> bool {
        !span.is_empty()
            && self
                .pieces
                .range(..span.end)
                .next_back()
                .is_some_and(|(_, (end, _))| *end > span.start)
    }

    /// The pieces that overlap `span`, clipped to it, with their values skipped to the
    /// clipped start.
    #[must_use]
    pub fn overlapping(&self, span: Span) -> Vec<(Span, V)> {
        if span.is_empty() {
            return Vec::new();
        }
        // Pieces are disjoint, so their ends grow with their starts: walking back from
        // the last start before `span.end`, the first end at or before `span.start` ends
        // the overlap.
        let mut out: Vec<(Span, V)> = self
            .pieces
            .range(..span.end)
            .rev()
            .take_while(|(_, (end, _))| *end > span.start)
            .map(|(&start, (end, v))| {
                let from = start.max(span.start);
                (Span::new(from, (*end).min(span.end)), v.skip(from - start))
            })
            .collect();
        out.reverse();
        out
    }

    /// The pieces that overlap `span`, whole (not clipped to it), in order.
    #[must_use]
    pub fn whole(&self, span: Span) -> Vec<(Span, V)> {
        if span.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<(Span, V)> = self
            .pieces
            .range(..span.end)
            .rev()
            .take_while(|(_, (end, _))| *end > span.start)
            .map(|(&start, (end, v))| (Span::new(start, *end), v.clone()))
            .collect();
        out.reverse();
        out
    }

    /// The parts of `span` no piece holds.
    #[must_use]
    pub fn gaps(&self, span: Span) -> Vec<Span> {
        let mut out = Vec::new();
        let mut at = span.start;
        for (piece, _) in self.overlapping(span) {
            if piece.start > at {
                out.push(Span::new(at, piece.start));
            }
            at = piece.end;
        }
        if at < span.end {
            out.push(Span::new(at, span.end));
        }
        out
    }

    /// Whether every byte of `span` is held.
    #[must_use]
    pub fn covers(&self, span: Span) -> bool {
        self.gaps(span).is_empty()
    }

    /// Sets `span` to `value`, replacing what was there.
    pub fn insert(&mut self, span: Span, value: V) {
        if span.is_empty() {
            return;
        }
        self.remove(span);
        self.pieces.insert(span.start, (span.end, value));
        self.merge_near(span);
    }

    /// Sets every span of `spans` (sorted, disjoint) to `value`: what one
    /// [`insert`](Self::insert) each gives, in one pass over the pieces from the first
    /// span to the last. A landing of millions of runs took a walk of the tree, two
    /// splits, a removal and a merge for each.
    pub fn insert_all(&mut self, spans: &[Span], value: &V) {
        /// Fewer than this are inserted one by one.
        const FEW: usize = 8;
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else {
            return;
        };
        if spans.len() < FEW {
            for &s in spans {
                self.insert(s, value.clone());
            }
            return;
        }
        let over = Span::new(first.start, last.end);
        // What was there, in order; then it and the spans woven into one sorted run of
        // pieces, the spans' value over what they cover, equal neighbours joined.
        let old = self.remove(over);
        let mut out: Vec<(Span, V)> = Vec::with_capacity(spans.len() + old.len());
        let push = |out: &mut Vec<(Span, V)>, s: Span, v: V| {
            if s.is_empty() {
                return;
            }
            match out.last_mut() {
                Some((l, lv)) if l.end == s.start && lv.skip(s.start - l.start) == v => l.end = s.end,
                _ => out.push((s, v)),
            }
        };
        let mut old = old.into_iter();
        // The old piece being cut, or what is left of it.
        let mut pending: Option<(Span, V)> = None;
        for &s in spans {
            if s.is_empty() {
                continue;
            }
            while let Some((p, v)) = pending.take().or_else(|| old.next()) {
                if p.start >= s.end {
                    pending = Some((p, v));
                    break;
                }
                if p.start < s.start {
                    push(&mut out, Span::new(p.start, p.end.min(s.start)), v.clone());
                }
                if p.end > s.end {
                    pending = Some((Span::new(s.end, p.end), v.skip(s.end - p.start)));
                    break;
                }
            }
            push(&mut out, s, value.clone());
        }
        for (p, v) in pending.into_iter().chain(old) {
            push(&mut out, p, v);
        }
        for (s, v) in out {
            self.pieces.insert(s.start, (s.end, v));
        }
        // The neighbours outside may equal the first and the last piece.
        self.merge_near(Span::new(over.start, over.start));
        self.merge_near(Span::new(over.end, over.end));
    }

    /// Removes `span` and returns what was there, clipped, in address order.
    pub fn remove(&mut self, span: Span) -> Vec<(Span, V)> {
        if span.is_empty() {
            return Vec::new();
        }
        self.split_at(span.start);
        self.split_at(span.end);
        let keys: Vec<u64> = self
            .pieces
            .range(span.start..span.end)
            .map(|(&k, _)| k)
            .collect();
        keys.into_iter()
            .filter_map(|k| {
                self.pieces
                    .remove(&k)
                    .map(|(end, v)| (Span::new(k, end), v))
            })
            .collect()
    }

    /// Calls `change` on every held piece inside `span` (split at its edges), then merges
    /// neighbours that became equal. Gaps stay gaps.
    pub fn update(&mut self, span: Span, mut change: impl FnMut(Span, &mut V)) {
        if span.is_empty() {
            return;
        }
        self.split_at(span.start);
        self.split_at(span.end);
        for (&start, (end, v)) in self.pieces.range_mut(span.start..span.end) {
            change(Span::new(start, *end), v);
        }
        self.merge_near(span);
    }

    /// Removes, inside `span`, the pieces for which `keep` says no.
    pub fn retain(&mut self, span: Span, mut keep: impl FnMut(Span, &V) -> bool) {
        if span.is_empty() {
            return;
        }
        self.split_at(span.start);
        self.split_at(span.end);
        let drop: Vec<u64> = self
            .pieces
            .range(span.start..span.end)
            .filter(|&(&start, (end, v))| !keep(Span::new(start, *end), v))
            .map(|(&k, _)| k)
            .collect();
        for k in drop {
            self.pieces.remove(&k);
        }
        self.merge_near(span);
    }

    /// Splits the piece that crosses `at`, if one does.
    fn split_at(&mut self, at: u64) {
        let Some((&start, (end, v))) = self.pieces.range(..at).next_back() else {
            return;
        };
        if *end <= at {
            return;
        }
        let (end, tail) = (*end, v.skip(at - start));
        if let Some(head) = self.pieces.get_mut(&start) {
            head.0 = at;
        }
        self.pieces.insert(at, (end, tail));
    }

    /// Merges equal neighbours from the piece before `span` to the piece after it.
    fn merge_near(&mut self, span: Span) {
        let first = self
            .pieces
            .range(..span.start)
            .next_back()
            .map_or(span.start, |(&k, _)| k);
        let keys: Vec<u64> = self
            .pieces
            .range(first..=span.end)
            .map(|(&k, _)| k)
            .collect();
        let mut keys = keys.into_iter();
        let Some(mut current) = keys.next() else {
            return;
        };
        for next in keys {
            let joins = {
                let (end, v) = &self.pieces[&current];
                let (_, next_v) = &self.pieces[&next];
                *end == next && v.skip(next - current) == *next_v
            };
            if joins {
                if let Some((next_end, _)) = self.pieces.remove(&next)
                    && let Some(cur) = self.pieces.get_mut(&current)
                {
                    cur.0 = next_end;
                }
            } else {
                current = next;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Piece for char {}
    impl Piece for u8 {}

    /// An offset that advances with the range, like a view's offset in its section.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Off(u64);
    impl Piece for Off {
        fn skip(&self, by: u64) -> Self {
            Off(self.0 + by)
        }
    }

    fn s(a: u64, b: u64) -> Span {
        Span::new(a, b)
    }

    #[test]
    fn insert_splits_and_merges() {
        let mut m = RangeMap::new();
        m.insert(s(0, 100), 'a');
        m.insert(s(40, 60), 'b');
        assert_eq!(
            m.overlapping(s(0, 100)),
            vec![(s(0, 40), 'a'), (s(40, 60), 'b'), (s(60, 100), 'a')]
        );
        // Setting the middle back merges the three into one.
        m.insert(s(40, 60), 'a');
        assert_eq!(m.piece_count(), 1);
        assert_eq!(m.get(99), Some((s(0, 100), &'a')));
        assert_eq!(m.get(100), None);
    }

    /// Many spans set at once leave the map as one insert each does, whatever was there:
    /// pieces of the same value and of others, cut by the spans, between them, touching
    /// them, and on both sides.
    #[test]
    fn spans_set_at_once_leave_what_one_insert_each_leaves() {
        let mut seed = 0x9e37_79b9_u32;
        let mut next = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % n
        };
        for round in 0..200 {
            let mut m = RangeMap::new();
            for _ in 0..next(40) {
                let a = u64::from(next(1000));
                m.insert(s(a, a + 1 + u64::from(next(60))), next(3) as u8);
            }
            // Sorted, disjoint, some touching, a few (under the bulk path) or many.
            let mut spans = Vec::new();
            let mut at = u64::from(next(50));
            for _ in 0..(1 + next(if round % 4 == 0 { 6 } else { 60 })) {
                let len = 1 + u64::from(next(12));
                spans.push(s(at, at + len));
                at += len + u64::from(next(20));
            }
            let value = next(3) as u8;
            let mut one_by_one = m.clone();
            for &sp in &spans {
                one_by_one.insert(sp, value);
            }
            m.insert_all(&spans, &value);
            let all = s(0, 5000);
            assert_eq!(m.overlapping(all), one_by_one.overlapping(all), "round {round}: {spans:?}");
            assert_eq!(m.piece_count(), one_by_one.piece_count(), "round {round}: merged alike");
        }
        // Nothing to set changes nothing.
        let mut m = RangeMap::new();
        m.insert(s(0, 10), 1u8);
        m.insert_all(&[], &2);
        assert_eq!(m.overlapping(s(0, 20)), vec![(s(0, 10), 1)]);
    }

    #[test]
    fn remove_clips_and_leaves_gaps() {
        let mut m = RangeMap::new();
        m.insert(s(0, 100), ());
        let removed = m.remove(s(30, 50));
        assert_eq!(removed, vec![(s(30, 50), ())]);
        assert_eq!(m.gaps(s(0, 120)), vec![s(30, 50), s(100, 120)]);
        assert!(m.covers(s(0, 30)) && !m.covers(s(0, 31 + 20)));
    }

    #[test]
    fn update_touches_only_held_parts_then_merges() {
        let mut m = RangeMap::new();
        m.insert(s(0, 10), 1u8);
        m.insert(s(20, 30), 2u8);
        m.update(s(5, 25), |_, v| *v = 7);
        assert_eq!(
            m.overlapping(s(0, 30)),
            vec![(s(0, 5), 1), (s(5, 10), 7), (s(20, 25), 7), (s(25, 30), 2)]
        );
        assert_eq!(
            m.gaps(s(0, 30)),
            vec![s(10, 20)],
            "a gap is not filled by an update"
        );
        m.update(s(0, 30), |_, v| *v = 7);
        assert_eq!(m.piece_count(), 2, "merged on each side of the gap");
    }

    #[test]
    fn offsets_split_and_merge_only_when_continuous() {
        let mut m = RangeMap::new();
        m.insert(s(0x1000, 0x3000), Off(0x10_0000));
        // A split keeps the offset of each part.
        m.insert(s(0x1800, 0x2000), Off(0x50_0000));
        assert_eq!(
            m.get(0x2800).map(|(sp, v)| (sp, *v)),
            Some((s(0x2000, 0x3000), Off(0x10_1000)))
        );
        // Putting back the continuous offset merges again.
        m.insert(s(0x1800, 0x2000), Off(0x10_0800));
        assert_eq!(m.piece_count(), 1);
        // Adjacent but not continuous: kept apart.
        m.insert(s(0x3000, 0x4000), Off(0));
        assert_eq!(m.piece_count(), 2);
        assert_eq!(
            m.overlapping(s(0x2fff, 0x3001)),
            vec![
                (s(0x2fff, 0x3000), Off(0x10_1fff)),
                (s(0x3000, 0x3001), Off(0))
            ]
        );
    }

    #[test]
    fn retain_drops_chosen_pieces() {
        let mut m = RangeMap::new();
        m.insert(s(0, 10), 1u8);
        m.insert(s(10, 20), 2u8);
        m.insert(s(20, 30), 1u8);
        m.retain(s(5, 25), |_, v| *v != 2);
        assert_eq!(m.overlapping(s(0, 30)), vec![(s(0, 10), 1), (s(20, 30), 1)]);
    }

    #[test]
    fn edges_of_the_address_space() {
        let mut m = RangeMap::new();
        m.insert(s(u64::MAX - 10, u64::MAX), ());
        m.insert(s(0, 1), ());
        assert_eq!(m.gaps(s(0, u64::MAX)), vec![s(1, u64::MAX - 10)]);
    }
}
