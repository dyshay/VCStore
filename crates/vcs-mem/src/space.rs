//! The title's address space: reservations, sections, views and private commits.
//!
//! It answers two questions everything else asks: where an address's bytes live
//! ([`AddressSpace::resolve`]) and at which addresses a physical range shows
//! ([`AddressSpace::views_of`]). The second is how a GPU write lands "to every view of it"
//! and why classes are kept by physical range.
//!
//! The second question is asked for every block a guard or write-watch covers, and the
//! census found tens of thousands of views at once, so it is answered from an index: per
//! 64 KiB physical page, the views that show part of it. The index is redone around each
//! change to the views (the pieces a change touches, and the neighbours it may merge with).

use std::collections::HashMap;

use crate::iface::{MemError, Protection, SectionId};
use crate::range_map::{Piece, RangeMap};
use crate::span::{Addr, Backing, PAGE_64K, PhysSpan, Span};

/// The byte span of a physical page number, if it fits in the address space.
pub(crate) fn physical_page(number: u64) -> Option<PhysSpan> {
    let start = number.checked_mul(PAGE_64K)?;
    let end = start.checked_add(PAGE_64K)?;
    Some(PhysSpan::new(Backing::Pages, Span::new(start, end)))
}

/// What one mapped range of addresses shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mapping {
    /// Where its bytes live.
    pub backing: Backing,
    /// Offset in the backing of the range's first byte.
    pub offset: u64,
    /// What the CPU may do through this view.
    pub prot: Protection,
}

impl Piece for Mapping {
    fn skip(&self, by: u64) -> Self {
        Self {
            offset: self.offset + by,
            ..*self
        }
    }
}

impl Mapping {
    /// The physical span shown at `va` (a part of the range this mapping was read for,
    /// already clipped by [`RangeMap::overlapping`]).
    #[must_use]
    pub const fn phys(self, va: Span) -> PhysSpan {
        PhysSpan::new(self.backing, Span::new(self.offset, self.offset + va.len()))
    }
}

/// The title's address space.
#[derive(Clone, Debug, Default)]
pub struct AddressSpace {
    reserved: RangeMap<()>,
    views: RangeMap<Mapping>,
    /// Live section handles and their sizes.
    sections: HashMap<SectionId, u64>,
    next_private: u64,
    /// Per 64 KiB physical page, the first address of each piece of `views` that shows
    /// part of it.
    by_page: HashMap<(Backing, u64), Vec<Addr>>,
    /// Pieces of `views` per backing.
    shown: HashMap<Backing, u64>,
}

/// The 64 KiB pages a physical range touches.
fn pages_of(phys: PhysSpan) -> std::ops::Range<u64> {
    phys.span.start / PAGE_64K..phys.span.end.div_ceil(PAGE_64K)
}

impl AddressSpace {
    /// An empty address space.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Changes the views over `span` with `change`, keeping the index: the pieces around
    /// `span` (those a change may split, replace or merge with) are taken out of it before
    /// and put back after.
    fn edit_views<R>(&mut self, span: Span, change: impl FnOnce(&mut RangeMap<Mapping>) -> R) -> R {
        let around = Span::new(span.start.saturating_sub(1), span.end.saturating_add(1));
        for (va, m) in self.views.whole(around) {
            self.unindex(va, m);
        }
        let r = change(&mut self.views);
        for (va, m) in self.views.whole(around) {
            self.index(va, m);
        }
        r
    }

    fn index(&mut self, va: Span, m: Mapping) {
        for page in pages_of(m.phys(va)) {
            self.by_page
                .entry((m.backing, page))
                .or_default()
                .push(va.start);
        }
        *self.shown.entry(m.backing).or_default() += 1;
    }

    fn unindex(&mut self, va: Span, m: Mapping) {
        for page in pages_of(m.phys(va)) {
            if let Some(list) = self.by_page.get_mut(&(m.backing, page)) {
                list.retain(|&a| a != va.start);
                if list.is_empty() {
                    self.by_page.remove(&(m.backing, page));
                }
            }
        }
        if let Some(n) = self.shown.get_mut(&m.backing) {
            *n -= 1;
            if *n == 0 {
                self.shown.remove(&m.backing);
            }
        }
    }

    /// Reserves `span`. A reservation may not overlap another.
    pub fn reserve(&mut self, span: Span) -> Result<(), MemError> {
        if !self.reserved.overlapping(span).is_empty() {
            return Err(MemError::Overlap(span));
        }
        self.reserved.insert(span, ());
        Ok(())
    }

    /// Ends the reservation over `span` and unmaps what was there; returns the removed
    /// mappings.
    pub fn release(&mut self, span: Span) -> Vec<(Span, PhysSpan)> {
        self.reserved.remove(span);
        self.unmap(span)
    }

    /// A new section of `bytes` bytes.
    pub fn section_created(&mut self, section: SectionId, bytes: u64) -> Result<(), MemError> {
        if self.sections.contains_key(&section) {
            return Err(MemError::SectionExists(section));
        }
        self.sections.insert(section, bytes);
        Ok(())
    }

    /// The section's handle is closed. Returns whether a view still shows it.
    pub fn section_gone(&mut self, section: SectionId) -> Result<bool, MemError> {
        if self.sections.remove(&section).is_none() {
            return Err(MemError::NoSection(section));
        }
        Ok(self.is_shown(Backing::Section(section)))
    }

    /// Maps `span` to the section's bytes from `offset`, replacing what was mapped there.
    pub fn map_view(
        &mut self,
        span: Span,
        section: SectionId,
        offset: u64,
        prot: Protection,
    ) -> Result<(), MemError> {
        let bytes = *self
            .sections
            .get(&section)
            .ok_or(MemError::NoSection(section))?;
        if offset.checked_add(span.len()).is_none_or(|end| end > bytes) {
            return Err(MemError::BeyondSection(section));
        }
        let m = Mapping {
            backing: Backing::Section(section),
            offset,
            prot,
        };
        self.edit_views(span, |views| views.insert(span, m));
        Ok(())
    }

    /// The range `map_pages` would cover, if `at` is page-aligned and it fits.
    #[must_use]
    pub fn pages_span(at: Addr, count: usize) -> Option<Span> {
        if !at.is_multiple_of(PAGE_64K) {
            return None;
        }
        Span::at(at, (count as u64).checked_mul(PAGE_64K)?)
    }

    /// Maps 64 KiB physical pages at `at`, one after the other, replacing what was mapped
    /// there. As on the console, the range must have been reserved; neighbouring pages
    /// whose numbers follow each other end up in one mapping.
    pub fn map_pages(&mut self, at: Addr, pages: &[u64], prot: Protection) -> Result<(), MemError> {
        let span =
            Self::pages_span(at, pages.len()).ok_or(MemError::NotReserved(Span::new(at, at)))?;
        if let Some(&gap) = self.reserved.gaps(span).first() {
            return Err(MemError::NotReserved(gap));
        }
        if let Some(&n) = pages.iter().find(|&&n| physical_page(n).is_none()) {
            return Err(MemError::BadPage(n));
        }
        self.edit_views(span, |views| {
            for (i, &n) in pages.iter().enumerate() {
                let va = at + i as u64 * PAGE_64K;
                views.insert(
                    Span::new(va, va + PAGE_64K),
                    Mapping {
                        backing: Backing::Pages,
                        offset: n * PAGE_64K,
                        prot,
                    },
                );
            }
        });
        Ok(())
    }

    /// Commits private memory at `span`; returns its new backing (offsets from 0).
    pub fn commit_private(&mut self, span: Span, prot: Protection) -> Result<Backing, MemError> {
        if !self.views.overlapping(span).is_empty() {
            return Err(MemError::Overlap(span));
        }
        self.next_private += 1;
        let backing = Backing::Private(self.next_private);
        let m = Mapping {
            backing,
            offset: 0,
            prot,
        };
        self.edit_views(span, |views| views.insert(span, m));
        Ok(backing)
    }

    /// Unmaps whatever is mapped in `span` (a part of a view may be unmapped); returns
    /// what was removed.
    pub fn unmap(&mut self, span: Span) -> Vec<(Span, PhysSpan)> {
        self.edit_views(span, |views| views.remove(span))
            .into_iter()
            .map(|(va, m)| (va, m.phys(va)))
            .collect()
    }

    /// Sets the protection of every view over `span`, which must be mapped throughout.
    pub fn protect(&mut self, span: Span, prot: Protection) -> Result<(), MemError> {
        if let Some(&gap) = self.views.gaps(span).first() {
            return Err(MemError::Unmapped(gap));
        }
        self.edit_views(span, |views| views.update(span, |_, m| m.prot = prot));
        Ok(())
    }

    /// The mapped parts of `span` and where they live, in address order; unmapped parts
    /// are skipped.
    #[must_use]
    pub fn mapped(&self, span: Span) -> Vec<(Span, PhysSpan)> {
        self.views
            .overlapping(span)
            .into_iter()
            .map(|(va, m)| (va, m.phys(va)))
            .collect()
    }

    /// The bytes mapped without a gap from `at` on, `most` at most; empty when `at` is
    /// not mapped. One lookup per view, stopping at the first gap, so a long run of
    /// small views costs only what it covers.
    #[must_use]
    pub fn mapped_run(&self, at: Addr, most: u64) -> Span {
        let limit = at.saturating_add(most);
        let mut end = at;
        while end < limit {
            let Some((va, _)) = self.views.get(end) else {
                break;
            };
            end = va.end;
        }
        Span::new(at, end.min(limit))
    }

    /// Where every byte of `span` lives, in address order, or the first unmapped part.
    pub fn resolve(&self, span: Span) -> Result<Vec<(Span, PhysSpan)>, MemError> {
        if let Some(&gap) = self.views.gaps(span).first() {
            return Err(MemError::Unmapped(gap));
        }
        Ok(self.mapped(span))
    }

    /// The mapping at `at`.
    #[must_use]
    pub fn mapping_at(&self, at: Addr) -> Option<(Span, Mapping)> {
        self.views.get(at).map(|(va, m)| (va, *m))
    }

    /// Every address range that shows a part of `phys`, with the part it shows, in
    /// address order. From the index; a range of more pages than the index holds is
    /// answered by a scan of every view instead.
    #[must_use]
    pub fn views_of(&self, phys: PhysSpan) -> Vec<(Span, PhysSpan)> {
        let pages = pages_of(phys);
        if pages.end - pages.start > self.by_page.len() as u64 {
            return self.views_of_scan(phys);
        }
        let mut starts: Vec<Addr> = pages
            .filter_map(|p| self.by_page.get(&(phys.backing, p)))
            .flatten()
            .copied()
            .collect();
        starts.sort_unstable();
        starts.dedup();
        starts
            .into_iter()
            .filter_map(|at| self.views.get(at).and_then(|(va, m)| shows(va, *m, phys)))
            .collect()
    }

    /// [`views_of`](Self::views_of) by a scan of every view.
    fn views_of_scan(&self, phys: PhysSpan) -> Vec<(Span, PhysSpan)> {
        self.views
            .pieces()
            .filter_map(|(va, m)| shows(va, *m, phys))
            .collect()
    }

    /// Whether some view shows a byte of `backing`.
    #[must_use]
    pub fn is_shown(&self, backing: Backing) -> bool {
        self.shown.contains_key(&backing)
    }

    /// The size of a live section.
    #[must_use]
    pub fn section_bytes(&self, section: SectionId) -> Option<u64> {
        self.sections.get(&section).copied()
    }
}

/// The part of `phys` the view piece `va` (mapping `m`) shows, and where.
fn shows(va: Span, m: Mapping, phys: PhysSpan) -> Option<(Span, PhysSpan)> {
    if m.backing != phys.backing {
        return None;
    }
    let shown = Span::new(m.offset, m.offset + va.len());
    let both = shown.intersect(phys.span)?;
    let at = va.start + (both.start - m.offset);
    Some((
        Span::new(at, at + both.len()),
        PhysSpan::new(m.backing, both),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(a: u64, b: u64) -> Span {
        Span::new(a, b)
    }

    #[test]
    fn two_views_of_one_section_alias() {
        let mut a = AddressSpace::new();
        a.section_created(7, 0x2_0000).unwrap();
        a.map_view(s(0x10_0000, 0x12_0000), 7, 0, Protection::READ_WRITE)
            .unwrap();
        a.map_view(s(0x50_0000, 0x50_1000), 7, 0x1_0000, Protection::READ)
            .unwrap();
        // The second view shows offset 0x10000.., which the first shows at 0x110000.
        let at_b = a.resolve(s(0x50_0000, 0x50_0010)).unwrap();
        let phys = at_b[0].1;
        assert_eq!(
            phys,
            PhysSpan::new(Backing::Section(7), s(0x1_0000, 0x1_0010))
        );
        let views = a.views_of(phys);
        assert_eq!(
            views.iter().map(|v| v.0).collect::<Vec<_>>(),
            vec![s(0x11_0000, 0x11_0010), s(0x50_0000, 0x50_0010)]
        );
        // Per-view protection.
        assert_eq!(
            a.mapping_at(0x11_0000).unwrap().1.prot,
            Protection::READ_WRITE
        );
        assert_eq!(a.mapping_at(0x50_0000).unwrap().1.prot, Protection::READ);
    }

    #[test]
    fn protect_splits_a_view_and_keeps_offsets() {
        let mut a = AddressSpace::new();
        a.section_created(1, 0x4000).unwrap();
        a.map_view(s(0x1000, 0x5000), 1, 0, Protection::READ_WRITE)
            .unwrap();
        a.protect(s(0x2000, 0x3000), Protection::NONE).unwrap();
        let (_, m) = a.mapping_at(0x2800).unwrap();
        assert_eq!((m.offset, m.prot), (0x1000, Protection::NONE));
        let (va, m) = a.mapping_at(0x3000).unwrap();
        assert_eq!((va, m.offset), (s(0x3000, 0x5000), 0x2000));
        // Back to read-write: one view again.
        a.protect(s(0x2000, 0x3000), Protection::READ_WRITE)
            .unwrap();
        assert_eq!(a.mapping_at(0x1000).unwrap().0, s(0x1000, 0x5000));
        assert_eq!(
            a.protect(s(0x4000, 0x6000), Protection::READ),
            Err(MemError::Unmapped(s(0x5000, 0x6000)))
        );
    }

    #[test]
    fn mapping_rules() {
        let mut a = AddressSpace::new();
        a.reserve(s(0, 0x10_0000)).unwrap();
        assert_eq!(
            a.reserve(s(0x8_0000, 0x20_0000)),
            Err(MemError::Overlap(s(0x8_0000, 0x20_0000)))
        );
        assert_eq!(
            a.map_view(s(0, 0x1000), 3, 0, Protection::READ),
            Err(MemError::NoSection(3))
        );
        a.section_created(3, 0x1000).unwrap();
        assert_eq!(
            a.map_view(s(0, 0x2000), 3, 0, Protection::READ),
            Err(MemError::BeyondSection(3))
        );
        a.map_view(s(0, 0x1000), 3, 0, Protection::READ).unwrap();
        let p = a
            .commit_private(s(0x1000, 0x3000), Protection::READ_WRITE)
            .unwrap();
        assert_eq!(
            a.resolve(s(0x2000, 0x2001)).unwrap()[0].1,
            PhysSpan::new(p, s(0x1000, 0x1001))
        );
        assert_eq!(
            a.resolve(s(0x2000, 0x4000)),
            Err(MemError::Unmapped(s(0x3000, 0x4000)))
        );
        // A closed handle leaves its views working.
        assert_eq!(a.section_gone(3), Ok(true));
        assert!(a.resolve(s(0, 0x1000)).is_ok());
        let removed = a.release(s(0, 0x10_0000));
        assert_eq!(removed.len(), 2);
        assert!(!a.is_shown(p));
    }

    /// The index answers as a scan of every view would, through random mappings,
    /// unmappings and protection changes over pages and sections that alias.
    #[test]
    fn the_index_agrees_with_a_scan() {
        const P: u64 = PAGE_64K;
        let mut a = AddressSpace::new();
        a.reserve(s(0, 0x100 * P)).unwrap();
        a.section_created(1, 16 * P).unwrap();
        a.section_created(2, 16 * P).unwrap();
        let mut x: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for round in 0..3000 {
            let at = next(0xf0) * P + if next(4) == 0 { next(P) & !0xfff } else { 0 };
            let len = (next(6) + 1) * P / if next(3) == 0 { 4 } else { 1 };
            let span = s(at, at + len);
            let prot = if next(2) == 0 {
                Protection::READ
            } else {
                Protection::READ_WRITE
            };
            match next(5) {
                0 => {
                    let pages: Vec<u64> = (0..=next(4)).map(|_| next(12)).collect();
                    let _ = a.map_pages(at & !(P - 1), &pages, prot);
                }
                1 => {
                    let sec = next(2) + 1;
                    let _ = a.map_view(span, sec, next(8) * P, prot);
                }
                2 => {
                    a.unmap(span);
                }
                3 => {
                    if a.views.gaps(span).is_empty() {
                        a.protect(span, prot).unwrap();
                    }
                }
                _ => {
                    if a.views.overlapping(span).is_empty() {
                        a.commit_private(span, prot).unwrap();
                    }
                }
            }
            for backing in [Backing::Pages, Backing::Section(1), Backing::Section(2)] {
                let n = next(16);
                let phys = PhysSpan::new(backing, s(n * P + next(P), (n + 2) * P));
                assert_eq!(a.views_of(phys), a.views_of_scan(phys), "round {round}");
                assert_eq!(
                    a.is_shown(backing),
                    a.views.pieces().any(|(_, m)| m.backing == backing)
                );
            }
        }
        let indexed: usize = a.by_page.values().map(Vec::len).sum();
        assert!(indexed > 0);
        a.release(s(0, 0x100 * P));
        assert!(a.by_page.is_empty() && a.shown.is_empty());
    }

    #[test]
    fn physical_pages_map_anywhere_and_replace() {
        const P: u64 = PAGE_64K;
        let mut a = AddressSpace::new();
        assert_eq!(
            a.map_pages(0x100 * P, &[7], Protection::READ),
            Err(MemError::NotReserved(s(0x100 * P, 0x101 * P)))
        );
        a.reserve(s(0x100 * P, 0x110 * P)).unwrap();
        a.reserve(s(0x200 * P, 0x210 * P)).unwrap();
        // Pages 7 and 8 follow each other: one mapping. Page 3 after them: another.
        a.map_pages(0x100 * P, &[7, 8, 3], Protection::READ_WRITE)
            .unwrap();
        assert_eq!(a.mapping_at(0x100 * P).unwrap().0, s(0x100 * P, 0x102 * P));
        // The same page 8 at a second address, read-only.
        a.map_pages(0x200 * P, &[8], Protection::READ).unwrap();
        let phys = PhysSpan::new(Backing::Pages, s(8 * P, 8 * P + 4));
        let at: Vec<Span> = a.views_of(phys).into_iter().map(|v| v.0).collect();
        assert_eq!(
            at,
            vec![s(0x101 * P, 0x101 * P + 4), s(0x200 * P, 0x200 * P + 4)]
        );
        // Mapping over a mapped page replaces it.
        a.map_pages(0x101 * P, &[9], Protection::READ_WRITE)
            .unwrap();
        assert_eq!(a.views_of(phys).len(), 1);
        assert_eq!(
            a.map_pages(0x100 * P + 1, &[1], Protection::READ),
            Err(MemError::NotReserved(s(0x100 * P + 1, 0x100 * P + 1)))
        );
    }

    #[test]
    fn physical_page_numbers_past_the_address_space_are_refused() {
        let mut a = AddressSpace::new();
        let at = 0x100 * PAGE_64K;
        a.reserve(Span::new(at, at + PAGE_64K)).unwrap();
        for page in [u64::MAX / PAGE_64K, u64::MAX] {
            assert_eq!(
                a.map_pages(at, &[page], Protection::READ_WRITE),
                Err(MemError::BadPage(page))
            );
        }
    }
}
