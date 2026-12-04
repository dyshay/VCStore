//! "Always copy": milestone A's first `mem`, and the oracle every later class is checked
//! against .
//!
//! - Every range a submission reads or writes is copied from title memory to the card
//!   when it is submitted. Written ranges are copied too: a submission may write only part
//!   of what it declares, and the rest must keep the title's bytes when it is landed.
//! - Every range the GPU writes is copied back after its fence, data before labels.
//! - Nothing is watched: there are no guards and no faults.
//!
//! Two rules keep it right where a naive copy would not be:
//! - **The card's copy is newer while a GPU write is in flight.** A submission reading
//!   what an earlier one writes, before that one is landed, must see the GPU's bytes, as
//!   on the console. So the copy in skips ranges with a GPU write in flight.
//! - **The last writer lands.** If two submissions write a range, only the later one's
//!   bytes land there; and a kernel write over a range forgets GPU writes still in flight
//!   over it, so they cannot overwrite what the kernel put there.
//!
//! Classes are recorded (allocation hints, mapping) and copies are counted under them, so
//! the counters say what "always copy" costs per class; nothing here acts on a class.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::time::Instant;

use crate::card::{
    CardMemory, CardSubmission, FakeCard, FakeTitle, TitleMemory, buffer_len, part_of,
};
use crate::class::{Cause, Class, ClassBook, ClassCounters};
use crate::iface::{
    Attrs, Fence, KernelWrite, LockId, Mem, MemError, Protection, SectionId, Submission,
};
use crate::range_map::{Piece, RangeMap};
use crate::span::{Addr, Backing, PhysSpan, Span};

/// The address a physical piece was reached through (for the copy in).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Via(Addr);

impl Piece for Via {
    fn skip(&self, by: u64) -> Self {
        Self(self.0 + by)
    }
}

/// A submission whose writes are not landed yet.
#[derive(Clone, Debug)]
struct Pending {
    fence: Fence,
    /// Its writes, then its labels: the order they land in.
    targets: Vec<PhysSpan>,
    /// How many of `targets` are writes (the rest are labels).
    writes: usize,
}

/// What "always copy" did, beyond the per-class counters.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CopyStats {
    /// Submissions taken.
    pub submissions: u64,
    /// Bytes copied to the card.
    pub bytes_in: u64,
    /// Bytes landed from the card.
    pub bytes_out: u64,
    /// Bytes not copied in because a GPU write was in flight over them.
    pub kept_on_card: u64,
    /// Bytes a GPU write left that no view showed when they were to land.
    pub unlandable: u64,
    /// Kernel writes announced (begun, or reported after).
    pub kernel_writes: u64,
    /// Bytes of GPU writes in flight that a kernel write made moot.
    pub dropped_by_kernel: u64,
}

/// The "always copy" `mem`.
#[derive(Debug)]
pub struct AlwaysCopy<T, C> {
    space: crate::space::AddressSpace,
    book: ClassBook,
    attrs: RangeMap<Attrs>,
    title: T,
    card: C,
    /// For each physical range a GPU write in flight covers, the fence of its last writer.
    in_flight: HashMap<Backing, RangeMap<Fence>>,
    pending: VecDeque<Pending>,
    submitted: Fence,
    passed: Fence,
    /// Submissions past `passed` that finished on their own queue
    /// ([`Mem::retire_one`]).
    passed_alone: BTreeSet<Fence>,
    /// Ranges the HLE holds, by lock, with when each was taken.
    locks: HashMap<u64, (std::time::Instant, Vec<PhysSpan>)>,
    next_lock: u64,
    kernel: HashMap<u64, Span>,
    next_kernel: u64,
    stats: CopyStats,
}

impl<T: TitleMemory, C: CardMemory> AlwaysCopy<T, C> {
    /// A `mem` over these two sides, with an empty address space.
    pub fn new(title: T, card: C) -> Self {
        Self {
            space: crate::space::AddressSpace::new(),
            book: ClassBook::new(),
            attrs: RangeMap::new(),
            title,
            card,
            in_flight: HashMap::new(),
            pending: VecDeque::new(),
            submitted: Fence(0),
            passed: Fence(0),
            passed_alone: BTreeSet::new(),
            locks: HashMap::new(),
            next_lock: 0,
            kernel: HashMap::new(),
            next_kernel: 0,
            stats: CopyStats::default(),
        }
    }

    /// The address space.
    pub const fn space(&self) -> &crate::space::AddressSpace {
        &self.space
    }

    /// Classes and transitions.
    pub const fn book(&self) -> &ClassBook {
        &self.book
    }

    /// What was copied.
    pub const fn stats(&self) -> CopyStats {
        self.stats
    }

    /// The title's side.
    pub const fn title(&self) -> &T {
        &self.title
    }

    /// The title's side, to change.
    pub const fn title_mut(&mut self) -> &mut T {
        &mut self.title
    }

    /// The card's side.
    pub const fn card(&self) -> &C {
        &self.card
    }

    /// The card's side, to change (tests: how the fake card writes).
    pub const fn card_mut(&mut self) -> &mut C {
        &mut self.card
    }

    /// The attributes last given for `at`.
    pub fn attrs_at(&self, at: Addr) -> Option<Attrs> {
        self.attrs.get(at).map(|(_, a)| *a)
    }

    /// Whether a GPU write is in flight over any byte of `phys`.
    pub fn in_flight_over(&self, phys: PhysSpan) -> bool {
        self.last_writer(phys).is_some()
    }

    /// The GPU writes in flight over a backing, by the fence of their last writer.
    pub(crate) fn in_flight_map(&self, backing: Backing) -> Option<&RangeMap<Fence>> {
        self.in_flight.get(&backing)
    }

    fn writers(&self, phys: PhysSpan) -> Vec<Fence> {
        self.in_flight
            .get(&phys.backing)
            .map_or_else(Vec::new, |m| {
                m.overlapping(phys.span)
                    .into_iter()
                    .map(|(_, f)| f)
                    .collect()
            })
    }

    fn last_writer(&self, phys: PhysSpan) -> Option<Fence> {
        self.in_flight
            .get(&phys.backing)?
            .overlapping(phys.span)
            .into_iter()
            .map(|(_, f)| f)
            .max()
    }

    fn locked(&self, phys: PhysSpan) -> bool {
        self.locks.values().flat_map(|(_, l)| l).any(|l| l.overlaps(phys))
    }

    /// Copies the parts of `phys` (reached at `va`) that no GPU write in flight covers.
    fn copy_in(&mut self, va: Addr, phys: PhysSpan) -> Result<(), MemError> {
        let parts = match self.in_flight.get(&phys.backing) {
            Some(m) => m.gaps(phys.span),
            None => vec![phys.span],
        };
        let kept: u64 = phys.span.len() - parts.iter().map(|s| s.len()).sum::<u64>();
        self.stats.kept_on_card += kept;
        let mut buf = Vec::new();
        for part in parts {
            let piece = PhysSpan::new(phys.backing, part);
            let at = va + (part.start - phys.span.start);
            let t = Instant::now();
            buf.resize(buffer_len(&self.title, part.len()), 0);
            self.title.read(at, piece, &mut buf)?;
            self.card.upload(piece, &buf)?;
            self.book.note_copy_in(piece, t.elapsed().as_nanos() as u64);
            self.stats.bytes_in += part.len();
        }
        Ok(())
    }

    /// Lands the bytes of `phys` submission `fence` changed (the title's stores to the
    /// others, made while it was in flight, stay), through a view of each part.
    fn land_changed(&mut self, fence: Fence, phys: PhysSpan) -> Result<(), MemError> {
        for part in self.card.changed(fence, phys)? {
            self.land(fence, PhysSpan::new(phys.backing, part))?;
        }
        Ok(())
    }

    /// Lands `phys` as submission `fence` left it, through a view of each part.
    fn land(&mut self, fence: Fence, phys: PhysSpan) -> Result<(), MemError> {
        let t = Instant::now();
        let mut buf = vec![0; buffer_len(&self.title, phys.span.len())];
        self.card.read_back(fence, phys, &mut buf)?;
        // Each physical byte is written once, through the first view that shows it: the
        // others show the same bytes.
        let mut done: RangeMap<()> = RangeMap::new();
        for (va, piece) in self.space.views_of(phys) {
            for part in done.gaps(piece.span) {
                let from = (part.start - phys.span.start) as usize;
                let at = va.start + (part.start - piece.span.start);
                let bytes = part_of(&buf, from, part.len());
                self.title
                    .write(at, PhysSpan::new(phys.backing, part), bytes)?;
                done.insert(part, ());
            }
        }
        let landed: u64 = done.pieces().map(|(s, ())| s.len()).sum();
        self.stats.bytes_out += landed;
        self.stats.unlandable += phys.span.len() - landed;
        self.book.note_copy_out(phys, t.elapsed().as_nanos() as u64);
        Ok(())
    }

    /// Lands every passed submission, in fence order, up to the first one a lock holds
    /// back (later ones wait behind it). A submission not passed yet does not hold back
    /// later ones that passed on their own queue: bytes both wrote stay with the later
    /// one (`in_flight`), so landings of one byte never pass each other.
    fn land_passed(&mut self) -> Result<(), MemError> {
        let mut i = 0;
        while let Some(front) = self.pending.get(i) {
            if front.fence > self.passed && !self.passed_alone.contains(&front.fence) {
                i += 1;
                continue;
            }
            if front.targets.iter().any(|&t| self.locked(t)) {
                break;
            }
            let Some(sub) = self.pending.remove(i) else {
                break;
            };
            self.passed_alone.remove(&sub.fence);
            for (i, &target) in sub.targets.iter().enumerate() {
                if i >= sub.writes {
                    // A label under a later write still in flight: landed now, when its
                    // own queue passed it; the later write lands what it changed after.
                    let later: Vec<Span> =
                        self.in_flight
                            .get(&target.backing)
                            .map_or_else(Vec::new, |m| {
                                m.overlapping(target.span)
                                    .into_iter()
                                    .filter(|&(_, f)| f > sub.fence)
                                    .map(|(s, _)| s)
                                    .collect()
                            });
                    for span in later {
                        self.land(sub.fence, PhysSpan::new(target.backing, span))?;
                    }
                }
                let mine: Vec<Span> =
                    self.in_flight
                        .get(&target.backing)
                        .map_or_else(Vec::new, |m| {
                            m.overlapping(target.span)
                                .into_iter()
                                .filter(|&(_, f)| f == sub.fence)
                                .map(|(s, _)| s)
                                .collect()
                        });
                for span in mine {
                    self.land_changed(sub.fence, PhysSpan::new(target.backing, span))?;
                    if let Some(m) = self.in_flight.get_mut(&target.backing) {
                        m.remove(span);
                    }
                }
            }
            self.card.release(sub.fence);
        }
        Ok(())
    }

    /// Waits for and lands every GPU write in flight over these pieces: each writer on
    /// its own, not every submission before it (those may be on a queue that waits for
    /// the CPU).
    fn settle_pieces(&mut self, pieces: &[(Span, PhysSpan)]) -> Result<(), MemError> {
        let writers: BTreeSet<Fence> = pieces.iter().flat_map(|&(_, p)| self.writers(p)).collect();
        for fence in writers {
            self.retire_one(fence)?;
        }
        match pieces.iter().find(|&&(_, p)| self.in_flight_over(p)) {
            Some(&(va, _)) => Err(MemError::Locked(va)),
            None => Ok(()),
        }
    }

    /// Forgets GPU writes in flight over `phys`: newer bytes are there.
    fn drop_in_flight(&mut self, phys: PhysSpan) {
        if let Some(m) = self.in_flight.get_mut(&phys.backing) {
            let dropped: u64 = m.remove(phys.span).iter().map(|(s, _)| s.len()).sum();
            self.stats.dropped_by_kernel += dropped;
        }
    }

    /// Forgets everything of a backing that no longer exists.
    fn forget_backing(&mut self, backing: Backing) {
        self.book.forget_backing(backing);
        self.in_flight.remove(&backing);
        self.card
            .forget(PhysSpan::new(backing, Span::new(0, u64::MAX)));
    }
}

/// Physical ranges with each byte once: overlapping or touching ranges of a backing
/// joined, in order. A submission's works name one range many times (every dispatch
/// writing one buffer): the card copies out and compares each byte once, not once per
/// work.
fn merged(spans: impl Iterator<Item = PhysSpan>) -> Vec<PhysSpan> {
    let mut v: Vec<PhysSpan> = spans.filter(|p| !p.span.is_empty()).collect();
    v.sort_by_key(|p| (p.backing, p.span.start));
    let mut out: Vec<PhysSpan> = Vec::with_capacity(v.len());
    for p in v {
        match out.last_mut() {
            Some(last) if last.backing == p.backing && p.span.start <= last.span.end => {
                last.span.end = last.span.end.max(p.span.end);
            }
            _ => out.push(p),
        }
    }
    out
}

impl<T: TitleMemory, C: CardMemory> Mem for AlwaysCopy<T, C> {
    fn maps(&self, span: Span) -> Option<bool> {
        Some(self.space.resolve(span).is_ok())
    }

    fn mapped_parts(&self, span: Span) -> Option<Vec<Span>> {
        Some(self.space.mapped(span).into_iter().map(|(va, _)| va).collect())
    }

    fn mapped_run(&self, at: Addr, most: u64) -> Option<Span> {
        Some(self.space.mapped_run(at, most))
    }

    fn held(&self, span: Span) -> Option<Vec<(Span, std::time::Duration)>> {
        let mut parts = Vec::new();
        if self.locks.is_empty() {
            return Some(parts);
        }
        for (va, phys) in self.space.mapped(span) {
            for (since, locked) in self.locks.values() {
                for l in locked.iter().filter(|l| l.backing == phys.backing) {
                    let (start, end) = (l.span.start.max(phys.span.start), l.span.end.min(phys.span.end));
                    if start < end {
                        let at = va.start + (start - phys.span.start);
                        parts.push((Span::new(at, at + (end - start)), since.elapsed()));
                    }
                }
            }
        }
        parts.sort_by_key(|&(s, _)| (s.start, s.end));
        Some(parts)
    }

    fn reserve(&mut self, span: Span) -> Result<(), MemError> {
        self.space.reserve(span)
    }

    fn release(&mut self, span: Span) -> Result<(), MemError> {
        // Land first: once unmapped, a private backing has nowhere to land.
        let pieces = self.space.mapped(span);
        self.settle_pieces(&pieces)?;
        for (_, phys) in self.space.release(span) {
            if matches!(phys.backing, Backing::Private(_)) {
                self.book.forget(phys);
                self.card.forget(phys);
            }
        }
        self.attrs.remove(span);
        Ok(())
    }

    fn section_created(&mut self, section: SectionId, bytes: u64) -> Result<(), MemError> {
        self.space.section_created(section, bytes)
    }

    fn section_gone(&mut self, section: SectionId) -> Result<(), MemError> {
        if !self.space.section_gone(section)? {
            self.forget_backing(Backing::Section(section));
        }
        Ok(())
    }

    fn map_pages(&mut self, at: Addr, pages: &[u64], prot: Protection) -> Result<(), MemError> {
        let span = crate::space::AddressSpace::pages_span(at, pages.len())
            .ok_or(MemError::NotReserved(Span::new(at, at)))?;
        // What was mapped there goes: land GPU writes through it first.
        let old = self.space.mapped(span);
        self.settle_pieces(&old)?;
        self.space.map_pages(at, pages, prot)?;
        for (_, phys) in self.space.mapped(span) {
            self.book.ensure(phys, Class::S, Cause::Mapped);
        }
        Ok(())
    }

    fn pages_freed(&mut self, pages: &[u64]) -> Result<(), MemError> {
        for &n in pages {
            let phys = crate::space::physical_page(n).ok_or(MemError::BadPage(n))?;
            if let Some(&(va, _)) = self.space.views_of(phys).first() {
                // The console refuses to free a page still mapped.
                return Err(MemError::Overlap(va));
            }
        }
        for &n in pages {
            let phys = crate::space::physical_page(n).ok_or(MemError::BadPage(n))?;
            self.book.forget(phys);
            if let Some(m) = self.in_flight.get_mut(&Backing::Pages) {
                m.remove(phys.span);
            }
            self.card.forget(phys);
        }
        Ok(())
    }

    fn map_view(
        &mut self,
        span: Span,
        section: SectionId,
        offset: u64,
        prot: Protection,
    ) -> Result<(), MemError> {
        let old = self.space.mapped(span);
        self.settle_pieces(&old)?;
        self.space.map_view(span, section, offset, prot)?;
        for (_, phys) in self.space.mapped(span) {
            self.book.ensure(phys, Class::S, Cause::Mapped);
        }
        Ok(())
    }

    fn unmap(&mut self, span: Span) -> Result<(), MemError> {
        // Land first: the landing goes through a view, and this may be the last one.
        let pieces = self.space.mapped(span);
        self.settle_pieces(&pieces)?;
        for (_, phys) in self.space.unmap(span) {
            if let Backing::Section(id) = phys.backing
                && self.space.section_bytes(id).is_none()
                && !self.space.is_shown(phys.backing)
            {
                self.forget_backing(phys.backing);
            }
        }
        self.attrs.remove(span);
        Ok(())
    }

    fn protect(&mut self, span: Span, prot: Protection) -> Result<(), MemError> {
        // No guards in this mode: the protection is kept as data for the classes.
        self.space.protect(span, prot)
    }

    fn allocate(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        let backing = self.space.commit_private(span, Protection::READ_WRITE)?;
        self.attrs.insert(span, attrs);
        self.book.ensure(
            PhysSpan::new(backing, Span::new(0, span.len())),
            Class::initial(attrs),
            Cause::Allocated,
        );
        Ok(())
    }

    fn set_attrs(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        let pieces = self.space.resolve(span)?;
        self.attrs.insert(span, attrs);
        for (_, phys) in pieces {
            // What the title says may set any class (class::allowed).
            let _ = self
                .book
                .set(phys, Class::initial(attrs), Cause::Attributes);
        }
        Ok(())
    }

    fn free(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.mapped(span);
        self.settle_pieces(&pieces)?;
        for (_, phys) in self.space.unmap(span) {
            if matches!(phys.backing, Backing::Private(_)) {
                self.book.forget(phys);
                if !self.space.is_shown(phys.backing) {
                    self.in_flight.remove(&phys.backing);
                }
            }
        }
        self.attrs.remove(span);
        Ok(())
    }

    fn kernel_write_begin(&mut self, span: Span) -> Result<KernelWrite, MemError> {
        let pieces = self.space.resolve(span)?;
        // A GPU write landing after the kernel's would replace the file's bytes.
        self.settle_pieces(&pieces)?;
        self.next_kernel += 1;
        self.kernel.insert(self.next_kernel, span);
        self.stats.kernel_writes += 1;
        Ok(KernelWrite::new(self.next_kernel))
    }

    fn kernel_write_end(&mut self, write: KernelWrite) -> Result<(), MemError> {
        let span = self
            .kernel
            .remove(&write.id())
            .ok_or(MemError::UnknownToken(write.id()))?;
        // A submission made while the kernel wrote may have declared a write over it: the
        // kernel's bytes are the newer.
        for (_, phys) in self.space.mapped(span) {
            self.drop_in_flight(phys);
        }
        Ok(())
    }

    fn kernel_wrote(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.resolve(span)?;
        self.stats.kernel_writes += 1;
        for (_, phys) in pieces {
            self.drop_in_flight(phys);
        }
        Ok(())
    }

    fn kernel_wrote_phys(&mut self, phys: PhysSpan) -> Result<(), MemError> {
        self.stats.kernel_writes += 1;
        self.drop_in_flight(phys);
        Ok(())
    }

    fn lock(&mut self, span: Span) -> Result<LockId, MemError> {
        let phys = self
            .space
            .mapped(span)
            .into_iter()
            .map(|(_, p)| p)
            .collect();
        self.next_lock += 1;
        self.locks.insert(self.next_lock, (std::time::Instant::now(), phys));
        Ok(LockId(self.next_lock))
    }

    fn unlock(&mut self, lock: LockId) -> Result<(), MemError> {
        self.locks
            .remove(&lock.0)
            .ok_or(MemError::UnknownToken(lock.0))?;
        self.land_passed()
    }

    fn submit(&mut self, sub: &Submission) -> Result<(), MemError> {
        if sub.fence <= self.submitted {
            return Err(MemError::FenceOrder {
                last: self.submitted,
                got: sub.fence,
            });
        }
        // Resolve and check everything before touching anything: a refused submission
        // changes nothing.
        let mut reads = Vec::new();
        for &span in &sub.reads {
            reads.extend(self.space.resolve(span)?);
        }
        let mut writes = Vec::new();
        for &span in &sub.writes {
            // Not where the title maps the GPU without write (#139): the console's card
            // cannot write there.
            for (va, phys) in self.space.resolve(span)? {
                writes.extend(crate::classed::gpu_writable(&self.attrs, va, phys).0);
            }
        }
        let mut labels = Vec::new();
        for label in &sub.labels {
            // 4 bytes 4-aligned or 8 bytes 8-aligned, as the console writes them.
            let sized =
                matches!(label.bytes, 4 | 8) && label.at.is_multiple_of(u64::from(label.bytes));
            let span = Span::at(label.at, u64::from(label.bytes)).filter(|_| sized);
            let span = span.ok_or(MemError::BadLabel(label.at))?;
            match self.space.resolve(span)?.as_slice() {
                [(_, phys)] => labels.push((*phys, label.value)),
                _ => return Err(MemError::BadLabel(label.at)),
            }
        }
        if let Some(&(va, _)) = reads.iter().chain(&writes).find(|&&(_, p)| self.locked(p)) {
            return Err(MemError::Locked(va));
        }
        if let Some(&(phys, _)) = labels.iter().find(|&&(p, _)| self.locked(p)) {
            return Err(MemError::Locked(phys.span));
        }

        let mut views: Vec<(Span, PhysSpan)> = reads.iter().chain(&writes).copied().collect();
        for (label, &(phys, _)) in sub.labels.iter().zip(&labels) {
            views.push((Span::new(label.at, label.at + phys.span.len()), phys));
        }
        self.card.shown(&views);

        // Copy in each physical byte once, however many spans or views name it.
        let mut wanted: HashMap<Backing, RangeMap<Via>> = HashMap::new();
        for &(va, phys) in reads.iter().chain(&writes) {
            wanted
                .entry(phys.backing)
                .or_default()
                .insert(phys.span, Via(va.start));
        }
        let mut wanted: Vec<(Backing, Vec<(Span, Via)>)> = wanted
            .into_iter()
            .map(|(b, m)| (b, m.pieces().map(|(s, v)| (s, *v)).collect()))
            .collect();
        wanted.sort_by_key(|w| w.0);
        for (backing, pieces) in wanted {
            for (span, via) in pieces {
                self.copy_in(via.0, PhysSpan::new(backing, span))?;
            }
        }

        let card_sub = CardSubmission {
            fence: sub.fence,
            reads: reads.iter().map(|r| r.1).collect(),
            writes: merged(writes.iter().map(|w| w.1)),
            labels: labels.clone(),
        };
        self.card.execute(&card_sub)?;

        let targets: Vec<PhysSpan> = card_sub
            .writes
            .iter()
            .copied()
            .chain(labels.iter().map(|l| l.0))
            .collect();
        for &t in &targets {
            self.in_flight
                .entry(t.backing)
                .or_default()
                .insert(t.span, sub.fence);
        }
        self.pending.push_back(Pending {
            fence: sub.fence,
            writes: card_sub.writes.len(),
            targets,
        });
        self.submitted = sub.fence;
        self.stats.submissions += 1;
        self.book.advance();
        Ok(())
    }

    fn retire(&mut self, fence: Fence) -> Result<(), MemError> {
        if fence > self.submitted {
            return Err(MemError::FenceNotSubmitted(fence));
        }
        self.card.wait(fence)?;
        self.passed = self.passed.max(fence);
        self.land_passed()
    }

    fn retire_one(&mut self, fence: Fence) -> Result<(), MemError> {
        if fence > self.submitted {
            return Err(MemError::FenceNotSubmitted(fence));
        }
        self.card.wait(fence)?;
        if fence > self.passed {
            self.passed_alone.insert(fence);
        }
        self.land_passed()
    }

    fn settle(&mut self, span: Span) -> Result<(), MemError> {
        let pieces = self.space.resolve(span)?;
        self.settle_pieces(&pieces)
    }

    fn update_label(
        &mut self,
        at: Addr,
        bytes: u8,
        f: &mut dyn FnMut(u64) -> u64,
    ) -> Result<u64, MemError> {
        let span = crate::iface::label_span(at, bytes)?;
        let pieces = self.space.resolve(span)?;
        let &[(_, phys)] = pieces.as_slice() else {
            return Err(MemError::BadLabel(at));
        };
        if self.locked(phys) {
            return Err(MemError::Locked(span));
        }
        // No wait for a submission still in flight over it (on another queue, perhaps
        // waiting for the CPU, which may wait for this label): it finishes after this
        // label in the card's order, so its bytes land over these, as they would on the
        // console. Every submission copies what it reads: the next one sees the value.
        self.title.update(at, phys, bytes, f)
    }

    fn counters(&self) -> ClassCounters {
        self.book.counters()
    }

    fn census(&self) -> Option<crate::census::Census> {
        Some(crate::census::take(&self.book, self.space()))
    }
}

/// The oracle on the fake card, as tests and the replay use it.
pub type FakeAlwaysCopy = AlwaysCopy<FakeTitle, FakeCard>;

impl FakeAlwaysCopy {
    /// "Always copy" on a fake title and a fake card.
    #[must_use]
    pub fn fake() -> Self {
        Self::new(FakeTitle::default(), FakeCard::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{DIGEST_START, digest, pattern};
    use crate::iface::{CpuCaching, GpuAccess, Label, UseHint};
    use crate::span::PAGE_64K;

    const SEC: SectionId = 5;

    fn s(a: u64, b: u64) -> Span {
        Span::new(a, b)
    }

    /// A section of 64 KiB shown at A (read-write) and at B (read-only).
    const A: u64 = 0x1000_0000;
    const B: u64 = 0x2000_0000;

    fn two_views() -> FakeAlwaysCopy {
        let mut m = FakeAlwaysCopy::fake();
        m.section_created(SEC, 0x1_0000).unwrap();
        m.map_view(s(A, A + 0x1_0000), SEC, 0, Protection::READ_WRITE)
            .unwrap();
        m.map_view(s(B, B + 0x1_0000), SEC, 0, Protection::READ)
            .unwrap();
        m
    }

    fn cpu_write(m: &mut FakeAlwaysCopy, span: Span, seed: u64) {
        for (_, phys) in m.space().resolve(span).unwrap() {
            m.title_mut().pages.fill(phys, seed);
        }
    }

    fn cpu_digest(m: &FakeAlwaysCopy, span: Span) -> u64 {
        let mut d = DIGEST_START;
        for (_, phys) in m.space().resolve(span).unwrap() {
            let mut buf = vec![0; phys.span.len() as usize];
            m.title().pages.read(phys, &mut buf);
            d = digest(d, &buf);
        }
        d
    }

    fn phys(off: u64) -> PhysSpan {
        PhysSpan::new(Backing::Section(SEC), s(off, off + 1))
    }

    fn sub(fence: u64, reads: &[Span], writes: &[Span]) -> Submission {
        Submission {
            fence: Fence(fence),
            reads: reads.to_vec(),
            writes: writes.to_vec(),
            labels: Vec::new(),
        }
    }

    #[test]
    fn cpu_write_through_one_view_is_read_by_the_card_through_another() {
        let mut m = two_views();
        cpu_write(&mut m, s(A + 0x100, A + 0x200), 42);
        m.submit(&sub(1, &[s(B + 0x100, B + 0x200)], &[])).unwrap();
        let want = cpu_digest(&m, s(A + 0x100, A + 0x200));
        assert_eq!(m.card().digests(), &[(Fence(1), want)]);
        assert_eq!(m.stats().bytes_in, 0x100);
    }

    #[test]
    fn gpu_writes_land_after_the_fence_to_every_view() {
        let mut m = two_views();
        m.submit(&sub(1, &[], &[s(B, B + 0x40)])).unwrap();
        assert_eq!(
            cpu_digest(&m, s(A, A + 0x40)),
            digest(DIGEST_START, &[0; 0x40]),
            "not landed before its fence"
        );
        m.retire(Fence(1)).unwrap();
        let mut b = [0; 1];
        m.title().pages.read(phys(0x3f), &mut b);
        assert_eq!(b[0], pattern(1, Backing::Section(SEC), 0x3f));
        assert_eq!(
            cpu_digest(&m, s(A, A + 0x40)),
            cpu_digest(&m, s(B, B + 0x40))
        );
        assert_eq!(m.card().held(), 0, "readback space released");
    }

    #[test]
    fn a_partial_write_keeps_the_title_bytes_around_it() {
        // The submission declares 0x100 bytes; the fake card writes all it declares, so
        // declare two and check the bytes between them survive the landing.
        let mut m = two_views();
        cpu_write(&mut m, s(A, A + 0x100), 7);
        let before = cpu_digest(&m, s(A + 0x40, A + 0x80));
        m.submit(&sub(1, &[], &[s(A, A + 0x40), s(A + 0x80, A + 0x100)]))
            .unwrap();
        m.retire(Fence(1)).unwrap();
        assert_eq!(cpu_digest(&m, s(A + 0x40, A + 0x80)), before);
    }

    #[test]
    fn a_later_submission_reads_the_gpu_bytes_not_stale_title_bytes() {
        let mut m = two_views();
        cpu_write(&mut m, s(A, A + 0x100), 3);
        m.submit(&sub(1, &[], &[s(A, A + 0x100)])).unwrap();
        // Not retired: the card's copy is newer than the title's.
        m.submit(&sub(2, &[s(B, B + 0x100)], &[])).unwrap();
        let gpu: Vec<u8> = (0..0x100)
            .map(|o| pattern(1, Backing::Section(SEC), o))
            .collect();
        assert_eq!(
            m.card().digests()[1],
            (Fence(2), digest(DIGEST_START, &gpu))
        );
        assert_eq!(
            m.stats().kept_on_card,
            0x100,
            "the second copy in skipped the bytes in flight"
        );
    }

    /// Works of one submission name one range many times; the card is given each byte
    /// once (overlapping or touching ranges of a backing joined), so a buffer written by
    /// every dispatch of a segment is copied out once, not once per dispatch.
    #[test]
    fn a_submission_s_writes_reach_the_card_each_byte_once() {
        let p = |b, a, e| PhysSpan::new(Backing::Section(b), s(a, e));
        let got = super::merged(
            [p(1, 0x100, 0x200), p(2, 0, 0x10), p(1, 0x100, 0x200), p(1, 0x180, 0x280), p(1, 0x280, 0x300), p(1, 0x400, 0x500), p(1, 0x50, 0x50)]
                .into_iter(),
        );
        assert_eq!(got, vec![p(1, 0x100, 0x300), p(1, 0x400, 0x500), p(2, 0, 0x10)]);

        let mut m = two_views();
        let w = s(A, A + 0x100);
        m.submit(&sub(1, &[w], &[w, w, s(A + 0x80, A + 0x180), w])).unwrap();
        m.retire(Fence(1)).unwrap();
        let mut b = [0; 2];
        m.title().pages.read(PhysSpan::new(Backing::Section(SEC), s(0xff, 0x101)), &mut b);
        assert_eq!(b, [pattern(1, Backing::Section(SEC), 0xff), pattern(1, Backing::Section(SEC), 0x100)]);
        assert_eq!(m.stats().bytes_out, 0x180, "each byte landed once");
    }

    #[test]
    fn the_last_writer_lands() {
        let mut m = two_views();
        m.submit(&sub(1, &[], &[s(A, A + 0x100)])).unwrap();
        m.submit(&sub(2, &[], &[s(A + 0x80, A + 0x180)])).unwrap();
        m.retire(Fence(2)).unwrap();
        let mut b = [0; 2];
        m.title()
            .pages
            .read(PhysSpan::new(Backing::Section(SEC), s(0x7f, 0x81)), &mut b);
        assert_eq!(
            b,
            [
                pattern(1, Backing::Section(SEC), 0x7f),
                pattern(2, Backing::Section(SEC), 0x80)
            ]
        );
    }

    #[test]
    fn labels_land_after_data() {
        let mut m = two_views();
        let label = Label {
            at: A + 0x1000,
            bytes: 8,
            value: 0x1122_3344_5566_7788,
        };
        let s1 = Submission {
            fence: Fence(1),
            writes: vec![s(A, A + 0x100)],
            labels: vec![label],
            reads: vec![],
        };
        m.submit(&s1).unwrap();
        m.settle(s(B + 0x1000, B + 0x1008)).unwrap();
        let mut v = [0; 8];
        m.title().pages.read(
            PhysSpan::new(Backing::Section(SEC), s(0x1000, 0x1008)),
            &mut v,
        );
        assert_eq!(u64::from_le_bytes(v), label.value);
        assert!(
            !m.in_flight_over(PhysSpan::new(Backing::Section(SEC), s(0, 0x2000))),
            "data landed with its label"
        );
        let bad = Submission {
            fence: Fence(2),
            labels: vec![Label { bytes: 3, ..label }],
            ..Submission::default()
        };
        assert_eq!(m.submit(&bad), Err(MemError::BadLabel(label.at)));
    }

    #[test]
    fn settle_waits_and_lands() {
        let mut m = two_views();
        m.submit(&sub(1, &[], &[s(A, A + 0x10)])).unwrap();
        m.submit(&sub(2, &[], &[s(A + 0x100, A + 0x110)])).unwrap();
        m.settle(s(B, B + 0x10)).unwrap();
        assert_eq!(
            m.card().passed(),
            Fence(1),
            "waits for the last writer only"
        );
        assert!(m.in_flight_over(PhysSpan::new(Backing::Section(SEC), s(0x100, 0x110))));
    }

    #[test]
    fn a_lock_holds_landings_back_in_order() {
        let mut m = two_views();
        m.submit(&sub(1, &[], &[s(A, A + 0x10)])).unwrap();
        m.submit(&sub(2, &[], &[s(A + 0x100, A + 0x110)])).unwrap();
        let lock = m.lock(s(B, B + 0x10)).unwrap();
        m.retire(Fence(2)).unwrap();
        // 1 is held by the lock, and 2 waits behind it.
        assert!(m.in_flight_over(PhysSpan::new(Backing::Section(SEC), s(0x100, 0x110))));
        assert_eq!(
            m.settle(s(A, A + 0x10)),
            Err(MemError::Locked(s(A, A + 0x10)))
        );
        assert_eq!(
            m.submit(&sub(3, &[s(A + 8, A + 9)], &[])),
            Err(MemError::Locked(s(A + 8, A + 9)))
        );
        m.unlock(lock).unwrap();
        assert!(!m.in_flight_over(PhysSpan::new(Backing::Section(SEC), s(0, 0x1_0000))));
        assert_eq!(m.unlock(lock), Err(MemError::UnknownToken(lock.0)));
    }

    #[test]
    fn kernel_writes_are_not_overwritten_by_gpu_writes() {
        let mut m = two_views();
        // Announced before: the GPU write in flight lands first.
        m.submit(&sub(1, &[], &[s(A, A + 0x100)])).unwrap();
        let w = m.kernel_write_begin(s(B, B + 0x100)).unwrap();
        assert!(!m.in_flight_over(phys(0)));
        cpu_write(&mut m, s(A, A + 0x100), 77);
        m.kernel_write_end(w).unwrap();
        let file = cpu_digest(&m, s(A, A + 0x100));
        // Reported after: the GPU write in flight is forgotten.
        m.submit(&sub(2, &[], &[s(A, A + 0x100)])).unwrap();
        cpu_write(&mut m, s(A, A + 0x100), 77);
        m.kernel_wrote(s(A, A + 0x100)).unwrap();
        m.retire(Fence(2)).unwrap();
        assert_eq!(cpu_digest(&m, s(A, A + 0x100)), file);
        assert_eq!(m.stats().dropped_by_kernel, 0x100);
    }

    /// The mapped parts of a span are its views' bytes in it, in order, cut to it.
    #[test]
    fn mapped_parts_are_the_views_in_a_span() {
        let m = two_views();
        assert_eq!(m.mapped_parts(s(A + 0x100, A + 0x1_0100)), Some(vec![s(A + 0x100, A + 0x1_0000)]));
        assert_eq!(m.mapped_parts(s(A + 0x1_0000, A + 0x1_0100)), Some(vec![]));
        assert_eq!(m.maps(s(A, A + 0x1_0000)), Some(true));
    }

    /// The mapped run from an address goes on across views that touch, stops at the
    /// first gap, is cut to its cap, and is empty where nothing is mapped.
    #[test]
    fn the_mapped_run_stops_at_the_first_gap() {
        let mut m = two_views();
        m.map_view(s(A + 0x1_0000, A + 0x2_0000), SEC, 0, Protection::READ).unwrap();
        assert_eq!(m.mapped_run(A + 0x100, 1 << 30), Some(s(A + 0x100, A + 0x2_0000)), "across two views that touch");
        assert_eq!(m.mapped_run(A + 0x100, 0x80), Some(s(A + 0x100, A + 0x180)), "cut to its cap");
        assert_eq!(m.mapped_run(B, 1 << 30), Some(s(B, B + 0x1_0000)), "to the gap after B's view");
        assert_eq!(m.mapped_run(A + 0x2_0000, 1 << 30), Some(s(A + 0x2_0000, A + 0x2_0000)), "nothing mapped there");
    }

    #[test]
    fn refused_calls_change_nothing() {
        let mut m = two_views();
        m.submit(&sub(1, &[], &[])).unwrap();
        assert_eq!(
            m.submit(&sub(1, &[], &[])),
            Err(MemError::FenceOrder {
                last: Fence(1),
                got: Fence(1)
            })
        );
        assert_eq!(
            m.submit(&sub(2, &[s(A, A + 0x2_0000)], &[s(A, A + 1)])),
            Err(MemError::Unmapped(s(A + 0x1_0000, A + 0x2_0000)))
        );
        assert!(
            !m.in_flight_over(phys(0)),
            "the refused submission's write was not taken"
        );
        assert_eq!(
            m.retire(Fence(5)),
            Err(MemError::FenceNotSubmitted(Fence(5)))
        );
    }

    #[test]
    fn allocations_get_attributes_and_classes() {
        let mut m = FakeAlwaysCopy::fake();
        let consts = Attrs {
            gpu: GpuAccess::Read,
            cpu: CpuCaching::WriteCombined,
            hint: UseHint::Constants,
            ..Attrs::default()
        };
        m.allocate(s(0x4000_0000, 0x4001_0000), consts).unwrap();
        assert_eq!(m.attrs_at(0x4000_8000), Some(consts));
        assert_eq!(m.counters().get(Class::HotCtoG).bytes, 0x1_0000);
        m.submit(&sub(1, &[s(0x4000_0000, 0x4000_0100)], &[]))
            .unwrap();
        assert_eq!(m.counters().get(Class::HotCtoG).copied_bytes, 0x100);
        let rt = Attrs {
            hint: UseHint::RenderTarget,
            gpu: GpuAccess::ReadWrite,
            ..consts
        };
        m.set_attrs(s(0x4000_0000, 0x4000_8000), rt).unwrap();
        assert_eq!(m.counters().get(Class::G).bytes, 0x8000);
        m.free(s(0x4000_0000, 0x4001_0000)).unwrap();
        assert_eq!(
            m.counters().get(Class::G).bytes + m.counters().get(Class::HotCtoG).bytes,
            0
        );
    }

    #[test]
    fn physical_pages_alias_remap_and_take_direct_writes() {
        const P: u64 = PAGE_64K;
        let mut m = FakeAlwaysCopy::fake();
        m.reserve(s(0x100 * P, 0x104 * P)).unwrap();
        m.reserve(s(0x200 * P, 0x204 * P)).unwrap();
        m.map_pages(0x100 * P, &[40, 41], Protection::READ_WRITE)
            .unwrap();
        m.map_pages(0x200 * P, &[41], Protection::READ).unwrap();
        // The GPU writes page 41 through the first address; the second shows it.
        m.submit(&sub(1, &[], &[s(0x101 * P, 0x101 * P + 0x20)]))
            .unwrap();
        // Remapping the first address lands the write before the old mapping goes.
        m.map_pages(0x101 * P, &[50], Protection::READ_WRITE)
            .unwrap();
        let mut b = [0; 1];
        m.title().pages.read(
            PhysSpan::new(Backing::Pages, s(41 * P + 3, 41 * P + 4)),
            &mut b,
        );
        assert_eq!(b[0], pattern(1, Backing::Pages, 41 * P + 3));
        // A direct write to physical pages (no address) wins over a GPU write in flight.
        m.submit(&sub(2, &[], &[s(0x200 * P, 0x200 * P + 0x10)]))
            .unwrap();
        m.kernel_wrote_phys(PhysSpan::new(Backing::Pages, s(41 * P, 41 * P + 0x10)))
            .unwrap();
        assert!(!m.in_flight_over(PhysSpan::new(Backing::Pages, s(41 * P, 42 * P))));
        // A page still mapped cannot be freed; once unmapped it can, and its record goes.
        assert_eq!(
            m.pages_freed(&[41]),
            Err(MemError::Overlap(s(0x200 * P, 0x201 * P)))
        );
        m.unmap(s(0x200 * P, 0x201 * P)).unwrap();
        m.pages_freed(&[41]).unwrap();
        assert_eq!(m.book().class_at(Backing::Pages, 41 * P), None);
        let bad = Submission {
            fence: Fence(3),
            labels: vec![Label {
                at: 0x100 * P + 4,
                bytes: 8,
                value: 1,
            }],
            ..Submission::default()
        };
        assert_eq!(
            m.submit(&bad),
            Err(MemError::BadLabel(0x100 * P + 4)),
            "an 8-byte label is 8-aligned"
        );
    }

    #[test]
    fn unmap_lands_before_the_last_view_goes() {
        let mut m = FakeAlwaysCopy::fake();
        m.section_created(1, 0x1000).unwrap();
        m.map_view(s(A, A + 0x1000), 1, 0, Protection::READ_WRITE)
            .unwrap();
        m.submit(&sub(1, &[], &[s(A, A + 0x10)])).unwrap();
        m.unmap(s(A, A + 0x1000)).unwrap();
        assert_eq!(m.stats().bytes_out, 0x10);
        assert_eq!(m.stats().unlandable, 0);
        m.section_gone(1).unwrap();
        assert_eq!(
            m.counters().get(Class::S).bytes,
            0,
            "the section's records went with it"
        );
    }

    /// A card that notes what `mem` tells it of views and of memory gone.
    #[derive(Default)]
    struct Noting {
        card: FakeCard,
        shown: Vec<(Span, PhysSpan)>,
        forgot: Vec<PhysSpan>,
    }

    impl CardMemory for Noting {
        fn shown(&mut self, views: &[(Span, PhysSpan)]) {
            self.shown.extend_from_slice(views);
        }
        fn forget(&mut self, phys: PhysSpan) {
            self.forgot.push(phys);
        }
        fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
            self.card.upload(to, bytes)
        }
        fn execute(&mut self, s: &CardSubmission) -> Result<(), MemError> {
            self.card.execute(s)
        }
        fn wait(&mut self, f: Fence) -> Result<(), MemError> {
            self.card.wait(f)
        }
        fn read_back(&mut self, f: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
            self.card.read_back(f, from, out)
        }
        fn changed(&mut self, f: Fence, from: PhysSpan) -> Result<Vec<Span>, MemError> {
            self.card.changed(f, from)
        }
        fn release(&mut self, f: Fence) {
            self.card.release(f);
        }
        fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
            self.card.read_now(from, out)
        }
    }

    /// The card hears, before each submission's uploads, at which addresses it reaches
    /// which physical bytes (reads, writes and labels, through whichever view the
    /// submission named), and hears when memory is gone, so a card that mirrors title
    /// addresses can map and unmap them.
    #[test]
    fn the_card_hears_the_views_a_submission_uses_and_memory_gone() {
        let mut m = AlwaysCopy::new(FakeTitle::default(), Box::new(Noting::default()) as Box<Noting>);
        m.section_created(SEC, 0x1_0000).unwrap();
        m.map_view(s(A, A + 0x1_0000), SEC, 0, Protection::READ_WRITE).unwrap();
        m.map_view(s(B, B + 0x1_0000), SEC, 0, Protection::READ).unwrap();
        let mut with_label = sub(1, &[s(B + 0x100, B + 0x200)], &[s(A, A + 0x40)]);
        with_label.labels.push(Label {
            at: A + 0x800,
            bytes: 8,
            value: 3,
        });
        m.submit(&with_label).unwrap();
        let sec = |a: u64, b: u64| PhysSpan::new(Backing::Section(SEC), s(a, b));
        assert_eq!(
            m.card().shown,
            vec![
                (s(B + 0x100, B + 0x200), sec(0x100, 0x200)),
                (s(A, A + 0x40), sec(0, 0x40)),
                (s(A + 0x800, A + 0x808), sec(0x800, 0x808)),
            ]
        );
        m.retire(Fence(1)).unwrap();
        // Private memory released, and a section gone once its last view is.
        let p = 0x3000_0000;
        m.allocate(s(p, p + 0x2_0000), Attrs::default()).unwrap();
        m.release(s(p, p + 0x2_0000)).unwrap();
        m.unmap(s(A, A + 0x1_0000)).unwrap();
        m.unmap(s(B, B + 0x1_0000)).unwrap();
        m.section_gone(SEC).unwrap();
        let forgot = &m.card().forgot;
        assert!(matches!(forgot[0].backing, Backing::Private(_)), "{forgot:?}");
        assert_eq!(forgot[0].span, s(0, 0x2_0000));
        assert_eq!(forgot.last(), Some(&PhysSpan::new(Backing::Section(SEC), s(0, u64::MAX))));
    }
}
