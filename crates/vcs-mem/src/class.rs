//! The class model as data: six classes, a record per physical range per epoch, explicit
//! transitions and per-class counters. No mechanism yet (no guard, no watch, no upload
//! heap): the "always copy" mode records classes and counts copies under them so each
//! class's mechanism can later be replayed against it.
//!
//! Why physical ranges: a class says how the bytes travel between CPU and card, and the
//! bytes are the same through every view. The census found 2 to 12 views per pool block;
//! a class kept per address would let one view call a range "card only" while another
//! writes it.
//!
//! Why epochs: the census saw 7,273 blocks change class 42,892 times in 10 minutes, mostly
//! G ↔ S and G ↔ C→G cold as the title reuses transient memory. A record says since when
//! a range has its class, and every change is a [`Transition`] with its cause.

use std::collections::HashMap;

use crate::iface::{Attrs, CpuCaching, GpuAccess, UseHint};
use crate::range_map::{Piece, RangeMap};
use crate::span::{Backing, PhysSpan, Span};

/// The six classes of part 1.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Class {
    /// Card only: lives in video memory; a CPU access is a reclassification.
    G,
    /// C→G hot: constants and dynamic rings, copied per submission.
    HotCtoG,
    /// C→G cold: textures, streamed meshes; copied when they change.
    ColdCtoG,
    /// G→C: fences, labels, readbacks; landed after their fence.
    GtoC,
    /// Interpreted: descriptors and indirect arguments, read and checked by us.
    Interpreted,
    /// Unknown (or both sides write): watched, landed in full.
    S,
}

impl Class {
    /// Every class, in counter order.
    pub const ALL: [Self; 6] = [
        Self::G,
        Self::HotCtoG,
        Self::ColdCtoG,
        Self::GtoC,
        Self::Interpreted,
        Self::S,
    ];

    /// Its place in [`Class::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// The class a range starts in, from what the title said about it.
    ///
    /// Only a guess, from the hint first, then from the attributes as the console defines
    /// them:
    /// - memory the GPU executes holds command buffers, which we read: Interpreted;
    /// - memory the GPU writes uncached and coherent with the CPU's caches is how the
    ///   console makes fence write-back memory: G→C;
    /// - memory the GPU only reads is C→G: hot if the CPU writes it write-combined (the
    ///   usual choice for buffers streamed every frame), else cold;
    /// - anything else goes to S, the class that is right for any content.
    #[must_use]
    pub const fn initial(attrs: Attrs) -> Self {
        let gpu_reads_only = matches!(attrs.gpu, GpuAccess::Read);
        match attrs.hint {
            UseHint::Descriptors | UseHint::IndirectArgs => Self::Interpreted,
            UseHint::Labels => Self::GtoC,
            UseHint::RenderTarget => Self::G,
            UseHint::Constants if gpu_reads_only => Self::HotCtoG,
            UseHint::Texture if gpu_reads_only => Self::ColdCtoG,
            _ if attrs.gpu_execute => Self::Interpreted,
            _ if attrs.coherent
                && attrs.gpu_uncached
                && matches!(attrs.gpu, GpuAccess::ReadWrite) =>
            {
                Self::GtoC
            }
            _ if gpu_reads_only && matches!(attrs.cpu, CpuCaching::WriteCombined) => Self::HotCtoG,
            _ if gpu_reads_only => Self::ColdCtoG,
            _ => Self::S,
        }
    }
}

/// What made a range change class.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Cause {
    /// The title allocated it.
    Allocated,
    /// The title mapped a view of it.
    Mapped,
    /// The title described it again (a resource placed there, attributes changed).
    Attributes,
    /// The title changed a view's protection.
    Protection,
    /// The CPU was seen accessing it (a fault, a watch, a kernel write).
    CpuAccess,
    /// A GPU write the graph named.
    GpuWrite,
    /// A GPU write the graph could not name.
    UnnamedGpuWrite,
    /// Asked for by a test or a policy.
    Explicit,
    /// No write was seen for the number of epochs the policy waits (C→G cold blocks).
    Quiet,
}

/// A count of submissions: the clock records are kept by.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Epoch(pub u64);

/// The class of one physical range, since when, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Record {
    /// Its class.
    pub class: Class,
    /// The epoch it entered the class.
    pub since: Epoch,
    /// What put it there.
    pub cause: Cause,
}

impl Piece for Record {}

/// One change of class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Transition {
    /// The range that changed.
    pub phys: PhysSpan,
    /// Its class before (`None`: it had no record).
    pub from: Option<Class>,
    /// Its class after.
    pub to: Class,
    /// When.
    pub epoch: Epoch,
    /// Why.
    pub cause: Cause,
}

/// Whether a range may go from `from` to `to` for `cause`.
///
/// The rules that make the model safe whatever the mechanisms do:
/// - a write the graph could not name only ever leads to S (the safety rule);
/// - a CPU access moves G out of "card only" (to a class the CPU may touch) and may make
///   C→G ranges hot, cold or S, but never makes a range card-only or interpreted;
/// - a named GPU write may make a range G, G→C or S;
/// - a range found unwritten for a while may become C→G cold, from S or C→G hot only;
/// - what the title says (allocation, mapping, attributes, protection) or an explicit
///   request may set any class.
#[must_use]
pub const fn allowed(from: Class, to: Class, cause: Cause) -> bool {
    match cause {
        Cause::UnnamedGpuWrite => matches!(to, Class::S),
        Cause::CpuAccess => match from {
            Class::G => !matches!(to, Class::G | Class::Interpreted),
            Class::HotCtoG | Class::ColdCtoG | Class::S => {
                matches!(to, Class::HotCtoG | Class::ColdCtoG | Class::S)
            }
            Class::GtoC | Class::Interpreted => matches!(to, Class::S),
        },
        Cause::GpuWrite => matches!(to, Class::G | Class::GtoC | Class::S),
        Cause::Quiet => {
            matches!(to, Class::ColdCtoG)
                && matches!(from, Class::S | Class::HotCtoG | Class::ColdCtoG)
        }
        Cause::Allocated
        | Cause::Mapped
        | Cause::Attributes
        | Cause::Protection
        | Cause::Explicit => true,
    }
}

/// What one class cost.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Counter {
    /// Physical bytes in the class now (each byte once, however many views show it).
    pub bytes: u64,
    /// Faults taken on it (guards; none in "always copy").
    pub faults: u64,
    /// Copies to the card.
    pub copies_in: u64,
    /// Copies back from the card.
    pub copies_out: u64,
    /// Bytes copied, both ways.
    pub copied_bytes: u64,
    /// Bytes copied to the card.
    pub bytes_in: u64,
    /// Bytes copied back from the card (landed).
    pub bytes_out: u64,
    /// Bytes watched: asked of write-watch, or put under a guard (each time).
    pub watched: u64,
    /// Time spent copying it, both ways, in nanoseconds.
    pub nanos: u64,
}

/// One [`Counter`] per class.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ClassCounters {
    per: [Counter; 6],
}

impl ClassCounters {
    /// The counter of `class`.
    #[must_use]
    pub const fn get(&self, class: Class) -> &Counter {
        &self.per[class.index()]
    }

    fn get_mut(&mut self, class: Class) -> &mut Counter {
        &mut self.per[class.index()]
    }

    /// Milliseconds spent copying `class`.
    #[must_use]
    pub fn ms(&self, class: Class) -> f64 {
        self.get(class).nanos as f64 / 1e6
    }
}

/// A transition was refused ([`allowed`] said no); nothing was changed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Refused {
    /// The first piece refused.
    pub phys: PhysSpan,
    /// Its class.
    pub from: Class,
    /// The class asked for.
    pub to: Class,
    /// The cause given.
    pub cause: Cause,
}

/// Classes of every physical range, the transitions that made them, and what each class
/// cost.
#[derive(Clone, Debug, Default)]
pub struct ClassBook {
    records: HashMap<Backing, RangeMap<Record>>,
    epoch: Epoch,
    transitions: Vec<Transition>,
    counters: ClassCounters,
    refused: u64,
}

impl ClassBook {
    /// An empty book at epoch 0.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The current epoch.
    #[must_use]
    pub const fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// Starts the next epoch (one per submission).
    pub fn advance(&mut self) -> Epoch {
        self.epoch.0 += 1;
        self.epoch
    }

    /// Every transition since the start, in order.
    #[must_use]
    pub fn transitions(&self) -> &[Transition] {
        &self.transitions
    }

    /// Per-class counters.
    #[must_use]
    pub const fn counters(&self) -> ClassCounters {
        self.counters
    }

    /// How many transitions [`set`](Self::set) refused.
    #[must_use]
    pub const fn refused(&self) -> u64 {
        self.refused
    }

    /// Every record, piece by piece, in no particular order of backing.
    pub fn all(&self) -> impl Iterator<Item = (PhysSpan, Record)> + '_ {
        self.records
            .iter()
            .flat_map(|(b, m)| m.pieces().map(move |(s, r)| (PhysSpan::new(*b, s), *r)))
    }

    /// The records over `phys`, clipped; gaps have none.
    #[must_use]
    pub fn records(&self, phys: PhysSpan) -> Vec<(PhysSpan, Record)> {
        self.records.get(&phys.backing).map_or_else(Vec::new, |m| {
            m.overlapping(phys.span)
                .into_iter()
                .map(|(s, r)| (PhysSpan::new(phys.backing, s), r))
                .collect()
        })
    }

    /// The class of one byte.
    #[must_use]
    pub fn class_at(&self, backing: Backing, offset: u64) -> Option<Class> {
        self.records
            .get(&backing)?
            .get(offset)
            .map(|(_, r)| r.class)
    }

    /// Puts all of `phys` in `class` for `cause`. Either every piece may change and all
    /// do, or nothing changes and the first refused piece is returned. Pieces already in
    /// `class` keep their record (and their `since`).
    pub fn set(&mut self, phys: PhysSpan, class: Class, cause: Cause) -> Result<(), Refused> {
        if let Some(refused) = self.check(phys, class, cause) {
            self.refused += 1;
            return Err(refused);
        }
        self.apply(phys, class, cause, true);
        Ok(())
    }

    /// Gives `class` to the parts of `phys` that have no record yet (a new view of
    /// memory already classed keeps its class).
    pub fn ensure(&mut self, phys: PhysSpan, class: Class, cause: Cause) {
        self.apply(phys, class, cause, false);
    }

    /// Drops the records over `phys` (the memory is gone).
    pub fn forget(&mut self, phys: PhysSpan) {
        let Some(map) = self.records.get_mut(&phys.backing) else {
            return;
        };
        for (span, r) in map.remove(phys.span) {
            self.counters.get_mut(r.class).bytes -= span.len();
        }
        if map.is_empty() {
            self.records.remove(&phys.backing);
        }
    }

    /// Drops every record of `backing`.
    pub fn forget_backing(&mut self, backing: Backing) {
        self.forget(PhysSpan::new(backing, Span::new(0, u64::MAX)));
    }

    /// `phys` was copied to the card in `nanos`.
    pub fn note_copy_in(&mut self, phys: PhysSpan, nanos: u64) {
        self.note_copy(phys, nanos, true);
    }

    /// `phys` was copied back from the card in `nanos`.
    pub fn note_copy_out(&mut self, phys: PhysSpan, nanos: u64) {
        self.note_copy(phys, nanos, false);
    }

    /// One landing of several runs of `backing` (sorted, disjoint): their bytes under
    /// each class, one copy out for each class they touch, `nanos` shared by bytes.
    pub fn note_copy_out_parts(&mut self, backing: crate::span::Backing, parts: &[crate::span::Span], nanos: u64) {
        self.note_copy_parts(backing, parts, nanos, false);
    }

    /// One copy to the card of several runs of `backing` (sorted, disjoint), read from the
    /// title together: as [`note_copy_out_parts`](Self::note_copy_out_parts), inward.
    pub fn note_copy_in_parts(&mut self, backing: crate::span::Backing, parts: &[crate::span::Span], nanos: u64) {
        self.note_copy_parts(backing, parts, nanos, true);
    }

    fn note_copy_parts(&mut self, backing: crate::span::Backing, parts: &[crate::span::Span], nanos: u64, inward: bool) {
        let (Some(first), Some(last)) = (parts.first(), parts.last()) else {
            return;
        };
        let total: u64 = parts.iter().map(|p| p.len()).sum::<u64>().max(1);
        // The records over all the runs, looked up once; the runs walk them in order.
        let records = self.records(PhysSpan::new(backing, crate::span::Span::new(first.start, last.end)));
        let mut by: Vec<(Class, u64)> = Vec::new();
        let mut add = |class: Class, bytes: u64| match by.iter_mut().find(|(c, _)| *c == class) {
            Some((_, b)) => *b += bytes,
            None => by.push((class, bytes)),
        };
        let mut r = 0;
        for &p in parts {
            while r < records.len() && records[r].0.span.end <= p.start {
                r += 1;
            }
            let mut known = 0;
            for (s, rec) in records[r..].iter().take_while(|(s, _)| s.span.start < p.end) {
                let bytes = s.span.end.min(p.end) - s.span.start.max(p.start);
                known += bytes;
                add(rec.class, bytes);
            }
            if known < p.len() {
                add(Class::S, p.len() - known);
            }
        }
        for (class, bytes) in by {
            let c = self.counters.get_mut(class);
            if inward {
                c.copies_in += 1;
                c.bytes_in += bytes;
            } else {
                c.copies_out += 1;
                c.bytes_out += bytes;
            }
            c.copied_bytes += bytes;
            c.nanos += (u128::from(nanos) * u128::from(bytes) / u128::from(total)) as u64;
        }
    }

    /// A fault was taken on `phys` (for the guarded classes, later).
    pub fn note_fault(&mut self, phys: PhysSpan) {
        let class = self
            .class_at(phys.backing, phys.span.start)
            .unwrap_or(Class::S);
        self.counters.get_mut(class).faults += 1;
    }

    /// `phys` was watched (asked of write-watch, or guarded), under each class in it.
    pub fn note_watched(&mut self, phys: PhysSpan) {
        for (class, bytes) in self.split(phys) {
            self.counters.get_mut(class).watched += bytes;
        }
    }

    /// The bytes of `phys` per class; bytes with no record count as S, the class for what
    /// is not known.
    fn split(&self, phys: PhysSpan) -> Vec<(Class, u64)> {
        let mut parts: Vec<(Class, u64)> = self
            .records(phys)
            .into_iter()
            .map(|(p, r)| (r.class, p.span.len()))
            .collect();
        let known: u64 = parts.iter().map(|p| p.1).sum();
        if known < phys.span.len() {
            parts.push((Class::S, phys.span.len() - known));
        }
        parts
    }

    /// Counts a copy under each class it touched; time is shared by bytes.
    fn note_copy(&mut self, phys: PhysSpan, nanos: u64, inward: bool) {
        let total = phys.span.len().max(1);
        for (class, bytes) in self.split(phys) {
            let c = self.counters.get_mut(class);
            if inward {
                c.copies_in += 1;
                c.bytes_in += bytes;
            } else {
                c.copies_out += 1;
                c.bytes_out += bytes;
            }
            c.copied_bytes += bytes;
            c.nanos += (u128::from(nanos) * u128::from(bytes) / u128::from(total)) as u64;
        }
    }

    fn check(&self, phys: PhysSpan, class: Class, cause: Cause) -> Option<Refused> {
        self.records(phys).into_iter().find_map(|(p, r)| {
            (r.class != class && !allowed(r.class, class, cause)).then_some(Refused {
                phys: p,
                from: r.class,
                to: class,
                cause,
            })
        })
    }

    fn apply(&mut self, phys: PhysSpan, class: Class, cause: Cause, replace: bool) {
        if phys.span.is_empty() {
            return;
        }
        let epoch = self.epoch;
        let record = Record {
            class,
            since: epoch,
            cause,
        };
        let map = self.records.entry(phys.backing).or_default();
        let mut changes = Vec::new();
        if replace {
            for (span, r) in map.overlapping(phys.span) {
                if r.class != class {
                    changes.push((span, Some(r.class)));
                }
            }
        }
        for gap in map.gaps(phys.span) {
            changes.push((gap, None));
        }
        changes.sort_by_key(|c| c.0.start);
        for (span, from) in changes {
            map.insert(span, record);
            if let Some(old) = from {
                self.counters.get_mut(old).bytes -= span.len();
            }
            self.counters.get_mut(class).bytes += span.len();
            self.transitions.push(Transition {
                phys: PhysSpan::new(phys.backing, span),
                from,
                to: class,
                epoch,
                cause,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iface::Protection;
    use crate::space::AddressSpace;

    fn s(a: u64, b: u64) -> Span {
        Span::new(a, b)
    }

    /// A landing's runs are counted under the classes of the bytes they cover, a run
    /// across a record's edge under both, bytes with no record under S: the records are
    /// looked up once for all the runs.
    #[test]
    fn a_landing_s_runs_count_under_the_classes_they_cover() {
        let mut book = ClassBook::new();
        let b = Backing::Section(3);
        book.ensure(PhysSpan::new(b, s(0x100, 0x200)), Class::G, Cause::Allocated);
        book.ensure(PhysSpan::new(b, s(0x300, 0x400)), Class::ColdCtoG, Cause::Allocated);
        let parts = [s(0x0, 0x80), s(0x1f0, 0x210), s(0x220, 0x230), s(0x380, 0x390), s(0x3f8, 0x408)];
        book.note_copy_out_parts(b, &parts, 1000);
        let c = book.counters();
        assert_eq!(c.get(Class::G).bytes_out, 0x10);
        assert_eq!(c.get(Class::ColdCtoG).bytes_out, 0x10 + 0x8);
        assert_eq!(c.get(Class::S).bytes_out, 0x80 + 0x10 + 0x10 + 0x8);
        for class in [Class::G, Class::ColdCtoG, Class::S] {
            assert_eq!(c.get(class).copies_out, 1, "{class:?}");
        }
        let nanos: u64 = Class::ALL.iter().map(|&k| c.get(k).nanos).sum();
        assert!((997..=1000).contains(&nanos), "time shared by bytes: {nanos}");
        assert_eq!(c.get(Class::HotCtoG).copies_out, 0);
    }

    fn p(n: u64, a: u64, b: u64) -> PhysSpan {
        PhysSpan::new(Backing::Section(n), s(a, b))
    }

    #[test]
    fn records_split_merge_and_count_bytes() {
        let mut book = ClassBook::new();
        book.set(p(1, 0, 0x1_0000), Class::S, Cause::Allocated)
            .unwrap();
        book.advance();
        book.set(p(1, 0x4000, 0x8000), Class::G, Cause::GpuWrite)
            .unwrap();
        let recs = book.records(p(1, 0, 0x1_0000));
        assert_eq!(recs.len(), 3);
        assert_eq!(
            recs[1].1,
            Record {
                class: Class::G,
                since: Epoch(1),
                cause: Cause::GpuWrite
            }
        );
        assert_eq!(book.counters().get(Class::S).bytes, 0xc000);
        assert_eq!(book.counters().get(Class::G).bytes, 0x4000);
        // Back to S: the epoch differs from the neighbours', so it stays its own record,
        // but the bytes are counted back.
        book.set(p(1, 0x4000, 0x8000), Class::S, Cause::UnnamedGpuWrite)
            .unwrap();
        assert_eq!(book.counters().get(Class::S).bytes, 0x1_0000);
        assert_eq!(book.counters().get(Class::G).bytes, 0);
        assert_eq!(book.transitions().len(), 3);
        // Setting what is already there changes nothing and logs nothing.
        book.set(p(1, 0, 0x1_0000), Class::S, Cause::Explicit)
            .unwrap();
        assert_eq!(book.transitions().len(), 3);
        book.forget(p(1, 0x2000, 0x1_0000));
        assert_eq!(book.counters().get(Class::S).bytes, 0x2000);
    }

    #[test]
    fn same_record_merges_back() {
        let mut book = ClassBook::new();
        book.set(p(1, 0, 0x3000), Class::ColdCtoG, Cause::Allocated)
            .unwrap();
        book.set(p(1, 0x1000, 0x2000), Class::S, Cause::CpuAccess)
            .unwrap();
        book.set(p(1, 0x1000, 0x2000), Class::ColdCtoG, Cause::Allocated)
            .unwrap();
        assert_eq!(
            book.records(p(1, 0, 0x3000)).len(),
            1,
            "same class, epoch and cause: one record"
        );
    }

    #[test]
    fn transition_rules() {
        assert!(allowed(Class::G, Class::S, Cause::UnnamedGpuWrite));
        assert!(
            !allowed(Class::S, Class::G, Cause::UnnamedGpuWrite),
            "an unnamed write only leads to S"
        );
        assert!(!allowed(Class::HotCtoG, Class::G, Cause::UnnamedGpuWrite));
        assert!(
            allowed(Class::G, Class::ColdCtoG, Cause::CpuAccess),
            "a CPU access takes G out of card-only"
        );
        assert!(
            !allowed(Class::S, Class::G, Cause::CpuAccess),
            "and never makes anything card-only"
        );
        assert!(!allowed(Class::S, Class::Interpreted, Cause::CpuAccess));
        assert!(allowed(Class::Interpreted, Class::S, Cause::CpuAccess));
        assert!(allowed(Class::S, Class::GtoC, Cause::GpuWrite));
        assert!(!allowed(Class::S, Class::HotCtoG, Cause::GpuWrite));
        for from in Class::ALL {
            for to in Class::ALL {
                assert!(allowed(from, to, Cause::Explicit));
                assert!(allowed(from, Class::S, Cause::UnnamedGpuWrite));
            }
        }
    }

    #[test]
    fn a_refused_transition_changes_nothing() {
        let mut book = ClassBook::new();
        book.set(p(1, 0, 0x1000), Class::G, Cause::Allocated)
            .unwrap();
        book.set(p(1, 0x1000, 0x2000), Class::S, Cause::Allocated)
            .unwrap();
        let before = book.records(p(1, 0, 0x2000));
        // G may go to C→G hot on a CPU access, but S may not become G.
        let err = book
            .set(p(1, 0, 0x2000), Class::G, Cause::CpuAccess)
            .unwrap_err();
        assert_eq!(err.from, Class::S);
        assert_eq!(book.records(p(1, 0, 0x2000)), before);
        assert_eq!(book.refused(), 1);
    }

    #[test]
    fn aliasing_one_class_through_every_view() {
        // Two views of one section: classing through one is seen through the other, and
        // its bytes count once.
        let mut space = AddressSpace::new();
        space.section_created(9, 0x2_0000).unwrap();
        space
            .map_view(s(0x100_0000, 0x102_0000), 9, 0, Protection::READ_WRITE)
            .unwrap();
        space
            .map_view(s(0x200_0000, 0x202_0000), 9, 0, Protection::READ)
            .unwrap();
        let mut book = ClassBook::new();
        for (_, phys) in space.resolve(s(0x100_0000, 0x102_0000)).unwrap() {
            book.set(phys, Class::S, Cause::Mapped).unwrap();
        }
        // A view added later keeps the class the bytes have.
        for (_, phys) in space.resolve(s(0x200_0000, 0x202_0000)).unwrap() {
            book.ensure(phys, Class::G, Cause::Mapped);
        }
        assert_eq!(book.counters().get(Class::S).bytes, 0x2_0000);
        assert_eq!(book.counters().get(Class::G).bytes, 0);
        // Class a part through the second view...
        for (_, phys) in space.resolve(s(0x200_1000, 0x200_2000)).unwrap() {
            book.set(phys, Class::HotCtoG, Cause::Attributes).unwrap();
        }
        // ...and the first view's address shows it.
        let (_, m) = space.mapping_at(0x100_1800).unwrap();
        assert_eq!(book.class_at(m.backing, 0x1800), Some(Class::HotCtoG));
        assert_eq!(book.counters().get(Class::HotCtoG).bytes, 0x1000);
        assert_eq!(book.counters().get(Class::S).bytes, 0x1_f000);
    }

    #[test]
    fn copies_are_counted_per_class() {
        let mut book = ClassBook::new();
        book.set(p(1, 0, 0x100), Class::HotCtoG, Cause::Allocated)
            .unwrap();
        book.note_copy_in(p(1, 0, 0x200), 1000);
        let c = book.counters();
        assert_eq!(
            (
                c.get(Class::HotCtoG).copied_bytes,
                c.get(Class::HotCtoG).nanos
            ),
            (0x100, 500)
        );
        assert_eq!(
            (c.get(Class::S).copied_bytes, c.get(Class::S).copies_in),
            (0x100, 1),
            "unknown bytes count as S"
        );
    }

    #[test]
    fn initial_classes_from_hints_and_attributes() {
        let a = |hint, gpu| Attrs {
            gpu,
            hint,
            ..Attrs::default()
        };
        assert_eq!(
            Class::initial(a(UseHint::Descriptors, GpuAccess::Read)),
            Class::Interpreted
        );
        assert_eq!(
            Class::initial(a(UseHint::Constants, GpuAccess::Read)),
            Class::HotCtoG
        );
        assert_eq!(
            Class::initial(a(UseHint::Constants, GpuAccess::ReadWrite)),
            Class::S
        );
        assert_eq!(
            Class::initial(a(UseHint::Unknown, GpuAccess::ReadWrite)),
            Class::S
        );
        // From attributes alone.
        let fence = Attrs {
            gpu: GpuAccess::ReadWrite,
            coherent: true,
            gpu_uncached: true,
            ..Attrs::default()
        };
        assert_eq!(Class::initial(fence), Class::GtoC);
        let commands = Attrs {
            gpu: GpuAccess::Read,
            gpu_execute: true,
            ..Attrs::default()
        };
        assert_eq!(Class::initial(commands), Class::Interpreted);
        let streamed = Attrs {
            gpu: GpuAccess::Read,
            cpu: CpuCaching::WriteCombined,
            ..Attrs::default()
        };
        assert_eq!(Class::initial(streamed), Class::HotCtoG);
        assert_eq!(
            Class::initial(a(UseHint::Unknown, GpuAccess::Read)),
            Class::ColdCtoG
        );
    }
}
