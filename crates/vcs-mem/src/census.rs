//! The class census: how much of the title's memory is in each class now, how much of it
//! the title maps at more than one address, how long it has kept its class, and which of
//! it the fast classes left for later could take (#159).
//!
//! A snapshot, taken under `mem`'s lock (`VCSTORE_MEM_CENSUS`, off): it walks every
//! physical range with a class and asks the address space which views show it. Counts
//! only: no address leaves this module.
//!
//! What it says of the fast classes ([crate] documentation, "Left for later"):
//! - **Upload heap**: C→G (hot or cold) bytes shown at one address only, that have kept
//!   their class for [`STABLE_EPOCHS`] submissions. `mem` does not see the CPU read C→G
//!   memory (it is never guarded), so "never CPU-read" is not proven here: the figure is
//!   the most such a heap could take.
//! - **Card pools**: card-only (G) bytes that have kept their class for
//!   [`STABLE_EPOCHS`] submissions. A CPU access moves G out of its class, so these
//!   bytes were not touched by the CPU in that time.
//!
//! **Why S stays S** ([`why_s`], #184): S is where a range starts when the title says
//! nothing of it, and what takes it out is seen only when the card uses its block. So each
//! S byte is counted under the one thing that keeps it there now ([`WhyS`]), with the cause
//! that made it S, and what its blocks cost so far (bytes staged, write-watch questions).

use std::fmt::Write as _;

use std::collections::{BTreeMap, HashMap};

use crate::class::{Cause, Class, ClassBook, ClassCounters};
use crate::classed::{Block, Phase};
use crate::range_map::RangeMap;
use crate::space::AddressSpace;
use crate::span::{Backing, PAGE_64K, PhysSpan, Span};

/// Submissions a range must keep its class to count as stable.
pub const STABLE_EPOCHS: u64 = 1_000;

/// One class in the census.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassCensus {
    /// Physical bytes in the class.
    pub bytes: u64,
    /// Ranges (pieces of one class) holding them.
    pub ranges: u64,
    /// Bytes shown at two addresses or more.
    pub aliased: u64,
    /// Bytes in the class for [`STABLE_EPOCHS`] submissions or more.
    pub stable: u64,
    /// Stable bytes shown at one address only.
    pub stable_unaliased: u64,
}

/// Every class, and what `mem` counted under each since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    /// Submissions so far.
    pub epoch: u64,
    /// Per class, in [`Class::ALL`] order.
    pub per: [ClassCensus; 6],
    /// Class changes since the start.
    pub transitions: u64,
    /// Copies, faults and watched bytes per class since the start.
    pub counters: ClassCounters,
    /// What keeps the S bytes in S (a `mem` with no mechanisms counts none).
    pub s: SCensus,
}

/// The one thing that keeps an S byte in S now, from its 64 KiB block's state. S leaves
/// for C→G cold when a use by the card finds its block unwritten for the quiet time, for
/// C→G hot when uses in a row find it written, for G when the card writes it while the
/// CPU is quiet; each of these is seen at a use, block by block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WhyS {
    /// No submission ever read or wrote its block and no watcher asked about it: nothing
    /// looks at it, so nothing moves it. It is neither watched nor copied.
    NeverUsed,
    /// No submission used its block, but a watcher (`desc`, the table readers) asked which
    /// of it was written: write-watch is asked, the class machine is not run.
    WatcherOnly,
    /// Its block also holds a G→C range (or an interpreted one copied whole): such a block
    /// is copied at every use and never armed, so it is never found quiet.
    WithCopied,
    /// Its block also holds a C→G hot range and the OS does not watch it: a hot block
    /// without write-watch is never armed.
    WithHot,
    /// Its block is already cold (protected, never asked again), and something made these
    /// bytes S after (a card write, a new view, new attributes): a cold block's uses look
    /// at nothing, so only a CPU write or a card write takes them out.
    ColdBlock,
    /// The CPU wrote its block within the quiet time, and not at enough uses in a row to
    /// make it hot.
    WrittenLately,
    /// Its block has been quiet long enough; the card has not used it since.
    AwaitingUse,
}

impl WhyS {
    /// Every reason, in the census's order.
    pub const ALL: [Self; 7] = [
        Self::NeverUsed,
        Self::WatcherOnly,
        Self::WithCopied,
        Self::WithHot,
        Self::ColdBlock,
        Self::WrittenLately,
        Self::AwaitingUse,
    ];

    /// Its name in the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NeverUsed => "never used by the card",
            Self::WatcherOnly => "asked by watchers only",
            Self::WithCopied => "block shared with GtoC",
            Self::WithHot => "block shared with CtoG hot, unwatched",
            Self::ColdBlock => "block already cold",
            Self::WrittenLately => "CPU wrote lately",
            Self::AwaitingUse => "quiet, not used since",
        }
    }
}

/// The causes a record can have, in the census's order.
const CAUSES: [(Cause, &str); 9] = [
    (Cause::Allocated, "allocated"),
    (Cause::Mapped, "mapped"),
    (Cause::Attributes, "attributes"),
    (Cause::Protection, "protection"),
    (Cause::CpuAccess, "CPU access"),
    (Cause::GpuWrite, "card write"),
    (Cause::UnnamedGpuWrite, "unnamed card write"),
    (Cause::Explicit, "explicit"),
    (Cause::Quiet, "quiet"),
];

/// The S bytes one [`WhyS`] keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SReason {
    /// S bytes.
    pub bytes: u64,
    /// 64 KiB blocks holding them.
    pub blocks: u64,
    /// Bytes in S for [`STABLE_EPOCHS`] submissions or more.
    pub stable: u64,
    /// Bytes in blocks the card used in the last [`STABLE_EPOCHS`] submissions.
    pub used_lately: u64,
    /// Bytes the card wrote and `mem` left there (they land at the first CPU access).
    pub on_card: u64,
    /// Bytes in blocks the OS does not watch (their writes are learnt by guards).
    pub unwatched: u64,
    /// Bytes staged for the card from those blocks since each has a block (all of the
    /// block's, whatever their class).
    pub staged: u64,
    /// Write-watch questions asked about those blocks.
    pub asks: u64,
    /// The bytes by the cause that made them S, in [`CAUSES`]' order.
    pub by_cause: [u64; 9],
}

/// S bytes by what keeps them in S, in [`WhyS::ALL`] order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SCensus {
    /// Per reason.
    pub per: [SReason; 7],
}

impl SCensus {
    /// The bytes `why` keeps.
    #[must_use]
    pub const fn of(&self, why: WhyS) -> &SReason {
        &self.per[why as usize]
    }

    /// One log line: each reason that keeps bytes, largest first. Sizes in MiB, rounded up.
    #[must_use]
    pub fn line(&self) -> String {
        let mut order = WhyS::ALL;
        order.sort_by_key(|&w| std::cmp::Reverse(self.of(w).bytes));
        let mut out = String::new();
        for w in order {
            let r = self.of(w);
            if r.bytes == 0 {
                continue;
            }
            if !out.is_empty() {
                out.push_str("; ");
            }
            let _ = write!(
                out,
                "{}: {} MiB in {} blocks (stable {}, used lately {}, on the card {}, unwatched {}; staged {} MiB and {} asks so far; made S by",
                w.name(),
                mib(r.bytes),
                r.blocks,
                mib(r.stable),
                mib(r.used_lately),
                mib(r.on_card),
                mib(r.unwatched),
                mib(r.staged),
                r.asks,
            );
            let mut first = true;
            for (i, (_, cause)) in CAUSES.iter().enumerate() {
                if r.by_cause[i] > 0 {
                    let _ = write!(out, "{} {cause} {}", if first { "" } else { "," }, mib(r.by_cause[i]));
                    first = false;
                }
            }
            out.push(')');
        }
        if out.is_empty() {
            out.push_str("no S bytes");
        }
        out
    }
}

/// What keeps the S bytes of `book` in S: `blocks` and `on_card` are the mechanisms' state
/// ([`crate::classed::ClassMem`]), `quiet` its quiet time in submissions,
/// `interpreted_copied` whether interpreted ranges are copied whole at every use.
#[must_use]
pub fn why_s<S: std::hash::BuildHasher>(
    book: &ClassBook,
    blocks: &BTreeMap<(Backing, u64), Block>,
    on_card: &HashMap<Backing, RangeMap<()>, S>,
    quiet: u64,
    interpreted_copied: bool,
) -> SCensus {
    let now = book.epoch().0;
    let mut out = SCensus::default();
    // A backing's records come in order, so a block's S pieces follow one another.
    let mut last: Option<(Backing, u64)> = None;
    for (phys, record) in book.all() {
        if record.class != Class::S {
            continue;
        }
        let cause = CAUSES.iter().position(|(c, _)| *c == record.cause).unwrap_or(0);
        let stable = record.since.0.saturating_add(STABLE_EPOCHS) <= now;
        let left = on_card.get(&phys.backing).filter(|m| !m.is_empty());
        for i in phys.span.start / PAGE_64K..phys.span.end.div_ceil(PAGE_64K) {
            let key = (phys.backing, i);
            let whole = Span::new(i * PAGE_64K, (i + 1).saturating_mul(PAGE_64K));
            let Some(part) = whole.intersect(phys.span) else {
                continue;
            };
            let block = blocks.get(&key);
            let why = why(book, PhysSpan::new(phys.backing, whole), block, now, quiet, interpreted_copied);
            let r = &mut out.per[why as usize];
            let len = part.len();
            r.bytes += len;
            r.by_cause[cause] += len;
            if stable {
                r.stable += len;
            }
            if let Some(m) = left {
                r.on_card += m.overlapping(part).iter().map(|(s, ())| s.len()).sum::<u64>();
            }
            if !block.is_some_and(|b| b.watch) {
                r.unwatched += len;
            }
            if block.is_some_and(|b| b.uses > 0 && b.used.0.saturating_add(STABLE_EPOCHS) > now) {
                r.used_lately += len;
            }
            if last != Some(key) {
                last = Some(key);
                r.blocks += 1;
                if let Some(b) = block {
                    r.staged += b.staged;
                    r.asks += b.asks;
                }
            }
        }
    }
    out
}

/// What keeps the S bytes of the block `whole` in S ([`WhyS`]), as
/// `ClassMem::sync_block` would treat it at its next use.
fn why(book: &ClassBook, whole: PhysSpan, block: Option<&Block>, now: u64, quiet: u64, interpreted_copied: bool) -> WhyS {
    let Some(b) = block else {
        return WhyS::NeverUsed;
    };
    if b.uses == 0 {
        return WhyS::WatcherOnly;
    }
    let records = book.records(whole);
    let has = |c: Class| records.iter().any(|(_, r)| r.class == c);
    if has(Class::GtoC) || (interpreted_copied && has(Class::Interpreted)) {
        WhyS::WithCopied
    } else if has(Class::HotCtoG) && !b.watch {
        WhyS::WithHot
    } else if matches!(b.phase, Phase::Armed | Phase::Cold) {
        WhyS::ColdBlock
    } else if now.saturating_sub(b.last_write.0) < quiet {
        WhyS::WrittenLately
    } else {
        WhyS::AwaitingUse
    }
}

impl Census {
    /// The census of class `c`.
    #[must_use]
    pub const fn of(&self, c: Class) -> &ClassCensus {
        &self.per[c.index()]
    }

    /// The most an upload heap could take (module documentation).
    #[must_use]
    pub const fn upload_heap(&self) -> u64 {
        self.of(Class::HotCtoG).stable_unaliased + self.of(Class::ColdCtoG).stable_unaliased
    }

    /// What card pools could take (module documentation).
    #[must_use]
    pub const fn card_pools(&self) -> u64 {
        self.of(Class::G).stable
    }

    /// One log line: each class now, then what `mem` counted under it since `before` (an
    /// earlier census of the same run; the default for the whole run). Sizes in MiB,
    /// rounded up.
    #[must_use]
    pub fn line(&self, before: &Self) -> String {
        let mut out = format!(
            "epoch {} (+{}), class changes +{}, upload heap could take {} MiB, card pools {} MiB",
            self.epoch,
            self.epoch.saturating_sub(before.epoch),
            self.transitions.saturating_sub(before.transitions),
            mib(self.upload_heap()),
            mib(self.card_pools()),
        );
        for c in Class::ALL {
            let (now, was) = (self.counters.get(c), before.counters.get(c));
            let n = self.of(c);
            if n.bytes == 0 && now == was {
                continue;
            }
            let _ = write!(
                out,
                "; {}: {} MiB in {} ranges, aliased {}, stable {} (unaliased {}), faults +{}, in +{} MiB, landed +{} MiB, watched +{} MiB",
                name(c),
                mib(n.bytes),
                n.ranges,
                mib(n.aliased),
                mib(n.stable),
                mib(n.stable_unaliased),
                now.faults.saturating_sub(was.faults),
                mib(now.bytes_in.saturating_sub(was.bytes_in)),
                mib(now.bytes_out.saturating_sub(was.bytes_out)),
                mib(now.watched.saturating_sub(was.watched)),
            );
        }
        out
    }
}

/// Whole MiB, rounded up (a byte is not nothing).
const fn mib(bytes: u64) -> u64 {
    bytes.div_ceil(1 << 20)
}

/// The class's name in the log.
const fn name(c: Class) -> &'static str {
    match c {
        Class::G => "G",
        Class::HotCtoG => "CtoG hot",
        Class::ColdCtoG => "CtoG cold",
        Class::GtoC => "GtoC",
        Class::Interpreted => "interpreted",
        Class::S => "S",
    }
}

/// The census of `book`, with views from `space`.
#[must_use]
pub fn take(book: &ClassBook, space: &AddressSpace) -> Census {
    let epoch = book.epoch().0;
    let mut per = [ClassCensus::default(); 6];
    for (phys, record) in book.all() {
        let c = &mut per[record.class.index()];
        let len = phys.span.len();
        let aliased = aliased(phys, &space.views_of(phys));
        c.bytes += len;
        c.ranges += 1;
        c.aliased += aliased;
        if record.since.0.saturating_add(STABLE_EPOCHS) <= epoch {
            c.stable += len;
            c.stable_unaliased += len - aliased;
        }
    }
    Census { epoch, per, transitions: book.transitions().len() as u64, counters: book.counters(), s: SCensus::default() }
}

/// The bytes of `phys` that two or more of `views` show.
fn aliased(phys: PhysSpan, views: &[(Span, PhysSpan)]) -> u64 {
    // Each view's part of `phys` opens at its start and closes at its end; a sweep over
    // the edges finds where two or more are open.
    let mut edges: Vec<(u64, i32)> = views
        .iter()
        .filter(|(_, p)| p.backing == phys.backing)
        .filter_map(|(_, p)| {
            let (s, e) = (p.span.start.max(phys.span.start), p.span.end.min(phys.span.end));
            (s < e).then_some([(s, 1), (e, -1)])
        })
        .flatten()
        .collect();
    edges.sort_unstable();
    let (mut open, mut from, mut bytes) = (0, 0, 0);
    for (at, step) in edges {
        if open >= 2 {
            bytes += at - from;
        }
        open += step;
        from = at;
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::class::Cause;
    use crate::iface::Protection;
    use crate::span::Backing;

    fn p(b: u64, s: u64, e: u64) -> PhysSpan {
        PhysSpan::new(Backing::Section(b), Span::new(s, e))
    }

    #[test]
    fn aliased_bytes_are_where_two_views_overlap() {
        let va = Span::new(0, 1);
        let phys = p(1, 0x1000, 0x5000);
        assert_eq!(aliased(phys, &[(va, p(1, 0, 0x10000))]), 0, "one view");
        assert_eq!(aliased(phys, &[(va, p(1, 0, 0x10000)), (va, p(1, 0x2000, 0x3000))]), 0x1000);
        assert_eq!(aliased(phys, &[(va, p(1, 0, 0x2000)), (va, p(1, 0x3000, 0x8000))]), 0, "side by side");
        assert_eq!(aliased(phys, &[(va, p(1, 0, 0x10000)), (va, p(2, 0, 0x10000))]), 0, "another backing");
        let three = [(va, p(1, 0, 0x10000)), (va, p(1, 0, 0x10000)), (va, p(1, 0x4000, 0x6000))];
        assert_eq!(aliased(phys, &three), 0x4000, "clipped to the range");
    }

    /// One section of four pages, shown whole at one address and its second page again at
    /// another: G over the first two pages, C→G hot over the last two, then the last page
    /// made cold after [`STABLE_EPOCHS`] submissions.
    fn world() -> (ClassBook, AddressSpace) {
        let mut a = AddressSpace::new();
        a.section_created(1, 0x4000).unwrap();
        a.map_view(Span::new(0x10_0000, 0x10_4000), 1, 0, Protection::READ_WRITE).unwrap();
        a.map_view(Span::new(0x20_0000, 0x20_1000), 1, 0x1000, Protection::READ).unwrap();
        let mut b = ClassBook::new();
        b.set(p(1, 0, 0x2000), Class::G, Cause::Allocated).unwrap();
        b.set(p(1, 0x2000, 0x4000), Class::HotCtoG, Cause::Allocated).unwrap();
        for _ in 0..STABLE_EPOCHS {
            b.advance();
        }
        b.set(p(1, 0x3000, 0x4000), Class::ColdCtoG, Cause::Quiet).unwrap();
        (b, a)
    }

    #[test]
    fn the_census_counts_bytes_aliases_and_stable_bytes_by_class() {
        let (book, space) = world();
        let c = take(&book, &space);
        assert_eq!(c.epoch, STABLE_EPOCHS);
        assert_eq!(
            *c.of(Class::G),
            ClassCensus { bytes: 0x2000, ranges: 1, aliased: 0x1000, stable: 0x2000, stable_unaliased: 0x1000 }
        );
        assert_eq!(
            *c.of(Class::HotCtoG),
            ClassCensus { bytes: 0x1000, ranges: 1, aliased: 0, stable: 0x1000, stable_unaliased: 0x1000 }
        );
        assert_eq!(
            *c.of(Class::ColdCtoG),
            ClassCensus { bytes: 0x1000, ranges: 1, ..ClassCensus::default() },
            "not stable yet"
        );
        assert_eq!(c.upload_heap(), 0x1000);
        assert_eq!(c.card_pools(), 0x2000);
        assert_eq!(c.transitions, book.transitions().len() as u64);
    }

    /// Six blocks of S, one per state the mechanisms can leave a block in, and a seventh
    /// with no block at all: each is counted under the one thing that keeps it S.
    #[test]
    fn s_bytes_are_counted_under_what_keeps_their_block_in_s() {
        use crate::class::Epoch;
        const B: u64 = PAGE_64K;
        let at = |i: u64| PhysSpan::new(Backing::Pages, Span::new(i * B, (i + 1) * B));
        let mut book = ClassBook::new();
        book.set(PhysSpan::new(Backing::Pages, Span::new(0, 7 * B)), Class::S, Cause::Allocated).unwrap();
        // Block 2 holds a fence, block 3 a hot ring, in their first page.
        book.set(PhysSpan::new(Backing::Pages, Span::new(2 * B, 2 * B + 0x1000)), Class::GtoC, Cause::Attributes).unwrap();
        book.set(PhysSpan::new(Backing::Pages, Span::new(3 * B, 3 * B + 0x1000)), Class::HotCtoG, Cause::Attributes).unwrap();
        for _ in 0..STABLE_EPOCHS + 100 {
            book.advance();
        }
        let now = book.epoch();
        // Block 4 went cold, then an unnamed card write made half of it S again.
        book.set(PhysSpan::new(Backing::Pages, Span::new(4 * B, 4 * B + B / 2)), Class::ColdCtoG, Cause::Quiet).unwrap();
        book.set(PhysSpan::new(Backing::Pages, Span::new(4 * B + B / 2, 5 * B)), Class::ColdCtoG, Cause::Quiet).unwrap();
        book.set(PhysSpan::new(Backing::Pages, Span::new(4 * B + B / 2, 5 * B)), Class::S, Cause::UnnamedGpuWrite).unwrap();
        let used = |watch, last_write: u64, phase| Block {
            phase,
            uses: 3,
            used: now,
            last_write: Epoch(last_write),
            staged: 0x300,
            asks: 2,
            ..Block::open(watch, now)
        };
        let mut blocks = BTreeMap::new();
        // Block 0 has none; block 1 was only asked about by a watcher.
        blocks.insert((Backing::Pages, 1), Block { asks: 5, ..Block::open(true, Epoch(0)) });
        blocks.insert((Backing::Pages, 2), used(true, 0, Phase::Open));
        blocks.insert((Backing::Pages, 3), used(false, 0, Phase::Open));
        blocks.insert((Backing::Pages, 4), used(true, 0, Phase::Cold));
        blocks.insert((Backing::Pages, 5), used(true, now.0 - 3, Phase::Open));
        blocks.insert((Backing::Pages, 6), Block { used: Epoch(10), ..used(true, 0, Phase::Open) });
        let mut on_card: HashMap<Backing, RangeMap<()>> = HashMap::new();
        on_card.entry(Backing::Pages).or_default().insert(Span::new(5 * B, 5 * B + 0x800), ());
        let s = why_s(&book, &blocks, &on_card, 64, false);

        let all = |r: &SReason| (r.bytes, r.blocks, r.stable, r.used_lately, r.unwatched, r.staged, r.asks);
        assert_eq!(all(s.of(WhyS::NeverUsed)), (B, 1, B, 0, B, 0, 0));
        assert_eq!(all(s.of(WhyS::WatcherOnly)), (B, 1, B, 0, 0, 0, 5));
        assert_eq!(all(s.of(WhyS::WithCopied)), (B - 0x1000, 1, B - 0x1000, B - 0x1000, 0, 0x300, 2));
        assert_eq!(all(s.of(WhyS::WithHot)), (B - 0x1000, 1, B - 0x1000, B - 0x1000, B - 0x1000, 0x300, 2));
        assert_eq!(all(s.of(WhyS::ColdBlock)), (B / 2, 1, 0, B / 2, 0, 0x300, 2), "S again just now: not stable");
        assert_eq!(all(s.of(WhyS::WrittenLately)), (B, 1, B, B, 0, 0x300, 2));
        assert_eq!(all(s.of(WhyS::AwaitingUse)), (B, 1, B, 0, 0, 0x300, 2), "last used long ago");
        assert_eq!(s.of(WhyS::WrittenLately).on_card, 0x800);
        assert_eq!(s.of(WhyS::ColdBlock).by_cause[6], B / 2, "made S by an unnamed card write");
        assert_eq!(s.of(WhyS::NeverUsed).by_cause[0], B);
        let total: u64 = s.per.iter().map(|r| r.bytes).sum();
        assert_eq!(total, book.counters().get(Class::S).bytes, "every S byte under one reason");
        // With interpreted ranges copied whole, a block they share is never armed either.
        book.set(at(6), Class::Interpreted, Cause::Attributes).unwrap();
        book.set(PhysSpan::new(Backing::Pages, Span::new(6 * B, 6 * B + 0x100)), Class::S, Cause::CpuAccess).unwrap();
        assert_eq!(why_s(&book, &blocks, &on_card, 64, true).of(WhyS::WithCopied).blocks, 2);
        assert_eq!(why_s(&book, &blocks, &on_card, 64, false).of(WhyS::AwaitingUse).bytes, 0x100);

        let line = s.line();
        assert!(line.starts_with("never used by the card: 1 MiB in 1 blocks (stable 1, used lately 0, on the card 0, unwatched 1; staged 0 MiB and 0 asks so far; made S by allocated 1)"), "{line}");
        assert!(line.contains("; block already cold: 1 MiB in 1 blocks (stable 0, used lately 1, on the card 0, unwatched 0; staged 1 MiB and 2 asks so far; made S by unnamed card write 1)"), "{line}");
        assert_eq!(SCensus::default().line(), "no S bytes");
    }

    #[test]
    fn the_line_names_classes_with_bytes_and_counts_since_the_last() {
        let (book, space) = world();
        let c = take(&book, &space);
        let line = c.line(&Census::default());
        assert!(line.starts_with("epoch 1000 (+1000), class changes +"), "{line}");
        assert!(line.contains("upload heap could take 1 MiB, card pools 1 MiB"), "{line}");
        assert!(line.contains("; G: 1 MiB in 1 ranges, aliased 1, stable 1 (unaliased 1)"), "{line}");
        assert!(line.contains("; CtoG cold: 1 MiB in 1 ranges, aliased 0, stable 0"), "{line}");
        assert!(!line.contains("GtoC"), "a class with nothing is left out: {line}");
        let again = c.line(&c);
        assert!(again.starts_with("epoch 1000 (+0), class changes +0,"), "{again}");
    }
}
