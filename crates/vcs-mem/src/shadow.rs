//! What `mem` last put on the card, byte for byte, for the ranges card writes are
//! declared over: so the title's stores under a card write still in flight can be told
//! from the bytes the card may have written, and copied to the card alone.
//!
//! A declared write names what the card **may** write (a whole buffer bound for writing,
//! a whole pool a program reaches by offsets). Until it lands, the card's copy of those
//! bytes is the newer one wherever the card wrote, so a later submission's copy cannot
//! take whole blocks of them from title memory: it would put the title's older bytes
//! over the card's output. But the console's CPU stores are visible to later GPU work
//! at once, and the title keeps storing to the bytes of such a range that the card does
//! not touch. The shadow holds the bytes `mem` itself last put there (copied in, or
//! landed): a byte of title memory that differs from it is one the title stored since,
//! and only those are copied.
//!
//! Kept in 64 KiB pages, only where a byte is known ([`Shadow::valid_parts`]), up to a
//! limit ([`Shadow::new`]); past it, ranges are not tracked and are handled as before.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::range_map::RangeMap;
use crate::span::{Backing, PAGE_64K, PhysSpan, Span};

/// Runs of differing bytes closer than this are copied as one, with the equal bytes
/// between them: a store of new values changes some bytes of each value and leaves the
/// others as they were, and one copy per byte run would be thousands of copies. The
/// bytes between are taken from the title too, so they must not be the card's output:
/// kept under a quadword, since programs write their own values, not bytes inside the
/// title's.
pub const JOIN: u64 = 8;

const PAGE: usize = PAGE_64K as usize;

/// Counters over the run, for the 5-second line ([`totals`]).
static HELD: AtomicU64 = AtomicU64::new(0);
static COMPARED: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static RUNS: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static NANOS: AtomicU64 = AtomicU64::new(0);
static UNKNOWN: AtomicU64 = AtomicU64::new(0);

/// What the shadow cost and did, over the run.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Totals {
    /// Bytes of shadow pages held now.
    pub held: u64,
    /// Title bytes compared with the shadow, under card writes in flight.
    pub compared: u64,
    /// Bytes the title had stored, copied to the card from there.
    pub copied: u64,
    /// The runs they made.
    pub runs: u64,
    /// Bytes a landing left alone because the title stored them after its copy in.
    pub kept: u64,
    /// Time comparing and copying, in nanoseconds.
    pub nanos: u64,
    /// Bytes under a card write in flight left out as before: no shadow of them.
    pub unknown: u64,
}

/// The counters now.
#[must_use]
pub fn totals() -> Totals {
    Totals {
        held: HELD.load(Ordering::Relaxed),
        compared: COMPARED.load(Ordering::Relaxed),
        copied: COPIED.load(Ordering::Relaxed),
        runs: RUNS.load(Ordering::Relaxed),
        kept: KEPT.load(Ordering::Relaxed),
        nanos: NANOS.load(Ordering::Relaxed),
        unknown: UNKNOWN.load(Ordering::Relaxed),
    }
}

/// A compare under a card write in flight: `compared` bytes, `copied` in `runs`, `nanos`.
pub fn note_compare(compared: u64, copied: u64, runs: u64, nanos: u64) {
    COMPARED.fetch_add(compared, Ordering::Relaxed);
    COPIED.fetch_add(copied, Ordering::Relaxed);
    RUNS.fetch_add(runs, Ordering::Relaxed);
    NANOS.fetch_add(nanos, Ordering::Relaxed);
}

/// A landing left `bytes` alone.
pub fn note_kept(bytes: u64) {
    KEPT.fetch_add(bytes, Ordering::Relaxed);
}

/// `bytes` under a card write in flight were left out with no shadow to compare.
pub fn note_unknown(bytes: u64) {
    UNKNOWN.fetch_add(bytes, Ordering::Relaxed);
}

/// The shadow of the tracked ranges.
#[derive(Debug, Default)]
pub struct Shadow {
    /// Most bytes of pages held (0: nothing is tracked).
    limit: u64,
    /// Ranges card writes were declared over.
    tracked: HashMap<Backing, RangeMap<()>>,
    /// Bytes known: what `mem` last put on the card there.
    valid: HashMap<Backing, RangeMap<()>>,
    pages: HashMap<(Backing, u64), Box<[u8]>>,
}

impl Shadow {
    /// A shadow of at most `limit` bytes.
    #[must_use]
    pub fn new(limit: u64) -> Self {
        Self { limit, ..Self::default() }
    }

    /// Bytes of pages held.
    #[must_use]
    pub fn held(&self) -> u64 {
        self.pages.len() as u64 * PAGE_64K
    }

    /// A card write is declared over `phys`: its bytes are tracked from now on, if their
    /// pages fit the limit. Whether they are.
    pub fn track(&mut self, phys: PhysSpan) -> bool {
        if phys.span.is_empty() {
            return false;
        }
        let pages = pages_of(phys.span);
        let new = pages.clone().filter(|&p| !self.pages.contains_key(&(phys.backing, p))).count() as u64;
        if self.held() + new * PAGE_64K > self.limit {
            return false;
        }
        for p in pages {
            self.pages.entry((phys.backing, p)).or_insert_with(|| vec![0u8; PAGE].into_boxed_slice());
        }
        HELD.store(self.held(), Ordering::Relaxed);
        self.tracked.entry(phys.backing).or_default().insert(phys.span, ());
        true
    }

    /// The tracked parts of `phys`.
    #[must_use]
    pub fn tracked_parts(&self, phys: PhysSpan) -> Vec<Span> {
        parts(self.tracked.get(&phys.backing), phys.span)
    }

    /// The parts of `phys` whose bytes are known.
    #[must_use]
    pub fn valid_parts(&self, phys: PhysSpan) -> Vec<Span> {
        parts(self.valid.get(&phys.backing), phys.span)
    }

    /// `mem` put `bytes` on the card at `phys` (copied in, or landed): its tracked parts
    /// are known from now on.
    pub fn put(&mut self, phys: PhysSpan, bytes: &[u8]) {
        for part in self.tracked_parts(phys) {
            let from = (part.start - phys.span.start) as usize;
            self.each_page(phys.backing, part, |page, within, at| {
                let n = within.len();
                page[within].copy_from_slice(&bytes[from + at..from + at + n]);
            });
            self.valid.entry(phys.backing).or_default().insert(part, ());
        }
    }

    /// The card's copy of `phys` is no longer what `mem` put there (bytes left on the
    /// card, memory given back): not known any more.
    pub fn unknown(&mut self, phys: PhysSpan) {
        if let Some(m) = self.valid.get_mut(&phys.backing) {
            m.remove(phys.span);
        }
    }

    /// `backing` is gone.
    pub fn forget_backing(&mut self, backing: Backing) {
        self.tracked.remove(&backing);
        self.valid.remove(&backing);
        self.pages.retain(|k, _| k.0 != backing);
        HELD.store(self.held(), Ordering::Relaxed);
    }

    /// The runs of `phys` (all of it known) where `title`, its bytes in title memory now,
    /// differ from the shadow: what the title stored since. Runs closer than [`JOIN`]
    /// are one.
    #[must_use]
    pub fn stored(&mut self, phys: PhysSpan, title: &[u8]) -> Vec<Span> {
        let mut out: Vec<Span> = Vec::new();
        self.each_page(phys.backing, phys.span, |page, within, at| {
            let base = phys.span.start + at as u64;
            let n = within.len();
            for (a, b) in differ(&page[within], &title[at..at + n]) {
                let s = Span::new(base + a as u64, base + b as u64);
                match out.last_mut() {
                    Some(last) if s.start - last.end < JOIN => last.end = s.end,
                    _ => out.push(s),
                }
            }
        });
        out
    }

    /// Calls `f` with each held page under `span`, the range of `span`'s bytes in it and
    /// where that range starts in `span`.
    fn each_page(&mut self, backing: Backing, span: Span, mut f: impl FnMut(&mut [u8], std::ops::Range<usize>, usize)) {
        for p in pages_of(span) {
            let Some(page) = self.pages.get_mut(&(backing, p)) else { continue };
            let lo = span.start.max(p * PAGE_64K);
            let hi = span.end.min((p + 1) * PAGE_64K);
            let within = (lo - p * PAGE_64K) as usize..(hi - p * PAGE_64K) as usize;
            f(page, within, (lo - span.start) as usize);
        }
    }
}

fn pages_of(span: Span) -> std::ops::Range<u64> {
    span.start / PAGE_64K..span.end.div_ceil(PAGE_64K)
}

fn parts(map: Option<&RangeMap<()>>, span: Span) -> Vec<Span> {
    map.map_or_else(Vec::new, |m| m.overlapping(span).into_iter().map(|(s, ())| s).collect())
}

/// The runs where `a` and `b` (as long) differ, eight bytes at a time where they agree.
fn differ(a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    let n = a.len().min(b.len());
    while i < n {
        if i + 8 <= n && a[i..i + 8] == b[i..i + 8] {
            i += 8;
            continue;
        }
        if a[i] == b[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && a[i] != b[i] {
            i += 1;
        }
        out.push((start, i));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: Backing = Backing::Section(7);

    fn p(a: u64, b: u64) -> PhysSpan {
        PhysSpan::new(B, Span::new(a, b))
    }

    #[test]
    fn only_what_the_title_stored_since_differs() {
        let mut s = Shadow::new(4 * PAGE_64K);
        // Across a page boundary.
        let at = PAGE_64K - 0x40;
        let range = p(at, at + 0x100);
        assert!(s.track(range));
        assert_eq!(s.valid_parts(range), [], "tracked, nothing known yet");
        let card: Vec<u8> = (0..0x100u32).map(|i| i as u8).collect();
        s.put(range, &card);
        assert_eq!(s.valid_parts(range), [range.span]);
        assert_eq!(s.stored(range, &card), [], "nothing stored since");
        let mut title = card.clone();
        title[0x10] ^= 0xff;
        title[0x3f] ^= 0xff; // the last byte of the first page
        title[0x40] ^= 0xff; // the first of the next
        title[0xa0] ^= 0xff;
        assert_eq!(
            s.stored(range, &title),
            [Span::new(at + 0x10, at + 0x11), Span::new(at + 0x3f, at + 0x41), Span::new(at + 0xa0, at + 0xa1)]
        );
        // Stores close together are one run, the equal bytes between them with it.
        title[0x18] ^= 0xff;
        assert_eq!(s.stored(range, &title)[0], Span::new(at + 0x10, at + 0x19));
        // Copied: known as the title has them.
        s.put(p(at + 0x10, at + 0x19), &title[0x10..0x19]);
        assert_eq!(s.stored(range, &title).len(), 2);
    }

    #[test]
    fn untracked_or_unknown_bytes_are_not_known() {
        let mut s = Shadow::new(PAGE_64K);
        assert!(s.track(p(0, 0x100)));
        assert!(!s.track(p(PAGE_64K, PAGE_64K + 1)), "past the limit: not tracked");
        assert!(s.track(p(0x200, 0x300)), "a page already held");
        s.put(p(0, 0x400), &[1; 0x400]);
        assert_eq!(s.valid_parts(p(0, 0x400)), [Span::new(0, 0x100), Span::new(0x200, 0x300)], "only what is tracked");
        s.unknown(p(0x80, 0x280));
        assert_eq!(s.valid_parts(p(0, 0x400)), [Span::new(0, 0x80), Span::new(0x280, 0x300)]);
        s.forget_backing(B);
        assert_eq!(s.held(), 0);
        assert_eq!(s.valid_parts(p(0, 0x400)), []);
        assert!(!Shadow::new(0).track(p(0, 1)), "no limit, no shadow");
    }
}
