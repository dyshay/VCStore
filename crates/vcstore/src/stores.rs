//! Where translated stores through the directory of title memory by address go, learnt
//! (`VCSTORE_DIRECTORY_STORES=1`, measuring; `vcs_gpu_back::directory`).
//!
//! Such a store reaches whatever page its pointer names; no work's words say which, so
//! `mem` never lands it unless the page is declared written. The shaders set a bit per
//! page they store to; the card copies the bitmap out now and then
//! (`CardShared::take_noted`). Here:
//!
//! - every page a recorded work declared written (named or unnamed) is remembered;
//! - a page noted and never declared is logged once (log-only: its GPU access, whether
//!   `mem` maps it, whether its card tile is mapped) and joins the **learnt** set;
//! - every later work whose programs store by address declares the learnt pages it may
//!   reach, read and written unnamed, so `mem` lands them by its before-and-after
//!   difference ([`Learner::writes`]), as for any unnamed write. Never more than
//!   [`LEARNT_CAP`] a work.
//!
//! The bitmap is a learner, never a source of landings: a page noted before it was learnt
//! is counted lost (its store stays on the card).
//!
//! **Loads** the same way: the shaders set a bit per page they load from (whether the
//! card has it or not); every page so learnt is declared read by later works whose
//! programs load by address ([`RunLearner::reads`]), so `mem` sends it to the card (and
//! the card makes the copy the directory names). Each such work that runs also declares
//! the page of every pair of root constants that names GPU memory (a 40-bit address),
//! which covers a structure built or walked for the first time. (Single dwords read in
//! 256-byte units named pages all over memory: guesses, which a boot showed should not
//! be declared.)
//!
//! shortcut: the learnt sets do not decay yet (they only grow), and nothing is seeded
//! from descriptors.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use vcs_gpu_back::card::CardShared;
use vcs_mem::{GpuAccess, SharedMem, Span};

/// Bytes of a page the directory knows.
const PAGE: u64 = 64 << 10;
/// Pages of the directory's reach.
const PAGES: usize = 1 << 22;
/// Learnt bytes a work declares at most (a submission copies out at most 256 MiB).
pub const LEARNT_CAP: u64 = 64 << 20;
/// Lines said for noted pages, at most (then counted).
const SAID: u64 = 256;

/// What a noted page was when it was first seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    pub page: u32,
    pub declared: bool,
    pub gpu: Option<GpuAccess>,
    pub mapped: bool,
    pub tile: bool,
}

/// The learner (module documentation).
pub struct Learner {
    /// Pages declared written by a recorded work, one bit each.
    declared: Vec<u64>,
    /// Pages noted, never declared: taken as written from now on.
    learnt: BTreeSet<u32>,
    /// Pages loaded from: taken as read from now on.
    read: BTreeSet<u32>,
    /// Counts: noted, noted and declared, noted on read-only pages.
    noted: u64,
    noted_declared: u64,
    said: u64,
}

impl Default for Learner {
    fn default() -> Self {
        Self { declared: vec![0; PAGES / 64], learnt: BTreeSet::new(), read: BTreeSet::new(), noted: 0, noted_declared: 0, said: 0 }
    }
}

/// The pages `span` touches.
fn pages(span: Span) -> std::ops::Range<u64> {
    span.start / PAGE..span.end.div_ceil(PAGE).min(PAGES as u64)
}

impl Learner {
    /// `spans` were declared written.
    pub fn declare(&mut self, spans: &[Span]) {
        for &s in spans {
            for p in pages(s) {
                self.declared[(p / 64) as usize] |= 1 << (p % 64);
            }
        }
    }

    fn is_declared(&self, page: u32) -> bool {
        self.declared.get(page as usize / 64).is_some_and(|w| w >> (page % 64) & 1 == 1)
    }

    /// Takes pages newly noted, asking `look` what each is; the undeclared ones are
    /// learnt. Gives what was seen.
    pub fn learn(&mut self, noted: &[u32], look: &mut dyn FnMut(u32) -> (Option<GpuAccess>, bool, bool)) -> Vec<Seen> {
        let mut out = Vec::with_capacity(noted.len());
        for &page in noted {
            let declared = self.is_declared(page);
            let (gpu, mapped, tile) = look(page);
            self.noted += 1;
            if declared {
                self.noted_declared += 1;
            } else if gpu != Some(GpuAccess::Read) {
                self.learnt.insert(page);
            }
            out.push(Seen { page, declared, gpu, mapped, tile });
        }
        out
    }

    /// Pages loaded from: learnt as read.
    pub fn learn_reads(&mut self, pages: &[u32]) {
        self.read.extend(pages.iter().copied());
    }

    /// The pages learnt read as spans, as [`Learner::writes`].
    #[must_use]
    pub fn reads(&self) -> (Vec<Span>, bool) {
        spans_of(&self.read)
    }

    /// The learnt pages as spans (touching ones joined), at most [`LEARNT_CAP`] bytes;
    /// whether some were left out.
    #[must_use]
    pub fn writes(&self) -> (Vec<Span>, bool) {
        spans_of(&self.learnt)
    }

    /// Pages noted, of them declared, and learnt.
    #[must_use]
    pub fn counts(&self) -> (u64, u64, usize) {
        (self.noted, self.noted_declared, self.learnt.len())
    }
}

/// `pages` as spans (touching ones joined), at most [`LEARNT_CAP`] bytes; whether some
/// were left out.
fn spans_of(pages: &BTreeSet<u32>) -> (Vec<Span>, bool) {
    {
        let mut out: Vec<Span> = Vec::new();
        let mut bytes = 0;
        for &p in pages {
            if bytes + PAGE > LEARNT_CAP {
                return (out, true);
            }
            bytes += PAGE;
            let s = Span::new(u64::from(p) * PAGE, (u64::from(p) + 1) * PAGE);
            match out.last_mut() {
                Some(l) if l.end == s.start => l.end = s.end,
                _ => out.push(s),
            }
        }
        (out, false)
    }
}

/// The pages root `constants` name as title addresses in `window`: each pair of dwords
/// read as a 40-bit address.
#[must_use]
pub fn constant_pages(constants: &[u32], window: Span) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    let mut take = |a: u64| {
        if (window.start..window.end).contains(&a) {
            out.insert((a / PAGE) as u32);
        }
    };
    for w in constants.windows(2) {
        if w[1] <= 0xff {
            take(u64::from(w[0]) | u64::from(w[1]) << 32);
        }
    }
    out
}

/// The learner in a run: the card's notes, `mem`'s answers, the log.
pub struct RunLearner {
    pub learner: Mutex<Learner>,
    card: Arc<CardShared>,
    mem: Arc<SharedMem>,
}

impl RunLearner {
    #[must_use]
    pub fn new(card: Arc<CardShared>, mem: Arc<SharedMem>) -> Self {
        Self { learner: Mutex::new(Learner::default()), card, mem }
    }

    /// `spans` were declared written by a recorded work.
    pub fn declare(&self, spans: &[Span]) {
        if !spans.is_empty() {
            self.learner.lock().unwrap_or_else(PoisonError::into_inner).declare(spans);
        }
    }

    /// The pages a work that loads by address declares read: the pages learnt, and those
    /// its root `constants` name in GPU memory `mem` maps.
    pub fn reads(&self, constants: &[u32]) -> Vec<Span> {
        self.intake();
        let (mut spans, _) = self.learner.lock().unwrap_or_else(PoisonError::into_inner).reads();
        let seeds = constant_pages(constants, self.card.window());
        self.mem.with(|m| {
            for p in seeds {
                let at = u64::from(p) * PAGE;
                if m.attrs_at(at).is_some_and(|a| a.gpu != GpuAccess::None) {
                    spans.push(Span::new(at, at + PAGE));
                }
            }
            spans
                .iter()
                .flat_map(|&s| m.mapped_parts(s).unwrap_or_else(|| vec![s]))
                .collect()
        })
    }

    /// Takes the card's latest notes: stores learnt (logged), loads learnt.
    fn intake(&self) {
        let (noted, loaded) = self.card.take_noted();
        if !loaded.is_empty() {
            let mut l = self.learner.lock().unwrap_or_else(PoisonError::into_inner);
            l.learn_reads(&loaded);
            let n = l.read.len();
            drop(l);
            let (card, mem) = (&self.card, &self.mem);
            for &page in loaded.iter().take(16) {
                let at = u64::from(page) * PAGE;
                let (gpu, mapped) = mem.with(|m| (m.attrs_at(at).map(|a| a.gpu), m.mapped_parts(Span::new(at, at + PAGE)).is_some_and(|p| !p.is_empty())));
                tracing::info!(page = format_args!("{at:#x}"), gpu = ?gpu, mapped, tile = card.tile_mapped(at), "a page read by address (the first 16 of each batch)");
            }
            tracing::info!(new = loaded.len(), learnt = n, "pages read by address: new, learnt");
        }
        let mut l = self.learner.lock().unwrap_or_else(PoisonError::into_inner);
        if !noted.is_empty() {
            let (card, mem) = (&self.card, &self.mem);
            let seen = l.learn(&noted, &mut |page| {
                let at = u64::from(page) * PAGE;
                let span = Span::new(at, at + PAGE);
                let (gpu, mapped) = mem.with(|m| {
                    let gpu = m.attrs_at(at).map(|a| a.gpu);
                    let mapped = m.mapped_parts(span).is_some_and(|p| !p.is_empty());
                    (gpu, mapped)
                });
                (gpu, mapped, card.tile_mapped(at))
            });
            for s in seen {
                if l.said < SAID {
                    l.said += 1;
                    tracing::info!(
                        page = format_args!("{:#x}", u64::from(s.page) * PAGE),
                        declared = s.declared,
                        gpu = ?s.gpu,
                        mapped = s.mapped,
                        tile = s.tile,
                        "a page stored to by address (the first {SAID} said)"
                    );
                }
            }
            let (n, d, learnt) = l.counts();
            tracing::info!(noted = n, declared = d, learnt, "pages stored to by address: noted, of them declared, learnt");
        }
    }

    /// The learnt pages a work that stores by address declares, after taking the card's
    /// latest notes (logged).
    pub fn writes(&self) -> Vec<Span> {
        self.intake();
        let l = self.learner.lock().unwrap_or_else(PoisonError::into_inner);
        let (spans, capped) = l.writes();
        drop(l);
        if capped {
            static SAID_CAP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID_CAP.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(cap_mib = LEARNT_CAP >> 20, "learnt pages stored to by address past the cap: the rest not declared (said once)");
            }
        }
        // Only what `mem` maps: it refuses the rest.
        self.mem.with(|m| {
            spans
                .iter()
                .flat_map(|&s| m.mapped_parts(s).unwrap_or_else(|| vec![s]))
                .collect()
        })
    }
}

/// `mem`'s GPU read-only ranges for the directory's pages closed to stores, asked at most
/// every [`READ_ONLY_EVERY`] and given only when they changed.
pub struct MemReadOnly {
    mem: Arc<SharedMem>,
    last: Mutex<(Option<Instant>, Vec<Span>)>,
}

/// How often `mem`'s read-only ranges are asked, at most.
const READ_ONLY_EVERY: Duration = Duration::from_millis(500);

impl MemReadOnly {
    #[must_use]
    pub fn new(mem: Arc<SharedMem>) -> Self {
        Self { mem, last: Mutex::new((None, Vec::new())) }
    }
}

impl vcs_gpu_back::tables::ReadOnlySource for MemReadOnly {
    fn read_only(&self) -> Option<Vec<Span>> {
        let mut last = self.last.lock().unwrap_or_else(PoisonError::into_inner);
        if last.0.is_some_and(|t| t.elapsed() < READ_ONLY_EVERY) {
            return None;
        }
        last.0 = Some(Instant::now());
        let now = self.mem.with(|m| m.gpu_read_only())?;
        if now == last.1 {
            return None;
        }
        last.1.clone_from(&now);
        Some(now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: u64 = PAGE;

    /// Pages declared written are not learnt; the others are, but for GPU read-only ones
    /// (the console drops stores there); learnt pages come back as joined spans.
    #[test]
    fn noted_pages_never_declared_are_learnt() {
        let mut l = Learner::default();
        l.declare(&[Span::new(10 * P + 8, 11 * P + 1)]);
        let seen = l.learn(&[10, 11, 12, 13, 20], &mut |p| (Some(if p == 20 { GpuAccess::Read } else { GpuAccess::ReadWrite }), true, true));
        assert_eq!(seen.iter().filter(|s| s.declared).count(), 2, "pages 10 and 11 were declared");
        assert_eq!(l.counts(), (5, 2, 2));
        assert_eq!(l.writes(), (vec![Span::new(12 * P, 14 * P)], false));
        // Seen again: counted, nothing new.
        l.learn(&[12], &mut |_| (None, true, true));
        assert_eq!(l.counts().2, 2);
    }

    /// Root constants name pages as a pair of dwords (a 40-bit address); only those in
    /// the window count, and a single dword names nothing.
    #[test]
    fn root_constants_name_pages() {
        let window = Span::new(1 << 30, 256 << 30);
        let pair = 0x12_3456_7890u64;
        let pages = constant_pages(&[pair as u32, (pair >> 32) as u32, 0x0060_0000], window);
        assert!(pages.contains(&((pair / P) as u32)), "the pair");
        assert_eq!(pages.len(), 1, "a single dword names nothing");
        assert!(constant_pages(&[5, 0], window).is_empty(), "small numbers name nothing");
    }

    /// Pages loaded from are learnt as read and come back as spans.
    #[test]
    fn pages_loaded_from_are_learnt_read() {
        let mut l = Learner::default();
        l.learn_reads(&[7, 8, 30]);
        l.learn_reads(&[8]);
        assert_eq!(l.reads(), (vec![Span::new(7 * P, 9 * P), Span::new(30 * P, 31 * P)], false));
    }

    /// No more than the cap is declared a work.
    #[test]
    fn learnt_pages_are_capped() {
        let mut l = Learner::default();
        let many: Vec<u32> = (0..(LEARNT_CAP / P) as u32 + 5).map(|i| i * 2).collect();
        l.learn(&many, &mut |_| (None, true, true));
        let (spans, capped) = l.writes();
        assert!(capped);
        assert_eq!(spans.iter().map(|s| s.len()).sum::<u64>(), LEARNT_CAP);
    }
}
