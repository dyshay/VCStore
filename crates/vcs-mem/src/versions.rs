//! Sides that keep **versions** instead of bytes, to replay a recorded run.
//!
//! A run of the title moves terabytes in "always copy" (every submission copies all it
//! names); the fakes of [`crate::card`] would have to hold and copy all of it. These sides
//! keep, per physical range, the number of the write that put its bytes there (a version)
//! and move those numbers instead: what the replay compares stays exact (two ranges hold
//! the same bytes if and only if they hold the same versions, since every synthetic write
//! is a pattern of its seed and place), at a cost per range, not per byte.
//!
//! The two sides share their state, because `mem` copies through a buffer it owns and
//! these sides say they carry no bytes ([`TitleMemory::carries_bytes`]): `mem` hands them
//! empty buffers, the card takes a copy in from the title's versions of the same physical
//! span, and a landing takes the versions the card read back last.
//!
//! Versions: 0 is "never written"; a CPU, kernel or `DirectStorage` write is its seed (the
//! record's place in the trace); a card write and a label are their fence, each in a range
//! of numbers of its own, so no write is taken for another.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::card::{
    CardMemory, CardSubmission, Contents, FakeCardSide, FakeTitleSide, Runs, TitleMemory,
};
use crate::classed::{ClassMem, Config};
use crate::copy::AlwaysCopy;
use crate::guard::FakeOs;
use crate::iface::{Fence, MemError};
use crate::range_map::{Piece, RangeMap};
use crate::span::{Addr, Backing, PhysSpan, Span};

/// The number of the write that put a range's bytes there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Ver(u64);

impl Piece for Ver {}

/// Card writes: their fence, from here.
const CARD: u64 = 1 << 62;
/// Labels: the value written (the replay gives the fence), from here.
const LABEL: u64 = 2 << 62;

type Map = HashMap<Backing, RangeMap<Ver>>;

/// Versions over a physical span, as (part, version).
type Parts = Vec<(Span, Ver)>;

/// The versions over `phys` in `map`, clipped, gaps left out.
fn versions(map: &Map, phys: PhysSpan) -> Vec<(Span, Ver)> {
    map.get(&phys.backing)
        .map_or_else(Vec::new, |m| m.overlapping(phys.span))
}

/// Sets `phys` in `map` to `parts` (versions inside `phys`; gaps become "never written").
fn put(map: &mut Map, phys: PhysSpan, parts: &[(Span, Ver)]) {
    let m = map.entry(phys.backing).or_default();
    m.remove(phys.span);
    for &(s, v) in parts {
        if let Some(s) = s.intersect(phys.span) {
            m.insert(s, v);
        }
    }
}

fn runs_of(map: &Map, phys: PhysSpan, out: &mut Runs) {
    let mut at = phys.span.start;
    for (s, v) in versions(map, phys) {
        out.push(s.start - at, 0);
        out.push(s.len(), v.0);
        at = s.end;
    }
    out.push(phys.span.end - at, 0);
}

#[derive(Debug, Default)]
struct World {
    title: Map,
    card: Map,
    /// Per submission not released, its targets as it left them.
    snapshots: HashMap<Fence, Vec<(PhysSpan, Parts)>>,
    /// What the card read back last, for the landing that follows.
    carry: Option<(PhysSpan, Parts)>,
    executed: Fence,
    passed: Fence,
    uploaded: u64,
}

/// The title's side, in versions.
#[derive(Debug, Clone)]
pub struct VersionTitle(Rc<RefCell<World>>);

/// The card's side, in versions.
#[derive(Debug)]
pub struct VersionCard {
    world: Rc<RefCell<World>>,
    /// Per submission, the digest of what it read.
    digests: Vec<(Fence, u64)>,
}

/// A title side and a card side that share their state.
#[must_use]
pub fn version_sides() -> (VersionTitle, VersionCard) {
    let world = Rc::new(RefCell::new(World::default()));
    (
        VersionTitle(world.clone()),
        VersionCard {
            world,
            digests: Vec::new(),
        },
    )
}

impl VersionTitle {
    /// Physical ranges held (after merging), on the title's side and the card's: what
    /// the replay costs in memory.
    #[must_use]
    pub fn pieces(&self) -> (usize, usize) {
        let w = self.0.borrow();
        let count = |m: &Map| m.values().map(RangeMap::piece_count).sum();
        (count(&w.title), count(&w.card))
    }
}

impl TitleMemory for VersionTitle {
    fn read(&mut self, _at: Addr, _phys: PhysSpan, _out: &mut [u8]) -> Result<(), MemError> {
        // The card takes the versions itself when they are uploaded.
        Ok(())
    }

    fn write(&mut self, _at: Addr, phys: PhysSpan, _bytes: &[u8]) -> Result<(), MemError> {
        let mut w = self.0.borrow_mut();
        let Some((from, parts)) = w.carry.as_ref() else {
            return Err(MemError::Card("a landing with nothing read back"));
        };
        if from.backing != phys.backing || !from.span.contains(phys.span) {
            return Err(MemError::Card("a landing outside what was read back"));
        }
        let parts = parts.clone();
        put(&mut w.title, phys, &parts);
        Ok(())
    }

    fn carries_bytes(&self) -> bool {
        false
    }
}

impl Contents for VersionTitle {
    fn runs(&self, phys: PhysSpan, out: &mut Runs) {
        runs_of(&self.0.borrow().title, phys, out);
    }
}

impl FakeTitleSide for VersionTitle {
    fn fill(&mut self, phys: PhysSpan, seed: u64) {
        let mut w = self.0.borrow_mut();
        put(&mut w.title, phys, &[(phys.span, Ver(seed))]);
    }
}

impl VersionCard {
    /// Bytes uploaded since the start.
    #[must_use]
    pub fn uploaded(&self) -> u64 {
        self.world.borrow().uploaded
    }
}

impl CardMemory for VersionCard {
    fn upload(&mut self, to: PhysSpan, _bytes: &[u8]) -> Result<(), MemError> {
        let mut w = self.world.borrow_mut();
        let parts = versions(&w.title, to);
        put(&mut w.card, to, &parts);
        w.uploaded += to.span.len();
        Ok(())
    }

    fn execute(&mut self, sub: &CardSubmission) -> Result<(), MemError> {
        let mut w = self.world.borrow_mut();
        if sub.fence <= w.executed {
            return Err(MemError::FenceOrder {
                last: w.executed,
                got: sub.fence,
            });
        }
        let mut runs = Runs::new();
        for &r in &sub.reads {
            runs_of(&w.card, r, &mut runs);
        }
        self.digests.push((sub.fence, runs.digest()));
        for &t in &sub.writes {
            put(&mut w.card, t, &[(t.span, Ver(CARD | sub.fence.0))]);
        }
        for &(t, value) in &sub.labels {
            put(&mut w.card, t, &[(t.span, Ver(LABEL | value))]);
        }
        let snap = sub
            .writes
            .iter()
            .copied()
            .chain(sub.labels.iter().map(|l| l.0))
            .map(|t| (t, versions(&w.card, t)))
            .collect();
        w.snapshots.insert(sub.fence, snap);
        w.executed = sub.fence;
        Ok(())
    }

    fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
        let mut w = self.world.borrow_mut();
        if fence > w.executed {
            return Err(MemError::FenceNotSubmitted(fence));
        }
        w.passed = w.passed.max(fence);
        Ok(())
    }

    fn read_back(&mut self, fence: Fence, from: PhysSpan, _out: &mut [u8]) -> Result<(), MemError> {
        let mut w = self.world.borrow_mut();
        if fence > w.passed {
            return Err(MemError::Card("read back before its fence passed"));
        }
        let snap = w
            .snapshots
            .get(&fence)
            .ok_or(MemError::Card("no readback for this fence"))?;
        // The last entry holding `from` is the one written last (labels after writes).
        let (_, parts) = snap
            .iter()
            .rev()
            .find(|(t, _)| t.backing == from.backing && t.span.contains(from.span))
            .ok_or(MemError::Card("not written by this submission"))?;
        let parts: Vec<(Span, Ver)> = parts
            .iter()
            .filter_map(|&(s, v)| s.intersect(from.span).map(|s| (s, v)))
            .collect();
        w.carry = Some((from, parts));
        Ok(())
    }

    fn changed(&mut self, fence: Fence, from: PhysSpan) -> Result<Vec<Span>, MemError> {
        let w = self.world.borrow();
        if fence > w.passed {
            return Err(MemError::Card("read back before its fence passed"));
        }
        // Every card write puts a version no earlier write put (its fence), over all it
        // declares: all of `from` changed.
        if !w.snapshots.contains_key(&fence) {
            return Err(MemError::Card("no readback for this fence"));
        }
        Ok(vec![from.span])
    }

    fn release(&mut self, fence: Fence) {
        self.world.borrow_mut().snapshots.remove(&fence);
    }

    fn read_now(&mut self, from: PhysSpan, _out: &mut [u8]) -> Result<(), MemError> {
        let mut w = self.world.borrow_mut();
        let parts = versions(&w.card, from);
        w.carry = Some((from, parts));
        Ok(())
    }
}

impl Contents for VersionCard {
    fn runs(&self, phys: PhysSpan, out: &mut Runs) {
        runs_of(&self.world.borrow().card, phys, out);
    }
}

impl FakeCardSide for VersionCard {
    fn digests(&self) -> &[(Fence, u64)] {
        &self.digests
    }
}

/// "Always copy" on version sides.
pub type VersionAlwaysCopy = AlwaysCopy<VersionTitle, VersionCard>;

/// `ClassMem` on version sides and the fake OS.
pub type VersionClassMem = ClassMem<VersionTitle, VersionCard, FakeOs>;

impl VersionAlwaysCopy {
    /// "Always copy" on fresh version sides.
    #[must_use]
    pub fn versions() -> Self {
        let (t, c) = version_sides();
        Self::new(t, c)
    }
}

impl VersionClassMem {
    /// `ClassMem` on fresh version sides, with `cfg`.
    #[must_use]
    pub fn versions(cfg: Config) -> Self {
        let (t, c) = version_sides();
        Self::new(t, c, FakeOs::default(), cfg)
    }
}
