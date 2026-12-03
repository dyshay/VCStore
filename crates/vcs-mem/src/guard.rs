//! Guards and write-watch: what `mem` asks of the operating system to learn about CPU
//! writes, behind a trait so the class mechanisms are tested without the OS.
//!
//! Two tools, as part 1 names them:
//! - **Write-watch**: the OS notes which pages were written since we last asked. Windows
//!   gives it only for memory allocated with it, and only through the address it was
//!   allocated at, so `mem` uses it for the title's private commits (one view each) and
//!   never for pages or sections, which the census found mapped at 2 to 12 addresses.
//! - **Guards**: our protection over a view, on top of the title's own. A write (or any
//!   access, for [`Guard::NoAccess`]) through a guarded view faults, and the fault handler
//!   calls [`ClassMem::fault`](crate::classed::ClassMem::fault). A guard is set on
//!   **every** view of the bytes it guards, so a write through any alias faults.
//!
//! The Windows implementation (`VirtualProtect` with a vectored handler, `GetWriteWatch`
//! with reset) comes later; [`FakeOs`] keeps the same rules in RAM.

use crate::range_map::{Piece, RangeMap};
use crate::span::{Addr, Span};

/// The size of a page as the OS protects and watches it.
pub const OS_PAGE: u64 = 0x1000;

/// Our protection over a view.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Guard {
    /// No guard: the title's own protection applies.
    #[default]
    Open,
    /// Writes fault; reads do not.
    ReadOnly,
    /// Every access faults.
    NoAccess,
}

impl Piece for Guard {}

impl Guard {
    /// Whether an access of this kind faults under the guard.
    #[must_use]
    pub const fn blocks(self, write: bool) -> bool {
        match self {
            Self::Open => false,
            Self::ReadOnly => write,
            Self::NoAccess => true,
        }
    }
}

/// What `mem` asks of the OS.
pub trait Guards {
    /// Puts `guard` over the addresses `va` (one view; `mem` calls it for each).
    fn set_guard(&mut self, va: Span, guard: Guard);
    /// `va` is about to show other memory, or none (unmapped, released, decommitted or
    /// mapped over), and its guards are lifted: what the OS side keeps of its pages (their
    /// own protection) goes.
    fn forget(&mut self, _va: Span) {}
    /// Starts write-watch on `va`; `false` where the OS cannot watch it.
    fn start_watch(&mut self, va: Span) -> bool;
    /// Stops write-watch on `va` (it is unmapped).
    fn stop_watch(&mut self, va: Span);
    /// The pages of `va` written since the last call that covered them, clipped to `va`;
    /// forgets them (the next call only reports newer writes).
    fn take_written(&mut self, va: Span) -> Vec<Span>;
    /// For a diagnostic: what the OS side holds for the page of `at` now (the system's
    /// own protection of it, what this side believes it set), in a few words, logging
    /// what it did to the page lately if it keeps that. Default: nothing known.
    fn explain(&mut self, _at: u64) -> String {
        String::new()
    }
    /// Whether the page of `at` is open although a guard was put on it: a write fault
    /// opened it, and the note of that write may still wait for `mem`. Default: no
    /// (an OS side whose faults reach `mem` at once).
    fn opened_under_guard(&mut self, _at: u64) -> bool {
        false
    }
}

/// The OS in RAM: guards and write-watch kept per address range.
#[derive(Clone, Debug)]
pub struct FakeOs {
    guards: RangeMap<Guard>,
    watched: RangeMap<()>,
    written: RangeMap<()>,
    /// Whether [`start_watch`](Guards::start_watch) succeeds (off: every range falls back
    /// to guards).
    pub can_watch: bool,
    /// Guard calls made.
    pub guard_calls: u64,
}

impl Default for FakeOs {
    fn default() -> Self {
        Self {
            guards: RangeMap::new(),
            watched: RangeMap::new(),
            written: RangeMap::new(),
            can_watch: true,
            guard_calls: 0,
        }
    }
}

impl FakeOs {
    /// The first address of `va` where an access of this kind would fault.
    #[must_use]
    pub fn blocked(&self, va: Span, write: bool) -> Option<Addr> {
        self.guards
            .overlapping(va)
            .into_iter()
            .find(|(_, g)| g.blocks(write))
            .map(|(s, _)| s.start)
    }

    /// The guard at `at`.
    #[must_use]
    pub fn guard_at(&self, at: Addr) -> Guard {
        self.guards.get(at).map_or(Guard::Open, |(_, g)| *g)
    }

    /// Notes a write through `va`, as the OS's write-watch would (whole pages, watched
    /// parts only).
    pub fn wrote(&mut self, va: Span) {
        if va.is_empty() {
            return;
        }
        let pages = Span::new(
            va.start & !(OS_PAGE - 1),
            va.end.div_ceil(OS_PAGE) * OS_PAGE,
        );
        for (part, ()) in self.watched.overlapping(pages) {
            self.written.insert(part, ());
        }
    }
}

impl Guards for FakeOs {
    fn set_guard(&mut self, va: Span, guard: Guard) {
        self.guard_calls += 1;
        if guard == Guard::Open {
            self.guards.remove(va);
        } else {
            self.guards.insert(va, guard);
        }
    }

    fn start_watch(&mut self, va: Span) -> bool {
        if self.can_watch {
            self.watched.insert(va, ());
        }
        self.can_watch
    }

    fn stop_watch(&mut self, va: Span) {
        self.watched.remove(va);
        self.written.remove(va);
    }

    fn take_written(&mut self, va: Span) -> Vec<Span> {
        self.written
            .remove(va)
            .into_iter()
            .map(|(s, ())| s)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_block_by_kind_and_watch_rounds_to_pages() {
        let mut os = FakeOs::default();
        os.set_guard(Span::new(0x1_0000, 0x2_0000), Guard::ReadOnly);
        assert_eq!(os.blocked(Span::new(0x1_8000, 0x1_8001), false), None);
        assert_eq!(
            os.blocked(Span::new(0xf000, 0x1_8001), true),
            Some(0x1_0000)
        );
        os.set_guard(Span::new(0x1_0000, 0x2_0000), Guard::Open);
        assert_eq!(os.blocked(Span::new(0x1_0000, 0x2_0000), true), None);

        assert!(os.start_watch(Span::new(0x10_0000, 0x10_3000)));
        os.wrote(Span::new(0x10_0ff0, 0x10_1010));
        os.wrote(Span::new(0x20_0000, 0x20_0010)); // not watched
        assert_eq!(
            os.take_written(Span::new(0x10_0000, 0x10_1800)),
            vec![Span::new(0x10_0000, 0x10_1800)]
        );
        assert_eq!(
            os.take_written(Span::new(0x10_0000, 0x10_3000)),
            vec![Span::new(0x10_1800, 0x10_2000)],
            "what was taken is forgotten; the rest is kept"
        );
        os.can_watch = false;
        assert!(!os.start_watch(Span::new(0, 0x1000)));
    }
}
