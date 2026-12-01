//! Range classes over time: what moves a physical range from one class to another.
//!
//! [`ClassBook`] keeps the classes as data; this module is the policy that changes them,
//! one explicit transition per thing seen, stamped with the epoch (part 1, item 1:
//! "mapping, creating a resource, a protection the title asks for, or an observed access
//! can each change the class, explicitly").
//!
//! The census is why it is a policy over time and not a class fixed at allocation: 7,273
//! blocks changed class 42,892 times in 10 minutes (about 71 a second, up to 4,943 a
//! second while loading), mostly G ↔ S and G ↔ C→G cold, as the title reuses transient
//! memory for render targets, then textures, then CPU data. So a transition must be cheap
//! (one record, merged back with its neighbours when they agree), and every one says why.
//!
//! What each class costs is the mechanisms' business ([`crate::classed`]); this module
//! only decides the class.

use crate::class::{Cause, Class, ClassBook, Epoch, Transition};
use crate::iface::Attrs;
use crate::span::PhysSpan;

/// How many writes in a row (at touches by the card one after the other) make a range
/// C→G hot: written at every use, it is cheaper to copy than to watch.
pub const HOT_STREAK: u32 = 3;

/// Something seen happening to a range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Seen {
    /// The title committed it with these attributes.
    Allocated(Attrs),
    /// A view of it was mapped. A range seen for the first time starts in S; memory
    /// already classed keeps its class whatever view shows it.
    Mapped,
    /// A resource was placed on it, or its attributes changed.
    Described(Attrs),
    /// The title changed a view's protection; `cpu_writable` says whether some view of
    /// the range still lets the CPU write it.
    Protected {
        /// Some view is writable.
        cpu_writable: bool,
    },
    /// The CPU wrote it (a fault, write-watch, a kernel write). `streak`: how many uses
    /// by the card in a row found it written, this one included.
    CpuWrote {
        /// Writes in a row.
        streak: u32,
    },
    /// The CPU read bytes the card had written and `mem` had left on the card.
    CpuRead,
    /// The card wrote it.
    GpuWrote {
        /// The graph named the bytes (an explicit target). An unnamed write only leads to
        /// S (part 1, safety rule).
        named: bool,
        /// No CPU write was seen on it for the policy's quiet time.
        cpu_quiet: bool,
    },
    /// No write was seen for the policy's quiet time.
    Quiet,
}

/// The class a range in `from` (`None`: no record) goes to when `seen` happens, and why;
/// `None` when it keeps its class.
///
/// - What the title says (allocation, a resource placed) sets the class from the hint.
/// - A view whose protection lets no view write the bytes any more makes S or C→G hot
///   cold at once: the CPU cannot write them without another protection call.
/// - A CPU write takes G, C→G cold and S to S, or to C→G hot once written
///   [`HOT_STREAK`] times in a row. G→C (fences the CPU resets), interpreted (descriptors)
///   and hot keep their class: the CPU writing them is what they are for.
/// - A CPU read of bytes left on the card makes G into G→C: the next card writes there
///   land after their fence instead of waiting for a fault.
/// - A named card write makes S, C→G hot and cold card-only (G) when the CPU has been
///   quiet, else S (both write). An unnamed one makes S.
/// - Quiet S and hot ranges become C→G cold.
#[must_use]
pub const fn next(from: Option<Class>, seen: Seen) -> Option<(Class, Cause)> {
    use Class::{ColdCtoG, G, GtoC, HotCtoG, Interpreted, S};
    let to = match seen {
        Seen::Allocated(a) => (Class::initial(a), Cause::Allocated),
        Seen::Described(a) => (Class::initial(a), Cause::Attributes),
        Seen::Mapped => match from {
            None => (S, Cause::Mapped),
            Some(_) => return None,
        },
        Seen::Protected { cpu_writable } => match from {
            Some(S | HotCtoG) if !cpu_writable => (ColdCtoG, Cause::Protection),
            _ => return None,
        },
        Seen::CpuWrote { streak } => match from {
            Some(GtoC | Interpreted | HotCtoG) => return None,
            _ if streak >= HOT_STREAK => (HotCtoG, Cause::CpuAccess),
            Some(S) => return None,
            None | Some(G | ColdCtoG) => (S, Cause::CpuAccess),
        },
        Seen::CpuRead => match from {
            Some(G) => (GtoC, Cause::CpuAccess),
            _ => return None,
        },
        Seen::GpuWrote { named: false, .. } => (S, Cause::UnnamedGpuWrite),
        Seen::GpuWrote {
            named: true,
            cpu_quiet,
        } => match (from, cpu_quiet) {
            (Some(GtoC | Interpreted | G), _) | (Some(S), false) => return None,
            (None | Some(S | HotCtoG | ColdCtoG), true) => (G, Cause::GpuWrite),
            (None | Some(HotCtoG | ColdCtoG), false) => (S, Cause::GpuWrite),
        },
        Seen::Quiet => match from {
            Some(S | HotCtoG) => (ColdCtoG, Cause::Quiet),
            _ => return None,
        },
    };
    match from {
        Some(c) if c as u8 == to.0 as u8 => None,
        _ => Some(to),
    }
}

/// Classes of every physical range over time: a [`ClassBook`] moved by [`next`].
#[derive(Clone, Debug, Default)]
pub struct Ranges {
    book: ClassBook,
    /// Transitions in the current epoch.
    this_epoch: u64,
    /// The most transitions one epoch saw.
    peak: u64,
    /// A named card write keeps C→G hot ranges the CPU is still writing hot.
    keep_hot: bool,
    /// Transitions [`keep_hot`](Self::set_keep_hot) held back.
    kept_hot: u64,
}

impl Ranges {
    /// No range, epoch 0.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Damps the S ↔ C→G hot flip: a named card write into a hot range while the CPU
    /// is not quiet keeps it hot instead of making it S, which its next writes made hot
    /// again ([`next`] is unchanged; this is a policy over it). Both classes copy what
    /// was written and land what the card wrote; hot is never guarded nor left on the
    /// card, which is what a range both sides write at every use wants.
    pub const fn set_keep_hot(&mut self, on: bool) {
        self.keep_hot = on;
    }

    /// How many transitions the damping held back.
    #[must_use]
    pub const fn kept_hot(&self) -> u64 {
        self.kept_hot
    }

    /// The classes, as data.
    #[must_use]
    pub const fn book(&self) -> &ClassBook {
        &self.book
    }

    /// The classes, to count copies and faults in.
    pub const fn book_mut(&mut self) -> &mut ClassBook {
        &mut self.book
    }

    /// The current epoch.
    #[must_use]
    pub const fn epoch(&self) -> Epoch {
        self.book.epoch()
    }

    /// Ends the epoch (one per submission).
    pub fn advance(&mut self) -> Epoch {
        self.peak = self.peak.max(self.this_epoch);
        self.this_epoch = 0;
        self.book.advance()
    }

    /// The most transitions seen in one epoch, the current one included.
    #[must_use]
    pub const fn peak_per_epoch(&self) -> u64 {
        if self.this_epoch > self.peak {
            self.this_epoch
        } else {
            self.peak
        }
    }

    /// Every transition since the start.
    #[must_use]
    pub fn transitions(&self) -> &[Transition] {
        self.book.transitions()
    }

    /// The class of one byte.
    #[must_use]
    pub fn class_at(&self, phys: PhysSpan) -> Option<Class> {
        self.book.class_at(phys.backing, phys.span.start)
    }

    /// Applies `seen` to every part of `phys`; returns how many transitions it made.
    ///
    /// Each part moves on its own, from its own class: a 64 KiB block holding a texture
    /// and a render target (the census found 920 such blocks) does not move as one.
    pub fn observe(&mut self, phys: PhysSpan, seen: Seen) -> usize {
        if phys.span.is_empty() {
            return 0;
        }
        let before = self.book.transitions().len();
        let mut parts: Vec<(PhysSpan, Option<Class>)> = Vec::new();
        let mut at = phys.span.start;
        for (p, r) in self.book.records(phys) {
            if p.span.start > at {
                parts.push((
                    PhysSpan::new(phys.backing, crate::span::Span::new(at, p.span.start)),
                    None,
                ));
            }
            at = p.span.end;
            parts.push((p, Some(r.class)));
        }
        if at < phys.span.end {
            parts.push((
                PhysSpan::new(phys.backing, crate::span::Span::new(at, phys.span.end)),
                None,
            ));
        }
        let damp = self.keep_hot
            && matches!(
                seen,
                Seen::GpuWrote {
                    named: true,
                    cpu_quiet: false
                }
            );
        for (part, from) in parts {
            if damp && from == Some(Class::HotCtoG) {
                self.kept_hot += 1;
                continue;
            }
            if let Some((to, cause)) = next(from, seen) {
                // `next` only proposes what `class::allowed` accepts; a refusal is counted
                // by the book and changes nothing.
                let _ = self.book.set(part, to, cause);
            }
        }
        let made = self.book.transitions().len() - before;
        self.this_epoch += made as u64;
        made
    }

    /// Drops the classes of memory that is gone.
    pub fn forget(&mut self, phys: PhysSpan) {
        self.book.forget(phys);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::class::allowed;
    use crate::iface::{CpuCaching, GpuAccess, Protection, UseHint};
    use crate::space::AddressSpace;
    use crate::span::{Backing, PAGE_64K, Span};

    const P: u64 = PAGE_64K;

    fn page(n: u64) -> PhysSpan {
        PhysSpan::new(Backing::Pages, Span::new(n * P, (n + 1) * P))
    }

    #[test]
    fn every_proposed_transition_is_allowed() {
        let seen = [
            Seen::Allocated(Attrs::default()),
            Seen::Mapped,
            Seen::Described(Attrs {
                hint: UseHint::RenderTarget,
                ..Attrs::default()
            }),
            Seen::Protected {
                cpu_writable: false,
            },
            Seen::Protected { cpu_writable: true },
            Seen::CpuWrote { streak: 1 },
            Seen::CpuWrote { streak: HOT_STREAK },
            Seen::CpuRead,
            Seen::GpuWrote {
                named: true,
                cpu_quiet: true,
            },
            Seen::GpuWrote {
                named: true,
                cpu_quiet: false,
            },
            Seen::GpuWrote {
                named: false,
                cpu_quiet: true,
            },
            Seen::Quiet,
        ];
        for s in seen {
            for from in Class::ALL {
                if let Some((to, cause)) = next(Some(from), s) {
                    assert_ne!(to, from, "{s:?} from {from:?} proposes no change");
                    assert!(allowed(from, to, cause), "{s:?}: {from:?} → {to:?}");
                }
            }
        }
        assert_eq!(
            next(
                Some(Class::G),
                Seen::GpuWrote {
                    named: false,
                    cpu_quiet: true
                }
            ),
            Some((Class::S, Cause::UnnamedGpuWrite)),
            "an unnamed card write makes even card-only memory S"
        );
    }

    /// The census's main flips: a block used as a render target (G), then rewritten by
    /// the CPU (S), then left alone (C→G cold), then a render target again, and so on,
    /// thousands of times. Each flip is one transition with its epoch and cause, and the
    /// records merge back so the book does not grow with the flips.
    #[test]
    fn transient_memory_flips_g_s_cold_and_back() {
        let mut r = Ranges::new();
        let b = page(7);
        r.observe(b, Seen::Mapped);
        r.advance();
        for round in 0..1000u64 {
            assert_eq!(
                r.observe(
                    b,
                    Seen::GpuWrote {
                        named: true,
                        cpu_quiet: true
                    }
                ),
                1
            );
            assert_eq!(r.class_at(b), Some(Class::G));
            r.advance();
            r.observe(b, Seen::CpuWrote { streak: 1 });
            assert_eq!(r.class_at(b), Some(Class::S));
            r.advance();
            if round % 2 == 0 {
                r.observe(b, Seen::Quiet);
                assert_eq!(r.class_at(b), Some(Class::ColdCtoG));
            }
            r.advance();
        }
        // 1 (mapped) + 1000 × (G, S) + 500 × cold.
        assert_eq!(r.transitions().len(), 1 + 2000 + 500);
        let last = r.transitions().last().unwrap();
        assert_eq!((last.from, last.to), (Some(Class::G), Class::S));
        assert_eq!(r.peak_per_epoch(), 1);
        assert_eq!(r.book().records(b).len(), 1, "one record for the block");
        assert_eq!(r.book().counters().get(Class::S).bytes, P);
    }

    #[test]
    fn streaks_make_hot_and_quiet_makes_cold() {
        let mut r = Ranges::new();
        let b = page(1);
        r.observe(b, Seen::Mapped);
        r.observe(b, Seen::CpuWrote { streak: 1 });
        r.observe(b, Seen::CpuWrote { streak: 2 });
        assert_eq!(r.class_at(b), Some(Class::S));
        r.observe(b, Seen::CpuWrote { streak: HOT_STREAK });
        assert_eq!(r.class_at(b), Some(Class::HotCtoG));
        // Hot stays hot while written, and goes cold when quiet.
        assert_eq!(r.observe(b, Seen::CpuWrote { streak: 9 }), 0);
        r.observe(b, Seen::Quiet);
        assert_eq!(r.class_at(b), Some(Class::ColdCtoG));
        // Fences: the CPU resetting them keeps them G→C.
        let f = page(2);
        let fences = Attrs {
            gpu: GpuAccess::ReadWrite,
            coherent: true,
            gpu_uncached: true,
            ..Attrs::default()
        };
        r.observe(f, Seen::Allocated(fences));
        assert_eq!(r.observe(f, Seen::CpuWrote { streak: 50 }), 0);
        assert_eq!(r.class_at(f), Some(Class::GtoC));
    }

    #[test]
    fn keeping_hot_damps_the_s_hot_flip() {
        let busy = Seen::GpuWrote {
            named: true,
            cpu_quiet: false,
        };
        for keep in [false, true] {
            let mut r = Ranges::new();
            r.set_keep_hot(keep);
            let b = page(9);
            r.observe(b, Seen::Mapped);
            for _ in 0..10 {
                r.observe(b, Seen::CpuWrote { streak: HOT_STREAK });
                r.observe(b, busy);
                r.advance();
            }
            // Undamped: S → hot → S ten times. Damped: hot once, and it stays.
            let changes = r.transitions().iter().filter(|t| t.from.is_some()).count();
            if keep {
                assert_eq!((changes, r.kept_hot()), (1, 10));
                assert_eq!(r.class_at(b), Some(Class::HotCtoG));
            } else {
                assert_eq!((changes, r.kept_hot()), (20, 0));
                assert_eq!(r.class_at(b), Some(Class::S));
            }
            // A card write while the CPU is quiet still makes it card-only, and an
            // unnamed one still makes it S.
            r.observe(
                b,
                Seen::GpuWrote {
                    named: false,
                    cpu_quiet: false,
                },
            );
            assert_eq!(r.class_at(b), Some(Class::S));
        }
    }

    #[test]
    fn a_rare_reader_turns_card_only_into_landed() {
        let mut r = Ranges::new();
        let b = page(3);
        r.observe(
            b,
            Seen::Described(Attrs {
                hint: UseHint::RenderTarget,
                gpu: GpuAccess::ReadWrite,
                ..Attrs::default()
            }),
        );
        assert_eq!(r.class_at(b), Some(Class::G));
        r.observe(b, Seen::CpuRead);
        assert_eq!(r.class_at(b), Some(Class::GtoC));
        // Card writes keep it G→C, so they land after their fence from now on.
        assert_eq!(
            r.observe(
                b,
                Seen::GpuWrote {
                    named: true,
                    cpu_quiet: true
                }
            ),
            0
        );
    }

    #[test]
    fn protection_that_stops_every_writer_makes_cold_at_once() {
        // One page at two views; the title makes one read-only: the other still writes.
        let mut space = AddressSpace::new();
        space.reserve(Span::new(0x100 * P, 0x101 * P)).unwrap();
        space.reserve(Span::new(0x200 * P, 0x201 * P)).unwrap();
        space
            .map_pages(0x100 * P, &[5], Protection::READ_WRITE)
            .unwrap();
        space
            .map_pages(0x200 * P, &[5], Protection::READ_WRITE)
            .unwrap();
        let mut r = Ranges::new();
        let b = page(5);
        r.observe(b, Seen::Mapped);
        let writable = |space: &AddressSpace| {
            space
                .views_of(b)
                .iter()
                .any(|(va, _)| space.mapping_at(va.start).unwrap().1.prot.can_write())
        };
        space
            .protect(Span::new(0x100 * P, 0x101 * P), Protection::READ)
            .unwrap();
        r.observe(
            b,
            Seen::Protected {
                cpu_writable: writable(&space),
            },
        );
        assert_eq!(r.class_at(b), Some(Class::S), "the alias still writes");
        space
            .protect(Span::new(0x200 * P, 0x201 * P), Protection::READ)
            .unwrap();
        r.observe(
            b,
            Seen::Protected {
                cpu_writable: writable(&space),
            },
        );
        assert_eq!(r.class_at(b), Some(Class::ColdCtoG));
        let t = r.transitions().last().unwrap();
        assert_eq!(t.cause, Cause::Protection);
    }

    #[test]
    fn parts_of_a_block_move_on_their_own() {
        let mut r = Ranges::new();
        let b = page(4);
        let tex = Attrs {
            hint: UseHint::Texture,
            gpu: GpuAccess::Read,
            cpu: CpuCaching::Cached,
            ..Attrs::default()
        };
        r.observe(b, Seen::Described(tex));
        let rt = PhysSpan::new(Backing::Pages, Span::new(4 * P + 0x8000, 5 * P));
        r.observe(
            rt,
            Seen::GpuWrote {
                named: true,
                cpu_quiet: true,
            },
        );
        assert_eq!(r.class_at(b), Some(Class::ColdCtoG));
        assert_eq!(r.class_at(rt), Some(Class::G));
        r.advance();
        // A CPU write over the whole block: the texture half and the target half each
        // move from their own class (both to S here), in one epoch.
        assert_eq!(r.observe(b, Seen::CpuWrote { streak: 1 }), 2);
        assert_eq!(r.peak_per_epoch(), 2);
        assert_eq!(
            r.book().records(b).len(),
            1,
            "same class, epoch and cause: merged back into one record"
        );
    }
}
