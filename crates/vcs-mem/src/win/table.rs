//! The guard of each 4 KiB page, readable by the fault handler with no lock.
//!
//! A two-level table of atomics: the top level is indexed by the address's bits 32 to 46
//! (the user address space of a 64-bit process), the second by its 4 KiB page within those
//! 4 GiB. A second level is made by [`set`] (never by the handler), only for the 4 GiB
//! ranges that hold a guard: a title's memory spans a few, at 4 MiB each.
//!
//! An entry is 0 (nothing known of the page), or the page's own protection (the title's:
//! the one to give back when a guard is lifted) with what is over it now: nothing of ours
//! ([`Entry::Open`]: kept so that a guard put back needs no question to the OS), a guard,
//! or a fault handler opening the page. A read-only entry also says whether its page is
//! the first of the guard it belongs to (one call to `set_guard` guards one block's part
//! of one view), so the fault handler can open the rest of that guard and nothing else.

use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

/// Bits of an entry that keep the page's own protection.
pub const PROTECT_MASK: u32 = 0x1fff_ffff;
/// The bit of a read-only entry that marks the first page of its guard.
const HEAD: u32 = 1 << 29;

/// What an entry says of its page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Entry {
    /// Nothing known: no guard of ours, and the page's own protection is not kept.
    Free,
    /// No guard of ours; the page has its own protection, kept here.
    Open(u32),
    /// Writes fault; the page's own protection is kept. `head`: the first page of the
    /// guard (of the span one `set_guard` call guarded).
    ReadOnly { own: u32, head: bool },
    /// Every access faults.
    NoAccess(u32),
    /// A fault handler is giving the page its own protection back now.
    Opening(u32),
}

impl Entry {
    const fn encode(self) -> u32 {
        match self {
            Self::Free => 0,
            Self::Open(p) => p & PROTECT_MASK,
            Self::ReadOnly { own, head } => (1 << 30) | if head { HEAD } else { 0 } | (own & PROTECT_MASK),
            Self::NoAccess(p) => (2 << 30) | (p & PROTECT_MASK),
            Self::Opening(p) => (3 << 30) | (p & PROTECT_MASK),
        }
    }

    const fn decode(v: u32) -> Self {
        let p = v & PROTECT_MASK;
        match v >> 30 {
            0 if p == 0 => Self::Free,
            0 => Self::Open(p),
            1 => Self::ReadOnly {
                own: p,
                head: v & HEAD != 0,
            },
            2 => Self::NoAccess(p),
            _ => Self::Opening(p),
        }
    }

    /// The page's own protection, if kept.
    #[must_use]
    pub const fn own(self) -> Option<u32> {
        match self {
            Self::Free => None,
            Self::Open(p) | Self::ReadOnly { own: p, .. } | Self::NoAccess(p) | Self::Opening(p) => Some(p),
        }
    }

    /// Whether a guard of ours is over the page (or being lifted by a fault handler).
    #[must_use]
    pub const fn guarded(self) -> bool {
        matches!(self, Self::ReadOnly { .. } | Self::NoAccess(_) | Self::Opening(_))
    }
}

const PAGE_SHIFT: u32 = 12;
const LEAF_BITS: u32 = 20;
const TOP: usize = 1 << 15;
const LEAF: usize = 1 << LEAF_BITS;

type Leaf = [AtomicU32; LEAF];

static TABLE: [AtomicPtr<Leaf>; TOP] = [const { AtomicPtr::new(std::ptr::null_mut()) }; TOP];

fn index(at: u64) -> Option<(usize, usize)> {
    let top = (at >> (PAGE_SHIFT + LEAF_BITS)) as usize;
    (top < TOP).then_some((top, ((at >> PAGE_SHIFT) as usize) & (LEAF - 1)))
}

fn leaf(top: usize) -> Option<&'static Leaf> {
    let p = TABLE[top].load(Ordering::Acquire);
    // SAFETY: a leaf, once published, is never freed (it lives as long as the process).
    (!p.is_null()).then(|| unsafe { &*p })
}

fn leaf_or_make(top: usize) -> &'static Leaf {
    if let Some(l) = leaf(top) {
        return l;
    }
    let made: Box<Leaf> = (0..LEAF)
        .map(|_| AtomicU32::new(0))
        .collect::<Vec<_>>()
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("LEAF entries were made"));
    let raw = Box::into_raw(made);
    match TABLE[top].compare_exchange(std::ptr::null_mut(), raw, Ordering::AcqRel, Ordering::Acquire) {
        // SAFETY: just published; never freed.
        Ok(_) => unsafe { &*raw },
        Err(theirs) => {
            // SAFETY: ours, never published.
            drop(unsafe { Box::from_raw(raw) });
            // SAFETY: published by another thread; never freed.
            unsafe { &*theirs }
        }
    }
}

/// The entry of the page holding `at`. Lock-free and allocation-free (the fault handler
/// calls it).
#[must_use]
pub fn get(at: u64) -> Entry {
    index(at)
        .and_then(|(t, i)| leaf(t).map(|l| Entry::decode(l[i].load(Ordering::Acquire))))
        .unwrap_or(Entry::Free)
}

/// Sets the entry of the page holding `at`.
#[track_caller]
pub fn set(at: u64, entry: Entry) {
    let Some((t, i)) = index(at) else { return };
    super::ring::record(super::ring::Kind::Table, at, 1, entry.encode(), std::panic::Location::caller());
    if entry == Entry::Free {
        if let Some(l) = leaf(t) {
            l[i].store(0, Ordering::Release);
        }
        return;
    }
    leaf_or_make(t)[i].store(entry.encode(), Ordering::Release);
}

/// Replaces the entry of the page holding `at` if it is still `from`: whether it was.
#[must_use]
#[track_caller]
pub fn replace(at: u64, from: Entry, to: Entry) -> bool {
    let Some((t, i)) = index(at) else { return false };
    let Some(l) = leaf(t) else {
        return from == Entry::Free && to == Entry::Free;
    };
    let done = l[i].compare_exchange(from.encode(), to.encode(), Ordering::AcqRel, Ordering::Acquire).is_ok();
    if done {
        super::ring::record(super::ring::Kind::Replaced, at, 1, to.encode(), std::panic::Location::caller());
    }
    done
}

/// Notes `entry` for the page holding `at` if nothing is noted there (compare and swap
/// from [`Entry::Free`]): whether it was. An entry of ours, or a fault handler's claim,
/// stays.
#[must_use]
#[track_caller]
pub fn note_if_free(at: u64, entry: Entry) -> bool {
    let Some((t, i)) = index(at) else { return false };
    let done = leaf_or_make(t)[i]
        .compare_exchange(0, entry.encode(), Ordering::AcqRel, Ordering::Acquire)
        .is_ok();
    if done {
        super::ring::record(super::ring::Kind::Replaced, at, 1, entry.encode(), std::panic::Location::caller());
    }
    done
}

/// Forgets the page holding `at` if no guard of ours is over it (its own protection may
/// not be its own any more: the page shows other memory, or none).
#[track_caller]
pub fn forget_open(at: u64) {
    let Some((t, i)) = index(at) else { return };
    let Some(l) = leaf(t) else { return };
    let v = l[i].load(Ordering::Acquire);
    if matches!(Entry::decode(v), Entry::Open(_)) {
        // Lost only to a guard put on meanwhile, which then keeps its entry.
        if l[i].compare_exchange(v, 0, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            super::ring::record(super::ring::Kind::Forgot, at, 1, v, std::panic::Location::caller());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_round_trip_and_replace_only_what_is_there() {
        // An address no other test uses (tests share the process-wide table).
        let at = 0x7ab_cdef_1000;
        let ro = |own, head| Entry::ReadOnly { own, head };
        assert_eq!(get(at), Entry::Free);
        set(at, ro(0x04, false));
        assert_eq!(get(at + 0xfff), ro(0x04, false), "the whole page");
        assert_eq!(get(at + 0x1000), Entry::Free, "not the next one");
        assert!(!replace(at, Entry::NoAccess(0x04), Entry::Free));
        assert!(!replace(at, ro(0x04, true), Entry::Free), "the head bit is part of the entry");
        assert!(replace(at, ro(0x04, false), Entry::Opening(0x04)));
        assert_eq!(get(at).own(), Some(0x04));
        set(at, ro(0x204, true));
        assert_eq!(get(at), ro(0x204, true));
        set(at, Entry::NoAccess(0x240));
        assert_eq!(get(at), Entry::NoAccess(0x240));
        forget_open(at);
        assert_eq!(get(at), Entry::NoAccess(0x240), "a guard is not forgotten");
        set(at, Entry::Open(0x40));
        assert_eq!(get(at), Entry::Open(0x40));
        assert_eq!(get(at).own(), Some(0x40));
        assert!(!get(at).guarded());
        forget_open(at);
        assert_eq!(get(at), Entry::Free);
        set(at, Entry::Open(0x04));
        set(at, Entry::Free);
        assert_eq!(get(at), Entry::Free);
        assert_eq!(get(u64::MAX), Entry::Free, "past the user address space");
    }
}
