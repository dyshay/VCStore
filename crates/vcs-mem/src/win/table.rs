//! The guard of each 4 KiB page, readable by the fault handler with no lock.
//!
//! A two-level table of atomics: the top level is indexed by the address's bits 32 to 46
//! (the user address space of a 64-bit process), the second by its 4 KiB page within those
//! 4 GiB. A second level is made by [`set`] (never by the handler), only for the 4 GiB
//! ranges that hold a guard: a title's memory spans a few, at 4 MiB each.
//!
//! An entry is 0 (no guard of ours) or the guard and the page's own protection before it
//! (the one to give back when the guard is lifted).

use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

/// Bits of an entry that keep the page's own protection.
pub const PROTECT_MASK: u32 = 0x3fff_ffff;

/// What an entry says of its page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Entry {
    /// No guard of ours.
    Free,
    /// Writes fault; the page's own protection is kept.
    ReadOnly(u32),
    /// Every access faults.
    NoAccess(u32),
    /// A fault handler is giving the page its own protection back now.
    Opening(u32),
}

impl Entry {
    const fn encode(self) -> u32 {
        match self {
            Self::Free => 0,
            Self::ReadOnly(p) => (1 << 30) | (p & PROTECT_MASK),
            Self::NoAccess(p) => (2 << 30) | (p & PROTECT_MASK),
            Self::Opening(p) => (3 << 30) | (p & PROTECT_MASK),
        }
    }

    const fn decode(v: u32) -> Self {
        let p = v & PROTECT_MASK;
        match v >> 30 {
            0 => Self::Free,
            1 => Self::ReadOnly(p),
            2 => Self::NoAccess(p),
            _ => Self::Opening(p),
        }
    }

    /// The page's own protection, if guarded.
    #[must_use]
    pub const fn own(self) -> Option<u32> {
        match self {
            Self::Free => None,
            Self::ReadOnly(p) | Self::NoAccess(p) | Self::Opening(p) => Some(p),
        }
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
pub fn set(at: u64, entry: Entry) {
    let Some((t, i)) = index(at) else { return };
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
pub fn replace(at: u64, from: Entry, to: Entry) -> bool {
    let Some((t, i)) = index(at) else { return false };
    let Some(l) = leaf(t) else {
        return from == Entry::Free && to == Entry::Free;
    };
    l[i].compare_exchange(from.encode(), to.encode(), Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_round_trip_and_replace_only_what_is_there() {
        // An address no other test uses (tests share the process-wide table).
        let at = 0x7ab_cdef_1000;
        assert_eq!(get(at), Entry::Free);
        set(at, Entry::ReadOnly(0x04));
        assert_eq!(get(at + 0xfff), Entry::ReadOnly(0x04), "the whole page");
        assert_eq!(get(at + 0x1000), Entry::Free, "not the next one");
        assert!(!replace(at, Entry::NoAccess(0x04), Entry::Free));
        assert!(replace(at, Entry::ReadOnly(0x04), Entry::Opening(0x04)));
        assert_eq!(get(at).own(), Some(0x04));
        set(at, Entry::NoAccess(0x240));
        assert_eq!(get(at), Entry::NoAccess(0x240));
        set(at, Entry::Free);
        assert_eq!(get(at), Entry::Free);
        assert_eq!(get(u64::MAX), Entry::Free, "past the user address space");
    }
}
