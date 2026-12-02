//! The last changes of page protection and of the guard table, kept in a ring with no
//! lock, for the fault handler to say what happened to a page before a fault it passes on.
//!
//! A fault passed on where the table says a page is open but the OS has it read-only
//! means our two views of the page went out of step; which writes made them so is not in
//! the log. Each `VirtualProtect` of ours ([`super::guards::protect`]), each table change
//! ([`super::table`]), each change of mapping under way ([`super::gap`]) and each mapping
//! change the HLE tells `mem` of ([`note`]) leaves a record here: its order, kind, pages,
//! value, thread and the place in our code that made it. When the handler passes a fault
//! on, it logs the records that touch the faulting page, oldest first ([`dump`]).
//!
//! Always on: a record is an atomic add and five relaxed stores (a few ns); the ring holds
//! the last [`SLOTS`] records, about 2.5 MiB. A record being written while it is dumped
//! is left out (its order number is written last and checked again after the read).

use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::guard::OS_PAGE;

/// Records the ring holds (a power of two).
pub const SLOTS: usize = 1 << 16;

/// What a record says was done.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Kind {
    /// `VirtualProtect` of ours to the value; `Refused`: the OS refused it.
    Protect = 1,
    Refused = 2,
    /// The table's entry set to the value (its encoding).
    Table = 3,
    /// The table's entry replaced, from the record before's value to this one, if it held.
    Replaced = 4,
    /// The table's entry forgotten (it said open).
    Forgot = 5,
    /// A change of mapping began or ended over the pages.
    GapBegin = 6,
    GapEnd = 7,
    /// The HLE told `mem` the pages show a view now, show nothing, or were protected by
    /// the title to the value.
    Mapped = 8,
    Unmapped = 9,
    TitleProtect = 10,
}

impl Kind {
    const fn of(v: u8) -> Option<Self> {
        Some(match v {
            1 => Self::Protect,
            2 => Self::Refused,
            3 => Self::Table,
            4 => Self::Replaced,
            5 => Self::Forgot,
            6 => Self::GapBegin,
            7 => Self::GapEnd,
            8 => Self::Mapped,
            9 => Self::Unmapped,
            10 => Self::TitleProtect,
            _ => return None,
        })
    }
}

/// One record: its order number plus one (0: never written), the first page and the
/// kind, the pages and the value, the thread, and where in our code.
struct Slot {
    seq: AtomicU64,
    at_kind: AtomicU64,
    pages_value: AtomicU64,
    thread: AtomicU64,
    place: AtomicU64,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Slot = Slot {
    seq: AtomicU64::new(0),
    at_kind: AtomicU64::new(0),
    pages_value: AtomicU64::new(0),
    thread: AtomicU64::new(0),
    place: AtomicU64::new(0),
};

static RING: [Slot; SLOTS] = [EMPTY; SLOTS];
static NEXT: AtomicU64 = AtomicU64::new(0);

fn thread_id() -> u32 {
    #[cfg(windows)]
    {
        // SAFETY: no arguments; reads the calling thread's id.
        unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Records `kind` over `[at, at + len)` with `value`, made at `place`.
pub fn record(kind: Kind, at: u64, len: u64, value: u32, place: &'static Location<'static>) {
    let first = at & !(OS_PAGE - 1);
    let pages = u32::try_from(at.saturating_add(len.max(1)).div_ceil(OS_PAGE).saturating_sub(first / OS_PAGE)).unwrap_or(u32::MAX);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let slot = &RING[(n as usize) & (SLOTS - 1)];
    // Marked unwritten first, so a dump racing this write leaves it out.
    slot.seq.store(0, Ordering::Release);
    slot.at_kind.store(first | (u64::from(kind as u8) << 56), Ordering::Relaxed);
    slot.pages_value.store(u64::from(pages) << 32 | u64::from(value), Ordering::Relaxed);
    slot.thread.store(u64::from(thread_id()), Ordering::Relaxed);
    slot.place.store(std::ptr::from_ref(place) as u64, Ordering::Relaxed);
    slot.seq.store(n + 1, Ordering::Release);
}

/// What the HLE tells `mem` (`kind` one of [`Kind::Mapped`], [`Kind::Unmapped`],
/// [`Kind::TitleProtect`]), recorded where it is told.
#[track_caller]
pub fn note(kind: Kind, at: u64, len: u64, value: u32) {
    record(kind, at, len, value, Location::caller());
}

/// A record read back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Record {
    /// Its order among all records.
    pub seq: u64,
    pub kind: Kind,
    pub first_page: u64,
    pub pages: u32,
    pub value: u32,
    pub thread: u32,
    pub place: &'static Location<'static>,
}

/// The records the ring still holds that touch the page holding `at`, oldest first.
#[must_use]
pub fn of_page(at: u64) -> Vec<Record> {
    let page = at & !(OS_PAGE - 1);
    let mut out = Vec::new();
    for slot in &RING {
        let seq = slot.seq.load(Ordering::Acquire);
        if seq == 0 {
            continue;
        }
        let at_kind = slot.at_kind.load(Ordering::Relaxed);
        let pages_value = slot.pages_value.load(Ordering::Relaxed);
        let thread = slot.thread.load(Ordering::Relaxed) as u32;
        let place = slot.place.load(Ordering::Relaxed);
        // Rewritten meanwhile: left out.
        if slot.seq.load(Ordering::Acquire) != seq || place == 0 {
            continue;
        }
        let first_page = at_kind & ((1 << 56) - 1);
        let pages = (pages_value >> 32) as u32;
        if page < first_page || page >= first_page + u64::from(pages) * OS_PAGE {
            continue;
        }
        let Some(kind) = Kind::of((at_kind >> 56) as u8) else { continue };
        // SAFETY: `place` was stored from a `&'static Location` by `record`, and the order
        // number read back unchanged says the slot was not rewritten in between.
        let place: &'static Location<'static> = unsafe { &*(place as *const Location<'static>) };
        out.push(Record { seq: seq - 1, kind, first_page, pages, value: pages_value as u32, thread, place });
    }
    out.sort_by_key(|r| r.seq);
    out
}

/// Logs [`of_page`] for the page holding `at`, a line per record, as a warning: what our
/// code did to the page before a fault passed on there.
pub fn dump(at: u64) {
    let records = of_page(at);
    tracing::warn!(
        at = format_args!("{at:#x}"),
        records = records.len(),
        last = NEXT.load(Ordering::Relaxed),
        "what our code did to the page, oldest first (the ring keeps the last {SLOTS} records of all pages)"
    );
    for r in records {
        tracing::warn!(
            seq = r.seq,
            kind = ?r.kind,
            pages = format_args!("{:#x}+{}", r.first_page, r.pages),
            value = format_args!("{:#x}", r.value),
            thread = r.thread,
            place = %r.place,
            "page record"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Records of a page are found by any page they cover, oldest first, with their place;
    /// records of other pages are not.
    #[test]
    fn the_ring_records_and_dumps_the_entries_for_a_page() {
        // Far from any page another test uses.
        let base = 0x7a5b_0000_0000u64;
        note(Kind::Mapped, base, 4 * OS_PAGE, 0x4);
        let place = Location::caller();
        record(Kind::Protect, base + OS_PAGE, OS_PAGE, 0x2, place);
        record(Kind::Table, base + 9 * OS_PAGE, OS_PAGE, 0x4, place);
        record(Kind::Table, base + OS_PAGE + 0x30, 8, 0x4, place);
        let got = of_page(base + OS_PAGE + 0x123);
        let kinds: Vec<(Kind, u32, u32)> = got.iter().map(|r| (r.kind, r.pages, r.value)).collect();
        assert_eq!(kinds, vec![(Kind::Mapped, 4, 0x4), (Kind::Protect, 1, 0x2), (Kind::Table, 1, 0x4)]);
        assert!(got.windows(2).all(|w| w[0].seq < w[1].seq), "oldest first");
        assert!(got[0].place.file().ends_with("ring.rs"), "{}", got[0].place);
        assert_eq!(got[1].thread, thread_id());
        assert!(of_page(base + 5 * OS_PAGE).is_empty(), "another page's records");
        dump(base + OS_PAGE);
    }
}
