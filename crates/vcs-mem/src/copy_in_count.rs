//! What copying title memory to the card costs, and how much of it copies bytes that did
//! not change, counted with no lock for the run's 5-second line. It changes nothing.
//!
//! - **Reads of title memory**, by how they were made and by who made them. Every read of
//!   the title's pages for the card goes through the title's side
//!   (`win::ProcessTitle`'s read): the OS's copy into the process, one system call per
//!   read, and where a page of it is under a no-access guard of ours, that page opened
//!   for its read; with `VCSTORE_COPY_IN_PLAIN`, plain loads that fail instead of
//!   faulting, with no system call, counted apart with the loads that faulted (the OS's
//!   copy then reads that page). Readers: `mem`'s copy-in ([`ClassMem`]'s, on whatever thread runs a
//!   submission), the rest of the submitting thread (`vcstore-frames`: descriptor checks
//!   and the like), the fills' checker (`vcs-fill-check`), the lander
//!   (`vcs-gpu-back-lander`), the CPU waits (`vcstore-waits`), and any other thread. A
//!   thread is told by its name, once.
//! - **Blocks made stale at a use unasked**: 64 KiB blocks copied whole at a use with no
//!   look at what was written, by why ([`Unasked`]), and of those, how many held the same
//!   bytes as at their last such copy (a hash of what was staged from the block, kept per
//!   block). A block whose staged parts were cut differently from one use to the next
//!   (some of it in flight or left on the card) counts as changed: the count of "same"
//!   is a floor.
//!
//! [`ClassMem`]: crate::ClassMem

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Who read title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reader {
    /// `mem`'s copy-in, on any thread.
    CopyIn,
    /// The submitting thread, outside the copy-in.
    Frames,
    /// The fills' checker.
    Fills,
    /// The lander.
    Lander,
    /// The CPU waits.
    Waits,
    /// Any other thread.
    Other,
}

impl Reader {
    pub const COUNT: usize = 6;

    /// The reader a thread of this name is, outside the copy-in.
    #[must_use]
    pub fn by_name(name: Option<&str>) -> Self {
        match name {
            Some("vcstore-frames") => Self::Frames,
            Some("vcs-fill-check") => Self::Fills,
            Some("vcs-gpu-back-lander") => Self::Lander,
            Some("vcstore-waits") => Self::Waits,
            _ => Self::Other,
        }
    }
}

const READER_NAMES: [&str; Reader::COUNT] = ["copy-in", "submitting thread", "fills", "lander", "waits", "other"];

/// Why a block was made stale whole at a use, with no look at what was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unasked {
    /// Copied at every use: no class known for it.
    CopiedNoClass,
    /// Copied at every use: its class says so (the card writes it, or it is interpreted).
    CopiedByClass,
    /// Hot, in private memory allocated with no write-watch.
    HotUnwatchedPrivate,
    /// Hot, in memory shown through views the OS cannot watch (sections, physical pages).
    HotUnwatchedShared,
    /// Cold with no write-watch, open until now: guarded from this use on.
    ColdFirstGuard,
}

impl Unasked {
    pub const COUNT: usize = 5;
}

const UNASKED_NAMES: [&str; Unasked::COUNT] = [
    "copied at every use, no class",
    "copied at every use by class",
    "hot, private with no write-watch",
    "hot, a view the system cannot watch",
    "cold, not guarded yet",
];

/// [`Reader`] × (calls, bytes, ns) of the OS's copy.
static OS_READS: [[AtomicU64; 3]; Reader::COUNT] = [const { [const { AtomicU64::new(0) }; 3] }; Reader::COUNT];
/// [`Reader`] × (calls, bytes, ns) of plain loads (`VCSTORE_COPY_IN_PLAIN`).
static PLAIN_READS: [[AtomicU64; 3]; Reader::COUNT] = [const { [const { AtomicU64::new(0) }; 3] }; Reader::COUNT];
/// Plain reads a fault stopped.
static PLAIN_FAULTED: AtomicU64 = AtomicU64::new(0);
/// Reads the OS's copy refused, and pages of ours opened for a read.
static FAILED: AtomicU64 = AtomicU64::new(0);
static OPENED: AtomicU64 = AtomicU64::new(0);
/// [`Unasked`] × (blocks, blocks compared with their last copy, of those the same).
static UNASKED: [[AtomicU64; 3]; Unasked::COUNT] = [const { [const { AtomicU64::new(0) }; 3] }; Unasked::COUNT];
/// Time spent hashing staged bytes for the comparison.
static HASH_NS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's reader by its name, once known.
    static NAMED: Cell<Option<Reader>> = const { Cell::new(None) };
    /// Inside `mem`'s copy-in.
    static IN_COPY_IN: Cell<bool> = const { Cell::new(false) };
}

fn ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// Who is reading on this thread now.
#[must_use]
pub fn reader() -> Reader {
    if IN_COPY_IN.get() {
        return Reader::CopyIn;
    }
    NAMED.with(|n| {
        n.get().unwrap_or_else(|| {
            let r = Reader::by_name(std::thread::current().name());
            n.set(Some(r));
            r
        })
    })
}

/// While held, this thread's reads are `mem`'s copy-in's.
#[derive(Debug)]
pub struct InCopyIn(bool);

impl InCopyIn {
    #[must_use]
    pub fn enter() -> Self {
        Self(IN_COPY_IN.replace(true))
    }
}

impl Drop for InCopyIn {
    fn drop(&mut self) {
        IN_COPY_IN.set(self.0);
    }
}

/// A read of `bytes` with the OS's copy took `took`; `ok`: all of it was read.
pub fn os_read(bytes: usize, took: Duration, ok: bool) {
    let r = &OS_READS[reader() as usize];
    r[0].fetch_add(1, Ordering::Relaxed);
    r[1].fetch_add(bytes as u64, Ordering::Relaxed);
    r[2].fetch_add(ns(took), Ordering::Relaxed);
    if !ok {
        FAILED.fetch_add(1, Ordering::Relaxed);
    }
}

/// A read of `bytes` with plain loads took `took`; `ok`: no fault stopped it.
pub fn plain_read(bytes: usize, took: Duration, ok: bool) {
    let r = &PLAIN_READS[reader() as usize];
    r[0].fetch_add(1, Ordering::Relaxed);
    r[1].fetch_add(bytes as u64, Ordering::Relaxed);
    r[2].fetch_add(ns(took), Ordering::Relaxed);
    if !ok {
        PLAIN_FAULTED.fetch_add(1, Ordering::Relaxed);
    }
}

/// A page of ours under a no-access guard was opened for a read.
pub fn opened_for_read() {
    OPENED.fetch_add(1, Ordering::Relaxed);
}

/// Blocks made stale unasked, compared and found the same, by [`Unasked`]; and the time
/// the comparison took.
pub fn unasked(by: &[[u64; 3]; Unasked::COUNT], took: Duration) {
    for (row, counts) in UNASKED.iter().zip(by) {
        for (total, &n) in row.iter().zip(counts) {
            if n > 0 {
                total.fetch_add(n, Ordering::Relaxed);
            }
        }
    }
    HASH_NS.fetch_add(ns(took), Ordering::Relaxed);
}

/// A hash of `bytes`, which start at `offset` of their backing: equal bytes at the same
/// place give the same hash. Hashes of a block's parts are summed (the order the parts
/// were staged in does not matter).
#[must_use]
pub fn hash_part(offset: u64, bytes: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let (words, rest) = bytes.as_chunks::<8>();
    let mut h = mix(offset);
    for w in words {
        h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(K).rotate_left(29);
    }
    for &b in rest {
        h = (h ^ u64::from(b)).wrapping_mul(K);
    }
    mix(h ^ bytes.len() as u64)
}

/// splitmix64's finaliser.
const fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The counts since the last [`take`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyInCounts {
    /// By [`Reader`]: calls of the OS's copy, bytes, time.
    pub os_reads: [(u64, u64, Duration); Reader::COUNT],
    /// By [`Reader`]: plain reads, bytes, time; and those a fault stopped.
    pub plain_reads: [(u64, u64, Duration); Reader::COUNT],
    pub plain_faulted: u64,
    pub failed: u64,
    pub opened: u64,
    /// By [`Unasked`]: blocks, compared, the same.
    pub unasked: [[u64; 3]; Unasked::COUNT],
    pub hash: Duration,
}

/// The counts since the last call, reset.
#[must_use]
pub fn take() -> CopyInCounts {
    let n = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    CopyInCounts {
        os_reads: std::array::from_fn(|who| {
            let row = &OS_READS[who];
            (n(&row[0]), n(&row[1]), Duration::from_nanos(n(&row[2])))
        }),
        plain_reads: std::array::from_fn(|who| {
            let row = &PLAIN_READS[who];
            (n(&row[0]), n(&row[1]), Duration::from_nanos(n(&row[2])))
        }),
        plain_faulted: n(&PLAIN_FAULTED),
        failed: n(&FAILED),
        opened: n(&OPENED),
        unasked: std::array::from_fn(|why| std::array::from_fn(|what| n(&UNASKED[why][what]))),
        hash: Duration::from_nanos(n(&HASH_NS)),
    }
}

impl CopyInCounts {
    /// The plain-words line for the run's log.
    #[must_use]
    pub fn line(&self) -> String {
        use std::fmt::Write as _;
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let mib = |b: u64| b >> 20;
        let mut out = String::from("reads of title memory in the last 5 s, the OS's copy by reader:");
        for (i, (name, (calls, bytes, d))) in READER_NAMES.iter().zip(self.os_reads).enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            let _ = write!(out, "{sep}{name} {calls} ({} MiB, {:.0} ms)", mib(bytes), ms(d));
        }
        let _ = write!(out, "; refused {}, pages of ours opened for a read {}", self.failed, self.opened);
        // With `VCSTORE_COPY_IN_PLAIN` only (all zero without).
        if self.plain_reads.iter().any(|r| r.0 > 0) {
            out.push_str("; plain loads by reader:");
            for (i, (name, (calls, bytes, d))) in READER_NAMES.iter().zip(self.plain_reads).enumerate() {
                let sep = if i == 0 { " " } else { ", " };
                let _ = write!(out, "{sep}{name} {calls} ({} MiB, {:.0} ms)", mib(bytes), ms(d));
            }
            let _ = write!(out, "; stopped by a fault {}", self.plain_faulted);
        }
        let blocks: u64 = self.unasked.iter().map(|u| u[0]).sum();
        let same: u64 = self.unasked.iter().map(|u| u[2]).sum();
        let _ = write!(
            out,
            "; 64 KiB blocks made stale at a use unasked {blocks} ({} MiB), the same bytes as their last copy {same} ({} MiB):",
            mib(blocks << 16),
            mib(same << 16)
        );
        for (i, (name, [b, compared, same])) in UNASKED_NAMES.iter().zip(self.unasked).enumerate() {
            let sep = if i == 0 { " " } else { ", " };
            let _ = write!(out, "{sep}{name} {b} (compared {compared}, same {same})");
        }
        let _ = write!(out, "; comparing took {:.0} ms", ms(self.hash));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_each_reader_and_reason_apart() {
        let mut c = CopyInCounts::default();
        c.os_reads[Reader::CopyIn as usize] = (10, 3 << 20, Duration::from_millis(7));
        c.os_reads[Reader::Fills as usize] = (2, 1 << 20, Duration::from_millis(1));
        c.failed = 1;
        c.opened = 4;
        c.unasked[Unasked::HotUnwatchedShared as usize] = [32, 16, 16];
        c.unasked[Unasked::CopiedByClass as usize] = [16, 8, 0];
        c.hash = Duration::from_millis(2);
        assert_eq!(
            c.line(),
            concat!(
                "reads of title memory in the last 5 s, the OS's copy by reader: copy-in 10 (3 MiB, 7 ms), ",
                "submitting thread 0 (0 MiB, 0 ms), fills 2 (1 MiB, 1 ms), lander 0 (0 MiB, 0 ms), ",
                "waits 0 (0 MiB, 0 ms), other 0 (0 MiB, 0 ms); refused 1, pages of ours opened for a read 4; ",
                "64 KiB blocks made stale at a use unasked 48 (3 MiB), the same bytes as their last copy 16 (1 MiB): ",
                "copied at every use, no class 0 (compared 0, same 0), copied at every use by class 16 (compared 8, same 0), ",
                "hot, private with no write-watch 0 (compared 0, same 0), ",
                "hot, a view the system cannot watch 32 (compared 16, same 16), ",
                "cold, not guarded yet 0 (compared 0, same 0); comparing took 2 ms"
            )
        );
        c.plain_reads[Reader::Frames as usize] = (5, 2 << 20, Duration::from_millis(1));
        c.plain_faulted = 3;
        let line = c.line();
        assert!(
            line.contains(concat!(
                "pages of ours opened for a read 4; plain loads by reader: copy-in 0 (0 MiB, 0 ms), ",
                "submitting thread 5 (2 MiB, 1 ms), fills 0 (0 MiB, 0 ms), lander 0 (0 MiB, 0 ms), ",
                "waits 0 (0 MiB, 0 ms), other 0 (0 MiB, 0 ms); stopped by a fault 3; 64 KiB blocks"
            )),
            "{line}"
        );
    }

    #[test]
    fn threads_are_told_by_name_and_the_copy_in_by_its_guard() {
        assert_eq!(Reader::by_name(Some("vcstore-frames")), Reader::Frames);
        assert_eq!(Reader::by_name(Some("vcs-fill-check")), Reader::Fills);
        assert_eq!(Reader::by_name(Some("vcs-gpu-back-lander")), Reader::Lander);
        assert_eq!(Reader::by_name(Some("vcstore-waits")), Reader::Waits);
        assert_eq!(Reader::by_name(None), Reader::Other);
        std::thread::Builder::new()
            .name("vcs-fill-check".into())
            .spawn(|| {
                assert_eq!(reader(), Reader::Fills);
                {
                    let _in = InCopyIn::enter();
                    assert_eq!(reader(), Reader::CopyIn);
                    {
                        let _again = InCopyIn::enter();
                    }
                    assert_eq!(reader(), Reader::CopyIn, "a nested guard gives back what it found");
                }
                assert_eq!(reader(), Reader::Fills);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn a_hash_tells_bytes_and_place_apart() {
        let a: Vec<u8> = (0..100u8).collect();
        let mut b = a.clone();
        assert_eq!(hash_part(0x40, &a), hash_part(0x40, &b));
        assert_ne!(hash_part(0x40, &a), hash_part(0x48, &a), "another place");
        b[97] ^= 1;
        assert_ne!(hash_part(0x40, &a), hash_part(0x40, &b), "a byte of the tail");
        b[97] ^= 1;
        b[3] ^= 0x80;
        assert_ne!(hash_part(0x40, &a), hash_part(0x40, &b), "a byte of a word");
        assert_ne!(hash_part(0, &a[..99]), hash_part(0, &a), "another length");
    }
}
