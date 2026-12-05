//! Host copies of the title's textures the card only reads.
//!
//! The textures the card writes get a host copy when the title creates them
//! ([`crate::resources`]); the others hold what the title loaded into its memory, laid out
//! in the console's tiling. A shader reads a texture through a host texture, so each of
//! them gets one too, made when a view first names it (`desc` asks through
//! [`D3d12Host::read_only_copy`]): creating one for every texture the title places would
//! take card memory for textures no view names.
//!
//! **Filling.** Before a submission goes to its queue ([`crate::Host::before_segment`]),
//! the copies not filled yet are filled on that queue: the texture's bytes are read from
//! title memory, detiled on the PC with the console's layout (`vcs_formats::texture`, the
//! layout the title's own layout library computes, with the XOR modes of the console
//! being emulated) into an upload buffer laid out as the host texture's subresources, and
//! copied in. The upload buffer is kept until the queue passes the copy.
//!
//! **Changes.** A copy is filled again when the title's bytes change. A worker thread
//! (`vcs-fill-check`) reads and hashes the filled textures in turn, a pass at most every
//! [`PASS_EVERY`], off the submitting thread, and hands over those whose bytes differ
//! from the last fill's (with the fill they were compared with). Before each submission,
//! the submitting thread reads each one handed over again and fills it again if its
//! bytes still differ (a fill made since the worker's read makes its result stale, and
//! it is dropped). Copies found changed are then checked by the submitting thread itself
//! at every submission until [`HOT`] checks find them unchanged (a texture the title
//! writes every frame, as a video's). So a texture the title loads or rewrites after its
//! first use is seen within one pass of the worker (a fraction of a second), as it was
//! within a few submissions when the submitting thread hashed [`REFRESH_BYTES`] of them
//! per submission: in both, a change is seen eventually, not before a given submission.
//!
//! **Unwritten copies** (measured: +6 to +12 % frame rate in a heavy scene):
//! before reading the hot copies and those the worker handed over, the submitting thread
//! asks `mem` which of their bytes were written since it last asked ([`WrittenSpans`], its
//! own record, apart from the worker's). A copy whose last read followed such a question,
//! whose bytes then hashed as its last fill, and on none of whose bytes a write was given
//! since (by this answer or an earlier one, kept in a log: copies may share bytes, and a
//! write is given once per address) is not read nor hashed again: it counts as checked
//! unchanged. The card holds what it held; only the read is left out.
//!
//! **Hash** ([`digest`]): eight independent multiply-rotate lanes over 64-byte blocks,
//! folded at the end. Each step is a bijection of its lane for a given word, and the fold
//! is a bijection of each lane for the others, so bytes that differ in a single 8-byte
//! word always give another hash (as the one-lane hash it replaces), and the lanes run in
//! parallel instead of waiting on each other.
//!
//! **Not filled** (counted by reason): formats the host stands in for with another
//! (other bytes per element), depth and stencil, multisampled textures, layouts the
//! detiling does not address, and bytes the title has not mapped.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use vcs_formats::texture::{Dimension, Texture, TextureDesc, layout_swizzle};
use vcs_graph::ResourceId;
use vcs_mem::{Backing, PhysSpan, Span, TitleMemory};
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;

use crate::barrier::{Access, HostBarrier, Layout, Legacy, Sub, Sync};
use crate::host::{Host, HostKind, HostQueueId};
use crate::mem_bridge::lock;
use crate::resources::TitleResourceDesc;
use crate::BarrierModel;

use super::{D3d12Host, buffer};

/// Bytes of filled textures the submitting thread read and hashed per submission, to
/// find changes, before the worker ([`PASS_EVERY`]) took it over.
pub const REFRESH_BYTES: u64 = 64 << 20;
/// The worker starts a pass over the filled textures at most this often.
pub const PASS_EVERY: Duration = Duration::from_millis(200);
/// What `mem` says of title spans (first byte, end): for each, whether it may have been
/// written since the last question (`vcs_mem::Mem::written_for`, the fills' own record:
/// CPU writes seen by guards or write-watch, the kernel's writes such as the reads the HLE
/// performs for the title's storage requests, the card's writes, changes of mapping).
pub type Written = dyn Fn(&[(u64, u64)]) -> Vec<bool> + Send + std::marker::Sync;

/// `VCSTORE_FILL_WRITTEN=1` (off by default; a path being measured): the worker hashes only
/// the copies whose title bytes `mem` says may have been written since it last asked
/// ([`Written`], installed by the program); the others keep their last fill.
#[must_use]
pub fn written_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_FILL_WRITTEN").is_some_and(|v| v == "1"))
}

/// What `mem` says of title spans (first byte, end), for the submitting thread's checks
/// (`vcs_mem::Watcher::Refill`): for each, the parts written since the last question that
/// covered them, or `None` when `mem` cannot say (all of it counts as written).
pub type WrittenSpans = dyn Fn(&[(u64, u64)]) -> Vec<Option<Vec<(u64, u64)>>> + Send + std::marker::Sync;

/// Written spans kept for [`WrittenSpans`]' checks: past this, the oldest go, and copies
/// asked before them are read again.
pub const WRITTEN_LOG: usize = 16_384;

/// `VCSTORE_FILL_HASH_MBPS=<n>` (unset by default; a path being measured): the worker
/// hashes at most `n` MB of title bytes a second, copies a draw's table named lately first,
/// then the others in turn from where the last pass stopped.
#[must_use]
pub fn hash_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| std::env::var("VCSTORE_FILL_HASH_MBPS").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&n| n > 0))
}

/// A copy named by a draw's table within this is hashed first under the cap.
pub const NAMED_LATELY: Duration = Duration::from_secs(2);

/// Bytes of the upload ring fills are detiled into ([`FillRing`]).
pub const FILL_RING: u64 = 256 << 20;

/// One upload buffer, mapped for its life, that fills are detiled into: space taken while
/// a fill list is recorded, tagged with the fence value it was executed at, and free again
/// once its queue has passed that value ([`crate::ring::Ring`]). Before it, each fill made
/// and released an upload buffer of its own: a creation and a release of a committed
/// resource per fill (a sixth of the submitting thread while a world loaded). A fill the
/// ring cannot take now (larger than it, or its space still in use) gets a buffer of its
/// own, as before (counted).
struct FillRing {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    ring: crate::ring::Ring,
    /// Regions taken by the list being recorded, tagged once it is executed.
    recorded: Vec<u64>,
}

// SAFETY: the mapping is written only under the fill state's lock, in regions no queue
// reads (the ring hands out a region once its last copy has run).
unsafe impl Send for FillRing {}
// SAFETY: as above.
unsafe impl std::marker::Sync for FillRing {}

impl FillRing {
    fn new(host: &D3d12Host, bytes: u64) -> Option<Self> {
        let buffer = buffer(host.device(), bytes, D3D12_HEAP_TYPE_UPLOAD).ok()?;
        let mut mapped = std::ptr::null_mut();
        let none = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: an upload buffer of ours, mapped once for its life.
        unsafe { buffer.Map(0, Some(&raw const none), Some(&raw mut mapped)) }.ok()?;
        Some(Self { buffer, mapped: mapped.cast(), ring: crate::ring::Ring::new(bytes), recorded: Vec::new() })
    }
}

/// Where a recorded fill's bytes wait for its copy: a region of the ring, or a buffer of
/// its own.
enum Staged {
    Ring,
    Own(ID3D12Resource),
}

/// Bytes of first fills per submission (the rest go with the next ones).
pub const FILL_BYTES: u64 = 512 << 20;

/// What the fills did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FillCounters {
    /// Copies made (a view named them).
    pub made: u64,
    /// Fills, and the bytes detiled.
    pub fills: u64,
    pub bytes: u64,
    /// Fills again after the title's bytes changed.
    pub refills: u64,
    /// First fills of bytes that were all zero (then probed once a frame).
    pub zero_fills: u64,
    /// Probes of copies last filled all zero ([`probe`]), and the copies they found
    /// written.
    pub probes: u64,
    pub probe_found: u64,
    /// The time the probes took, on the submitting thread (with the choice of the copies
    /// to probe).
    pub probe_ns: u64,
    /// Presents seen (per frame: `probes / frames`, `probe_ns / frames`), and the
    /// submissions whose probes were left to the next frame (they run once a frame).
    pub frames: u64,
    pub probe_rounds_skipped: u64,
    /// Copies not filled: a format the host stands in for, depth or stencil, multisampled,
    /// a layout the detiling does not address.
    pub unsupported: u64,
    /// Reads put off: the title's bytes could not be read (each try: a copy never read
    /// is tried again at every submission), and how many copies that happened to.
    pub unread: u64,
    pub unread_copies: u64,
    /// Filled copies checked for changes (hashed) on the submitting thread, their bytes,
    /// and those found changed.
    pub checked: u64,
    pub checked_bytes: u64,
    pub changed: u64,
    /// The worker: passes, copies and bytes it hashed, its busy time, copies it found
    /// changed, and of those, the ones a fill since its read made stale.
    pub passes: u64,
    pub worker_checked: u64,
    pub worker_bytes: u64,
    pub worker_ns: u64,
    pub worker_changed: u64,
    pub worker_stale: u64,
    /// The submitting thread's fills ([`ReadOnly::fill`], which holds the state's lock
    /// throughout): calls, their time and the longest.
    pub fill_calls: u64,
    pub fill_ns: u64,
    pub fill_longest_ns: u64,
    /// Waits for that lock where the title creates and releases textures
    /// ([`ReadOnly::told`], [`ReadOnly::forget`], the latter also when a copy cannot be
    /// made): their time and the longest wait.
    pub title_wait_ns: u64,
    pub title_wait_longest_ns: u64,
    /// Copies whose bytes could not be read, waiting to be tried again.
    pub retry_waiting: u64,
    /// Of the copies made, those of image views made from memory with no resource
    /// (`D3d12Host::view_texture`), and the bytes first filled into each kind (title
    /// textures: `made - view_made`, `bytes - view_bytes`).
    pub view_made: u64,
    pub view_bytes: u64,
    /// Of the worker's bytes hashed, those of view copies; view copies filled again and
    /// their bytes.
    pub worker_view_bytes: u64,
    pub view_refills: u64,
    pub view_refill_bytes: u64,
    /// Copies of image views not made: `mem` maps nothing at their address.
    pub unmapped_views: u64,
    /// View copies released (`super::views`).
    pub retired: u64,
    /// Fills detiled into the upload ring, and those that took a buffer of their own (the
    /// ring could not take them then).
    pub ring_fills: u64,
    pub own_buffers: u64,
    /// The worker's copies left out of a pass, and their bytes: `mem` saw no write to them
    /// since the last pass (`VCSTORE_FILL_WRITTEN`); over the bytes a pass may hash
    /// (`VCSTORE_FILL_HASH_MBPS`, hashed at a later pass).
    pub unwritten: u64,
    pub unwritten_bytes: u64,
    pub capped: u64,
    pub capped_bytes: u64,
    /// The submitting thread's reads of title bytes (first fills, checks, probes found
    /// written; not the probes' words): bytes, and the time of the reads and their hashes.
    pub read_bytes: u64,
    pub read_ns: u64,
    /// Checks of hot or handed-over copies left out, and their bytes: `mem` saw no write
    /// since a read that matched their fill (module documentation); the copies
    /// asked of `mem`, and the time of the questions.
    pub skipped_unwritten: u64,
    pub skipped_unwritten_bytes: u64,
    pub asked: u64,
    pub ask_ns: u64,
}

fn ns_of(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// The state's lock for a title thread, its wait counted.
fn lock_for_title(m: &Mutex<State>) -> std::sync::MutexGuard<'_, State> {
    let start = Instant::now();
    #[cfg(test)]
    tests::waiting_from(start);
    let mut st = lock(m);
    let ns = ns_of(start.elapsed());
    st.counters.title_wait_ns = st.counters.title_wait_ns.saturating_add(ns);
    st.counters.title_wait_longest_ns = st.counters.title_wait_longest_ns.max(ns);
    st
}

#[allow(clippy::struct_excessive_bools)]
struct Entry {
    desc: TitleResourceDesc,
    made: bool,
    /// Never to be filled (counted once).
    skip: bool,
    /// The hash of the bytes last filled.
    digest: Option<u64>,
    /// Its title bytes (known once filled).
    bytes: u64,
    /// Fills of it so far (a worker's result names the one it compared with).
    fill_no: u64,
    /// Written on the card through a view: filled once (its first contents), never again.
    on_card: bool,
    /// When it was last filled, and on which queue (for draw markers).
    filled: Option<(std::time::Instant, HostQueueId)>,
    /// Its console layout, worked out once.
    layout: Option<Texture>,
    /// When a draw's table last named it (view copies).
    named: Option<Instant>,
    /// Its last fill was all zero: probed once a frame ([`probe`]).
    zero: bool,
    /// Its place among the copies made (`State::order`), for [`State::zeros`].
    seq: u64,
    /// The question to `mem` ([`WrittenSpans`], by its number) its last read followed, and
    /// that read's hash: unwritten since and equal to its fill's, it is not read again.
    asked: Option<(u64, u64)>,
}

#[derive(Default)]
struct State {
    entries: HashMap<ResourceId, Entry>,
    /// Copies a texture-region copy landed in (`super::texcopy`): each mip's hash at their
    /// last fill, and the mips landed since ([`ReadOnly::landed`]).
    landed: HashMap<ResourceId, (Vec<u64>, Vec<u32>)>,
    /// Fills of those said in the log so far.
    landed_said: u32,
    /// When a copy last landed in each texture, and its title span then.
    landed_at: HashMap<ResourceId, (Instant, u64, u64)>,
    /// Releases of landed textures said in the log so far.
    released_said: u32,
    /// The copies whose last fill was all zero, by their place in `order` (`Entry::seq`):
    /// the probes go over these, not over every copy.
    zeros: std::collections::BTreeSet<(u64, ResourceId)>,
    /// Copies made so far (the next `Entry::seq`).
    made_seq: u64,
    /// The present after which the probes last ran (once a frame).
    probed_frame: Option<u64>,
    /// Copies made, in the order they are checked for changes.
    order: Vec<ResourceId>,
    /// Upload buffers of their own (a fill the ring could not take) until their copies have
    /// run: the buffer, the queue's fence, the value.
    uploads: Vec<(ID3D12Resource, ID3D12Fence, u64)>,
    /// The upload ring fills are detiled into ([`FillRing`]), made at the first fill.
    ring: Option<FillRing>,
    counters: FillCounters,
    /// Copies not filled, by reason: how many, and the first's description.
    reasons: Vec<(&'static str, u64, String)>,
    /// Copies whose bytes changed lately: checked at every submission, outside the turn,
    /// until [`HOT`] checks find them unchanged (a texture the title writes every frame,
    /// as a video's).
    hot: HashMap<ResourceId, u8>,
    /// Copies whose bytes could not be read once (each said once).
    unread: std::collections::HashSet<ResourceId>,
    /// What the worker found changed: copy, the fill it compared with.
    found: Vec<(ResourceId, u64)>,
    /// The worker is running.
    worker: bool,
    /// Copies made and not tried yet: their first fill is tried before the next
    /// submission.
    fresh: Vec<ResourceId>,
    /// Copies whose bytes could not be read: tried again later ([`Retries`]).
    retries: Retries,
    /// What `mem` says was written ([`Written`]), when the program installed it.
    written: Option<Arc<Written>>,
    /// Where the worker's next pass goes on under the cap (an index into `order`).
    cursor: usize,
    /// Byte buffers of reads done with, used again (a video's planes are read at every
    /// submission: a fresh zeroed allocation each time faults its pages in again).
    pool: Vec<Vec<u8>>,
    /// What `mem` says was written, for the submitting thread ([`WrittenSpans`]), when the
    /// program installed it.
    refill_written: Option<Arc<WrittenSpans>>,
    /// The questions asked of it so far (the last one's number), the spans given written
    /// with the question's number, and the number of the last question whose spans left
    /// the log (copies asked before it cannot rely on the log).
    ask_no: u64,
    written_log: std::collections::VecDeque<(u64, u64, u64)>,
    log_floor: u64,
}

/// Buffers kept for reads ([`State::pool`]).
const POOL: usize = 32;

/// A buffer of `size` bytes, from the pool when one is there (its old bytes are
/// overwritten by the read).
fn take_buffer(pool: &mut Vec<Vec<u8>>, size: usize) -> Vec<u8> {
    let at = pool.iter().position(|b| b.len() == size).or_else(|| pool.iter().position(|b| b.capacity() >= size));
    let mut b = at.map(|i| pool.swap_remove(i)).unwrap_or_default();
    b.resize(size, 0);
    b
}

/// A buffer done with, kept for another read.
fn give_buffer(pool: &mut Vec<Vec<u8>>, b: Vec<u8>) {
    if pool.len() < POOL && b.capacity() > 0 {
        pool.push(b);
    }
}

/// The first wait before a copy whose bytes could not be read is tried again, and the
/// longest: each failure doubles it.
pub const RETRY_FIRST: Duration = Duration::from_millis(50);
pub const RETRY_MOST: Duration = Duration::from_millis(1600);

/// Copies whose title bytes could not be read, each tried again once its wait is over,
/// the wait doubling with each failure from [`RETRY_FIRST`] to [`RETRY_MOST`]. Before,
/// every such copy was read again before every submission, each try a fresh buffer of
/// its full size: thousands of copies the title never maps took the submitting thread's
/// whole time.
#[derive(Default)]
struct Retries(HashMap<ResourceId, (Instant, Duration)>);

impl Retries {
    /// The copies due at `now`, taken out (each goes back with [`failed`](Self::failed)
    /// if it fails again).
    fn due(&mut self, now: Instant) -> Vec<(ResourceId, Duration)> {
        let due: Vec<(ResourceId, Duration)> =
            self.0.iter().filter(|(_, (at, _))| *at <= now).map(|(id, (_, wait))| (*id, *wait)).collect();
        for (id, _) in &due {
            self.0.remove(id);
        }
        due
    }

    /// `id` could not be read at `now`, its last wait `last` (`None`: its first try).
    fn failed(&mut self, id: ResourceId, now: Instant, last: Option<Duration>) {
        let wait = last.map_or(RETRY_FIRST, |w| (w * 2).min(RETRY_MOST));
        self.0.insert(id, (now + wait, wait));
    }

    fn forget(&mut self, id: ResourceId) {
        self.0.remove(&id);
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

/// Reads `n` title bytes at `address` with `read`, into a buffer from `pool`: the first
/// and the last byte first, so a copy whose bytes are not there costs two small reads, not
/// a buffer of its size. The bytes, if all were read (a failed read's buffer goes back).
fn read_title(read: &dyn Fn(u64, &mut [u8]) -> bool, address: u64, n: usize, pool: &mut Vec<Vec<u8>>) -> Option<Vec<u8>> {
    let last = n.checked_sub(1).and_then(|l| address.checked_add(l as u64))?;
    let mut one = [0u8; 1];
    if !read(address, &mut one) || !read(last, &mut one) {
        return None;
    }
    let mut buf = take_buffer(pool, n);
    if read(address, &mut buf) {
        Some(buf)
    } else {
        give_buffer(pool, buf);
        None
    }
}

/// Title memory as the fills read it: the process's own pages, through the title's side
/// (`vcs_mem::win::ProcessTitle`: plain loads that fail instead of faulting, the OS's copy
/// where one faults). This path goes around `mem`'s lock; a page `mem` left no-access
/// (bytes left on the card) is opened for the read and closed again, as for `mem`'s own
/// reads.
fn title_read(at: u64, out: &mut [u8]) -> bool {
    let none = PhysSpan::new(Backing::Pages, Span::new(0, 0));
    vcs_mem::win::ProcessTitle.read(at, none, out).is_ok()
}

/// A copy for the worker to hash: its address and bytes, the hash of its last fill and
/// that fill's number.
#[derive(Clone, Copy)]
struct Job {
    id: ResourceId,
    address: u64,
    bytes: u64,
    digest: u64,
    fill_no: u64,
}

/// Whether every byte is zero (word by word, then the rest).
fn all_zero(bytes: &[u8]) -> bool {
    let (words, rest) = bytes.as_chunks::<8>();
    words.iter().all(|&w| u64::from_ne_bytes(w) == 0) && rest.iter().all(|&b| b == 0)
}

/// Words read from a copy whose last fill was all zero, once a frame.
pub const PROBES: u64 = 8;

/// Whether any of [`PROBES`] 8-byte words spread evenly over `bytes` bytes at `address`
/// (the first and the last among them) reads as not zero with `read`. A title that
/// writes a texture it left zero (a video decoding its first frame into its frame
/// buffers) writes all of it, so a few words see it; one that writes a part only is
/// seen by the worker's next pass instead.
fn probe(address: u64, bytes: u64, read: &dyn Fn(u64, &mut [u8]) -> bool) -> bool {
    if bytes < 8 {
        return false;
    }
    let last = (bytes - 8) & !7;
    let mut word = [0u8; 8];
    (0..PROBES).any(|i| read((address + last * i / (PROBES - 1)) & !7, &mut word) && word != [0; 8])
}

/// Submissions a changed texture is checked at, unchanged, before it leaves the hot set.
pub const HOT: u8 = 16;

impl State {
    /// Whether copy `id`'s last fill was all zero ([`State::zeros`] kept with it).
    fn set_zero(&mut self, id: ResourceId, zero: bool) {
        if let Some(e) = self.entries.get_mut(&id) {
            e.zero = zero;
            let key = (e.seq, id);
            if zero {
                self.zeros.insert(key);
            } else {
                self.zeros.remove(&key);
            }
        }
    }

    /// Whether the probes run at this submission: the first after each present (the
    /// others counted).
    fn probe_round(&mut self) -> bool {
        let round = self.probed_frame != Some(self.counters.frames);
        if round {
            self.probed_frame = Some(self.counters.frames);
        } else {
            self.counters.probe_rounds_skipped += 1;
        }
        round
    }

    fn remove(&mut self, id: ResourceId) {
        if let Some(e) = self.entries.get(&id) {
            self.zeros.remove(&(e.seq, id));
        }
        if self.entries.remove(&id).is_some_and(|e| e.made) {
            self.order.retain(|r| *r != id);
            self.fresh.retain(|r| *r != id);
        }
        self.hot.remove(&id);
        self.unread.remove(&id);
        self.retries.forget(id);
    }

    fn unsupported(&mut self, why: &'static str, d: &TitleResourceDesc) {
        self.counters.unsupported += 1;
        match self.reasons.iter_mut().find(|r| r.0 == why) {
            Some(r) => r.1 += 1,
            None => self.reasons.push((why, 1, format!("{d:?}"))),
        }
    }
}

/// The textures the card only reads, and their host copies (module documentation); the
/// second lock keeps fills one at a time (a fill asks `mem` outside the state's lock, then
/// reads: another fill between the two would see its question half answered).
#[derive(Default)]
pub struct ReadOnly(Arc<Mutex<State>>, Mutex<()>);

// SAFETY: D3D12 objects are free-threaded; the state is used under its mutex.
unsafe impl Send for ReadOnly {}
// SAFETY: as above.
unsafe impl std::marker::Sync for ReadOnly {}

/// Odd: multiplying by it is a bijection of the 64-bit words.
const K: u64 = 0x9e37_79b9_7f4a_7c15;

/// One step of a lane: a bijection of the lane for a given word (xor, multiply by an odd
/// number, rotate), and of the word for a given lane.
#[inline]
const fn step(lane: u64, word: u64) -> u64 {
    (lane ^ word).wrapping_mul(K).rotate_left(29)
}

/// 64-bit hash of `bytes`, to see a change (module documentation): eight lanes over
/// 64-byte blocks, then the rest word by word into the first lane and byte by byte, then
/// the lanes folded, each by a step. Bytes that differ in one 8-byte word always hash
/// differently.
#[must_use]
pub fn digest(bytes: &[u8]) -> u64 {
    let mut lanes: [u64; 8] = std::array::from_fn(|i| 0xcbf2_9ce4_8422_2325 ^ (i as u64).wrapping_mul(K));
    let (blocks, rest) = bytes.as_chunks::<64>();
    for b in blocks {
        let (words, _) = b.as_chunks::<8>();
        for (lane, w) in lanes.iter_mut().zip(words) {
            *lane = step(*lane, u64::from_le_bytes(*w));
        }
    }
    let (words, tail) = rest.as_chunks::<8>();
    for w in words {
        lanes[0] = step(lanes[0], u64::from_le_bytes(*w));
    }
    for &b in tail {
        lanes[1] = step(lanes[1], u64::from(b));
    }
    let mut h = bytes.len() as u64;
    for lane in lanes {
        h = step(h, lane);
    }
    h
}

/// The description of the texture an image view names, for a view made from memory with
/// no resource: its dimension, size, layers, mips from 0 to the view's last, the host
/// format that reads the card's, and the view's tiling mode as a layout.
#[must_use]
pub fn desc_of_view(i: &vcs_desc::ImageView) -> Option<TitleResourceDesc> {
    use vcs_desc::Dim;
    let (dimension, layers) = match i.dim {
        Dim::D1 => (2, 1),
        Dim::D1Array => (2, i.depth),
        Dim::D2 => (3, 1),
        Dim::D2Array | Dim::Cube => (3, i.depth),
        Dim::D3 => (4, i.depth),
        Dim::D2Msaa | Dim::D2MsaaArray => return None,
    };
    let format = vcs_desc::formats::host_format(i.format, None)?.format;
    Some(TitleResourceDesc {
        dimension,
        width: u64::from(i.width),
        height: i.height,
        depth_or_array_size: u16::try_from(layers.max(1)).ok()?,
        mip_levels: u16::from(i.last_level) + 1,
        format,
        sample_count: 1,
        flags: 0,
        layout: 0x100 | u32::from(i.tiling),
        address: i.address,
    })
}

/// Whether copy `id` is of an image view made from memory with no resource.
const fn is_view(id: ResourceId) -> bool {
    id.0 >= super::VIEW_TEXTURES
}

/// The title bytes the texture `d` describes takes, if its copy can be filled from them.
#[must_use]
pub fn title_bytes(d: &TitleResourceDesc) -> Option<u64> {
    layout(d).ok().map(|t| t.size)
}

/// The console layout of `d`, if the host copy can be filled from it: one data plane of a
/// format the host keeps as it is, single-sampled, addressable; else why not.
fn layout(d: &TitleResourceDesc) -> Result<Texture, &'static str> {
    let dimension = match d.dimension {
        2 => Dimension::Tex1d,
        3 => Dimension::Tex2d,
        4 => Dimension::Tex3d,
        _ => return Err("not a texture"),
    };
    if crate::resources::host_format(d.format) != d.format {
        return Err("a format the host stands in for with another");
    }
    if d.sample_count > 1 {
        return Err("multisampled");
    }
    if d.address == 0 {
        return Err("no title address");
    }
    let swizzle = layout_swizzle(dimension, d.layout, d.flags).ok_or("a layout with no swizzle mode")?;
    let mut t = Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(d.width).map_err(|_| "too wide")?,
        height: d.height.max(1),
        depth_or_array: u32::from(d.depth_or_array_size.max(1)),
        mips: u32::from(d.mip_levels),
        format: d.format,
        samples: 1,
        swizzle,
    })
    .map_err(|e| match e {
        vcs_formats::texture::Error::Unsupported => "a swizzle mode the layouts do not address",
        _ => "a description the layouts refuse (format, size or mode)",
    })?;
    if t.planes.len() != 1 {
        return Err("depth with stencil");
    }
    t.planes[0].layout.configure_xor(vcs_res::console::current().pipes());
    if t.planes[0].layout.addressable() { Ok(t) } else { Err("a swizzle mode the detiling does not address") }
}

impl ReadOnly {
    /// The title created texture `id`, which the card only reads.
    pub fn told(&self, id: ResourceId, desc: TitleResourceDesc) {
        lock_for_title(&self.0).entries.insert(id, Entry { desc, made: false, skip: false, digest: None, bytes: 0, fill_no: 0, on_card: false, filled: None, layout: None, named: None, zero: false, seq: 0, asked: None });
    }

    /// The title released `id`.
    pub fn forget(&self, id: ResourceId) {
        let mut st = lock_for_title(&self.0);
        // A texture a copy landed in, released by the title: said (the first 64), with the
        // time since the last landing, so a texture whose memory the title reuses at once
        // shows.
        if let Some((at, lo, hi)) = st.landed_at.remove(&id)
            && st.released_said < 64
        {
            st.released_said += 1;
            tracing::info!(id = id.0, ms = at.elapsed().as_millis() as u64, span = format_args!("{lo:#x}..{hi:#x}"), "a texture a copy landed in released by the title");
        }
        st.landed.remove(&id);
        st.remove(id);
    }

    /// The host released view copy `id` (`super::views`).
    pub fn retire(&self, id: ResourceId) {
        let mut st = lock(&self.0);
        st.remove(id);
        st.counters.retired += 1;
    }

    /// `mem`'s record of the spans written ([`Written`]), for the worker
    /// (`VCSTORE_FILL_WRITTEN`).
    pub fn set_written(&self, written: Arc<Written>) {
        lock(&self.0).written = Some(written);
    }

    /// `mem`'s record of the spans written, for the submitting thread's checks
    /// ([`WrittenSpans`]; without it every check reads).
    pub fn set_refill_written(&self, written: Arc<WrittenSpans>) {
        lock(&self.0).refill_written = Some(written);
    }

    /// Draws' tables named copies `ids` now: hashed first under the cap
    /// (`VCSTORE_FILL_HASH_MBPS`).
    pub fn named(&self, ids: &[ResourceId]) {
        let now = Instant::now();
        let mut st = lock(&self.0);
        for id in ids {
            if let Some(e) = st.entries.get_mut(id) {
                e.named = Some(now);
            }
        }
    }

    /// Texture `id` is written on the card: not filled again once filled.
    pub fn written_on_card(&self, id: ResourceId) {
        let mut st = lock(&self.0);
        if let Some(e) = st.entries.get_mut(&id) {
            e.on_card = true;
        }
        st.hot.remove(&id);
    }

    /// The other textures the card only reads whose title bytes `span` reaches (their
    /// numbers, at most 64).
    #[must_use]
    pub fn overlapping(&self, id: ResourceId, span: vcs_mem::Span) -> Vec<u32> {
        let st = lock(&self.0);
        st.entries
            .iter()
            .filter(|&(&other, e)| {
                let bytes = e.layout.as_ref().map_or(e.bytes, |t| t.size);
                other != id && e.desc.address < span.end && span.start < e.desc.address.saturating_add(bytes.max(1))
            })
            .map(|(other, _)| other.0)
            .take(64)
            .collect()
    }

    /// A texture-region copy landed mip `mip` of copy `id` in title memory: its next fills
    /// compare each mip with the last ([`compare_landed`]).
    pub fn landed(&self, id: ResourceId, mip: u32) {
        let mut st = lock(&self.0);
        let e = st.landed.entry(id).or_default();
        if !e.1.contains(&mip) {
            e.1.push(mip);
        }
        if let Some((lo, len)) = st.entries.get(&id).map(|e| (e.desc.address, e.layout.as_ref().map_or(e.bytes, |t| t.size))) {
            st.landed_at.insert(id, (Instant::now(), lo, lo.saturating_add(len)));
        }
    }

    /// For a texture the card only reads: its title address and its console layout (worked
    /// out once, as its fills take it), or why it has none. `None` for any other texture.
    #[must_use]
    pub fn layout_of(&self, id: ResourceId) -> Option<Result<(u64, Texture), &'static str>> {
        let mut st = lock(&self.0);
        let e = st.entries.get_mut(&id)?;
        if e.layout.is_none() {
            match layout(&e.desc) {
                Ok(t) => e.layout = Some(t),
                Err(why) => return Some(Err(why)),
            }
        }
        Some(e.layout.clone().map(|t| (e.desc.address, t)).ok_or("no layout"))
    }

    /// The state of copy `id` in one line, for draw markers: whether it is made, its
    /// fills so far, whether its bytes are known, written on the card, changing lately
    /// ("hot"), unreadable, or never to be filled. `None` when the title never told of it
    /// as a texture the card only reads.
    #[must_use]
    pub fn describe(&self, id: ResourceId) -> Option<String> {
        let st = lock(&self.0);
        let e = st.entries.get(&id)?;
        Some(format!(
            "made {} fills {}{}{}{}{}{}{}",
            e.made,
            e.fill_no,
            e.filled.map_or_else(String::new, |(at, q)| format!(" last {} ms ago on {q:?}", at.elapsed().as_millis())),
            if e.digest.is_some() { format!(" bytes {}", e.bytes) } else { " never filled".into() },
            if e.on_card { " on-card" } else { "" },
            st.hot.get(&id).map_or_else(String::new, |n| format!(" hot {n}")),
            if st.unread.contains(&id) { " unreadable" } else { "" },
            if e.skip { " skipped" } else { "" },
        ))
    }

    /// A present was made (counted; the probes run again at the next submission).
    pub fn presented(&self) {
        presented(&mut lock(&self.0));
    }

    /// A copy of an image view was not made: `mem` maps nothing at its address.
    pub fn view_unmapped(&self) {
        lock(&self.0).counters.unmapped_views += 1;
    }

    /// What the fills did.
    #[must_use]
    pub fn counters(&self) -> FillCounters {
        lock(&self.0).counters
    }

    /// Copies not filled, by reason: how many, and the first's description.
    #[must_use]
    pub fn reasons(&self) -> Vec<(&'static str, u64, String)> {
        lock(&self.0).reasons.clone()
    }

    /// The description of a texture the card only reads, whose copy is not made yet.
    #[must_use]
    pub fn to_make(&self, id: ResourceId) -> Option<TitleResourceDesc> {
        lock(&self.0).entries.get(&id).filter(|e| !e.made).map(|e| e.desc)
    }

    /// Its copy was made: it is filled before the next submission.
    pub fn made(&self, id: ResourceId) {
        let mut st = lock(&self.0);
        let seq = st.made_seq;
        if let Some(e) = st.entries.get_mut(&id)
            && !e.made
        {
            e.made = true;
            e.seq = seq;
            st.made_seq += 1;
            st.order.push(id);
            st.fresh.push(id);
            st.counters.made += 1;
            st.counters.view_made += u64::from(is_view(id));
        }
        if !st.worker {
            st.worker = true;
            let weak = Arc::downgrade(&self.0);
            if std::thread::Builder::new().name("vcs-fill-check".into()).spawn(move || check_loop(&weak)).is_err() {
                st.worker = false;
            }
        }
    }

    /// Fills, on `queue`, the copies not filled yet and those whose bytes changed
    /// (module documentation).
    pub fn fill(&self, host: &D3d12Host, queue: HostQueueId) {
        let start = Instant::now();
        self.fill_locked(host, queue);
        let ns = ns_of(start.elapsed());
        let mut st = lock(&self.0);
        st.counters.fill_calls += 1;
        st.counters.fill_ns = st.counters.fill_ns.saturating_add(ns);
        st.counters.fill_longest_ns = st.counters.fill_longest_ns.max(ns);
    }

    fn fill_locked(&self, host: &D3d12Host, queue: HostQueueId) {
        let _one = lock(&self.1);
        // Asked before the state's lock is taken (each answer holds `mem`'s lock), and
        // before the reads it spares.
        let asked = ask(&self.0);
        let mut st = lock(&self.0);
        st.uploads.retain(|(_, f, v)| {
            // SAFETY: a fence of ours.
            let done = unsafe { f.GetCompletedValue() };
            done < *v
        });
        if let Some(r) = st.ring.as_mut() {
            r.ring.free(|f| host.completed(f));
        }
        let now = Instant::now();
        let todo = gather(&mut st, now, &title_read, asked.as_ref());
        if todo.is_empty() {
            return;
        }
        // A copy queue takes no texture barrier of these: its segments wait for the next
        // fill on another queue.
        // First fills not recorded now are tried at the next submission (copies changed
        // since are found again by the worker).
        let kind = host.queue_kind(queue);
        let rec = if kind == HostKind::Copy { None } else { host.open(kind).ok() };
        let Some(mut rec) = rec else {
            st.fresh.extend(todo.iter().filter(|t| !t.4).map(|t| t.0));
            for (_, _, bytes, _, _) in todo {
                give_buffer(&mut st.pool, bytes);
            }
            return;
        };
        if st.ring.is_none() {
            st.ring = FillRing::new(host, FILL_RING);
        }
        let mut any = false;
        for (id, t, bytes, d, again) in todo {
            let Some(res) = host.resource(id) else {
                give_buffer(&mut st.pool, bytes);
                if !again {
                    st.retries.failed(id, now, None);
                }
                continue;
            };
            let recorded = record(host, &mut rec, id, &res, &t, &bytes, st.ring.as_mut());
            let len = bytes.len() as u64;
            // A fill of bytes that are all zero: most likely memory the title has not
            // written yet (a video's frame buffers, filled at a menu long before the first
            // frame is decoded into them). Probed once a frame, so the title's first write
            // is filled by the next frame, not at the worker's next pass (until then the
            // card sampled zeros: a video's first frames were green).
            let zero = all_zero(&bytes);
            compare_landed(&mut st, id, &t, &bytes);
            give_buffer(&mut st.pool, bytes);
            match recorded {
                Ok(staged) => {
                    any = true;
                    match staged {
                        Staged::Ring => st.counters.ring_fills += 1,
                        Staged::Own(upload) => {
                            st.uploads.push((upload, host.queue(queue).fence.clone(), 0));
                            st.counters.own_buffers += 1;
                        }
                    }
                    filled(&mut st, id, d, len, zero, again, queue);
                    // The first fill of a large copy (a frame, a screen) is said, to follow
                    // what a run shows.
                    if !again && len >= 1 << 20 {
                        let desc = st.entries.get(&id).map(|e| e.desc);
                        tracing::info!(id = id.0, ?desc, bytes = len, "a read-only texture's copy filled first (1 MiB or more)");
                    }
                }
                Err(why) => {
                    if let Some(e) = st.entries.get_mut(&id) {
                        e.skip = true;
                    }
                    let desc = st.entries.get(&id).map(|e| e.desc);
                    if let Some(desc) = desc {
                        st.unsupported(why, &desc);
                    }
                }
            }
        }
        // The ring's regions are tagged with the value the list ran at; a list that did not
        // run frees them at once (value 0 has passed).
        let fence = host.queue_fence(queue);
        let value = host.close(rec).ok().filter(|_| any).and_then(|list| host.execute(queue, vec![list]).ok());
        if let Some(r) = st.ring.as_mut() {
            for id in std::mem::take(&mut r.recorded) {
                r.ring.tag(id, (fence, value.unwrap_or(0)));
            }
        }
        if let Some(value) = value {
            for u in st.uploads.iter_mut().filter(|u| u.2 == 0) {
                u.2 = value;
            }
        }
    }
}

/// Fills of copies landed in said in the log ([`compare_landed`]).
const LANDED_SAID: u32 = 64;

/// Copy `id` is filled from `bytes` (laid out as `t`): if a texture-region copy landed in
/// it, each mip's hash is compared with its last fill's, and the first [`LANDED_SAID`]
/// fills say which mips changed and which were landed since (a mip that changed but was
/// not landed was written by someone else: the title, or a landing past its mip).
fn compare_landed(st: &mut State, id: ResourceId, t: &Texture, bytes: &[u8]) {
    // With partial copies landing too (`VCSTORE_TEXCOPY_LAND=1`, while their crash is
    // investigated), every fill keeps its mips' hashes, so a texture's first fill after a
    // landing has one to compare with; by default only textures landed in do, from their
    // first fill after it.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !st.landed.contains_key(&id) && !*ON.get_or_init(|| std::env::var_os("VCSTORE_TEXCOPY_LAND").is_some_and(|v| v == "1")) {
        return;
    }
    let (before, landed) = st.landed.entry(id).or_default();
    let layout = &t.planes[0].layout;
    let slices = if layout.desc.dimension == Dimension::Tex3d { 1 } else { layout.slices };
    let mut now = Vec::new();
    for slice in 0..slices {
        for mip in 0..layout.mips.len() as u32 {
            let d = super::texcopy::mip_range(layout, mip, slice)
                .and_then(|(at, len)| bytes.get(usize::try_from(at).ok()?..usize::try_from(at + len).ok()?.min(bytes.len())))
                .map_or(0, digest);
            now.push(d);
        }
    }
    let changed: Vec<usize> = now.iter().enumerate().filter(|&(i, d)| before.get(i).is_some_and(|b| b != d)).map(|(i, _)| i).collect();
    let mips = layout.mips.len();
    let landed_now = std::mem::take(landed);
    let first = before.is_empty();
    *before = now;
    if !first && !landed_now.is_empty() && st.landed_said < LANDED_SAID {
        st.landed_said += 1;
        let foreign: Vec<usize> = changed.iter().copied().filter(|&i| !landed_now.contains(&((i % mips) as u32))).collect();
        tracing::info!(id = id.0, mips, ?changed, landed = ?landed_now, ?foreign, "a landed texture filled again: the mips that changed in title memory since its last fill (index: slice * mips + mip)");
    }
}

/// A copy to fill: its layout, its title bytes, their hash, and whether it was filled
/// before.
type Todo = (ResourceId, Texture, Vec<u8>, u64, bool);

/// Copy `id` was filled on `queue` from `len` bytes hashing `d` (all zero or not), again
/// or for the first time: its record and the counters.
fn filled(st: &mut State, id: ResourceId, d: u64, len: u64, zero: bool, again: bool, queue: HostQueueId) {
    if let Some(e) = st.entries.get_mut(&id) {
        e.digest = Some(d);
        e.bytes = len;
        e.fill_no += 1;
        e.filled = Some((std::time::Instant::now(), queue));
    }
    st.set_zero(id, zero);
    st.counters.fills += 1;
    st.counters.bytes += len;
    if is_view(id) {
        if again {
            st.counters.view_refills += 1;
            st.counters.view_refill_bytes += len;
        } else {
            st.counters.view_bytes += len;
        }
    }
    st.counters.refills += u64::from(again);
    st.counters.zero_fills += u64::from(zero);
}

/// A question to `mem` before a fill ([`ask`]): the copies asked of, the spans given
/// written, and the time it took.
struct Asked {
    ids: Vec<ResourceId>,
    written: Vec<(u64, u64)>,
    ns: u64,
}

/// What a fill takes from [`Asked`] ([`answered`]): the question's number, the copies
/// asked of, and those unwritten since a read that matched their fill.
#[derive(Default)]
struct Answer {
    no: u64,
    ids: std::collections::HashSet<ResourceId>,
    unwritten: std::collections::HashSet<ResourceId>,
}

/// The copies a fill checks by reading them (hot, or handed over by the worker): filled,
/// not written on the card; their address and bytes.
fn to_check(st: &State) -> Vec<(ResourceId, u64, u64)> {
    let mut ids: Vec<ResourceId> = st.hot.keys().copied().chain(st.found.iter().map(|f| f.0)).collect();
    ids.sort_unstable_by_key(|id| id.0);
    ids.dedup();
    ids.into_iter()
        .filter_map(|id| st.entries.get(&id).filter(|e| !e.on_card && e.digest.is_some() && e.bytes > 0).map(|e| (id, e.desc.address, e.bytes)))
        .collect()
}

/// Spans sorted, those that overlap or touch made one.
fn merge(mut spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    spans.retain(|s| s.0 < s.1);
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Asks `mem` ([`WrittenSpans`]) what was written of the copies the fill will check, each
/// byte once (copies may share bytes); `None` when nothing is installed or to check.
fn ask(state: &Mutex<State>) -> Option<Asked> {
    let (w, checks) = {
        let st = lock(state);
        (st.refill_written.clone()?, to_check(&st))
    };
    if checks.is_empty() {
        return None;
    }
    Some(ask_with(&*w, checks))
}

fn ask_with(w: &WrittenSpans, checks: Vec<(ResourceId, u64, u64)>) -> Asked {
    let start = Instant::now();
    let spans = merge(checks.iter().map(|c| (c.1, c.1.saturating_add(c.2))).collect());
    let mut written = Vec::new();
    // A few hundred at a time (each answer holds `mem`'s lock).
    for chunk in spans.chunks(256) {
        let mut answer = w(chunk);
        answer.resize(chunk.len(), None);
        for (span, a) in chunk.iter().zip(answer) {
            match a {
                Some(parts) => written.extend(parts),
                None => written.push(*span),
            }
        }
    }
    Asked { ids: checks.into_iter().map(|c| c.0).collect(), written: merge(written), ns: ns_of(start.elapsed()) }
}

/// Takes `mem`'s answer in: its written spans logged under a new question's number, the
/// copies asked of that are unwritten since a read that matched their fill (their record
/// moved to this question), the others' records dropped (a read now records it again).
fn answered(st: &mut State, asked: &Asked) -> Answer {
    st.ask_no += 1;
    let no = st.ask_no;
    st.counters.asked += asked.ids.len() as u64;
    st.counters.ask_ns = st.counters.ask_ns.saturating_add(asked.ns);
    for &(s, e) in &asked.written {
        st.written_log.push_back((no, s, e));
    }
    while st.written_log.len() > WRITTEN_LOG {
        if let Some((k, _, _)) = st.written_log.pop_front() {
            st.log_floor = st.log_floor.max(k);
        }
    }
    let mut out = Answer { no, ..Answer::default() };
    for &id in &asked.ids {
        let Some(e) = st.entries.get(&id) else { continue };
        let (lo, hi) = (e.desc.address, e.desc.address.saturating_add(e.bytes));
        let clean = e.asked.is_some_and(|(k, d)| {
            if k < st.log_floor || e.digest != Some(d) {
                return false;
            }
            // The spans given since question `k` (the log is in question order).
            let from = st.written_log.partition_point(|r| r.0 <= k);
            !st.written_log.range(from..).any(|&(_, s, x)| s < hi && lo < x)
        });
        out.ids.insert(id);
        if let Some(e) = st.entries.get_mut(&id) {
            e.asked = if clean { e.asked.map(|(_, d)| (no, d)) } else { None };
        }
        if clean {
            out.unwritten.insert(id);
        }
    }
    out
}

/// A check of copy `id` left out: `mem` saw no write since a read that matched its fill.
fn skipped(st: &mut State, id: ResourceId) {
    let bytes = st.entries.get(&id).map_or(0, |e| e.bytes);
    st.counters.skipped_unwritten += 1;
    st.counters.skipped_unwritten_bytes += bytes;
}

/// A hot copy checked unchanged: one check fewer before it leaves the hot set.
fn cooled(st: &mut State, id: ResourceId) {
    let left = st.hot.get_mut(&id).map_or(0, |n| {
        *n = n.saturating_sub(1);
        *n
    });
    if left == 0 {
        st.hot.remove(&id);
    }
}

/// Copy `id`, asked of in this fill, read now and hashing `d`: recorded with the question.
fn read_after(st: &mut State, answer: &Answer, id: ResourceId, d: u64) {
    if answer.ids.contains(&id)
        && let Some(e) = st.entries.get_mut(&id)
    {
        e.asked = Some((answer.no, d));
    }
}

/// The copies to fill before a submission at `now` (module documentation), their title
/// bytes read with `title`: first fills (within [`FILL_BYTES`]), then the hot copies and
/// those the worker handed over whose bytes changed, then those last filled all zero that
/// a probe finds written. `asked`: `mem`'s answer for the checks
/// (none: every check reads).
fn gather(st: &mut State, now: Instant, title: &dyn Fn(u64, &mut [u8]) -> bool, asked: Option<&Asked>) -> Vec<Todo> {
    let answer = asked.map(|a| answered(st, a)).unwrap_or_default();
    let mut todo: Vec<Todo> = Vec::new();
    let mut budget = FILL_BYTES;
    // Copies never tried, then those whose wait is over; one that fails waits longer.
    let mut first: Vec<(ResourceId, Option<Duration>)> = std::mem::take(&mut st.fresh).into_iter().map(|id| (id, None)).collect();
    first.extend(st.retries.due(now).into_iter().map(|(id, w)| (id, Some(w))));
    let mut left = first.into_iter();
    for (id, last) in left.by_ref() {
        if !st.entries.get(&id).is_some_and(|e| !e.skip && e.digest.is_none()) {
            continue;
        }
        match read(st, id, title) {
            Some((t, bytes, d)) => {
                budget = budget.saturating_sub(bytes.len() as u64);
                todo.push((id, t, bytes, d, false));
            }
            None if st.entries.get(&id).is_some_and(|e| !e.skip) => st.retries.failed(id, now, last),
            None => {}
        }
        if budget == 0 {
            break;
        }
    }
    // Past the budget: the next submission's.
    let rest: Vec<(ResourceId, Option<Duration>)> = left.collect();
    for (id, last) in rest {
        match last {
            None => st.fresh.push(id),
            Some(w) => {
                st.retries.0.insert(id, (now, w));
            }
        }
    }
    st.counters.retry_waiting = st.retries.len() as u64;
    // The hot ones, every time (those `mem` says are unwritten count as unchanged).
    let hot: Vec<ResourceId> = st.hot.keys().copied().collect();
    for id in hot {
        let Some(old) = st.entries.get(&id).filter(|e| !e.on_card).and_then(|e| e.digest) else {
            st.hot.remove(&id);
            continue;
        };
        if todo.iter().any(|t| t.0 == id) {
            continue;
        }
        if answer.unwritten.contains(&id) {
            skipped(st, id);
            cooled(st, id);
            continue;
        }
        if let Some((t, bytes, d)) = read(st, id, title) {
            read_after(st, &answer, id, d);
            st.counters.checked += 1;
            st.counters.checked_bytes += bytes.len() as u64;
            st.counters.changed += u64::from(d != old);
            if d == old {
                give_buffer(&mut st.pool, bytes);
                cooled(st, id);
            } else {
                st.hot.insert(id, HOT);
                todo.push((id, t, bytes, d, true));
            }
        }
    }
    // What the worker found changed: read again now, filled again if still changed
    // (dropped if a fill since made its comparison stale, or `mem` saw no write since a
    // read here that matched the fill: the worker read the bytes before it).
    let found = std::mem::take(&mut st.found);
    for (id, fill_no) in found {
        let Some(old) = st.entries.get(&id).filter(|e| !e.on_card && e.fill_no == fill_no).and_then(|e| e.digest) else {
            st.counters.worker_stale += 1;
            continue;
        };
        if todo.iter().any(|t| t.0 == id) {
            continue;
        }
        if answer.unwritten.contains(&id) {
            skipped(st, id);
            continue;
        }
        if let Some((t, bytes, d)) = read(st, id, title) {
            read_after(st, &answer, id, d);
            st.counters.checked += 1;
            st.counters.checked_bytes += bytes.len() as u64;
            st.counters.changed += u64::from(d != old);
            if d == old {
                give_buffer(&mut st.pool, bytes);
            } else {
                st.hot.insert(id, HOT);
                todo.push((id, t, bytes, d, true));
            }
        }
    }
    // Copies last filled all zero: a few words each; one written is read whole and
    // filled again, and is hot from then on. Probed whatever `mem` says was written
    // (`VCSTORE_FILL_WRITTEN` steers the worker only): a write `mem` does not see (a
    // decoder's) is still found, at the first submission after the next present.
    // Probed before every submission, they took a sixth of the submitting thread; once
    // a frame, a movie's frames showed no zeros (measured). Hot copies are read whole
    // above already.
    let probing = Instant::now();
    let round = st.probe_round();
    let zeros = if round && !st.zeros.is_empty() {
        let filling: std::collections::HashSet<ResourceId> = todo.iter().map(|t| t.0).collect();
        to_probe(st, &filling)
    } else {
        Vec::new()
    };
    let mut written = Vec::new();
    for (id, address, bytes) in zeros {
        st.counters.probes += 1;
        if probe(address, bytes, title) {
            written.push(id);
        }
    }
    st.counters.probe_ns = st.counters.probe_ns.saturating_add(ns_of(probing.elapsed()));
    for id in written {
        st.counters.probe_found += 1;
        if let Some((t, bytes, d)) = read(st, id, title) {
            st.hot.insert(id, HOT);
            todo.push((id, t, bytes, d, true));
        }
    }
    todo
}

/// The copies to probe ([`probe`]): last filled all zero, not hot, not written on the
/// card, not skipped, not being filled now (`filling`); in the order they were made. The
/// same as a walk over every copy made (`State::order`), at the cost of the zero ones.
fn to_probe(st: &State, filling: &std::collections::HashSet<ResourceId>) -> Vec<(ResourceId, u64, u64)> {
    st.zeros
        .iter()
        .map(|&(_, id)| id)
        .filter(|id| !st.hot.contains_key(id))
        .filter_map(|id| st.entries.get(&id).filter(|e| e.zero && !e.on_card && !e.skip).map(|e| (id, e.desc.address, e.bytes)))
        .filter(|z| !filling.contains(&z.0))
        .collect()
}

/// A present was made: the probes run again at the next submission.
fn presented(st: &mut State) {
    st.counters.frames += 1;
}

/// The worker (module documentation): a pass over the filled copies at most every
/// [`PASS_EVERY`], until the copies are gone.
fn check_loop(state: &Weak<Mutex<State>>) {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let start = Instant::now();
        let Some(st) = state.upgrade() else { return };
        let (all, written, named, cursor) = {
            let g = lock(&st);
            let all = jobs(&g);
            let named: Vec<bool> = all.iter().map(|j| g.entries.get(&j.id).and_then(|e| e.named).is_some_and(|t| t.elapsed() < NAMED_LATELY)).collect();
            (all, g.written.clone(), named, g.cursor)
        };
        // Asked of `mem` outside the state's lock, a few hundred at a time (each answer
        // holds `mem`'s lock).
        let maybe: Vec<bool> = match written.filter(|_| written_on()) {
            Some(w) => all.chunks(256).flat_map(|c| {
                let spans: Vec<(u64, u64)> = c.iter().map(|j| (j.address, j.address + j.bytes)).collect();
                let mut a = w(&spans);
                a.resize(c.len(), true);
                a
            }).collect(),
            None => vec![true; all.len()],
        };
        let budget = hash_cap().map(|mbps| mbps * 1_000_000 * PASS_EVERY.as_millis() as u64 / 1000);
        let pick = pick(&all, &maybe, &named, budget, cursor);
        let jobs: Vec<Job> = pick.jobs.iter().map(|&k| all[k]).collect();
        let (found, checked, bytes) = check(&jobs, &mut buf, &title_read);
        let view_bytes: u64 = jobs.iter().filter(|j| is_view(j.id)).map(|j| j.bytes).sum();
        {
            let mut g = lock(&st);
            g.counters.passes += 1;
            g.counters.unwritten += pick.unwritten.0;
            g.counters.unwritten_bytes += pick.unwritten.1;
            g.counters.capped += pick.capped.0;
            g.counters.capped_bytes += pick.capped.1;
            g.cursor = pick.cursor;
            g.counters.worker_checked += checked;
            g.counters.worker_bytes += bytes;
            g.counters.worker_view_bytes += view_bytes;
            g.counters.worker_ns += start.elapsed().as_nanos() as u64;
            g.counters.worker_changed += found.len() as u64;
            g.found.extend(found);
        }
        drop(st);
        std::thread::sleep(PASS_EVERY.saturating_sub(start.elapsed()).max(Duration::from_millis(1)));
    }
}

/// What a pass of the worker hashes ([`pick`]).
struct Pick {
    /// Indices into the pass's jobs.
    jobs: Vec<usize>,
    /// Left out, not written since the last pass: copies, bytes.
    unwritten: (u64, u64),
    /// Left out over the pass's bytes: copies, bytes.
    capped: (u64, u64),
    /// Where the next pass goes on.
    cursor: usize,
}

/// The jobs of a pass to hash: those `maybe` written, within `budget` bytes if any (those
/// `named` lately first, then the others in turn from `cursor`; a pass always takes at
/// least one).
fn pick(all: &[Job], maybe: &[bool], named: &[bool], budget: Option<u64>, cursor: usize) -> Pick {
    let mut out = Pick { jobs: Vec::new(), unwritten: (0, 0), capped: (0, 0), cursor: 0 };
    let mut wanted: Vec<usize> = Vec::new();
    for (k, j) in all.iter().enumerate() {
        if maybe.get(k).copied().unwrap_or(true) {
            wanted.push(k);
        } else {
            out.unwritten.0 += 1;
            out.unwritten.1 += j.bytes;
        }
    }
    let Some(budget) = budget else {
        out.jobs = wanted;
        return out;
    };
    let n = all.len().max(1);
    let start = cursor % n;
    // Named lately first, then the rest from the cursor round.
    let mut order: Vec<usize> = wanted.iter().copied().filter(|&k| named.get(k).copied().unwrap_or(false)).collect();
    let mut rest: Vec<usize> = wanted.iter().copied().filter(|&k| !named.get(k).copied().unwrap_or(false)).collect();
    rest.sort_by_key(|&k| (k + n - start) % n);
    order.extend(rest);
    let mut used = 0u64;
    let mut last = None;
    for k in order {
        let b = all[k].bytes;
        if !out.jobs.is_empty() && used + b > budget {
            out.capped.0 += 1;
            out.capped.1 += b;
            continue;
        }
        used += b;
        out.jobs.push(k);
        if !named.get(k).copied().unwrap_or(false) {
            last = Some(k);
        }
    }
    out.cursor = last.map_or(start, |k| k + 1);
    out
}

/// The filled copies for the worker to hash (not changing lately, not written on the
/// card).
fn jobs(g: &State) -> Vec<Job> {
    g.order
        .iter()
        .filter(|id| !g.hot.contains_key(id))
        .filter_map(|id| {
            let e = g.entries.get(id)?;
            let digest = e.digest.filter(|_| !e.on_card && !e.skip && e.bytes > 0)?;
            Some(Job { id: *id, address: e.desc.address, bytes: e.bytes, digest, fill_no: e.fill_no })
        })
        .collect()
}

/// One pass of the worker over `jobs`, reading with `read` into `buf`: the copies whose
/// bytes hash otherwise than their last fill (with that fill's number), and the copies and
/// bytes hashed. A copy whose bytes cannot be read now is skipped.
fn check(jobs: &[Job], buf: &mut Vec<u8>, read: &dyn Fn(u64, &mut [u8]) -> bool) -> (Vec<(ResourceId, u64)>, u64, u64) {
    let (mut found, mut checked, mut bytes) = (Vec::new(), 0, 0);
    for j in jobs {
        let Ok(n) = usize::try_from(j.bytes) else { continue };
        if buf.len() < n {
            buf.resize(n, 0);
        }
        let out = &mut buf[..n];
        if !read(j.address, out) {
            continue;
        }
        checked += 1;
        bytes += j.bytes;
        if digest(out) != j.digest {
            found.push((j.id, j.fill_no));
        }
    }
    (found, checked, bytes)
}

/// Texture `id`'s layout, its title bytes (read with `title`) and their hash; `None`
/// (counted) if it cannot be filled or its bytes cannot be read now. The bytes are read into a buffer from the
/// state's pool, handed over with them (a caller done with them gives the buffer back).
fn read(st: &mut State, id: ResourceId, title: &dyn Fn(u64, &mut [u8]) -> bool) -> Option<(Texture, Vec<u8>, u64)> {
    let e = st.entries.get_mut(&id)?;
    if e.layout.is_none() {
        match layout(&e.desc) {
            Ok(t) => e.layout = Some(t),
            Err(why) => {
                e.skip = true;
                let desc = e.desc;
                st.unsupported(why, &desc);
                return None;
            }
        }
    }
    let t = e.layout.clone()?;
    let n = usize::try_from(t.size).ok()?;
    let (address, filled) = (e.desc.address, e.digest.is_some());
    let start = Instant::now();
    let got = read_title(title, address, n, &mut st.pool);
    let d = got.as_deref().map(digest);
    st.counters.read_ns = st.counters.read_ns.saturating_add(ns_of(start.elapsed()));
    let (Some(bytes), Some(d)) = (got, d) else {
        st.counters.unread += 1;
        if st.unread.insert(id) {
            st.counters.unread_copies += 1;
            // Said for the first 32, with `mem`'s guard over its first page (a no-access
            // guard: bytes left on the card; none: not mapped, or mapped elsewhere).
            if st.counters.unread_copies <= 32 {
                let guard = vcs_mem::win::table::get(address);
                tracing::info!(id = id.0, address = format_args!("{address:#x}"), bytes = n, filled, ?guard, "a read-only texture's title bytes could not be read (tried again later, waiting longer each time)");
            }
        }
        return None;
    };
    st.counters.read_bytes += bytes.len() as u64;
    Some((t, bytes, d))
}

/// Records the fill of `res` from `bytes` (laid out as `t`), detiled into a region of
/// `ring` if it has room, else into an upload buffer of its own; where the bytes wait.
fn record(
    host: &D3d12Host,
    rec: &mut super::D3d12Rec,
    id: ResourceId,
    res: &ID3D12Resource,
    texture: &Texture,
    bytes: &[u8],
    ring: Option<&mut FillRing>,
) -> Result<Staged, &'static str> {
    let device = host.device();
    // SAFETY: a resource of ours.
    let d = unsafe { res.GetDesc() };
    let layout = &texture.planes[0].layout;
    let mips = u32::from(d.MipLevels.max(1));
    if layout.mips.len() as u32 != mips {
        return Err("a mip count other than the host copy's");
    }
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize.max(1)) };
    let n = mips * slices;
    let mut feet = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n as usize];
    let mut rows = vec![0u32; n as usize];
    let mut total = 0u64;
    // SAFETY: arrays of `n` entries each.
    unsafe {
        device.GetCopyableFootprints(&raw const d, 0, n, 0, Some(feet.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&raw mut total));
    }
    // The total the host gives ends at the last subresource's last row's bytes, not its
    // pitch: the detiling writes whole pitches, so the buffer runs to the last one's end.
    let end = feet
        .iter()
        .zip(&rows)
        .map(|(f, &r)| f.Offset + u64::from(f.Footprint.RowPitch) * u64::from(r) * u64::from(f.Footprint.Depth))
        .max()
        .unwrap_or(0);
    let total = total.max(end);
    let len = usize::try_from(total).map_err(|_| "too large")?;
    // A region of the ring (placed footprints start on 512 bytes), else a buffer of its own.
    let region = ring.and_then(|r| {
        let region = r.ring.alloc(total.max(256), u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)).ok()?;
        // Tagged with the list's fence whatever happens below (an untagged region would
        // hold the ring).
        r.recorded.push(region.id);
        Some((r.buffer.clone(), region.offset, r.mapped))
    });
    let (upload, base, p, staged) = if let Some((b, offset, mapped)) = region {
        // SAFETY: the region lies in the ring's mapping (its offset fits: the ring is
        // smaller than the address space).
        let p = unsafe { mapped.add(offset as usize) };
        (b, offset, p, Staged::Ring)
    } else {
        let b = buffer(device, total.max(256), D3D12_HEAP_TYPE_UPLOAD).map_err(|_| "no upload buffer")?;
        let mut p = std::ptr::null_mut();
        // SAFETY: an upload buffer of ours, mapped once and written before the copy runs.
        unsafe { b.Map(0, None, Some(&raw mut p)) }.map_err(|_| "no upload buffer")?;
        (b.clone(), 0, p.cast::<u8>(), Staged::Own(b))
    };
    // SAFETY: the region (or the buffer's mapping) is `total` bytes long, and no queue reads
    // it until the copy recorded here runs.
    let out = unsafe { std::slice::from_raw_parts_mut(p, len) };
    for i in 0..n {
        let (mip, slice) = (i % mips, i / mips);
        let f = feet[i as usize];
        let pitch = f.Footprint.RowPitch as usize;
        let depth_pitch = pitch * rows[i as usize] as usize;
        let at = usize::try_from(f.Offset).map_err(|_| "too large")?;
        let len = depth_pitch * f.Footprint.Depth as usize;
        let to = out.get_mut(at..at + len).ok_or("a host footprint past the upload")?;
        layout.detile(bytes, mip, slice, to, pitch, depth_pitch).map_err(|_| "a subresource the detiling refuses")?;
    }
    let barrier = |before: bool| match host.model() {
        BarrierModel::Legacy => HostBarrier::Transition {
            resource: id,
            sub: Sub::All,
            before: if before { Legacy::COMMON } else { Legacy::COPY_DEST },
            after: if before { Legacy::COPY_DEST } else { Legacy::COMMON },
        },
        BarrierModel::Enhanced => HostBarrier::Texture {
            resource: id,
            sub: Sub::All,
            sync_before: if before { Sync::NONE } else { Sync::COPY },
            sync_after: if before { Sync::COPY } else { Sync::NONE },
            access_before: if before { Access::NO_ACCESS } else { Access::COPY_DEST },
            access_after: if before { Access::COPY_DEST } else { Access::NO_ACCESS },
            layout_before: if before { Layout::Common } else { Layout::CopyDest },
            layout_after: if before { Layout::CopyDest } else { Layout::Common },
        },
    };
    host.barriers(rec, &[barrier(true)]);
    for (i, f) in feet.iter().enumerate() {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer; the resource outlives the list's run.
            pResource: unsafe { std::mem::transmute_copy(res) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above, for the upload buffer (kept until the copy has run).
            pResource: unsafe { std::mem::transmute_copy(&upload) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: base + f.Offset, ..*f } },
        };
        // SAFETY: an open list of ours; both locations are alive.
        unsafe { rec.list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None) };
    }
    host.barriers(rec, &[barrier(false)]);
    drop(upload);
    Ok(staged)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hash this one replaced (FNV-1a over 8-byte words), for the timing.
    fn fnv(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let (words, rest) = bytes.as_chunks::<8>();
        for w in words {
            h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(0x0100_0000_01b3);
        }
        for &b in rest {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
        (0..n).map(|_| rng.next() as u8).collect()
    }

    /// Identical bytes hash the same; a change of any one byte, at any place (in the
    /// 64-byte blocks, the words after them, the last bytes) and of any value, always
    /// hashes otherwise; so does a change of one whole 8-byte word.
    #[test]
    fn any_one_byte_or_word_changed_is_seen_and_equal_bytes_hash_equal() {
        let mut rng = Rng(0x5eed);
        for n in [0usize, 1, 7, 8, 63, 64, 65, 200, 4096 + 13] {
            let a = bytes(&mut rng, n);
            assert_eq!(digest(&a), digest(&a.clone()), "{n} bytes");
            let d = digest(&a);
            for at in 0..n {
                for flip in [1u8, 0x80, 0xff, (rng.next() as u8) | 1] {
                    let mut b = a.clone();
                    b[at] ^= flip;
                    assert_ne!(digest(&b), d, "{n} bytes, byte {at} ^ {flip:#x}");
                }
            }
            for w in 0..n / 8 {
                let mut b = a.clone();
                let x = rng.next() | 1;
                for (k, byte) in b[w * 8..w * 8 + 8].iter_mut().enumerate() {
                    *byte ^= (x >> (k * 8)) as u8;
                }
                if b != a {
                    assert_ne!(digest(&b), d, "{n} bytes, word {w}");
                }
            }
        }
    }

    /// Changes in several places at once, at random: none hashes as the original (the
    /// hash does not promise it, but 100,000 tries see no collision).
    #[test]
    fn random_changes_are_seen() {
        let mut rng = Rng(0xfeed);
        let a = bytes(&mut rng, 1 << 12);
        let d = digest(&a);
        for _ in 0..100_000 {
            let mut b = a.clone();
            for _ in 0..=(rng.next() % 4) {
                let at = (rng.next() % b.len() as u64) as usize;
                b[at] = b[at].wrapping_add(1 + (rng.next() % 255) as u8);
            }
            assert_ne!(digest(&b), d);
        }
    }

    /// The worker's pass: the copies whose bytes no longer hash as their last fill, with
    /// that fill's number; unreadable ones skipped; a buffer reused.
    #[test]
    fn a_pass_hands_over_the_changed_copies() {
        let mut rng = Rng(3);
        let mem: Vec<Vec<u8>> = (0..6).map(|i| bytes(&mut rng, 1000 + i * 333)).collect();
        let mut jobs: Vec<Job> = mem
            .iter()
            .enumerate()
            .map(|(i, m)| Job { id: ResourceId(i as u32), address: i as u64, bytes: m.len() as u64, digest: digest(m), fill_no: 7 + i as u64 })
            .collect();
        jobs[2].digest ^= 1;
        jobs[4].digest = 0;
        let read = |at: u64, out: &mut [u8]| {
            if at == 5 {
                return false;
            }
            out.copy_from_slice(&mem[at as usize]);
            true
        };
        let mut buf = Vec::new();
        let (found, checked, n) = check(&jobs, &mut buf, &read);
        assert_eq!(found, vec![(ResourceId(2), 9), (ResourceId(4), 11)]);
        assert_eq!(checked, 5);
        assert_eq!(n, mem[..5].iter().map(|m| m.len() as u64).sum::<u64>());
    }

    /// A copy whose bytes are not there is tried again less and less often, two one-byte
    /// reads a try (no buffer of its size), and is read whole within the longest wait once
    /// they are. Before, it was read whole before every submission.
    #[test]
    fn a_copy_that_cannot_be_read_waits_longer_each_time_and_is_read_once_it_can_be() {
        use std::cell::Cell;
        const N: usize = 4 << 20;
        let id = ResourceId(1);
        let (tries, largest, readable) = (Cell::new(0u32), Cell::new(0usize), Cell::new(false));
        let read = |_: u64, out: &mut [u8]| {
            largest.set(largest.get().max(out.len()));
            if out.len() == 1 {
                tries.set(tries.get() + 1);
            }
            readable.get()
        };
        let start = Instant::now();
        let mut retries = Retries::default();
        let mut pool = Vec::new();
        let mut len = 0;
        let mut fresh = Some(id);
        let mut read_at = None;
        // A submission every 10 ms for 12 s; the bytes appear at 8 s.
        for step in 0..1200u32 {
            let now = start + Duration::from_millis(u64::from(step) * 10);
            readable.set(now >= start + Duration::from_secs(8));
            let mut due: Vec<(ResourceId, Option<Duration>)> = fresh.take().map(|i| (i, None)).into_iter().collect();
            due.extend(retries.due(now).into_iter().map(|(i, w)| (i, Some(w))));
            for (i, last) in due {
                if let Some(b) = read_title(&read, 0x1000, N, &mut pool) {
                    len = b.len();
                    give_buffer(&mut pool, b);
                    read_at.get_or_insert(now);
                } else {
                    assert!(largest.get() <= 1, "no read of its size while its bytes are not there");
                    retries.failed(i, now, last);
                }
            }
        }
        let read_at = read_at.expect("read once its bytes are there");
        assert!(read_at <= start + Duration::from_secs(8) + RETRY_MOST + Duration::from_millis(10), "{:?}", read_at - start);
        // 50 ms doubling to 1.6 s: six tries in the first 3.15 s, then one each 1.6 s.
        assert!(tries.get() <= 2 * 12, "{} one-byte reads", tries.get());
        assert_eq!(len, N);
        assert_eq!(retries.len(), 0);
    }

    #[test]
    fn copies_of_image_views_are_counted_apart_from_the_title_textures() {
        let ro = ReadOnly::default();
        let desc = TitleResourceDesc { dimension: 3, width: 4, height: 4, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0, address: 0x1000 };
        for id in [ResourceId(5), ResourceId(super::super::VIEW_TEXTURES + 1), ResourceId(super::super::VIEW_TEXTURES + 2)] {
            ro.told(id, desc);
            ro.made(id);
        }
        let c = ro.counters();
        assert_eq!((c.made, c.view_made), (3, 2));
    }

    /// A released view copy is gone from every list: not hashed, not checked, not filled.
    #[test]
    fn a_retired_view_copy_is_gone_from_every_list() {
        let ro = ReadOnly::default();
        let desc = TitleResourceDesc { dimension: 3, width: 4, height: 4, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0, address: 0x1000 };
        let (a, b) = (ResourceId(super::super::VIEW_TEXTURES + 1), ResourceId(super::super::VIEW_TEXTURES + 2));
        for id in [a, b] {
            ro.told(id, desc);
            ro.made(id);
            let mut st = lock(&ro.0);
            let e = st.entries.get_mut(&id).expect("told");
            e.digest = Some(7);
            e.bytes = 64;
        }
        lock(&ro.0).hot.insert(b, HOT);
        ro.retire(b);
        assert_eq!(jobs(&lock(&ro.0)).iter().map(|j| j.id).collect::<Vec<_>>(), vec![a]);
        let st = lock(&ro.0);
        assert!(!st.entries.contains_key(&b) && !st.order.contains(&b) && !st.hot.contains_key(&b));
        assert_eq!(st.counters.retired, 1);
    }

    fn job(id: u32, bytes: u64) -> Job {
        Job { id: ResourceId(id), address: u64::from(id) << 20, bytes, digest: 0, fill_no: 1 }
    }

    /// A pass hashes only the copies `mem` says may have been written; with a cap, those a
    /// draw named lately first, then the others in turn, every copy within a few passes.
    #[test]
    fn a_pass_hashes_the_written_copies_and_the_named_first_under_the_cap() {
        let all: Vec<Job> = (0..10).map(|i| job(i, 100)).collect();
        let maybe: Vec<bool> = (0..10).map(|i| i != 3).collect();
        let none = vec![false; 10];
        let p = pick(&all, &maybe, &none, None, 0);
        assert_eq!(p.jobs, vec![0, 1, 2, 4, 5, 6, 7, 8, 9], "not written: left out");
        assert_eq!(p.unwritten, (1, 100));
        // A cap of 300 bytes: copy 7, named lately, first; then in turn from the cursor.
        let mut named = none.clone();
        named[7] = true;
        let p = pick(&all, &[true; 10], &named, Some(300), 0);
        assert_eq!(p.jobs, vec![7, 0, 1]);
        assert_eq!(p.capped, (7, 700));
        let mut seen: std::collections::HashSet<usize> = p.jobs.iter().copied().collect();
        let mut cursor = p.cursor;
        for _ in 0..4 {
            let p = pick(&all, &[true; 10], &named, Some(300), cursor);
            assert_eq!(p.jobs[0], 7, "the named one at every pass");
            seen.extend(p.jobs.iter().copied());
            cursor = p.cursor;
        }
        assert_eq!(seen.len(), 10, "every copy within a few passes");
        // A copy larger than the cap is still hashed when it comes first.
        let big = vec![job(1, 1000)];
        assert_eq!(pick(&big, &[true], &[false], Some(300), 0).jobs, vec![0]);
    }

    thread_local! {
        /// Told when this thread starts timing a wait for the state's lock.
        static WAITING: std::cell::RefCell<Option<std::sync::mpsc::Sender<Instant>>> = const { std::cell::RefCell::new(None) };
    }

    /// [`lock_for_title`] started timing its wait at `start` (tests that hold the lock
    /// meanwhile learn it here, instead of guessing how long a thread takes to get there).
    pub(super) fn waiting_from(start: Instant) {
        WAITING.with(|w| {
            if let Some(tx) = w.borrow().as_ref() {
                let _ = tx.send(start);
            }
        });
    }

    /// The lock is held as a fill holds it while a title thread asks for it: the wait
    /// counted covers at least the time from when the title thread began waiting to when
    /// the lock was let go. Synchronised on the title thread's own start, not on a sleep
    /// long enough for it to get there (under a loaded suite it did not).
    #[test]
    fn a_title_thread_waiting_for_a_fill_is_counted() {
        let ro = ReadOnly::default();
        let held = lock(&ro.0);
        let other = Arc::clone(&ro.0);
        let (tx, rx) = std::sync::mpsc::channel();
        let title = std::thread::spawn(move || {
            WAITING.with(|w| *w.borrow_mut() = Some(tx));
            let ro = ReadOnly(other, Mutex::default());
            let desc = TitleResourceDesc { dimension: 3, width: 4, height: 4, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0, address: 0x1000 };
            ro.told(ResourceId(1), desc);
            ro.forget(ResourceId(1));
        });
        // `told` has started timing (its `forget` comes only after the lock is let go).
        let began = rx.recv().expect("the title thread waits");
        std::thread::sleep(Duration::from_millis(5));
        let released = Instant::now();
        drop(held);
        title.join().expect("the title thread");
        let held_while_waiting = ns_of(released - began);
        let c = ro.counters();
        assert!(held_while_waiting > 0);
        assert!(c.title_wait_longest_ns >= held_while_waiting, "{c:?}, held {held_while_waiting} ns");
        assert!(c.title_wait_ns >= c.title_wait_longest_ns);
        assert_eq!(c.fill_calls, 0);
    }

    /// GB/s of the hash and of the one it replaced. Not a check: run it with
    /// `cargo test --release -p vcs-gpu-back --lib -- --ignored --nocapture hash_speed`.
    #[test]
    #[ignore = "a timing, printed"]
    fn hash_speed() {
        let mut rng = Rng(9);
        for (size, times) in [(64usize << 20, 10u32), (1 << 20, 640)] {
            let a = bytes(&mut rng, size);
            for (name, f) in [("fnv, one lane (before)", fnv as fn(&[u8]) -> u64), ("eight lanes (now)", digest)] {
                let start = Instant::now();
                let mut x = 0u64;
                for _ in 0..times {
                    x = x.wrapping_add(f(std::hint::black_box(&a)));
                }
                let s = start.elapsed().as_secs_f64();
                println!("{name}, {} MiB: {:.1} GB/s ({x:#x})", size >> 20, f64::from(times) * a.len() as f64 / s / 1e9);
            }
        }
    }

    /// A read's buffer given back is the one the next read of that size gets (no fresh
    /// zeroed allocation per read: a video's planes are read at every submission), a
    /// larger kept buffer serves a smaller read, and the pool keeps at most `POOL`.
    #[test]
    fn read_buffers_are_used_again() {
        let mut pool = Vec::new();
        let first = take_buffer(&mut pool, 4096);
        assert_eq!(first.len(), 4096);
        let at = first.as_ptr();
        give_buffer(&mut pool, first);
        let again = take_buffer(&mut pool, 4096);
        assert_eq!(again.as_ptr(), at, "the same buffer, not a new allocation");
        give_buffer(&mut pool, again);
        let smaller = take_buffer(&mut pool, 1000);
        assert_eq!((smaller.len(), smaller.as_ptr()), (1000, at));
        assert!(pool.is_empty());
        for _ in 0..POOL + 5 {
            give_buffer(&mut pool, vec![0u8; 16]);
        }
        assert_eq!(pool.len(), POOL);
    }

    #[test]
    fn all_zero_sees_any_byte_that_is_not() {
        assert!(all_zero(&[]) && all_zero(&[0; 13]) && all_zero(&[0; 64]));
        for len in [1usize, 7, 8, 9, 64, 67] {
            for at in 0..len {
                let mut b = vec![0u8; len];
                b[at] = 1;
                assert!(!all_zero(&b), "byte {at} of {len}");
            }
        }
    }

    #[test]
    fn a_probe_sees_a_whole_write_and_reads_only_inside_the_copy() {
        let mem = std::cell::RefCell::new(vec![0u8; 4096 + 12]);
        let reads = std::cell::RefCell::new(Vec::new());
        let read = |at: u64, out: &mut [u8]| {
            reads.borrow_mut().push(at);
            let at = usize::try_from(at - 0x1000).expect("inside");
            out.copy_from_slice(&mem.borrow()[at..at + out.len()]);
            true
        };
        let bytes = mem.borrow().len() as u64;
        assert!(!probe(0x1000, bytes, &read), "all zero");
        let r = reads.borrow().clone();
        assert_eq!((r.len() as u64, r[0], r.iter().all(|a| a % 8 == 0 && a + 8 <= 0x1000 + bytes)), (PROBES, 0x1000, true), "{r:x?}");
        // A frame decoded into it: every word written.
        mem.borrow_mut().fill(16);
        assert!(probe(0x1000, bytes, &read));
        // Too small to hold a word, or unreadable: not seen.
        assert!(!probe(0x1000, 7, &read) && !probe(0x1000, bytes, &|_, _| false));
    }
}

/// The choice of the copies to probe, and how often they are probed.
#[cfg(test)]
mod probe_cost_tests {
    use super::*;

    /// The walk [`to_probe`] replaced: every copy made, in order.
    fn walk(st: &State, todo: &[ResourceId]) -> Vec<(ResourceId, u64, u64)> {
        st.order
            .iter()
            .filter(|id| !st.hot.contains_key(id))
            .filter_map(|id| st.entries.get(id).filter(|e| e.zero && !e.on_card && !e.skip).map(|e| (*id, e.desc.address, e.bytes)))
            .filter(|z| !todo.contains(&z.0))
            .collect()
    }

    struct Gen(u64);
    impl Gen {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// Copies made, filled zero or not, made hot, written on the card, released and made
    /// again, some being filled: the copies probed are the walk's, in the walk's order.
    #[test]
    fn the_copies_probed_are_the_walks_in_its_order() {
        let ro = ReadOnly::default();
        let mut g = Gen(0x2545_f491_4f6c_dd1d);
        let mut next = 1u32;
        let mut live: Vec<ResourceId> = Vec::new();
        for round in 0..3000 {
            match g.below(6) {
                0 | 1 => {
                    let id = ResourceId(next);
                    next += 1;
                    let desc = TitleResourceDesc { dimension: 3, width: 4, height: 4, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0, address: u64::from(id.0) << 16 };
                    ro.told(id, desc);
                    ro.made(id);
                    live.push(id);
                }
                2 if !live.is_empty() => {
                    let id = live.swap_remove(g.below(live.len() as u64) as usize);
                    ro.forget(id);
                }
                _ if !live.is_empty() => {
                    let id = live[g.below(live.len() as u64) as usize];
                    let mut st = lock(&ro.0);
                    match g.below(4) {
                        0 => {
                            st.hot.insert(id, HOT);
                        }
                        1 => {
                            st.hot.remove(&id);
                        }
                        2 => st.entries.get_mut(&id).unwrap().on_card = g.below(4) == 0,
                        _ => {
                            st.entries.get_mut(&id).unwrap().bytes = 64 + g.below(64);
                            let zero = g.below(2) == 0;
                            st.set_zero(id, zero);
                        }
                    }
                }
                _ => {}
            }
            let st = lock(&ro.0);
            let filling: Vec<ResourceId> = live.iter().copied().filter(|_| g.below(5) == 0).collect();
            let set = filling.iter().copied().collect();
            assert_eq!(to_probe(&st, &set), walk(&st, &filling), "round {round}");
        }
    }

    /// The probes run once after each present.
    #[test]
    fn the_probes_run_once_after_each_present() {
        let mut st = State::default();
        assert!(st.probe_round(), "the first submission");
        assert!(!st.probe_round() && !st.probe_round());
        presented(&mut st);
        assert!(st.probe_round(), "the first after a present");
        assert!(!st.probe_round());
        assert_eq!((st.counters.frames, st.counters.probe_rounds_skipped), (1, 3));
    }
}

/// The checks before a submission left out where `mem` saw no write
/// (module documentation), against a fake title memory that records writes as
/// `mem` does (per page, given once to the one who asks).
#[cfg(test)]
mod skip_tests {
    use super::*;
    use std::collections::{BTreeSet, HashMap};

    const PAGE: u64 = 4096;
    const BASE: u64 = 0x10_0000;

    /// Title bytes from `BASE`, the pages written since the fills last asked, and the bytes
    /// read whole (not the one-byte tries).
    #[derive(Default)]
    struct Fake {
        bytes: Vec<u8>,
        seen: BTreeSet<u64>,
        read: u64,
    }

    fn write(m: &Mutex<Fake>, at: u64, data: &[u8]) {
        let mut f = lock(m);
        let o = (at - BASE) as usize;
        f.bytes[o..o + data.len()].copy_from_slice(data);
        for p in at / PAGE..=(at + data.len() as u64 - 1) / PAGE {
            f.seen.remove(&p);
        }
    }

    fn read_fake(m: &Mutex<Fake>, at: u64, out: &mut [u8]) -> bool {
        let mut f = lock(m);
        let Some(o) = at.checked_sub(BASE).map(|o| o as usize).filter(|o| o + out.len() <= f.bytes.len()) else { return false };
        out.copy_from_slice(&f.bytes[o..o + out.len()]);
        if out.len() > 1 {
            f.read += out.len() as u64;
        }
        true
    }

    /// `mem`'s answer: the pages of each span not seen since the last question, clipped.
    fn written(m: &Arc<Mutex<Fake>>) -> Arc<WrittenSpans> {
        let m = Arc::clone(m);
        Arc::new(move |spans: &[(u64, u64)]| {
            let mut f = lock(&m);
            spans
                .iter()
                .map(|&(s, e)| {
                    let mut out: Vec<(u64, u64)> = Vec::new();
                    for p in s / PAGE..e.div_ceil(PAGE) {
                        if f.seen.insert(p) {
                            out.push(((p * PAGE).max(s), ((p + 1) * PAGE).min(e)));
                        }
                    }
                    Some(merge(out))
                })
                .collect()
        })
    }

    fn desc(address: u64) -> TitleResourceDesc {
        TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 1, address }
    }

    fn size() -> u64 {
        layout(&desc(BASE)).expect("a linear texture").size
    }

    /// A copy made (as [`ReadOnly::made`], without its worker: the tests hand over
    /// what it would find).
    fn make(ro: &ReadOnly, id: ResourceId, address: u64) {
        ro.told(id, desc(address));
        let mut st = lock(&ro.0);
        let seq = st.made_seq;
        let e = st.entries.get_mut(&id).expect("told");
        e.made = true;
        e.seq = seq;
        st.made_seq += 1;
        st.order.push(id);
        st.fresh.push(id);
    }

    /// One submission's fills as [`ReadOnly::fill_locked`] makes them, the card's copies
    /// kept in `card`.
    fn submit(ro: &ReadOnly, m: &Mutex<Fake>, card: &mut HashMap<ResourceId, Vec<u8>>) {
        let asked = ask(&ro.0);
        let mut st = lock(&ro.0);
        let todo = gather(&mut st, Instant::now(), &|a, o| read_fake(m, a, o), asked.as_ref());
        for (id, _, bytes, d, again) in todo {
            filled(&mut st, id, d, bytes.len() as u64, all_zero(&bytes), again, HostQueueId(0));
            card.insert(id, bytes);
        }
    }

    /// The worker found copy `id` changed.
    fn hand_over(ro: &ReadOnly, id: ResourceId) {
        let mut st = lock(&ro.0);
        let n = st.entries[&id].fill_no;
        st.found.push((id, n));
    }

    fn setup(n: usize, with_written: bool) -> (ReadOnly, Arc<Mutex<Fake>>) {
        let m = Arc::new(Mutex::new(Fake { bytes: (0..n).map(|i| (i % 251) as u8 + 1).collect(), ..Fake::default() }));
        let ro = ReadOnly::default();
        if with_written {
            ro.set_refill_written(written(&m));
        }
        (ro, m)
    }

    #[test]
    fn an_unwritten_hot_copy_is_not_read_again_and_a_written_one_is_filled_again() {
        let n = size();
        let (ro, m) = setup(n as usize * 2, true);
        let id = ResourceId(1);
        make(&ro, id, BASE);
        let mut card = HashMap::new();
        submit(&ro, &m, &mut card);
        assert_eq!(lock(&m).read, n, "the first fill reads it");
        // Written, found by the worker: read, filled again, hot.
        write(&m, BASE + 100, &[0xaa; 8]);
        hand_over(&ro, id);
        submit(&ro, &m, &mut card);
        assert_eq!(lock(&m).read, 2 * n);
        assert_eq!(ro.counters().refills, 1);
        assert!(lock(&ro.0).hot.contains_key(&id));
        // Not written since: not read, counted as a check unchanged.
        for k in 1..=3 {
            submit(&ro, &m, &mut card);
            assert_eq!(lock(&m).read, 2 * n, "submission {k}: not read again");
            assert_eq!(lock(&ro.0).hot[&id], HOT - k);
        }
        let c = ro.counters();
        assert_eq!((c.skipped_unwritten, c.skipped_unwritten_bytes, c.refills), (3, 3 * n, 1));
        // Written again: read, filled again with the new bytes.
        write(&m, BASE + n - 8, &[0x55; 8]);
        submit(&ro, &m, &mut card);
        assert_eq!(lock(&m).read, 3 * n);
        assert_eq!(ro.counters().refills, 2);
        assert_eq!(card[&id], lock(&m).bytes[..n as usize]);
        // Handed over again by the worker though unwritten (its read came before the last
        // one here): not read.
        hand_over(&ro, id);
        submit(&ro, &m, &mut card);
        assert_eq!(lock(&m).read, 3 * n);
        assert_eq!(ro.counters().skipped_unwritten, 5, "the hot check and the hand-over");
    }

    /// Copies that share bytes: a write given to one's question is seen by the other's
    /// later check (the log), not lost.
    #[test]
    fn a_write_given_for_one_copy_is_not_lost_for_another_on_the_same_bytes() {
        let n = size();
        let (ro, m) = setup(n as usize * 2, true);
        let (a, b) = (ResourceId(1), ResourceId(2));
        make(&ro, a, BASE);
        make(&ro, b, BASE + n / 2);
        let mut card = HashMap::new();
        submit(&ro, &m, &mut card);
        // Both made hot and recorded.
        write(&m, BASE + n / 2, &[9; 8]);
        hand_over(&ro, a);
        hand_over(&ro, b);
        submit(&ro, &m, &mut card);
        // `a` cools down and leaves the hot set; `b` stays.
        lock(&ro.0).hot.remove(&a);
        lock(&ro.0).hot.insert(b, HOT);
        // A write in the shared bytes, given to `b`'s question only.
        write(&m, BASE + n - 16, &[7; 8]);
        submit(&ro, &m, &mut card);
        assert_eq!(card[&b], lock(&m).bytes[(n / 2) as usize..(n / 2 + n) as usize]);
        // The worker finds `a` changed: `mem` gives no write now, the log has it.
        let before = lock(&m).read;
        hand_over(&ro, a);
        submit(&ro, &m, &mut card);
        assert_eq!(lock(&m).read, before + n, "read again");
        assert_eq!(card[&a], lock(&m).bytes[..n as usize]);
    }

    /// Random writes, hand-overs and copies sharing bytes: what the card holds after each
    /// submission is the same with the checks left out as without, with fewer bytes read.
    #[test]
    fn the_card_holds_the_same_with_and_without_the_skip() {
        let n = size();
        let total = (n * 4) as usize;
        let (on, mon) = setup(total, true);
        let (off, moff) = setup(total, false);
        let ids: Vec<(ResourceId, u64)> = (0..6).map(|i| (ResourceId(i + 1), BASE + u64::from(i) * n / 2)).collect();
        for &(id, at) in &ids {
            make(&on, id, at);
            make(&off, id, at);
        }
        let (mut con, mut coff) = (HashMap::new(), HashMap::new());
        let mut x = 0x9e37_79b9_u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for step in 0..400 {
            match next() % 4 {
                0 => {
                    let at = BASE + next() % (total as u64 - 8);
                    let v = (next() as u8) | 1;
                    write(&mon, at, &[v; 8]);
                    write(&moff, at, &[v; 8]);
                }
                1 => {
                    let id = ids[(next() % ids.len() as u64) as usize].0;
                    hand_over(&on, id);
                    hand_over(&off, id);
                }
                _ => {}
            }
            submit(&on, &mon, &mut con);
            submit(&off, &moff, &mut coff);
            assert_eq!(con, coff, "step {step}");
            let (hon, hoff) = (lock(&on.0).hot.clone(), lock(&off.0).hot.clone());
            assert_eq!(hon, hoff, "step {step}");
        }
        let (a, b) = (on.counters(), off.counters());
        assert_eq!((a.fills, a.refills), (b.fills, b.refills));
        assert!(a.skipped_unwritten > 0 && lock(&mon).read < lock(&moff).read, "{} vs {} bytes read", lock(&mon).read, lock(&moff).read);
        assert_eq!(a.read_bytes, lock(&mon).read);
    }

    #[test]
    fn spans_merge_when_they_overlap_or_touch() {
        assert_eq!(merge(vec![(10, 20), (0, 5), (5, 7), (15, 30), (40, 40), (31, 32)]), vec![(0, 7), (10, 30), (31, 32)]);
    }
}
