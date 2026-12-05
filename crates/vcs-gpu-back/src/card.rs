//! `mem`'s card side on Direct3D 12 ([`D3d12Card`]): the title's GPU addresses mirrored on
//! the card.
//!
//! **One buffer over the title's graphics window.** The card's copy of title memory is a
//! reserved (tiled) buffer as long as the window the title places graphics memory in, so
//! a title address is a fixed offset in it ([`CardShared::gpu_address`]): the encoder
//! binds root views, vertex, index and constant buffers at `base + (address - window
//! start)` when it records, without asking where the bytes are. Nothing is behind the
//! buffer at first (the window is far larger than the card's memory); its 64 KiB tiles are
//! mapped from heaps of 64 MiB as submissions reach them, so only pages the title committed
//! and the card uses take card memory ([`CardShared::mapped_bytes`], logged every 5 s by
//! the core).
//!
//! **Aliasing.** The console maps one physical page at several addresses. The card keeps
//! one tile per physical page, and maps every address tile that shows the page to it: a
//! write through one view is read through the others, as on the console. Private memory
//! (never aliased) is keyed by its address tile, so allocations smaller than a tile that
//! share one share its tile. A view of a section or of physical pages whose address and
//! offset are not equal modulo 64 KiB cannot be shown by tiles: it is not mapped, and
//! counted ([`CardCounters::misaligned`]).
//!
//! **Views and copies: view buffers.** A buffer view's bytes, and a copy's, must lie
//! within 4 GiB of their resource's start: the runtime checks views in 32 bits (the debug
//! layer removes the device for one past it), and the RTX 4090 drops a copy's bytes past
//! it without an error. Root views and vertex, index and constant buffers take an address
//! and are not bound by it. So views and copies past the window's first 2 GiB go through
//! view buffers ([`CardShared::view_buffer`]): reserved buffers of [`VIEW_BYTES`], one
//! every [`VIEW_STEP`] of the window, whose tiles are mapped to the same card tiles as the
//! window buffer's. They are made as the tiles they cover are first shown, or a view is
//! asked for there.
//!
//! **Order.** Tile mappings change on a queue of the card's own ([`CardSpace::map_on`]),
//! before the submission's uploads. Fresh mappings (an address tile that showed nothing)
//! go at once; unmappings and changes wait on the card for the work every queue has in
//! flight, which may still use the tiles. Every queue waits for the last mappings before
//! running more. A dropped tile is not given out again before its unmapping is on the
//! card's queue. Uploads (staged by `mem`, copied by the host from its upload ring) and the
//! copies out run in lists of their own, ahead of and after the segment: the buffer is
//! title memory, in one state between calls.
//!
//! **Landing only what changed.** For each submission that writes title memory, the card
//! copies the bytes it may write to a readback buffer before the submission (after its
//! uploads) and after it; [`CardMemory::changed`] compares the two, so `mem` lands only
//! the bytes the card wrote, and the title's stores to the others, made while the
//! submission was in flight, stay. Labels are values the card side keeps: their bytes are
//! the value, landed whole.
//!
//! **Or finding them on the card** (`VCSTORE_CARD_DIFF`, off: being measured; [`diff`]):
//! the copy before goes to a buffer on the card, and a compute pass after the submission
//! compares it with the bytes there and appends only the changed 64-byte chunks, with a
//! byte mask, to a buffer in CPU memory. The same bytes land; what crosses the bus and
//! what the CPU reads is what changed, not every byte the submission may write. A
//! submission whose copies are recorded on a copy queue's list (no compute there) takes
//! the copies out.
//!
//! **Or by 64 KiB pieces** (`VCSTORE_CARD_PIECES`, off: being measured; [`pieces`]): a
//! compute pass hashes each 64 KiB tile holding declared bytes before the submission and
//! after it; only the tiles whose hash changed come back, and are compared on the CPU as
//! above. The bytes before come from the CPU's memory of the tile when the card's hash
//! matches it, else from a copy on the card made by the same pass (never across the bus
//! unless the tile changed). Takes precedence over `VCSTORE_CARD_DIFF`.
//!
//! **Large writes always go by pieces** ([`pieces::large`]): a submission that may write
//! 16 MiB or more through one range, or more in all than is copied out, is hashed by
//! pieces whatever the switches say, in batches of [`pieces::MAX`] pieces, up to
//! [`pieces::MOST`]. A program's buffer is declared whole (it may store anywhere in it)
//! and can be hundreds of MiB of which a submission changes little: copied out twice it
//! would not fit, and nothing of the submission would land.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use vcs_mem::{Backing, CardMemory, CardSubmission, Fence, MemError, PAGE_64K, PhysSpan, Span};
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::d3d12::{CardSpace, buffer, wait_fence};
use crate::directory::{D3d12Directory, DirectoryBinding};
use crate::tables::{D3d12Strides, StrideSource};
use crate::mem_bridge::lock;

pub mod diff;
pub mod pieces;

/// Bytes of a tile.
pub const TILE: u64 = PAGE_64K;
/// Tiles per heap (64 MiB).
pub const TILES_PER_HEAP: u32 = 1024;
/// How long a landing waits for a submission's copies out before refusing.
const WAIT: Duration = Duration::from_secs(10);
/// Readback buffers kept for reuse.
const POOL: usize = 32;
/// Bytes of baselines, and of records, kept for reuse (a large write's are hundreds of
/// MiB each).
const POOL_BYTES: u64 = 2 << 30;
/// Bytes of a view buffer: a buffer view's bytes must end within 4 GiB of its resource's
/// start (the runtime checks views in 32 bits; the debug layer removes the device for one
/// past it, and without it the card would read elsewhere).
pub const VIEW_BYTES: u64 = 3 << 30;
/// A view buffer starts every this many bytes of the window: a view of up to
/// `VIEW_BYTES - VIEW_STEP` bytes always fits in the one its start falls in.
pub const VIEW_STEP: u64 = 1 << 30;
/// Bytes a submission's writes may take to be copied out (twice that in readback).
const MAX_COPIED_OUT: u64 = 256 << 20;
/// Tiles whose bytes the card side remembers for [`pieces`] (256 MiB).
pub const KNOWN_MAX: usize = 4096;

/// What a card tile holds the card's copy of.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Key {
    /// Private memory, by its address tile.
    Private(u64),
    /// A physical page of a section or of the physical pages, by its number.
    Page(Backing, u64),
}

/// How the card side finds what a submission wrote ([`CardShared::with_mode`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compare {
    /// Copied out before and after, compared on the CPU.
    Copy,
    /// Compared on the card by 64-byte chunks (`VCSTORE_CARD_DIFF`, [`diff`]).
    Diff,
    /// Hashed on the card by 64 KiB pieces (`VCSTORE_CARD_PIECES`, [`pieces`]).
    Pieces,
}

/// A reserved buffer over part of the window, for views ([`CardShared::view_buffer`]).
struct ViewBuffer {
    buffer: ID3D12Resource,
}

/// `n` bytes from window offset `off`, cut so they lie in the one buffer
/// [`CardShared::target`] picks for `off`.
fn cap(off: u64, n: u64) -> u64 {
    let end = if off < VIEW_BYTES - VIEW_STEP { VIEW_BYTES - VIEW_STEP } else { off / VIEW_STEP * VIEW_STEP + VIEW_BYTES };
    n.min(end - off)
}

/// The window's tiles view buffer `k` shows: `[lo, hi)`, counted from the window's first.
fn view_tiles(k: u64, window: Span) -> (u64, u64) {
    let lo = k * VIEW_STEP / TILE;
    (lo, (lo + VIEW_BYTES / TILE).min(window.len() / TILE))
}

/// A card tile and the address tiles mapped to it.
struct Tile {
    id: u32,
    vas: BTreeSet<u64>,
    /// The private allocations it holds bytes of ([`Key::Private`]).
    owners: BTreeSet<u64>,
}

/// A readback buffer, mapped for its life.
struct Readback {
    buffer: ID3D12Resource,
    size: u64,
    mapped: *const u8,
}

/// A buffer in CPU memory the card writes (unordered access), mapped for its life: the
/// records of [`diff`].
struct Shared {
    buffer: ID3D12Resource,
    size: u64,
    mapped: *mut u8,
}

/// A card buffer: the baseline of [`diff`].
struct Baseline {
    buffer: ID3D12Resource,
    size: u64,
}

/// Where a submission's writes are brought back.
enum Back {
    /// Copied out before and after, compared on the CPU.
    Copy(Readback),
    /// Compared on the card ([`diff`]).
    Diff(Diffed),
    /// Hashed by 64 KiB pieces on the card ([`pieces`]), in batches whose pieces follow
    /// one another in the window ([`pieces::Layout::batches`]).
    Pieces(Vec<Pieced>),
}

/// The findings of a plan's batches, once every one was read.
fn views(batches: &[Pieced]) -> Option<pieces::Views<'_>> {
    batches.iter().map(Pieced::view).collect::<Option<Vec<_>>>().map(pieces::Views)
}

/// A submission hashed by pieces on the card.
struct Pieced {
    base: Baseline,
    results: Shared,
    layout: pieces::Layout,
    /// The bytes the CPU held for each piece when the pass was recorded.
    known: Vec<Option<Arc<[u8]>>>,
    /// What the pass found, read once the copies out ran.
    states: Option<Vec<pieces::State>>,
}

impl Pieced {
    /// The pass's findings over its results, once read.
    fn view(&self) -> Option<pieces::View<'_>> {
        // SAFETY: the results are mapped for their life, `size` bytes long, and the card
        // finished writing them (the caller waited for the copies out).
        let results = unsafe { std::slice::from_raw_parts(self.results.mapped.cast_const(), self.results.size as usize) };
        Some(pieces::View { layout: &self.layout, states: self.states.as_deref()?, results, known: &self.known })
    }
}

/// A tile's bytes the CPU holds for [`pieces`]: as a submission left them, with the card's
/// hash of them.
struct Known {
    hash: [u32; 4],
    bytes: Arc<[u8]>,
    /// When last used (for dropping the oldest).
    used: u64,
}

/// A submission compared on the card.
struct Diffed {
    base: Baseline,
    records: Shared,
    layout: diff::Layout,
    /// The changed chunks of each target, read once the copies out ran.
    chunks: Option<Vec<Vec<diff::Chunk>>>,
}

/// The compute pass of [`diff`].
struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// A write target of a submission: its bytes as they were before (`at`) and after
/// (`at + half`), and the parts the card holds (offset in the target, length, offset in
/// the window buffer).
struct Target {
    phys: PhysSpan,
    at: u64,
    pieces: Vec<(u64, u64, u64)>,
}

/// What the card does for one submission.
struct Plan {
    targets: Vec<Target>,
    labels: Vec<(PhysSpan, u64)>,
    back: Option<Back>,
    /// Bytes of each half of a [`Back::Copy`]'s readback.
    half: u64,
    /// The call its copies out ran in, once executed.
    done: Option<(ID3D12Fence, u64)>,
    /// To be compared on the card: its buffers are taken when its copies before are
    /// recorded (on a copy queue's list, it is copied out instead).
    wants_diff: bool,
    /// To be hashed by pieces on the card: as `wants_diff`.
    wants_pieces: bool,
    /// Its writes were not brought back ([`CardShared::not_brought_back`]): what it
    /// changed is not known ([`CardMemory::changes_known`]).
    unlanded: bool,
}

#[derive(Default)]
#[expect(clippy::struct_excessive_bools, reason = "three said-once flags and one overflow mark, each independent")]
struct State {
    heaps: Vec<ID3D12Heap>,
    free: Vec<u32>,
    made: u32,
    tiles: HashMap<Key, Tile>,
    /// Address tile (absolute, address / 64 KiB) to what it shows.
    va: HashMap<u64, Key>,
    /// Private allocation to the address of its byte 0.
    private_base: HashMap<u64, u64>,
    /// Tiles of each backing, for forgetting.
    private_tiles: HashMap<u64, BTreeSet<u64>>,
    pages: HashMap<Backing, BTreeSet<u64>>,
    /// Mapping changes not made yet: address tile, card tile (`None`: unmapped).
    pending: HashMap<u64, Option<u32>>,
    /// What each address tile shows as far as the card's queue was told (mappings sent
    /// to it, whether it has made them yet or not): what tells a fresh mapping from a
    /// change ([`split`]).
    on_card: HashMap<u64, u32>,
    /// Card tiles dropped since the last [`CardSpace::map_on`]: not free again until
    /// their unmapping is on the card's queue (a fresh mapping, sent at once, must not
    /// give one to new work while the old addresses' unmapping still waits for work in
    /// flight that uses it).
    quarantine: Vec<u32>,
    /// The card fence value every queue waits for before running more: the last
    /// mappings sent (fresh ones or changes; unmappings alone need no wait).
    need: u64,
    /// The card fence value each host queue last waited for, by queue (its pointer).
    waited: HashMap<usize, u64>,
    plans: HashMap<u64, Plan>,
    /// View buffers by index ([`CardShared::view_buffer`]).
    views: HashMap<u64, ViewBuffer>,
    pool: Vec<Readback>,
    /// Kept for reuse by [`diff`]: baselines and records.
    bases: Vec<Baseline>,
    records: Vec<Shared>,
    /// Tiles' bytes as submissions left them, by window offset ([`pieces`]).
    known: HashMap<u64, Known>,
    stamp: u64,
    said_misaligned: bool,
    said_full: bool,
    said_unlanded: bool,
    /// Address tiles that stopped showing what they showed, or could not be shown, since
    /// the last [`CardMemory::take_displaced`]; `displaced_lost`: more than
    /// [`DISPLACED_MOST`] were, and which is no longer known.
    displaced: Vec<u64>,
    displaced_lost: bool,
}

/// Address tiles [`State::displaced`] keeps before it gives up naming them.
const DISPLACED_MOST: usize = 1 << 16;

impl State {
    /// Address tile `va` no longer shows what it showed (or could not be shown).
    fn displace(&mut self, va: u64) {
        if self.displaced.len() >= DISPLACED_MOST {
            self.displaced.clear();
            self.displaced_lost = true;
        }
        self.displaced.push(va);
    }
}

/// What the card side counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardCounters {
    /// Card bytes mapped now.
    pub mapped: u64,
    /// Tile mapping calls made.
    pub map_calls: u64,
    /// Views outside the window (not on the card).
    pub outside: u64,
    /// Views of sections or pages whose address and offset differ modulo 64 KiB.
    pub misaligned: u64,
    /// Address tiles that showed one thing and were mapped to another.
    pub remapped: u64,
    /// Bytes copied out (before and after).
    pub read_back: u64,
    /// Landings that found their copies not run in time.
    pub late: u64,
    /// Bytes submissions wrote that were not copied out, so did not land.
    pub unlanded: u64,
    /// Mapping batches with unmappings or changes that waited on the card for the work
    /// queues had in flight (fresh mappings go at once).
    pub remaps_waited: u64,
    /// Mapping batches with unmappings or changes where a queue's work was waited for
    /// only up to a fence wait not met yet (its signal may come after the mappings: waiting past it could
    /// hang every queue).
    pub remaps_bounded: u64,
    /// Bytes compared on the card (`VCSTORE_CARD_DIFF`); what they brought back is in
    /// `read_back`.
    pub compared: u64,
    /// Pieces hashed on the card (`VCSTORE_CARD_PIECES`), once per submission.
    pub pieces_hashed: u64,
    /// Pieces a submission changed (brought back).
    pub pieces_changed: u64,
    /// Bytes the pieces brought back (also in `read_back`).
    pub pieces_read: u64,
    /// Nanoseconds the CPU spent reading and comparing pieces.
    pub pieces_ns: u64,
}

/// The card side shared by `mem` (through [`D3d12Card`]), the host ([`CardSpace`]) and
/// the encoder ([`CardShared::gpu_address`]).
pub struct CardShared {
    device: ID3D12Device,
    window: Span,
    buffer: ID3D12Resource,
    gpu_base: u64,
    state: Mutex<State>,
    cv: Condvar,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: Mutex<u64>,
    mapped: AtomicU64,
    map_calls: AtomicU64,
    outside: AtomicU64,
    misaligned: AtomicU64,
    remapped: AtomicU64,
    read_back: AtomicU64,
    late: AtomicU64,
    unlanded: AtomicU64,
    remaps_waited: AtomicU64,
    remaps_bounded: AtomicU64,
    /// The directory of title memory by address ([`crate::directory`]), once attached.
    directory: Mutex<Option<D3d12Directory>>,
    /// View buffers made so far, and how many the directory was last brought up to
    /// (`u64::MAX` once attached, until its first upload).
    views_made: AtomicU64,
    directory_seen: AtomicU64,
    /// The table of strides ([`crate::tables`]), once attached.
    strides: Mutex<Option<D3d12Strides>>,
    /// The card fence value after the host tables' last upload (0: none).
    tables_done: AtomicU64,
    compared: AtomicU64,
    /// The pass that compares writes on the card, with `VCSTORE_CARD_DIFF`.
    pass: Option<Pass>,
    /// The pass that hashes writes by pieces on the card: for large writes
    /// ([`pieces::large`]), and for every write with `VCSTORE_CARD_PIECES`.
    pieces: Option<Pass>,
    /// Every write is hashed by pieces (`VCSTORE_CARD_PIECES`).
    all_pieces: bool,
    /// A write of this many bytes or more makes its submission a large one
    /// ([`pieces::LARGE`]), and the pieces of one batch ([`pieces::MAX`]): lowered by
    /// tests, whose writes are small.
    large_from: AtomicU64,
    batch: AtomicU64,
    pieces_hashed: AtomicU64,
    pieces_changed: AtomicU64,
    pieces_read: AtomicU64,
    pieces_ns: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; readback pointers are read only after the
// card has finished writing them, under the state's mutex.
unsafe impl Send for CardShared {}
// SAFETY: as above.
unsafe impl Sync for CardShared {}

fn card_error(what: &'static str) -> impl Fn(windows::core::Error) -> String {
    move |e| {
        crate::removed::check(what, e.code().0);
        format!("{what}: {e}")
    }
}

impl CardShared {
    /// The card side over title addresses `window` (both ends 64 KiB aligned).
    ///
    /// # Errors
    /// If the card has no tiled resources of tier 2 (unmapped tiles must read zero), or
    /// the buffer, the queue or the fence cannot be made.
    pub fn new(device: &ID3D12Device, window: Span) -> Result<Arc<Self>, String> {
        // VCSTORE_CARD_DIFF=1 (off by default, being measured): a submission's writes are
        // compared with their bytes before it on the card, and only the changed bytes are
        // brought back (module documentation, `diff`), instead of copying all of them out
        // twice and comparing on the CPU.
        let diff = std::env::var("VCSTORE_CARD_DIFF").is_ok_and(|v| v == "1");
        // VCSTORE_CARD_PIECES=1 (off by default, being measured; over VCSTORE_CARD_DIFF):
        // a submission's writes are hashed by 64 KiB pieces on the card before and after
        // it, and only the pieces whose hash changed are brought back and compared on the
        // CPU (module documentation, `pieces`).
        let pieces = std::env::var("VCSTORE_CARD_PIECES").is_ok_and(|v| v == "1");
        let mode = if pieces {
            Compare::Pieces
        } else if diff {
            Compare::Diff
        } else {
            Compare::Copy
        };
        Self::with_mode(device, window, mode)
    }

    /// [`new`](Self::new), comparing writes on the card or not, whatever the environment
    /// says. If the pass cannot be made, they are copied out.
    pub fn with_diff(device: &ID3D12Device, window: Span, diff: bool) -> Result<Arc<Self>, String> {
        Self::with_mode(device, window, if diff { Compare::Diff } else { Compare::Copy })
    }

    /// [`new`](Self::new), finding what submissions wrote as `mode` says, whatever the
    /// environment says. If its pass cannot be made, writes are copied out.
    pub fn with_mode(device: &ID3D12Device, window: Span, mode: Compare) -> Result<Arc<Self>, String> {
        if !window.start.is_multiple_of(TILE) || !window.end.is_multiple_of(TILE) || window.is_empty() {
            return Err(format!("a window not on 64 KiB tiles: {window:?}"));
        }
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a feature structure of its size.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut o).cast(),
                size_of_val(&o) as u32,
            )
        }
        .map_err(card_error("CheckFeatureSupport(OPTIONS)"))?;
        if o.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
            return Err(format!("tiled resources tier {} (2 needed)", o.TiledResourcesTier.0));
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: window.len(),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain resource creation.
        unsafe { device.CreateReservedResource(&raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &raw mut res) }
            .map_err(card_error("CreateReservedResource(title window)"))?;
        let buffer = res.ok_or("CreateReservedResource gave nothing")?;
        // SAFETY: plain object creation and queries.
        let (queue, fence, gpu_base) = unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .map_err(card_error("CreateCommandQueue(card)"))?;
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(card_error("CreateFence(card)"))?;
            (queue, fence, buffer.GetGPUVirtualAddress())
        };
        tracing::info!(
            start = format_args!("{:#x}", window.start),
            gib = window.len() >> 30,
            "title memory on the card: one reserved buffer over the window, tiles mapped as used"
        );
        Ok(Arc::new(Self {
            device: device.clone(),
            window,
            buffer,
            gpu_base,
            state: Mutex::new(State::default()),
            cv: Condvar::new(),
            queue,
            fence,
            value: Mutex::new(0),
            mapped: AtomicU64::new(0),
            map_calls: AtomicU64::new(0),
            outside: AtomicU64::new(0),
            misaligned: AtomicU64::new(0),
            remapped: AtomicU64::new(0),
            read_back: AtomicU64::new(0),
            late: AtomicU64::new(0),
            unlanded: AtomicU64::new(0),
            remaps_waited: AtomicU64::new(0),
            remaps_bounded: AtomicU64::new(0),
            directory: Mutex::new(None),
            views_made: AtomicU64::new(0),
            directory_seen: AtomicU64::new(0),
            strides: Mutex::new(None),
            tables_done: AtomicU64::new(0),
            compared: AtomicU64::new(0),
            pass: (mode == Compare::Diff)
                .then(|| make_pass(device, "card compare", diff::SHADER, "VCSTORE_CARD_DIFF: writes are compared on the card; only what changed is brought back"))
                .flatten(),
            pieces: make_pass(
                device,
                "card pieces",
                pieces::SHADER,
                if mode == Compare::Pieces {
                    "VCSTORE_CARD_PIECES: writes are hashed by 64 KiB pieces on the card; only changed pieces are brought back"
                } else {
                    "large writes are hashed by 64 KiB pieces on the card; only changed pieces are brought back"
                },
            ),
            all_pieces: mode == Compare::Pieces,
            large_from: AtomicU64::new(pieces::LARGE),
            batch: AtomicU64::new(pieces::MAX as u64),
            pieces_hashed: AtomicU64::new(0),
            pieces_changed: AtomicU64::new(0),
            pieces_read: AtomicU64::new(0),
            pieces_ns: AtomicU64::new(0),
        }))
    }

    /// The title addresses mirrored.
    #[must_use]
    pub const fn window(&self) -> Span {
        self.window
    }

    /// The buffer over the window.
    #[must_use]
    pub const fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// The host GPU address of title address `addr`, if it lies in the window.
    #[must_use]
    pub fn gpu_address(&self, addr: u64) -> Option<u64> {
        (self.window.start..self.window.end)
            .contains(&addr)
            .then(|| self.gpu_base + (addr - self.window.start))
    }

    /// The buffer and offset of title bytes `[addr, addr + len)`, if they lie in the
    /// window.
    #[must_use]
    pub fn locate_title(&self, addr: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        let end = addr.checked_add(len)?;
        if addr < self.window.start || end > self.window.end {
            return None;
        }
        let off = addr - self.window.start;
        if end - self.window.start <= VIEW_BYTES {
            return Some((self.buffer.clone(), off));
        }
        // Past the first view buffer's reach: the view buffer it falls in, made if new
        // (its tiles shown from the next submission's mappings on; the tiles a submission
        // uses are made there before it, in `map_on`).
        let (buffer, start, bytes) = self.view_buffer(addr)?;
        (end - start <= bytes).then_some((buffer, addr - start))
    }

    /// Card bytes mapped now.
    #[must_use]
    pub fn mapped_bytes(&self) -> u64 {
        self.mapped.load(Ordering::Relaxed)
    }

    /// What the card side counted.
    #[must_use]
    pub fn counters(&self) -> CardCounters {
        let r = |a: &AtomicU64| a.load(Ordering::Relaxed);
        CardCounters {
            mapped: r(&self.mapped),
            map_calls: r(&self.map_calls),
            outside: r(&self.outside),
            misaligned: r(&self.misaligned),
            remapped: r(&self.remapped),
            read_back: r(&self.read_back),
            late: r(&self.late),
            unlanded: r(&self.unlanded),
            remaps_waited: r(&self.remaps_waited),
            remaps_bounded: r(&self.remaps_bounded),
            compared: r(&self.compared),
            pieces_hashed: r(&self.pieces_hashed),
            pieces_changed: r(&self.pieces_changed),
            pieces_read: r(&self.pieces_read),
            pieces_ns: r(&self.pieces_ns),
        }
    }

    /// The card tile of `key`, made if new.
    fn tile_of(&self, st: &mut State, key: Key) -> Option<u32> {
        if let Some(t) = st.tiles.get(&key) {
            return Some(t.id);
        }
        let id = if let Some(id) = st.free.pop() {
            id
        } else {
            if st.made.is_multiple_of(TILES_PER_HEAP) {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: u64::from(TILES_PER_HEAP) * TILE,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    Alignment: TILE,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                };
                let mut heap: Option<ID3D12Heap> = None;
                // SAFETY: plain heap creation.
                let made = unsafe { self.device.CreateHeap(&raw const desc, &raw mut heap) };
                match (made, heap) {
                    (Ok(()), Some(h)) => st.heaps.push(h),
                    (r, _) => {
                        if let Err(e) = &r {
                            crate::removed::check("CreateHeap(card tiles)", e.code().0);
                        }
                        if !st.said_full {
                            st.said_full = true;
                            tracing::error!(?r, mapped = self.mapped_bytes(), "no card memory for title memory: pages left unmapped");
                        }
                        return None;
                    }
                }
            }
            st.made += 1;
            st.made - 1
        };
        st.tiles.insert(key, Tile { id, vas: BTreeSet::new(), owners: BTreeSet::new() });
        match key {
            Key::Private(_) => {}
            Key::Page(b, page) => {
                st.pages.entry(b).or_default().insert(page);
            }
        }
        self.mapped.fetch_add(TILE, Ordering::Relaxed);
        Some(id)
    }

    /// Address tile `va` shows `key` from now on.
    fn show(&self, st: &mut State, va: u64, key: Key) {
        if st.va.get(&va) == Some(&key) {
            return;
        }
        let Some(id) = self.tile_of(st, key) else {
            st.displace(va);
            return;
        };
        if let Some(old) = st.va.insert(va, key) {
            st.displace(va);
            self.remapped.fetch_add(1, Ordering::Relaxed);
            if let Some(t) = st.tiles.get_mut(&old) {
                t.vas.remove(&va);
            }
        }
        if let Some(t) = st.tiles.get_mut(&key) {
            t.vas.insert(va);
        }
        st.pending.insert(va, Some(id));
    }

    /// Drops `key`'s tile: its address tiles are unmapped and it is free again.
    fn drop_key(&self, st: &mut State, key: Key) {
        let Some(t) = st.tiles.remove(&key) else { return };
        for va in t.vas {
            // Its bytes are no longer the tile's.
            st.known.remove(&(va.wrapping_sub(self.window.start / TILE) * TILE));
            if st.va.get(&va) == Some(&key) {
                st.va.remove(&va);
                st.pending.insert(va, None);
                st.displace(va);
            }
        }
        st.quarantine.push(t.id);
        self.mapped.fetch_sub(TILE, Ordering::Relaxed);
    }

    /// Where the card's copy of `phys` starts in the window buffer, and how many bytes
    /// from there lie in a row (up to the end of `phys`).
    fn place(st: &State, window: Span, phys: PhysSpan) -> Option<(u64, u64)> {
        let len = phys.span.len();
        match phys.backing {
            Backing::Private(n) => {
                let va = st.private_base.get(&n)? + phys.span.start;
                let t = va / TILE;
                (st.va.get(&t) == Some(&Key::Private(t)) && va >= window.start).then(|| {
                    // Private bytes lie in a row as far as their tiles are mapped.
                    let mut run = TILE - va % TILE;
                    while run < len && st.va.get(&((va + run) / TILE)) == Some(&Key::Private((va + run) / TILE)) {
                        run += TILE;
                    }
                    let off = va - window.start;
                    (off, cap(off, run.min(len)))
                })
            }
            b => {
                let page = phys.span.start / TILE;
                let tile = st.tiles.get(&Key::Page(b, page))?;
                let va = *tile.vas.first()? * TILE + phys.span.start % TILE;
                let off = va - window.start;
                Some((off, cap(off, (TILE - phys.span.start % TILE).min(len))))
            }
        }
    }

    /// The parts of `phys` the card holds: (offset in `phys`, length, offset in the
    /// window buffer).
    fn pieces(st: &State, window: Span, phys: PhysSpan) -> Vec<(u64, u64, u64)> {
        let mut out = Vec::new();
        let mut at = phys.span.start;
        while at < phys.span.end {
            let rest = PhysSpan::new(phys.backing, Span::new(at, phys.span.end));
            match Self::place(st, window, rest) {
                Some((off, n)) => {
                    out.push((at - phys.span.start, n, off));
                    at += n;
                }
                // Not on the card: to the next tile.
                None => at = ((at / TILE) + 1) * TILE,
            }
        }
        out
    }

    /// For tests: writes of `from` bytes or more are large, and a batch holds `batch`
    /// pieces.
    #[cfg(test)]
    pub(crate) fn set_large(&self, from: u64, batch: usize) {
        self.large_from.store(from, Ordering::Relaxed);
        self.batch.store(batch as u64, Ordering::Relaxed);
    }

    /// A readback buffer of at least `size` bytes.
    fn readback(&self, st: &mut State, size: u64) -> Option<Readback> {
        if let Some(i) = st.pool.iter().position(|r| r.size >= size) {
            return Some(st.pool.swap_remove(i));
        }
        let size = size.next_power_of_two().max(TILE);
        let buffer = buffer(&self.device, size, D3D12_HEAP_TYPE_READBACK).ok()?;
        let mut p = std::ptr::null_mut();
        // SAFETY: a readback buffer of ours, mapped for its life.
        unsafe { buffer.Map(0, None, Some(&raw mut p)) }.ok()?;
        Some(Readback { buffer, size, mapped: p.cast_const().cast() })
    }

    /// A card buffer of at least `size` bytes, for a baseline ([`diff`]).
    fn baseline(&self, st: &mut State, size: u64) -> Option<Baseline> {
        // The smallest that fits: a small write does not take a large one's buffer.
        if let Some(i) = (0..st.bases.len()).filter(|&i| st.bases[i].size >= size).min_by_key(|&i| st.bases[i].size) {
            return Some(st.bases.swap_remove(i));
        }
        let size = pieces::rounded(size);
        let buffer = buffer(&self.device, size, D3D12_HEAP_TYPE_DEFAULT).ok()?;
        Some(Baseline { buffer, size })
    }

    /// A buffer in CPU memory the card writes, of at least `size` bytes, mapped: for
    /// records ([`diff`]).
    fn records_buffer(&self, st: &mut State, size: u64) -> Option<Shared> {
        if let Some(i) = (0..st.records.len()).filter(|&i| st.records[i].size >= size).min_by_key(|&i| st.records[i].size) {
            return Some(st.records.swap_remove(i));
        }
        let size = pieces::rounded(size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        let mut p = std::ptr::null_mut();
        // SAFETY: plain creation of a buffer of ours, mapped for its life.
        let made = unsafe {
            self.device
                .CreateCommittedResource(&raw const heap, D3D12_HEAP_FLAG_NONE, &raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &raw mut res)
                .and_then(|()| res.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&raw mut p)))
        };
        if let Err(e) = made {
            crate::removed::check("CreateCommittedResource(card compare records)", e.code().0);
            return None;
        }
        Some(Shared { buffer: res?, size, mapped: p.cast() })
    }

    /// A plan's writes are not brought back (too large, or no memory for it): counted,
    /// said once, and its pieces dropped so nothing of them lands.
    fn not_brought_back(&self, st: &mut State, plan: &mut Plan) {
        self.unlanded.fetch_add(plan.half, Ordering::Relaxed);
        if !st.said_unlanded {
            st.said_unlanded = true;
            tracing::error!(bytes = plan.half, "a submission's writes are not copied out (too large, or no readback memory): they do not land (counted)");
        }
        plan.unlanded = true;
        for t in &mut plan.targets {
            t.pieces.clear();
        }
    }

    /// Gives a plan's buffers back for reuse, within what is kept ([`POOL`],
    /// [`POOL_BYTES`]).
    fn keep(st: &mut State, base: Baseline, records: Shared) {
        if st.bases.len() < POOL && st.bases.iter().map(|b| b.size).sum::<u64>() + base.size <= POOL_BYTES {
            st.bases.push(base);
        }
        if st.records.len() < POOL && st.records.iter().map(|r| r.size).sum::<u64>() + records.size <= POOL_BYTES {
            st.records.push(records);
        }
    }

    /// [`CardSpace::record_before`] of a plan to hash by pieces on the card: takes its
    /// buffers, writes the hashes of the bytes the CPU holds for its pieces, and records
    /// the pass before, one batch of at most [`pieces::MAX`] pieces after another. On a
    /// copy queue's list (no compute there), with more than [`pieces::MOST`] pieces or
    /// without the buffers, it is copied out instead if that fits, its readback taken now
    /// (else it is not brought back). Whether the pass was recorded here.
    fn begin_pieces(&self, list: &ID3D12GraphicsCommandList, seq: u64) -> bool {
        let mut st = lock(&self.state);
        let Some(mut plan) = st.plans.remove(&seq) else { return true };
        if !plan.wants_pieces {
            st.plans.insert(seq, plan);
            return false;
        }
        plan.wants_pieces = false;
        // SAFETY: a list of ours.
        let compute = unsafe { list.GetType() } != D3D12_COMMAND_LIST_TYPE_COPY;
        let batch = self.batch.load(Ordering::Relaxed) as usize;
        let layouts = pieces::Layout::batches(plan.targets.iter().flat_map(|t| t.pieces.iter().map(|&(_, n, off)| (off, n))), batch);
        let count: usize = layouts.iter().map(pieces::Layout::len).sum();
        let mut bufs: Vec<(Baseline, Shared)> = Vec::with_capacity(layouts.len());
        if self.pieces.is_some() && compute && count > 0 && count <= pieces::MOST {
            for layout in &layouts {
                match (self.baseline(&mut st, layout.base_bytes()), self.records_buffer(&mut st, layout.room())) {
                    (Some(b), Some(r)) => bufs.push((b, r)),
                    (b, r) => {
                        // Without every batch's buffers, none is hashed.
                        st.bases.extend(b);
                        st.records.extend(r);
                        for (b, r) in bufs.drain(..) {
                            Self::keep(&mut st, b, r);
                        }
                        break;
                    }
                }
            }
        }
        let recorded = if let (Some(pass), false) = (&self.pieces, bufs.is_empty()) {
            st.stamp += 1;
            let stamp = st.stamp;
            let mut batches = Vec::with_capacity(layouts.len());
            for (layout, (base, results)) in layouts.into_iter().zip(bufs) {
                let (mut known, mut hashes) = (Vec::with_capacity(layout.len()), Vec::with_capacity(layout.len()));
                for off in &layout.tiles {
                    let k = st.known.get_mut(off).map(|k| {
                        k.used = stamp;
                        (Arc::clone(&k.bytes), k.hash)
                    });
                    known.push(k.as_ref().map(|k| Arc::clone(&k.0)));
                    hashes.push(k.map(|k| k.1));
                }
                // SAFETY: the results are mapped, at least `room` bytes; the card reads them
                // only once this list's call has run.
                let meta = unsafe { std::slice::from_raw_parts_mut(results.mapped, layout.data_at() as usize) };
                pieces::write_meta(meta, &layout, &hashes);
                self.pieces_pass(list, pass, &layout, &base, &results, 0);
                self.pieces_hashed.fetch_add(layout.len() as u64, Ordering::Relaxed);
                batches.push(Pieced { base, results, layout, known, states: None });
            }
            plan.back = Some(Back::Pieces(batches));
            true
        } else {
            plan.back = if plan.half <= MAX_COPIED_OUT { self.readback(&mut st, plan.half * 2).map(Back::Copy) } else { None };
            if plan.back.is_none() {
                self.not_brought_back(&mut st, &mut plan);
            }
            false
        };
        st.plans.insert(seq, plan);
        recorded
    }

    /// Records [`pieces::SHADER`] in `mode` (0 before, 1 after) over `layout`'s pieces,
    /// one dispatch a region.
    fn pieces_pass(&self, list: &ID3D12GraphicsCommandList, pass: &Pass, layout: &pieces::Layout, base: &Baseline, results: &Shared, mode: u32) {
        // SAFETY: an open list of a queue that runs compute work; root views of the
        // window buffer from a region's start (its pieces lie on mapped tiles, or tiles
        // reading zero), of the results and the baseline, all ours and alive until the
        // plan is released.
        unsafe {
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootUnorderedAccessView(2, results.buffer.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, base.buffer.GetGPUVirtualAddress());
            for r in &layout.regions {
                let k = [mode, r.first, layout.data_at() as u32, 0];
                list.SetComputeRoot32BitConstants(0, 4, k.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, self.gpu_base + r.base);
                list.Dispatch(r.count, 1, 1);
            }
        }
    }

    /// [`CardSpace::record_after`] of a plan hashed by pieces: the pass after. Whether it
    /// was one.
    fn record_pieces(&self, list: &ID3D12GraphicsCommandList, seq: u64) -> bool {
        let st = lock(&self.state);
        let Some(Some(Back::Pieces(batches))) = st.plans.get(&seq).map(|p| p.back.as_ref()) else { return false };
        let Some(pass) = self.pieces.as_ref() else { return false };
        for p in batches {
            self.pieces_pass(list, pass, &p.layout, &p.base, &p.results, 1);
        }
        true
    }

    /// Reads what the pass found for `seq`'s pieces, once (its copies out ran): counts
    /// what came back, and remembers the changed pieces' bytes for the next submissions.
    fn read_pieces(&self, st: &mut State, seq: u64) {
        let t = Instant::now();
        let Some(Back::Pieces(batches)) = st.plans.get_mut(&seq).and_then(|p| p.back.as_mut()) else { return };
        let mut fresh: Vec<(u64, [u32; 4], Arc<[u8]>)> = Vec::new();
        let mut bytes = 0;
        for p in batches.iter_mut().filter(|p| p.states.is_none()) {
            // SAFETY: as in `Pieced::view`.
            let results = unsafe { std::slice::from_raw_parts(p.results.mapped.cast_const(), p.results.size as usize) };
            let states = pieces::decode(results, &p.layout);
            bytes += pieces::read_bytes(&states);
            fresh.extend(
                states
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.changed)
                    .map(|(i, s)| (p.layout.tiles[i], s.after, Arc::from(pieces::slot(results, &p.layout, i, 0)))),
            );
            p.states = Some(states);
        }
        self.pieces_changed.fetch_add(fresh.len() as u64, Ordering::Relaxed);
        self.pieces_read.fetch_add(bytes, Ordering::Relaxed);
        self.read_back.fetch_add(bytes, Ordering::Relaxed);
        for (off, hash, bytes) in fresh {
            remember(st, off, hash, bytes);
        }
        self.pieces_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// [`CardSpace::record_before`] of a plan to compare on the card: takes its buffers
    /// and records the copies of its writes to its baseline. On a copy queue's list (no
    /// compute there) or without the buffers, it is copied out instead, its readback taken
    /// now. Whether the copies before are recorded here.
    fn begin_diff(&self, list: &ID3D12GraphicsCommandList, seq: u64) -> bool {
        let mut st = lock(&self.state);
        let Some(mut plan) = st.plans.remove(&seq) else { return true };
        if !plan.wants_diff {
            st.plans.insert(seq, plan);
            return false;
        }
        plan.wants_diff = false;
        // SAFETY: a list of ours.
        let compute = unsafe { list.GetType() } != D3D12_COMMAND_LIST_TYPE_COPY;
        // Pieces whose buffer is there (a view buffer not made: not compared, so not
        // landed, as the copies out skip them).
        let mut lost = 0;
        let mut runs: Vec<(usize, u64, u64, u64)> = Vec::new();
        for (i, t) in plan.targets.iter_mut().enumerate() {
            t.pieces.retain(|&(_, n, off)| {
                let ok = self.target(&st, off - off % diff::ALIGN).is_some();
                if !ok {
                    lost += n;
                }
                ok
            });
            runs.extend(t.pieces.iter().map(|&(w, n, off)| (i, w, n, off)));
        }
        self.unlanded.fetch_add(lost, Ordering::Relaxed);
        let layout = diff::layout(runs);
        let bufs = if compute && !layout.pieces.is_empty() {
            match (self.baseline(&mut st, layout.base), self.records_buffer(&mut st, layout.room())) {
                (Some(b), Some(r)) => Some((b, r)),
                (b, r) => {
                    st.bases.extend(b);
                    st.records.extend(r);
                    None
                }
            }
        } else {
            None
        };
        let recorded = if let Some((base, records)) = bufs {
            // SAFETY: the records are mapped and at least `HEADER` long; the card writes
            // them only once this list's call has run.
            unsafe { std::ptr::write_bytes(records.mapped, 0, diff::HEADER as usize) };
            for p in &layout.pieces {
                if let Some((from, at)) = self.target(&st, p.first()) {
                    // SAFETY: an open list; the piece's aligned range lies in the buffer
                    // `target` gives (cut at 16-byte multiples) and in its baseline slot.
                    unsafe { list.CopyBufferRegion(&base.buffer, p.slot, &from, at, p.copied()) };
                }
            }
            plan.back = Some(Back::Diff(Diffed { base, records, layout, chunks: None }));
            true
        } else if layout.pieces.is_empty() {
            false
        } else {
            plan.back = self.readback(&mut st, plan.half * 2).map(Back::Copy);
            if plan.back.is_none() {
                self.not_brought_back(&mut st, &mut plan);
            }
            false
        };
        st.plans.insert(seq, plan);
        recorded
    }

    /// [`CardSpace::record_after`] of a plan compared on the card: the pass, piece by
    /// piece. Whether it was one.
    fn record_diff(&self, list: &ID3D12GraphicsCommandList, seq: u64) -> bool {
        let st = lock(&self.state);
        let Some(Some(Back::Diff(d))) = st.plans.get(&seq).map(|p| p.back.as_ref()) else { return false };
        let Some(pass) = self.pass.as_ref() else { return false };
        let mut bytes = 0;
        // SAFETY: an open list of a queue that runs compute work; root views of the
        // window buffer at a piece (mapped tiles, or tiles reading zero), of the baseline
        // at the piece's slot and of the records, all ours and alive until the plan is
        // released.
        unsafe {
            let base = d.base.buffer.GetGPUVirtualAddress();
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pass.pso);
            list.SetComputeRootUnorderedAccessView(3, d.records.buffer.GetGPUVirtualAddress());
            let rec0 = d.layout.records_at() as u32;
            for (i, p) in d.layout.pieces.iter().enumerate() {
                list.SetComputeRootShaderResourceView(1, self.gpu_base + p.first());
                list.SetComputeRootShaderResourceView(2, base + p.slot);
                let groups = p.chunks().div_ceil(diff::GROUP);
                let mut g = 0;
                while g < groups {
                    let n = (groups - g).min(diff::MAX_GROUPS);
                    let k = [p.lead() as u32, p.total() as u32, i as u32, (g * diff::GROUP) as u32, p.hslot as u32, rec0];
                    list.SetComputeRoot32BitConstants(0, 6, k.as_ptr().cast(), 0);
                    list.Dispatch(n as u32, 1, 1);
                    g += n;
                }
                bytes += p.n;
            }
        }
        self.compared.fetch_add(bytes, Ordering::Relaxed);
        true
    }

    fn copies(&self, list: &ID3D12GraphicsCommandList, seq: u64, after: bool) {
        let st = lock(&self.state);
        let Some(plan) = st.plans.get(&seq) else { return };
        let Some(Back::Copy(back)) = plan.back.as_ref() else { return };
        let base = if after { plan.half } else { 0 };
        let mut bytes = 0;
        for t in &plan.targets {
            for &(within, n, off) in &t.pieces {
                let Some((from, at)) = self.target(&st, off) else { continue };
                // SAFETY: an open list; both ranges lie in their buffers.
                unsafe { list.CopyBufferRegion(&back.buffer, base + t.at + within, &from, at, n) };
                bytes += n;
            }
        }
        self.read_back.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Bytes of a plan's readback `back` (halves of `half_bytes`), `half` 0 (before) or 1
    /// (after).
    fn bytes_of<'a>(half_bytes: u64, back: &'a Readback, t: &Target, half: u64, within: u64, n: u64) -> &'a [u8] {
        let at = (half * half_bytes + t.at + within) as usize;
        // SAFETY: the readback is mapped for its life, `size` bytes long, and the card
        // finished writing it (the caller waited).
        unsafe { std::slice::from_raw_parts(back.mapped.add(at), n as usize) }
    }

    /// Waits until `seq`'s copies out have run.
    fn wait_for(&self, seq: u64) -> Result<(), MemError> {
        let end = Instant::now() + WAIT;
        let mut st = lock(&self.state);
        loop {
            let Some(plan) = st.plans.get(&seq) else { return Ok(()) };
            if plan.back.is_none() {
                return Ok(());
            }
            if let Some((f, v)) = plan.done.clone() {
                drop(st);
                return match wait_fence(&f, v, end.saturating_duration_since(Instant::now())) {
                    Ok(true) => Ok(()),
                    Ok(false) => {
                        self.late.fetch_add(1, Ordering::Relaxed);
                        Err(MemError::Card("a submission's copies out did not finish in time"))
                    }
                    Err(_) => Err(MemError::Card("the device was lost")),
                };
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                self.late.fetch_add(1, Ordering::Relaxed);
                return Err(MemError::Card("a submission's copies out were never run"));
            }
            st = self.cv.wait_timeout(st, left).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
    }

    /// Maps address tiles `tiles` (absolute address tile; card tile, or `None`: unmapped)
    /// in `resource`, where `coord` gives an address tile's tile coordinate.
    fn update(&self, resource: &ID3D12Resource, tiles: &[(u64, Option<u32>)], heaps: &[ID3D12Heap], coord: impl Fn(u64) -> Option<u32>) {
        // One call per heap mapped from, and one for the tiles unmapped.
        let mut by_heap: HashMap<Option<usize>, Vec<(u32, u32)>> = HashMap::new();
        for &(va, tile) in tiles {
            let Some(c) = coord(va) else { continue };
            match tile {
                Some(id) => by_heap
                    .entry(Some((id / TILES_PER_HEAP) as usize))
                    .or_default()
                    .push((c, id % TILES_PER_HEAP)),
                None => by_heap.entry(None).or_default().push((c, 0)),
            }
        }
        for (heap, tiles) in by_heap {
            let coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = tiles
                .iter()
                .map(|&(x, _)| D3D12_TILED_RESOURCE_COORDINATE { X: x, Y: 0, Z: 0, Subresource: 0 })
                .collect();
            let sizes = vec![D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), Width: 1, Height: 1, Depth: 1 }; tiles.len()];
            let counts = vec![1u32; tiles.len()];
            let starts: Vec<u32> = tiles.iter().map(|&(_, s)| s).collect();
            let (flags, h) = match heap {
                Some(i) => (vec![D3D12_TILE_RANGE_FLAG_NONE; tiles.len()], heaps.get(i).cloned()),
                None => (vec![D3D12_TILE_RANGE_FLAG_NULL; tiles.len()], None),
            };
            if heap.is_some() && h.is_none() {
                continue;
            }
            let n = tiles.len() as u32;
            // SAFETY: arrays of `n` entries each, alive over the call; tiles inside the
            // resource and the heap.
            unsafe {
                self.queue.UpdateTileMappings(
                    resource,
                    n,
                    Some(coords.as_ptr()),
                    Some(sizes.as_ptr()),
                    h.as_ref(),
                    n,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            self.map_calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The view buffer a view of title address `addr` is made in: its resource, the title
    /// address of its byte 0 and its length (module documentation, "Views"). Made on
    /// first use; its tiles are mapped as the window's from the next submission on.
    /// `None` outside the window, or if it cannot be made.
    pub fn view_buffer(&self, addr: u64) -> Option<(ID3D12Resource, u64, u64)> {
        if !(self.window.start..self.window.end).contains(&addr) {
            return None;
        }
        let k = (addr - self.window.start) / VIEW_STEP;
        let start = self.window.start + k * VIEW_STEP;
        let len = VIEW_BYTES.min(self.window.end - start);
        let buffer = self.ensure_view(&mut lock(&self.state), k)?;
        Some((buffer, start, len))
    }

    /// View buffer `k`, made if new: what the window shows in its range now is put in
    /// the pending mappings, so it shows it too from the next [`CardSpace::map_on`].
    fn ensure_view(&self, st: &mut State, k: u64) -> Option<ID3D12Resource> {
        if let Some(v) = st.views.get(&k) {
            return Some(v.buffer.clone());
        }
        let start = self.window.start + k * VIEW_STEP;
        let len = VIEW_BYTES.min(self.window.end.checked_sub(start)?);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: len,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain resource creation.
        let made = unsafe { self.device.CreateReservedResource(&raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &raw mut res) };
        let buffer = match (made, res) {
            (Ok(()), Some(b)) => b,
            (r, _) => {
                if let Err(e) = &r {
                    crate::removed::check("CreateReservedResource(view buffer)", e.code().0);
                }
                tracing::error!(?r, start = format_args!("{start:#x}"), "no view buffer: views and copies of title memory there are not made");
                return None;
            }
        };
        let (lo, hi) = view_tiles(k, self.window);
        let first = self.window.start / TILE;
        let shown: Vec<(u64, u32)> = st
            .va
            .iter()
            .filter(|(va, _)| (lo..hi).contains(&(**va - first)))
            .filter_map(|(va, key)| Some((*va, st.tiles.get(key)?.id)))
            .collect();
        for (va, id) in shown {
            st.pending.entry(va).or_insert(Some(id));
        }
        st.views.insert(k, ViewBuffer { buffer: buffer.clone() });
        self.views_made.fetch_add(1, Ordering::Release);
        Some(buffer)
    }

    /// Makes the directory of title memory by address ([`crate::directory`]), its copies'
    /// views in slots `own` of `heap` (the shader-visible view heap lists are opened
    /// with), and says where shaders find it. Its entries are sent with the next
    /// submission's mappings.
    ///
    /// # Errors
    /// If `own` is too short for the window's copies, or its buffers cannot be made.
    pub fn attach_directory(&self, heap: &ID3D12DescriptorHeap, own: std::ops::Range<u32>) -> Result<DirectoryBinding, String> {
        let d = D3d12Directory::new(&self.device, self.window, heap, own)?;
        let b = d.binding();
        *lock(&self.directory) = Some(d);
        // Different from any count: the first mapping sends copy 1.
        self.directory_seen.store(u64::MAX, Ordering::Release);
        Ok(b)
    }

    /// Where shaders find the directory of title memory by address, if attached.
    #[must_use]
    pub fn directory(&self) -> Option<DirectoryBinding> {
        lock(&self.directory).as_ref().map(D3d12Directory::binding)
    }

    /// The directory's entry for title address `addr` as last sent (`None`: no directory).
    #[must_use]
    pub fn directory_entry(&self, addr: u64) -> Option<[u32; 2]> {
        lock(&self.directory).as_ref().map(|d| d.contents().entry(addr))
    }

    /// The pages translated shaders reached by address and found no copy of, as the
    /// directory's fault notes hold them now ([`crate::directory::noted_pages`]): a
    /// diagnostic, read with a copy on the card's own queue, which the caller waits for.
    /// `None`: no directory, or the copy could not be made or did not finish in time.
    #[must_use]
    pub fn fault_notes(&self) -> Option<Vec<u32>> {
        let notes = lock(&self.directory).as_ref().map(|d| d.faults().clone())?;
        let size = u64::from(crate::directory::MEMORY_FAULTS) * 4;
        let back = buffer(&self.device, size, D3D12_HEAP_TYPE_READBACK).ok()?;
        // SAFETY: a list of our own on our queue; the copy lies in both buffers (the
        // notes are `size` bytes); the readback is read after its fence passed. Shaders
        // may store notes meanwhile: a buffer may be written and copied at once.
        unsafe {
            let alloc: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList =
                self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None::<&ID3D12PipelineState>).ok()?;
            list.CopyBufferRegion(&back, 0, &notes, 0, size);
            list.Close().ok()?;
            let target = {
                let mut value = lock(&self.value);
                *value += 1;
                self.queue.ExecuteCommandLists(&[list.cast::<ID3D12CommandList>().ok()]);
                self.queue.Signal(&self.fence, *value).ok()?;
                *value
            };
            if !wait_fence(&self.fence, target, WAIT).ok()? {
                return None;
            }
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&raw mut mapped)).ok()?;
            let pages = crate::directory::noted_pages(std::slice::from_raw_parts(mapped.cast::<u8>(), size as usize));
            back.Unmap(0, None);
            Some(pages)
        }
    }

    /// The directory's fault notes, for tests.
    #[cfg(test)]
    pub(crate) fn directory_faults(&self) -> Option<ID3D12Resource> {
        lock(&self.directory).as_ref().map(|d| d.faults().clone())
    }

    /// Whether view buffers were made since the directory was last brought up to date.
    fn directory_due(&self) -> bool {
        self.directory_seen.load(Ordering::Acquire) != self.views_made.load(Ordering::Acquire)
    }

    /// Brings the directory up to the view buffers made (on the card's queue, before the
    /// signal of `next`). Whether an upload was sent.
    fn sync_directory(&self, next: u64) -> bool {
        let mut dir = lock(&self.directory);
        let made = self.views_made.load(Ordering::Acquire);
        let Some(d) = dir.as_mut() else {
            self.directory_seen.store(made, Ordering::Release);
            return false;
        };
        let views: Vec<(u64, ID3D12Resource, u64)> = {
            let st = lock(&self.state);
            st.views
                .iter()
                .map(|(k, v)| (*k, v.buffer.clone(), VIEW_BYTES.min(self.window.end.saturating_sub(self.window.start + k * VIEW_STEP))))
                .collect()
        };
        self.directory_seen.store(made, Ordering::Release);
        d.sync((&self.buffer, self.window.len()), &views, &self.queue, &self.fence, next)
    }

    /// Makes the heap's table of strides on the card, its changes taken from `source` at
    /// each submission's mapping, and gives its host address (a root read-only view).
    ///
    /// # Errors
    /// If its buffers cannot be made.
    pub fn attach_strides(&self, source: Arc<dyn StrideSource>) -> Result<u64, String> {
        let s = D3d12Strides::new(&self.device, source)?;
        let at = s.address();
        *lock(&self.strides) = Some(s);
        Ok(at)
    }

    /// The host address of the table of strides, if attached.
    #[must_use]
    pub fn strides_address(&self) -> Option<u64> {
        lock(&self.strides).as_ref().map(D3d12Strides::address)
    }

    /// The table of strides' changes since the last mapping (empty: none, or no table).
    fn stride_changes(&self) -> Vec<(u32, Vec<u32>)> {
        lock(&self.strides).as_ref().map(D3d12Strides::changes).unwrap_or_default()
    }

    /// Sends what the host tables need (the directory if view buffers were made, the
    /// strides `changes`) on the card's queue before the signal of `next`. Whether
    /// anything was sent.
    fn send_tables(&self, next: u64, changes: &[(u32, Vec<u32>)]) -> bool {
        let dir = self.directory_due() && self.sync_directory(next);
        let strides = !changes.is_empty()
            && lock(&self.strides).as_mut().is_some_and(|s| match s.send(changes, &self.queue, &self.fence, next) {
                Ok(()) => true,
                Err(e) => {
                    tracing::error!(%e, "the table of strides was not brought up to date");
                    false
                }
            });
        if dir || strides {
            self.tables_done.fetch_max(next, Ordering::AcqRel);
        }
        dir || strides
    }

    /// The buffer a copy of window bytes from `off` goes through, and the offset in it:
    /// the window buffer within its first [`VIEW_BYTES`], else the view buffer `off`
    /// falls in (copies, like views, must lie within 4 GiB of their buffer's start: past
    /// it the 4090 drops a copy's bytes without an error). Runs are cut to fit ([`cap`]).
    fn target(&self, st: &State, off: u64) -> Option<(ID3D12Resource, u64)> {
        if off < VIEW_BYTES - VIEW_STEP {
            return Some((self.buffer.clone(), off));
        }
        let k = off / VIEW_STEP;
        st.views.get(&k).map(|v| (v.buffer.clone(), off - k * VIEW_STEP))
    }

    /// View buffers made.
    #[must_use]
    pub fn view_buffers(&self) -> usize {
        lock(&self.state).views.len()
    }
}

/// `pending`'s mappings in two: fresh ones (an address tile the card's queue was told
/// shows nothing, or the same tile again for a new view buffer), which no work in flight
/// can be using, and unmappings and changes, which must wait for the work in flight.
/// Unmapping an address tile that shows nothing is dropped. `on_card` becomes what the
/// card's queue is told.
#[allow(clippy::type_complexity)]
fn split(
    pending: &[(u64, Option<u32>)],
    on_card: &mut HashMap<u64, u32>,
) -> (Vec<(u64, Option<u32>)>, Vec<(u64, Option<u32>)>) {
    let (mut fresh, mut slow) = (Vec::new(), Vec::new());
    for &(va, t) in pending {
        let was = match t {
            Some(id) => on_card.insert(va, id),
            None => on_card.remove(&va),
        };
        match (t, was) {
            (Some(id), Some(old)) if old != id => slow.push((va, t)),
            (Some(_), _) => fresh.push((va, t)),
            (None, Some(_)) => slow.push((va, None)),
            (None, None) => {}
        }
    }
    (fresh, slow)
}

impl CardSpace for CardShared {
    fn locate(&self, phys: PhysSpan) -> Option<(ID3D12Resource, u64)> {
        let st = lock(&self.state);
        Self::place(&st, self.window, phys).and_then(|(off, _)| self.target(&st, off))
    }

    fn contiguous(&self, phys: PhysSpan) -> u64 {
        let st = lock(&self.state);
        Self::place(&st, self.window, phys).map_or_else(|| (TILE - phys.span.start % TILE).min(phys.span.len()), |(_, n)| n)
    }

    fn map_on(&self, queue: &ID3D12CommandQueue, behind: &[(ID3D12Fence, u64)], bounded: bool) {
        // Asked before the card's value is held: `desc` may call the card.
        let changes = self.stride_changes();
        // Held over the whole call: the card queue's commands go in the order of their
        // fence values.
        let mut v = lock(&self.value);
        let (fresh, slow, heaps, views, freed) = {
            let mut st = lock(&self.state);
            if st.pending.is_empty() {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            } else {
                // Copies of a tile past the first 2 GiB go through a view buffer: it is
                // made now, before this submission's uploads and copies.
                let first = self.window.start / TILE;
                let need: BTreeSet<u64> = st
                    .pending
                    .iter()
                    .filter(|(_, t)| t.is_some())
                    .map(|(va, _)| (va - first) * TILE)
                    .filter(|off| *off >= VIEW_BYTES - VIEW_STEP)
                    .map(|off| off / VIEW_STEP)
                    .collect();
                for k in need {
                    self.ensure_view(&mut st, k);
                }
                let mut p: Vec<_> = st.pending.drain().collect();
                p.sort_unstable();
                let (fresh, slow) = split(&p, &mut st.on_card);
                let views: Vec<(u64, ID3D12Resource)> = st.views.iter().map(|(k, v)| (*k, v.buffer.clone())).collect();
                (fresh, slow, st.heaps.clone(), views, std::mem::take(&mut st.quarantine))
            }
        };
        let first = self.window.start / TILE;
        // The window buffer, then each view buffer over its part of the window: every
        // resource that shows an address tile is mapped alike.
        let update = |tiles: &[(u64, Option<u32>)]| {
            self.update(&self.buffer, tiles, &heaps, |va| u32::try_from(va - first).ok());
            for (k, buffer) in &views {
                let (lo, hi) = view_tiles(*k, self.window);
                let mine: Vec<(u64, Option<u32>)> =
                    tiles.iter().copied().filter(|(va, _)| (lo..hi).contains(&(va - first))).collect();
                if !mine.is_empty() {
                    self.update(buffer, &mine, &heaps, |va| u32::try_from(va - first - lo).ok());
                }
            }
        };
        let signal = |v: &mut u64| {
            *v += 1;
            // SAFETY: our queue and fence.
            if let Err(e) = unsafe { self.queue.Signal(&self.fence, *v) } {
                crate::removed::check("Signal(card mappings)", e.code().0);
                tracing::error!(%e, "card mapping signal");
            }
        };
        let mut need = None;
        // Fresh mappings first, at once: an address that showed nothing cannot be in
        // use by work in flight.
        if !fresh.is_empty() {
            update(&fresh);
            signal(&mut v);
            need = Some(*v);
        }
        // Unmappings and changes after every queue's work so far: tiles are not
        // remapped under work that still uses them (D3D12 refuses it: debug layer error
        // 1047, and the device may be removed).
        if !slow.is_empty() {
            let mut waited = false;
            for (fence, value) in behind {
                // SAFETY: a fence of the host's.
                if unsafe { fence.GetCompletedValue() } >= *value {
                    continue;
                }
                waited = true;
                // SAFETY: our queue and a fence of the host's.
                if let Err(e) = unsafe { self.queue.Wait(fence, *value) } {
                    crate::removed::check("Wait(work before card mappings)", e.code().0);
                    tracing::error!(%e, "the card's mappings' wait for work in flight");
                }
            }
            if waited {
                self.remaps_waited.fetch_add(1, Ordering::Relaxed);
            }
            if bounded {
                self.remaps_bounded.fetch_add(1, Ordering::Relaxed);
            }
            update(&slow);
            signal(&mut v);
            // New work must see the changes; an unmapped address is not read again.
            if slow.iter().any(|(_, t)| t.is_some()) {
                need = Some(*v);
            }
        }
        // The host tables (the directory of title memory by address, the heap's table of
        // strides): their changes on the card's queue after the mappings, which every
        // queue waits for below as for mappings.
        if self.send_tables(*v + 1, &changes) {
            signal(&mut v);
            need = Some(*v);
        }
        let mut st = lock(&self.state);
        // The dropped tiles' unmappings are on the card's queue: what is mapped to them
        // from now on is made after (one queue, in order).
        st.free.extend(freed);
        if let Some(n) = need {
            st.need = n;
        }
        // Every queue waits for the last mappings before running more, with or without
        // changes of its own: a third queue's next work must not run against tiles not
        // mapped yet (they read zero and drop writes).
        let need = st.need;
        let seen = st.waited.entry(queue.as_raw() as usize).or_insert(0);
        if *seen < need {
            *seen = need;
            // SAFETY: a queue of the host's and our fence.
            if let Err(e) = unsafe { queue.Wait(&self.fence, need) } {
                crate::removed::check("Wait(card mappings)", e.code().0);
                tracing::error!(%e, "a queue's wait for the card's mappings");
            }
        }
    }

    fn reads_back(&self, seq: u64) -> bool {
        lock(&self.state).plans.get(&seq).is_some_and(|p| p.back.is_some() || p.wants_diff || p.wants_pieces)
    }

    fn record_before(&self, list: &ID3D12GraphicsCommandList, seq: u64) {
        if !self.begin_pieces(list, seq) && !self.begin_diff(list, seq) {
            self.copies(list, seq, false);
        }
    }

    fn record_after(&self, list: &ID3D12GraphicsCommandList, seq: u64) {
        if !self.record_pieces(list, seq) && !self.record_diff(list, seq) {
            self.copies(list, seq, true);
        }
    }

    fn executed(&self, seqs: &[u64], fence: &ID3D12Fence, value: u64) {
        let mut st = lock(&self.state);
        for s in seqs {
            if let Some(p) = st.plans.get_mut(s) {
                p.done = Some((fence.clone(), value));
            }
        }
        drop(st);
        self.cv.notify_all();
    }
}

/// The runs where `a` and `b` differ: (start, end) byte offsets, at byte precision,
/// sorted and never touching (runs that touch are one).
///
/// Compared 32 bytes at a time (four words, which the compiler makes vector compares);
/// a block that differs is looked at word by word, and a word that differs gives its runs
/// of changed bytes from the difference of its two halves ([`word_runs`]), with no loop
/// over its bytes. The result is the byte-by-byte comparison's ([`differ_bytes`] in the
/// tests): a retire's diff over tens of MiB found millions of runs of two or three bytes.
#[must_use]
pub fn differ(a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
    const BLOCK: usize = 32;
    let mut out: Vec<(usize, usize)> = Vec::new();
    let len = a.len().min(b.len());
    let (before, after) = (&a[..len], &b[..len]);
    let word = |s: &[u8], at: usize| u64::from_le_bytes(s[at..at + 8].try_into().expect("eight bytes"));
    let mut at = 0;
    while at + BLOCK <= len {
        let (was, now) = (&before[at..at + BLOCK], &after[at..at + BLOCK]);
        if was != now {
            for k in (0..BLOCK).step_by(8) {
                let diff = word(was, k) ^ word(now, k);
                if diff != 0 {
                    word_runs(&mut out, at + k, diff);
                }
            }
        }
        at += BLOCK;
    }
    while at + 8 <= len {
        let diff = word(before, at) ^ word(after, at);
        if diff != 0 {
            word_runs(&mut out, at, diff);
        }
        at += 8;
    }
    while at < len {
        if before[at] != after[at] {
            push_run(&mut out, at, at + 1);
        }
        at += 1;
    }
    out
}

/// Adds the run `[start, end)` to `out`, joined to the last one if they touch.
fn push_run(out: &mut Vec<(usize, usize)>, start: usize, end: usize) {
    match out.last_mut() {
        Some((_, last)) if *last == start => *last = end,
        _ => out.push((start, end)),
    }
}

/// The runs of changed bytes of the word at byte `at` whose two halves differ by `d`
/// (little-endian: byte `k` is bits `8k..8k + 8`), added to `out`.
fn word_runs(out: &mut Vec<(usize, usize)>, at: usize, d: u64) {
    const LOW: u64 = 0x0101_0101_0101_0101;
    // Bit 0 of each byte: whether that byte differs.
    let mut t = d | (d >> 4);
    t |= t >> 2;
    t |= t >> 1;
    let mut changed = t & LOW;
    while changed != 0 {
        let first = changed.trailing_zeros() as usize / 8;
        // The first byte after it that is the same.
        let same = !changed & LOW & (u64::MAX << (first * 8));
        let end = if same == 0 { 8 } else { same.trailing_zeros() as usize / 8 };
        push_run(out, at + first, at + end);
        changed = if end == 8 { 0 } else { changed & (u64::MAX << (end * 8)) };
    }
}

/// Remembers tile `off`'s bytes (the card's hash of them `hash`) for [`pieces`], dropping
/// the least recently used quarter when [`KNOWN_MAX`] are held.
fn remember(st: &mut State, off: u64, hash: [u32; 4], bytes: Arc<[u8]>) {
    if st.known.len() >= KNOWN_MAX && !st.known.contains_key(&off) {
        let mut used: Vec<u64> = st.known.values().map(|k| k.used).collect();
        let cut = KNOWN_MAX / 4;
        used.select_nth_unstable(cut);
        let below = used[cut];
        st.known.retain(|_, k| k.used > below);
    }
    st.stamp += 1;
    let used = st.stamp;
    st.known.insert(off, Known { hash, bytes, used });
}

/// A pass of [`diff`] or [`pieces`], compiled now; `None` (writes are copied out) if it cannot
/// be made.
fn make_pass(device: &ID3D12Device, name: &'static str, source: &str, says: &'static str) -> Option<Pass> {
    let code = vcs_res::compile_compute(name, source)
        .inspect_err(|e| tracing::error!(%e, name, "a card pass does not compile: writes are copied out"))
        .ok()?;
    // SAFETY: plain object creation from the shader's own root signature, which the
    // pipeline description borrows for the call.
    let made = unsafe {
        device.CreateRootSignature::<ID3D12RootSignature>(0, &code).and_then(|root| {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let pso = device.CreateComputePipelineState::<ID3D12PipelineState>(&raw const desc)?;
            Ok(Pass { root, pso })
        })
    };
    match made {
        Ok(p) => {
            tracing::info!("{says}");
            Some(p)
        }
        Err(e) => {
            crate::removed::check(name, e.code().0);
            tracing::error!(%e, name, "a card pass cannot be made: writes are copied out");
            None
        }
    }
}

/// Reads `d`'s records once (its copies out ran), counting the bytes they brought back.
fn decoded(d: &mut Diffed, targets: usize, read_back: &AtomicU64) -> Result<(), MemError> {
    if d.chunks.is_some() {
        return Ok(());
    }
    // SAFETY: the records are mapped for their life, `size` bytes long, and the card
    // finished writing them (the caller waited for the copies out).
    let records = unsafe { std::slice::from_raw_parts(d.records.mapped.cast_const(), d.records.size as usize) };
    // The header, a hash for each chunk the card did not change, a record for each other.
    let n = diff::count(records).min(d.layout.chunks);
    read_back.fetch_add(diff::HEADER + (d.layout.chunks - n) * diff::HASH + n * diff::RECORD, Ordering::Relaxed);
    let chunks = diff::decode(records, &d.layout, targets).map_err(|e| {
        tracing::error!(?e, "the card compare's records cannot be read");
        MemError::Card("the card compare's records cannot be read")
    })?;
    d.chunks = Some(chunks);
    Ok(())
}

/// The card side goes once its queue has run its mappings and table uploads: D3D12
/// refuses a queue (or the lists and buffers it uses) released while still in use.
impl Drop for CardShared {
    fn drop(&mut self) {
        let value = *self.value.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if value > 0 && !matches!(wait_fence(&self.fence, value, Duration::from_secs(10)), Ok(true)) {
            tracing::error!(value, "the card's queue did not finish its work at its end");
        }
    }
}

/// [`CardMemory`] on the device: what `mem` holds (module documentation).
pub struct D3d12Card(pub Arc<CardShared>);

impl CardMemory for D3d12Card {
    fn shown(&mut self, views: &[(Span, PhysSpan)]) {
        let c = &*self.0;
        let mut st = lock(&c.state);
        for &(va, phys) in views {
            if va.is_empty() {
                continue;
            }
            if va.start < c.window.start || va.end > c.window.end {
                c.outside.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let (first, last) = (va.start / TILE, (va.end - 1) / TILE);
            match phys.backing {
                Backing::Private(n) => {
                    st.private_base.insert(n, va.start - phys.span.start);
                    for t in first..=last {
                        c.show(&mut st, t, Key::Private(t));
                        if let Some(tile) = st.tiles.get_mut(&Key::Private(t)) {
                            tile.owners.insert(n);
                        }
                        st.private_tiles.entry(n).or_default().insert(t);
                    }
                }
                b => {
                    if va.start.wrapping_sub(phys.span.start) % TILE != 0 {
                        c.misaligned.fetch_add(1, Ordering::Relaxed);
                        if !st.said_misaligned {
                            st.said_misaligned = true;
                            tracing::warn!(?b, "a view whose address and offset differ modulo 64 KiB: not on the card (counted)");
                        }
                        continue;
                    }
                    let delta = va.start - phys.span.start;
                    for t in first..=last {
                        c.show(&mut st, t, Key::Page(b, (t * TILE - delta) / TILE));
                    }
                }
            }
        }
    }

    fn take_displaced(&mut self) -> Option<Vec<Span>> {
        let mut st = lock(&self.0.state);
        let tiles = std::mem::take(&mut st.displaced);
        if std::mem::take(&mut st.displaced_lost) {
            return None;
        }
        Some(tiles.into_iter().map(|t| Span::new(t * TILE, (t + 1) * TILE)).collect())
    }

    fn forget(&mut self, phys: PhysSpan) {
        let c = &*self.0;
        let mut st = lock(&c.state);
        match phys.backing {
            Backing::Private(n) => {
                let Some(base) = st.private_base.get(&n).copied() else { return };
                let (lo, hi) = (base.saturating_add(phys.span.start), base.saturating_add(phys.span.end));
                let tiles: Vec<u64> = st
                    .private_tiles
                    .get(&n)
                    .map(|s| s.iter().copied().filter(|&t| t * TILE < hi && (t + 1) * TILE > lo).collect())
                    .unwrap_or_default();
                for t in tiles {
                    if let Some(s) = st.private_tiles.get_mut(&n) {
                        s.remove(&t);
                    }
                    let gone = st.tiles.get_mut(&Key::Private(t)).is_some_and(|tile| {
                        tile.owners.remove(&n);
                        tile.owners.is_empty()
                    });
                    if gone {
                        c.drop_key(&mut st, Key::Private(t));
                    }
                }
                // Its last tile gone, the allocation is.
                if st.private_tiles.get(&n).is_none_or(BTreeSet::is_empty) {
                    st.private_tiles.remove(&n);
                    st.private_base.remove(&n);
                }
            }
            b => {
                // Whole pages only.
                let (lo, hi) = (phys.span.start.div_ceil(TILE), phys.span.end / TILE);
                let pages: Vec<u64> = st.pages.get(&b).map(|s| s.range(lo..hi).copied().collect()).unwrap_or_default();
                for p in pages {
                    if let Some(s) = st.pages.get_mut(&b) {
                        s.remove(&p);
                    }
                    c.drop_key(&mut st, Key::Page(b, p));
                }
            }
        }
    }

    fn upload(&mut self, _to: PhysSpan, _bytes: &[u8]) -> Result<(), MemError> {
        // The backend copies `mem`'s uploads (the bridge's tap gathers them).
        Err(MemError::Card("uploads to the device's card go through the backend"))
    }

    fn execute(&mut self, sub: &CardSubmission) -> Result<(), MemError> {
        let c = &*self.0;
        let mut st = lock(&c.state);
        let mut targets = Vec::with_capacity(sub.writes.len());
        let mut half = 0;
        for &w in &sub.writes {
            let pieces = CardShared::pieces(&st, c.window, w);
            targets.push(Target { phys: w, at: half, pieces });
            half += w.span.len().next_multiple_of(16);
        }
        let any = targets.iter().any(|t| !t.pieces.is_empty());
        let fits = half <= MAX_COPIED_OUT;
        // Compared or hashed on the card: its buffers are taken when its copies before are
        // recorded. A large write is hashed by pieces whatever the mode (it need not fit
        // what is copied out).
        let large = pieces::large(sub.writes.iter().map(|w| w.span.len()), c.large_from.load(Ordering::Relaxed), MAX_COPIED_OUT);
        let wants_pieces = any && c.pieces.is_some() && (c.all_pieces || large);
        let wants_diff = any && fits && !wants_pieces && c.pass.is_some();
        let back = if any && fits && !wants_diff && !wants_pieces { c.readback(&mut st, half * 2) } else { None };
        let mut plan = Plan { targets, labels: sub.labels.clone(), back: back.map(Back::Copy), half, done: None, wants_diff, wants_pieces, unlanded: false };
        if any && !wants_diff && !wants_pieces && plan.back.is_none() {
            // Nothing of it lands (its writes stay on the card).
            c.not_brought_back(&mut st, &mut plan);
        }
        st.plans.insert(sub.fence.0, plan);
        Ok(())
    }

    fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
        self.0.wait_for(fence.0)
    }

    fn read_back(&mut self, fence: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        let card = &*self.0;
        let mut st = lock(&card.state);
        card.read_pieces(&mut st, fence.0);
        let t0 = Instant::now();
        let plan = st.plans.get_mut(&fence.0).ok_or(MemError::Card("no readback for this fence"))?;
        let mut found = false;
        if let Some(ti) = plan.targets.iter().position(|t| t.phys.backing == from.backing && t.phys.span.contains(from.span)) {
            found = true;
            out.fill(0);
            let ntargets = plan.targets.len();
            let t = &plan.targets[ti];
            match &mut plan.back {
                Some(Back::Copy(back)) => {
                    for &(within, n, _) in &t.pieces {
                        let piece = Span::new(t.phys.span.start + within, t.phys.span.start + within + n);
                        if let Some(part) = piece.intersect(from.span) {
                            let bytes = CardShared::bytes_of(plan.half, back, t, 1, part.start - t.phys.span.start, part.len());
                            let at = (part.start - from.span.start) as usize;
                            out[at..at + bytes.len()].copy_from_slice(bytes);
                        }
                    }
                }
                Some(Back::Diff(d)) => {
                    decoded(d, ntargets, &card.read_back)?;
                    let chunks = d.chunks.as_ref().map_or(&[][..], |c| &c[ti][..]);
                    // SAFETY: as in `decoded`: mapped, `size` bytes, written by the card.
                    let records = unsafe { std::slice::from_raw_parts(d.records.mapped.cast_const(), d.records.size as usize) };
                    let rel = Span::new(from.span.start - t.phys.span.start, from.span.end - t.phys.span.start);
                    diff::fill(chunks, records, rel, out);
                }
                Some(Back::Pieces(p)) => {
                    let view = views(p).ok_or(MemError::Card("the card's pieces were not read"))?;
                    for &(within, n, off) in &t.pieces {
                        let piece = Span::new(t.phys.span.start + within, t.phys.span.start + within + n);
                        if let Some(part) = piece.intersect(from.span) {
                            let at = (part.start - from.span.start) as usize;
                            view.fill(off + (part.start - piece.start), &mut out[at..at + part.len() as usize]);
                        }
                    }
                    card.pieces_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                // Not brought back: nothing of it lands.
                None => {}
            }
        }
        // Labels are written after the writes.
        for &(l, value) in &plan.labels {
            if l.backing != from.backing {
                continue;
            }
            if let Some(part) = l.span.intersect(from.span) {
                found = true;
                let v = value.to_le_bytes();
                let src = &v[(part.start - l.span.start) as usize..(part.end - l.span.start) as usize];
                let at = (part.start - from.span.start) as usize;
                out[at..at + src.len()].copy_from_slice(src);
            }
        }
        if found { Ok(()) } else { Err(MemError::Card("not written by this submission")) }
    }

    fn changed(&mut self, fence: Fence, from: PhysSpan) -> Result<Vec<Span>, MemError> {
        let card = &*self.0;
        let mut st = lock(&card.state);
        card.read_pieces(&mut st, fence.0);
        let t0 = Instant::now();
        let plan = st.plans.get_mut(&fence.0).ok_or(MemError::Card("no readback for this fence"))?;
        if plan.labels.iter().any(|(l, _)| l.backing == from.backing && l.span.contains(from.span)) {
            return Ok(vec![from.span]);
        }
        let ti = plan
            .targets
            .iter()
            .position(|t| t.phys.backing == from.backing && t.phys.span.contains(from.span))
            .ok_or(MemError::Card("not written by this submission"))?;
        let ntargets = plan.targets.len();
        let t = &plan.targets[ti];
        let mut out: Vec<Span> = Vec::new();
        match &mut plan.back {
            Some(Back::Copy(back)) => {
                for &(within, n, _) in &t.pieces {
                    let piece = Span::new(t.phys.span.start + within, t.phys.span.start + within + n);
                    let Some(part) = piece.intersect(from.span) else { continue };
                    let off = part.start - t.phys.span.start;
                    let before = CardShared::bytes_of(plan.half, back, t, 0, off, part.len());
                    let after = CardShared::bytes_of(plan.half, back, t, 1, off, part.len());
                    for (a, b) in differ(before, after) {
                        let s = Span::new(part.start + a as u64, part.start + b as u64);
                        match out.last_mut() {
                            Some(last) if last.end == s.start => last.end = s.end,
                            _ => out.push(s),
                        }
                    }
                }
            }
            Some(Back::Diff(d)) => {
                decoded(d, ntargets, &card.read_back)?;
                let chunks = d.chunks.as_ref().map_or(&[][..], |c| &c[ti][..]);
                let base = t.phys.span.start;
                let rel = Span::new(from.span.start - base, from.span.end - base);
                out = diff::runs(chunks, rel).into_iter().map(|s| Span::new(base + s.start, base + s.end)).collect();
            }
            Some(Back::Pieces(p)) => {
                let view = views(p).ok_or(MemError::Card("the card's pieces were not read"))?;
                for &(within, n, off) in &t.pieces {
                    let piece = Span::new(t.phys.span.start + within, t.phys.span.start + within + n);
                    let Some(part) = piece.intersect(from.span) else { continue };
                    for (a, b) in view.changed(off + (part.start - piece.start), part.len()) {
                        let s = Span::new(part.start + a, part.start + b);
                        match out.last_mut() {
                            Some(last) if last.end == s.start => last.end = s.end,
                            _ => out.push(s),
                        }
                    }
                }
                card.pieces_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            // Not brought back: nothing of it lands.
            None => {}
        }
        // The lock ledger's part of the asking that finds the changed bytes.
        vcs_mem::shared::holds::Split::RetireFind.add(t0.elapsed());
        Ok(out)
    }

    fn changed_parts(
        &mut self,
        fence: Fence,
        from: PhysSpan,
        each: &mut vcs_mem::PartVisitor<'_>,
    ) -> Option<Result<(), MemError>> {
        let card = &*self.0;
        let mut st = lock(&card.state);
        card.read_pieces(&mut st, fence.0);
        let t0 = Instant::now();
        let Some(plan) = st.plans.get_mut(&fence.0) else {
            return Some(Err(MemError::Card("no readback for this fence")));
        };
        // Labels, and writes compared on the card by chunks, go by runs.
        if plan.labels.iter().any(|(l, _)| l.backing == from.backing && l.span.overlaps(from.span)) {
            return None;
        }
        let Some(ti) = plan.targets.iter().position(|t| t.phys.backing == from.backing && t.phys.span.contains(from.span)) else {
            return Some(Err(MemError::Card("not written by this submission")));
        };
        let t = &plan.targets[ti];
        match &plan.back {
            Some(Back::Copy(back)) => {
                for &(within, n, _) in &t.pieces {
                    let piece = Span::new(t.phys.span.start + within, t.phys.span.start + within + n);
                    let Some(part) = piece.intersect(from.span) else { continue };
                    let off = part.start - t.phys.span.start;
                    let before = CardShared::bytes_of(plan.half, back, t, 0, off, part.len());
                    let after = CardShared::bytes_of(plan.half, back, t, 1, off, part.len());
                    each(part.start, Some(before), after);
                }
            }
            Some(Back::Pieces(p)) => {
                let Some(view) = views(p) else {
                    return Some(Err(MemError::Card("the card's pieces were not read")));
                };
                for &(within, n, off) in &t.pieces {
                    let piece = Span::new(t.phys.span.start + within, t.phys.span.start + within + n);
                    let Some(part) = piece.intersect(from.span) else { continue };
                    view.changed_parts(off + (part.start - piece.start), part.len(), &mut |rel, before, after| {
                        each(part.start + rel, before, after);
                    });
                }
                card.pieces_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            Some(Back::Diff(_)) => return None,
            // Not brought back: nothing of it lands.
            None => {}
        }
        Some(Ok(()))
    }

    fn changes_known(&mut self, fence: Fence, _from: PhysSpan) -> bool {
        // Not brought back (too large, or no readback memory), or its copies before never
        // recorded: `changed` names nothing of it, whatever the submission wrote.
        // A plan hashed by pieces, in one batch or several, knows them: every tile holding
        // a declared byte is in one batch's layout, and it either has every batch's
        // buffers or falls back whole (copied out if that fits, else not brought back).
        lock(&self.0.state).plans.get(&fence.0).is_some_and(|plan| !plan.unlanded && !plan.wants_diff && !plan.wants_pieces)
    }

    fn read_back_is_whole(&self) -> bool {
        // Compared or hashed on the card, only the changed bytes are brought back.
        self.0.pass.is_none() && !self.0.all_pieces
    }

    fn read_back_whole_for(&self, fence: Fence) -> bool {
        // By submission: a large write is hashed by pieces whatever the mode, and one on a
        // copy queue's list is copied out whatever the mode.
        !matches!(lock(&self.0.state).plans.get(&fence.0).and_then(|p| p.back.as_ref()), Some(Back::Diff(_) | Back::Pieces(_)))
    }

    fn same_as(&mut self, fence: Fence, from: PhysSpan, title: &[u8]) -> Option<Vec<Span>> {
        let card = &*self.0;
        let mut st = lock(&card.state);
        card.read_pieces(&mut st, fence.0);
        let t0 = Instant::now();
        let plan = st.plans.get_mut(&fence.0)?;
        let ti = plan.targets.iter().position(|t| t.phys.backing == from.backing && t.phys.span.contains(from.span))?;
        let ntargets = plan.targets.len();
        let base = plan.targets[ti].phys.span.start;
        if let Some(Back::Pieces(p)) = &plan.back {
            let view = views(p)?;
            let t = &plan.targets[ti];
            let mut out: Vec<Span> = Vec::new();
            for &(within, n, off) in &t.pieces {
                let piece = Span::new(t.phys.span.start + within, t.phys.span.start + within + n);
                let Some(part) = piece.intersect(from.span) else { continue };
                let at = (part.start - from.span.start) as usize;
                for (a, b) in view.same(off + (part.start - piece.start), &title[at..at + part.len() as usize]) {
                    let s = Span::new(part.start + a, part.start + b);
                    match out.last_mut() {
                        Some(last) if last.end == s.start => last.end = s.end,
                        _ => out.push(s),
                    }
                }
            }
            card.pieces_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return Some(out);
        }
        let Some(Back::Diff(d)) = &mut plan.back else { return None };
        decoded(d, ntargets, &card.read_back).ok()?;
        let chunks = d.chunks.as_ref().map_or(&[][..], |c| &c[ti][..]);
        // SAFETY: as in `decoded`: mapped, `size` bytes, written by the card.
        let records = unsafe { std::slice::from_raw_parts(d.records.mapped.cast_const(), d.records.size as usize) };
        let rel = Span::new(from.span.start - base, from.span.end - base);
        let same = diff::same(&d.layout, ti, chunks, records, rel, title);
        Some(same.into_iter().map(|s| Span::new(base + s.start, base + s.end)).collect())
    }

    fn release(&mut self, fence: Fence) {
        let mut st = lock(&self.0.state);
        match st.plans.remove(&fence.0).and_then(|p| p.back) {
            Some(Back::Copy(back)) if st.pool.len() < POOL => st.pool.push(back),
            Some(Back::Diff(Diffed { base, records, .. })) => CardShared::keep(&mut st, base, records),
            Some(Back::Pieces(batches)) => {
                for Pieced { base, results, .. } in batches {
                    CardShared::keep(&mut st, base, results);
                }
            }
            _ => {}
        }
    }

    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        let card = &*self.0;
        out.fill(0);
        let pieces = CardShared::pieces(&lock(&card.state), card.window, from);
        if pieces.is_empty() {
            return Ok(());
        }
        let size = from.span.len().max(16);
        let back = buffer(&card.device, size, D3D12_HEAP_TYPE_READBACK).map_err(|_| MemError::Card("a readback buffer"))?;
        // SAFETY: a list of our own on our queue; the copies lie in both buffers; the
        // readback is read after its fence passed.
        unsafe {
            let alloc: ID3D12CommandAllocator = card
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(|_| MemError::Card("a command allocator"))?;
            let list: ID3D12GraphicsCommandList = card
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None::<&ID3D12PipelineState>)
                .map_err(|_| MemError::Card("a command list"))?;
            let st = lock(&card.state);
            for &(within, len, off) in &pieces {
                if let Some((src, at)) = card.target(&st, off) {
                    list.CopyBufferRegion(&back, within, &src, at, len);
                }
            }
            drop(st);
            list.Close().map_err(|_| MemError::Card("closing a list"))?;
            let target = {
                let mut value = lock(&card.value);
                *value += 1;
                card.queue.ExecuteCommandLists(&[list.cast::<ID3D12CommandList>().ok()]);
                card.queue.Signal(&card.fence, *value).map_err(|_| MemError::Card("Signal"))?;
                *value
            };
            if !wait_fence(&card.fence, target, WAIT).map_err(|_| MemError::Card("the device was lost"))? {
                return Err(MemError::Card("reading the card now did not finish in time"));
            }
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&raw mut mapped)).map_err(|_| MemError::Card("Map"))?;
            let src = std::slice::from_raw_parts(mapped.cast::<u8>(), from.span.len() as usize);
            for &(within, len, _) in &pieces {
                let (lo, hi) = (within as usize, (within + len) as usize);
                out[lo..hi].copy_from_slice(&src[lo..hi]);
            }
            back.Unmap(0, None);
        }
        card.read_back.fetch_add(from.span.len(), Ordering::Relaxed);
        Ok(())
    }
}

/// Where a texture the title's descriptors name lies on the host: its host resource and
/// its title bytes and host format.
pub type Textures = dyn Fn(u64) -> Option<(ID3D12Resource, vcs_desc::views::HostResource)> + Send + Sync;

/// What `desc` asks to make host views of the title's descriptors
/// (`vcs_desc::d3d12::Resolve`): textures through `textures` (the title's textures the
/// host made a copy of), and every other address in the window as a buffer view of the
/// window buffer, so a descriptor naming title memory reads the card's copy of it.
pub struct CardResolve {
    pub card: Arc<CardShared>,
    pub textures: Option<Arc<Textures>>,
    /// Host textures for image views no texture resource holds (made from the view).
    pub images: Option<Arc<Images>>,
    /// The generation of the resource holding an address (`vcs_desc::Host::generation`):
    /// a number that changes when another resource is placed there, so a view of the new
    /// one is never taken for a view of the old (`None`: 0 for all).
    pub generations: Option<Arc<Generations>>,
}

/// The generation of the resource holding an address ([`CardResolve::generations`]).
pub type Generations = dyn Fn(u64) -> u32 + Send + Sync;

/// A host texture for an image view no texture resource holds.
pub type Images = dyn Fn(&vcs_desc::ImageView) -> Option<(ID3D12Resource, vcs_desc::views::HostResource)> + Send + Sync;

impl vcs_desc::d3d12::Resolve for CardResolve {
    fn resolve(&self, address: u64) -> Option<(ID3D12Resource, vcs_desc::views::HostResource)> {
        if let Some(t) = self.textures.as_ref().and_then(|t| t(address)) {
            return Some(t);
        }
        self.buffer(address)
    }

    /// The window buffer, past the title's textures: a buffer view of a texture's bytes
    /// reads and writes the card's copy of title memory.
    ///
    /// The texture's host copy (`d3d12::fill`) stays coherent with writes through such a
    /// view by the path of every unnamed write: `front` names the bytes a read-write
    /// buffer view may reach (to the end of the resource holding its address: here the
    /// texture), `mem` makes them class S and lands them in title memory in full after
    /// the work's fence (never left on the card), and the change check sees the
    /// texture's bytes differ there and fills the copy again (within one pass of its
    /// worker, as for a CPU write). Not before a given submission, and not for a texture
    /// also written through an image view (`written_on_card`: never filled again).
    fn buffer(&self, address: u64) -> Option<(ID3D12Resource, vcs_desc::views::HostResource)> {
        let (buffer, start, bytes) = self.card.view_buffer(address)?;
        Some((buffer, vcs_desc::views::HostResource { address: start, bytes, texture: None }))
    }

    fn image(&self, view: &vcs_desc::ImageView) -> Option<(ID3D12Resource, vcs_desc::views::HostResource)> {
        self.images.as_ref().and_then(|f| f(view))
    }

    fn generation(&self, view: &vcs_desc::View) -> u32 {
        let address = match view {
            vcs_desc::View::Buffer(b) => b.address,
            vcs_desc::View::Image(i) => i.address,
            vcs_desc::View::Null => return 0,
        };
        self.generations.as_ref().map_or(0, |g| g(address))
    }
}

#[cfg(test)]
pub(crate) mod tests;
