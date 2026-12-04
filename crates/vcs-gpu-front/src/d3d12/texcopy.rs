//! Texture-region copies made through a buffer, and their landing in title memory
//! ([`vcs_gpu_back::d3d12::texcopy`], #177).
//!
//! A copy between textures whose formats D3D12 does not copy between, but whose elements
//! have one size, goes through rows of a **scratch buffer of the list's own**: the source
//! region into them in the source's format, then the rows into the destination in its
//! format. A copy into a texture the card only reads also goes through them (when its
//! source is a texture), and a compute pass then writes the same elements from the rows
//! into the texture's title memory on the card, in its console layout; a copy from a
//! footprint in title memory takes its rows from there. The bytes it writes are declared
//! to the encoder ([`crate::encode::note_landed`]).
//!
//! **Lifetime** (as the normalise pass's buffers): scratch rows and job tables are kept
//! per host list object; the host gives a list out again only once its last run has
//! passed its fence. Each use takes rows no earlier use of the recording took, starts
//! from the common state and goes back to it (legacy), so uses need no tracking.

use std::collections::HashMap;
use std::sync::Mutex;

use vcs_gpu_back::d3d12::texcopy::{Landing, Through};
use vcs_gpu_back::d3d12::{D3d12Host, D3d12Rec};
use vcs_gpu_back::{BarrierModel, Host, HostKind};
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use super::{HostObjects, compile};
use crate::encode::Skip;

/// Bytes of a scratch or job-table buffer, unless one copy needs more.
const CHUNK: u64 = 4 << 20;
/// Most bytes one copy's rows take.
pub const ROWS_MAX: u64 = 256 << 20;
/// Threads of one dispatch at most (65,535 groups of 64).
const THREADS: u32 = 65_535 * 64;

/// A buffer of a list's own.
struct Chunk {
    res: ID3D12Resource,
    bytes: u64,
    va: u64,
    /// Where it is mapped (job tables, on an upload heap), as an address.
    mapped: usize,
}

/// The buffers of one host list object.
#[derive(Default)]
struct Arena {
    rows: Vec<Chunk>,
    jobs: Vec<Chunk>,
}

/// A recording's place in its arena: the chunk in use and the bytes taken in it.
type Cursor = Option<(usize, u64)>;

/// What a recording keeps (in the normalise pass's list state).
#[derive(Default)]
pub struct Cursors {
    rows: Cursor,
    jobs: Cursor,
}

/// The landing kernel and the lists' buffers.
pub struct Copier {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    arenas: Mutex<HashMap<usize, Arena>>,
}

/// A buffer of `bytes` on `props`, in `state`.
fn made(device: &ID3D12Device, props: &D3D12_HEAP_PROPERTIES, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain resource creation.
    unsafe { device.CreateCommittedResource(props, D3D12_HEAP_FLAG_NONE, &raw const desc, state, None, &raw mut out) }.map_err(|e| e.to_string())?;
    out.ok_or_else(|| "no buffer".to_owned())
}

/// What the scratch rows are used as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Use {
    Common,
    CopyDest,
    CopySource,
    Unordered,
}

impl Use {
    const fn legacy(self) -> D3D12_RESOURCE_STATES {
        match self {
            Self::Common => D3D12_RESOURCE_STATE_COMMON,
            Self::CopyDest => D3D12_RESOURCE_STATE_COPY_DEST,
            Self::CopySource => D3D12_RESOURCE_STATE_COPY_SOURCE,
            Self::Unordered => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        }
    }

    const fn enhanced(self) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
        match self {
            Self::Common => (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS),
            Self::CopyDest => (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST),
            Self::CopySource => (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE),
            Self::Unordered => (D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
        }
    }
}

/// The scratch buffer's barrier on `rec`, from one use to the next.
fn barrier(model: BarrierModel, rec: &D3d12Rec, res: &ID3D12Resource, from: Use, to: Use) {
    match model {
        BarrierModel::Legacy => {
            let b = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: a borrowed pointer; `res` outlives the call.
                        pResource: unsafe { std::mem::transmute_copy(res) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: from.legacy(),
                        StateAfter: to.legacy(),
                    }),
                },
            };
            // SAFETY: an open list; the resource is alive through the call.
            unsafe { rec.list.ResourceBarrier(&[b]) };
        }
        BarrierModel::Enhanced => {
            let ((sb, ab), (sa, aa)) = (from.enhanced(), to.enhanced());
            let b = D3D12_BUFFER_BARRIER {
                SyncBefore: sb,
                SyncAfter: sa,
                AccessBefore: ab,
                AccessAfter: aa,
                // SAFETY: a borrowed pointer; `res` outlives the call.
                pResource: unsafe { std::mem::transmute_copy(res) },
                Offset: 0,
                Size: u64::MAX,
            };
            let group = D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &raw const b },
            };
            match rec.list.cast::<ID3D12GraphicsCommandList7>() {
                // SAFETY: an open list; the barrier and resource outlive the call.
                Ok(l7) => unsafe { l7.Barrier(&[group]) },
                Err(e) => tracing::error!(error = %e, "an enhanced host whose list has no Barrier: the copy rows' barrier dropped"),
            }
        }
    }
}

/// A copy location borrowing `res` (no reference taken: the caller keeps it alive).
fn location(res: &ID3D12Resource, at: D3D12_TEXTURE_COPY_LOCATION_0, kind: D3D12_TEXTURE_COPY_TYPE) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer in a `ManuallyDrop`, never released through it.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: kind,
        Anonymous: at,
    }
}

/// `VCSTORE_TEXCOPY_LAND`: whether a copy into a texture the card only reads also lands
/// in title memory (module notes). Unset (the default), a copy of a whole subresource
/// lands, and a copy of part of one changes the texture's host copy alone: opening boots
/// that landed those too crashed in loading, while boots that landed only whole
/// subresources ran 300 s (the partial copies were pages copied into large single-mip
/// textures). While that crash is investigated, `1` lands partial copies too, and `0`
/// lands none, as before #177. Copies between formats of one element size go through a
/// buffer either way.
#[must_use]
pub fn land_on() -> bool {
    LAND_IN_TESTS.load(std::sync::atomic::Ordering::Relaxed) || land_mode() != Land::Off
}

/// Whether a copy of part of its subresource lands too (`VCSTORE_TEXCOPY_LAND=1`).
#[must_use]
pub fn land_partial() -> bool {
    LAND_IN_TESTS.load(std::sync::atomic::Ordering::Relaxed) || land_mode() == Land::All
}

/// What `VCSTORE_TEXCOPY_LAND` asks ([`land_on`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Land {
    Off,
    Whole,
    All,
}

fn land_mode() -> Land {
    static MODE: std::sync::OnceLock<Land> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VCSTORE_TEXCOPY_LAND").as_deref() {
        Ok("0") => Land::Off,
        Ok("1") => Land::All,
        _ => Land::Whole,
    })
}

/// Turns [`land_on`] on for this crate's tests, whatever the environment says.
pub(crate) static LAND_IN_TESTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Landings of part of a subresource so far: the first [`LANDINGS_SAID`] are said, and
/// then each power of two.
static PARTIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Landings said in the log so far (the first [`LANDINGS_SAID`]).
static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The first landings recorded are said in the log, each with its texture.
pub const LANDINGS_SAID: u32 = 64;
/// Past them, the first landing into each texture is said, for this many textures.
pub const TEXTURES_SAID: usize = 512;

/// A landing recorded into a texture the card only reads: the first [`LANDINGS_SAID`] are
/// said in the log (texture, subresource, mip and slice, the host's and the layout's mip
/// counts, where the copy starts, elements, the span it may write and the pages and bytes
/// declared written, and the other textures the card only reads whose title memory that
/// span reaches). Landings of part of a subresource are counted, and said too.
pub fn said(host: &D3d12Host, texture: u32, sub: u32, host_mips: u32, at: [u32; 3], land: &Landing) {
    // The first landings, and past them the first landing into each texture (at most
    // [`TEXTURES_SAID`] textures).
    static TEXTURES: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let new_texture = {
        let mut t = TEXTURES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let new = !t.contains(&texture) && t.len() < TEXTURES_SAID;
        if new {
            t.push(texture);
        }
        new
    };
    // Landings of part of a subresource (#212) are counted: the first said, then each
    // power of two.
    let partial = !land.whole && {
        let n = PARTIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        n <= u64::from(LANDINGS_SAID) || n.is_power_of_two()
    };
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < LANDINGS_SAID || new_texture || partial {
        // Other textures the card only reads whose title memory the declared span reaches
        // (aliases; buffers are not known here).
        let others = host.read_only_overlapping(vcs_graph::ResourceId(texture), land.span);
        tracing::info!(
            texture,
            sub,
            mip = land.mip,
            slice = land.slice,
            host_mips,
            layout_mips = land.mips,
            ?at,
            elements = land.elements,
            address = format_args!("{:#x}", land.address),
            span = format_args!("{:#x}..{:#x}", land.span.start, land.span.end),
            written_runs = land.written.len(),
            written_bytes = land.written.iter().map(|w| w.end - w.start).sum::<u64>(),
            mode = land.words[0],
            whole = land.whole,
            ?others,
            partial = PARTIAL.load(std::sync::atomic::Ordering::Relaxed),
            "texture-region copy landing in title memory"
        );
    }
}

/// Copies whose landing was not made, by reason (counted, and said at powers of two).
static NOT_LANDED: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);

/// A copy into a texture the card only reads that does not land in title memory: its
/// host copy alone holds it, until a fill replaces it (as before #177).
pub fn not_landed(why: &'static str) {
    let mut g = NOT_LANDED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let n = g.get_or_insert_with(HashMap::new).entry(why).or_insert(0);
    *n += 1;
    if n.is_power_of_two() {
        tracing::info!(why, copies = *n, "texture-region copies into a texture the card only reads not landed in title memory");
    }
}

impl Copier {
    /// The landing kernel.
    pub fn new(device: &ID3D12Device) -> Result<Self, String> {
        let code = compile(vcs_gpu_back::d3d12::texcopy::SOURCE, "main", "cs_5_1")?;
        // SAFETY: plain object creation from the shader's own root signature.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).map_err(|e| e.to_string())?;
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = device.CreateComputePipelineState(&raw const desc).map_err(|e| e.to_string())?;
            (root, pso)
        };
        Ok(Self { root, pso, arenas: Mutex::new(HashMap::new()) })
    }

    /// Space for `bytes` (aligned to `align`) in the list's buffers of one kind (`jobs`:
    /// job tables, on an upload heap; else rows on the card): the resource, its GPU
    /// address, its mapped address, and the offset taken.
    fn take(&self, device: &ID3D12Device, key: usize, cursor: &mut Cursor, jobs: bool, bytes: u64, align: u64) -> Result<(ID3D12Resource, u64, usize, u64), Skip> {
        let mut arenas = self.arenas.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let arena = arenas.entry(key).or_default();
        let chunks = if jobs { &mut arena.jobs } else { &mut arena.rows };
        let next = match *cursor {
            Some((i, used)) => {
                let at = used.next_multiple_of(align);
                if let Some(c) = chunks.get(i)
                    && at + bytes <= c.bytes
                {
                    *cursor = Some((i, at + bytes));
                    return Ok((c.res.clone(), c.va, c.mapped, at));
                }
                i + 1
            }
            None => 0,
        };
        // The chunk at `next` is not used yet in this recording, and its last run is over.
        if chunks.get(next).is_none_or(|c| c.bytes < bytes) {
            let size = bytes.max(CHUNK);
            let made = if jobs {
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
                made(device, &props, size, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ).and_then(|r| {
                    let mut p = std::ptr::null_mut();
                    // SAFETY: an upload buffer of ours, mapped once and never unmapped.
                    unsafe { r.Map(0, None, Some(&raw mut p)) }.map_err(|e| e.to_string())?;
                    Ok((r, p as usize))
                })
            } else {
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                made(device, &props, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON).map(|r| (r, 0))
            };
            let (res, mapped) = made.map_err(|e| {
                tracing::error!(error = %e, "no buffer for texture-region copies");
                Skip::Unsupported("a buffer for texture-region copies")
            })?;
            // SAFETY: a buffer of ours.
            let va = unsafe { res.GetGPUVirtualAddress() };
            let chunk = Chunk { res, bytes: size, va, mapped };
            if next < chunks.len() {
                chunks[next] = chunk;
            } else {
                chunks.push(chunk);
            }
        }
        let c = &chunks[next];
        *cursor = Some((next, bytes));
        Ok((c.res.clone(), c.va, c.mapped, 0))
    }

    /// Records the copy of `plan` from subresource `src_sub` of `src` into `dst_sub` of
    /// `dst` at `at` through rows of the list's own; with `land`, the pass that writes
    /// the same elements into title memory from those rows (its job made for rows at
    /// offset 0 with the plan's pitch). Whether it landed: a landing that cannot be made
    /// leaves the copy made, counted ([`not_landed`]).
    #[allow(clippy::too_many_arguments)]
    pub fn through<O: HostObjects>(
        &self,
        host: &D3d12Host,
        rec: &mut D3d12Rec,
        objects: &O,
        (dst, dst_sub, at): (&ID3D12Resource, u32, [u32; 3]),
        (src, src_sub): (&ID3D12Resource, u32),
        plan: &Through,
        land: Option<&Landing>,
    ) -> Result<bool, Skip> {
        if plan.bytes > ROWS_MAX {
            return Err(Skip::Unsupported("a texture-region copy larger than its rows"));
        }
        let key = rec.list.as_raw() as usize;
        let device = host.device().clone();
        let mut cursors = std::mem::take(&mut super::normalise::list_state(rec).copies);
        let got = self.take(&device, key, &mut cursors.rows, false, plan.bytes, u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
        super::normalise::list_state(rec).copies = cursors;
        let (rows, rows_va, _, offset) = got?;
        let model = host.model();
        barrier(model, rec, &rows, Use::Common, Use::CopyDest);
        let placed = |f: D3D12_SUBRESOURCE_FOOTPRINT| {
            location(&rows, D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offset, Footprint: f } }, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT)
        };
        let sub = |res: &ID3D12Resource, i: u32| location(res, D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i }, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX);
        let (into_rows, from_src) = (placed(plan.src_rows), sub(src, src_sub));
        // SAFETY: an open list; every location borrows a resource alive while the list
        // may run (the host keeps its textures, the arena its rows).
        unsafe { rec.list.CopyTextureRegion(&raw const into_rows, 0, 0, 0, &raw const from_src, Some(&raw const plan.src_box)) };
        barrier(model, rec, &rows, Use::CopyDest, Use::CopySource);
        let (into_dst, from_rows) = (sub(dst, dst_sub), placed(plan.dst_rows));
        // SAFETY: as above.
        unsafe { rec.list.CopyTextureRegion(&raw const into_dst, at[0], at[1], at[2], &raw const from_rows, None) };
        let Some(l) = land else {
            barrier(model, rec, &rows, Use::CopySource, Use::Common);
            return Ok(false);
        };
        barrier(model, rec, &rows, Use::CopySource, Use::Unordered);
        let landed = self.land(host, rec, objects, l, rows_va + offset);
        barrier(model, rec, &rows, Use::Unordered, Use::Common);
        Ok(landed.is_ok())
    }

    /// Records the pass that writes `land`'s elements, read from rows at GPU address
    /// `src`, into the texture's title memory on the card.
    pub fn land<O: HostObjects>(&self, host: &D3d12Host, rec: &mut D3d12Rec, objects: &O, land: &Landing, src: u64) -> Result<(), Skip> {
        let r = self.land_inner(host, rec, objects, land, src);
        if let Err(Skip::Missing(why) | Skip::Unsupported(why)) = r {
            not_landed(why);
        }
        r
    }

    fn land_inner<O: HostObjects>(&self, host: &D3d12Host, rec: &mut D3d12Rec, objects: &O, land: &Landing, src: u64) -> Result<(), Skip> {
        if rec.kind == HostKind::Copy {
            return Err(Skip::Unsupported("a landing on a list that runs no shader"));
        }
        if land.elements == 0 {
            return Ok(());
        }
        let reach = land.span.end.saturating_sub(land.address);
        objects.locate(land.address, reach).ok_or(Skip::Missing("title memory on the card"))?;
        let title = objects.gpu_address(land.address).ok_or(Skip::Missing("title memory on the card"))?;
        let key = rec.list.as_raw() as usize;
        let device = host.device().clone();
        let bytes = 4 * land.words.len() as u64;
        let mut cursors = std::mem::take(&mut super::normalise::list_state(rec).copies);
        let got = self.take(&device, key, &mut cursors.jobs, true, bytes, 256);
        super::normalise::list_state(rec).copies = cursors;
        let (_, job_va, mapped, at) = got?;
        // SAFETY: the job table's mapped bytes, taken for this landing above; the card
        // reads them only once the list runs.
        unsafe { std::ptr::copy_nonoverlapping(land.words.as_ptr().cast::<u8>(), (mapped as *mut u8).add(at as usize), bytes as usize) };
        let between = vcs_gpu_back::barrier::title_memory_between(host.model(), rec.kind);
        if let Some(b) = between {
            host.barriers(rec, &[b]);
        }
        let list = &rec.list;
        let mut first = 0u32;
        // SAFETY: an open list; our own root signature, pipeline and buffers, alive while
        // the list may run (the arena keeps them until the list is recorded again).
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            while first < land.elements {
                let n = (land.elements - first).min(THREADS);
                list.SetComputeRoot32BitConstants(0, 1, (&raw const first).cast(), 0);
                list.SetComputeRootUnorderedAccessView(1, title);
                list.SetComputeRootUnorderedAccessView(2, src);
                list.SetComputeRootShaderResourceView(3, job_va + at);
                list.Dispatch(n.div_ceil(64), 1, 1);
                first += n;
            }
        }
        if let Some(b) = between {
            host.barriers(rec, &[b]);
        }
        Ok(())
    }
}
