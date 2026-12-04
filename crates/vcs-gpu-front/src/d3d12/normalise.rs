//! The normalise pass of indirect executions on Direct3D 12 (always on; module notes of
//! [`crate::indirect`] and [`crate::meshclamp`]).
//!
//! A pass is one compute dispatch per source buffer ([`NORMALISE`]): each group copies
//! one execution's records from title memory into a **scratch buffer of the list's own**,
//! its work's counts bounded ([`crate::indirect::normalise_record`]), and counts the
//! records it changed, by reason, in a counter the CPU reads in place (a CPU-visible
//! buffer the card writes; [`crate::indirect::clamps`]). The execution then reads its
//! records from the scratch buffer. Before the pass the scratch buffer goes to unordered
//! access, after it to indirect arguments (legacy transitions, or enhanced buffer
//! barriers).
//!
//! **Lifetime.** Scratch and job-table buffers are kept per host list object (its
//! address): the host gives a list out again only once its last run has passed its
//! fence, so the buffers it used then are free when it is recorded again. A recording's
//! place in them, and its plan, live in the list's `own` slot, which is new at each
//! opening (buffers decay to their common state between runs, so each recording starts
//! them there).

use std::collections::HashMap;
use std::sync::Mutex;

use vcs_gpu_back::d3d12::{D3d12Host, D3d12Rec};
use vcs_gpu_back::{BarrierModel, Host, HostKind};
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use super::{HostObjects, compile};
use crate::encode::Skip;

/// The normalise kernel: group `first + g` copies job `first + g`'s records (`bytes`
/// bytes each, `stride` apart) from `src` into `dst`, and bounds the counts of each
/// record's work at `work` as [`crate::indirect::normalise_record`] does for the job's
/// `kind`, `elements` indices in the bound index buffer (`0xFFFFFFFF`: not known). Each
/// record changed is counted at the word of its reason in `counts`
/// ([`crate::indirect::CLAMP_REASONS`]), and the last dispatch and draw zeroed are kept
/// after them ([`crate::indirect::CLAMP_WORDS`]). A dispatch job with room for cut
/// dispatches (`room` > 0) cuts a record past 65,535 groups in a dimension as
/// [`crate::indirect::split_dispatch`] does: it takes slots from the count at `cut` in
/// `dst` (zeroed first) and writes each piece at `cut + 16 + 24 * slot` as the group
/// offset then the three counts; pieces past the room are written as nothing (offset and
/// counts 0) and the record is then zeroed as before. A job is twelve words: source
/// offset, records, stride, destination offset, work offset, record bytes, kind,
/// elements, cut, room, and two unused.
pub const NORMALISE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1), SRV(t0), UAV(u2)"
cbuffer N : register(b0) { uint jobs; uint first; };
RWByteAddressBuffer dst : register(u0);
RWByteAddressBuffer src : register(u1);
ByteAddressBuffer table : register(t0);
RWByteAddressBuffer counts : register(u2);
static const uint DIM_MAX = 65535;
static const uint DISPATCH_MAX = 1u << 28;
static const uint DRAW_MAX = 1u << 30;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
    bool live = g.x < jobs;
    uint job = (first + (live ? g.x : 0)) * 48;
    uint4 a = table.Load4(job);
    uint4 b = table.Load4(job + 16);
    uint4 c = table.Load4(job + 32);
    // The cut dispatches' count starts at 0 before any record takes slots.
    if (live && c.y != 0 && t.x == 0) dst.Store(c.x, 0);
    DeviceMemoryBarrierWithGroupSync();
    if (!live) return;
    for (uint r = t.x; r < a.y; r += 64) {
        uint s = a.x + r * a.z;
        uint d = a.w + r * a.z;
        for (uint i = 0; i < b.y; i += 4) dst.Store(d + i, src.Load(s + i));
        uint3 m = src.Load3(s + b.x);
        if (b.z == 0) {
            // A mesh dispatch: one-dimensional.
            bool past = m.x > DIM_MAX;
            dst.Store3(d + b.x, uint3(past ? 0 : m.x, 1, 1));
            if (past) counts.InterlockedAdd(0, 1);
            if (m.y != 1 || m.z != 1) counts.InterlockedAdd(4, 1);
        } else if (b.z == 1) {
            // A dispatch: each dimension and the product bounded (x * y is computed only
            // once x is at most DISPATCH_MAX / y).
            bool dim = m.x > DIM_MAX || m.y > DIM_MAX || m.z > DIM_MAX;
            bool many = m.y != 0 && m.z != 0 && (m.x > DISPATCH_MAX / m.y || m.x * m.y > DISPATCH_MAX / m.z);
            bool cut = false;
            if (dim && !many && c.y != 0 && m.x != 0 && m.y != 0 && m.z != 0) {
                uint3 n = (m - 1) / DIM_MAX + 1;
                uint total = n.x * n.y * n.z;
                uint at;
                dst.InterlockedAdd(c.x, total, at);
                cut = at + total <= c.y;
                for (uint k = 0; k < total && at + k < c.y; k++) {
                    uint3 o = uint3(k % n.x, k / n.x % n.y, k / (n.x * n.y)) * DIM_MAX;
                    uint p = c.x + 16 + (at + k) * 24;
                    dst.Store3(p, cut ? o : uint3(0, 0, 0));
                    dst.Store3(p + 12, cut ? min(m - o, DIM_MAX) : uint3(0, 0, 0));
                }
                if (cut) counts.InterlockedAdd(44, 1);
            }
            if (dim || many) {
                dst.Store3(d + b.x, uint3(0, 0, 0));
                if (!cut) {
                    counts.InterlockedAdd(dim ? 8 : 12, 1);
                    counts.Store3(24, m);
                }
            }
        } else {
            // A draw (count, instances, first) or an indexed draw (count, instances,
            // first index): within the index buffer, then within the bound.
            uint n = m.x;
            if (b.z == 3 && b.w != 0xFFFFFFFF) {
                uint room = b.w > m.z ? b.w - m.z : 0;
                if (n > room) {
                    n = room;
                    counts.InterlockedAdd(20, 1);
                }
            }
            uint inst = m.y;
            if (inst != 0 && n > DRAW_MAX / inst) {
                n = 0;
                inst = 0;
                counts.InterlockedAdd(16, 1);
                counts.Store2(36, m.xy);
            }
            if (n != m.x || inst != m.y) dst.Store2(d + b.x, uint2(n, inst));
        }
    }
}
"#;

use crate::indirect::CLAMP_WORDS;

/// Bytes of one job.
const JOB: u64 = 48;
/// Bytes of the cut dispatches' area of a member that may cut its records: the count
/// (padded to 16 bytes), then [`crate::indirect::SPLIT_MAX`] pieces of six words (group
/// offset, counts), and 16 bytes the execution that reads the counts alone (12 bytes in)
/// may count as read past the last piece.
pub const CUT_BYTES: u64 = 16 + 24 * crate::indirect::SPLIT_MAX as u64 + 16;
/// Bytes of a scratch or job-table buffer, unless one pass needs more.
const CHUNK: u64 = 64 << 10;
/// Groups of one dispatch at most.
const GROUPS: u32 = 65_535;

/// One indirect execution whose records a pass copies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    /// Its index in the segment.
    pub index: usize,
    /// Title address of its first record.
    pub args: u64,
    pub records: u32,
    pub stride: u32,
    /// Bytes of one record's arguments.
    pub bytes: u32,
    /// Offset of the work (its draw or dispatch) in a record.
    pub work: u32,
    /// Its work's kind (`crate::indirect::job_kind`).
    pub kind: u32,
    /// Indices in the index buffer bound for it, from the buffer's start (`u32::MAX`:
    /// not known).
    pub elements: u32,
    /// A dispatch whose program takes a group offset: a record past 65,535 groups in a
    /// dimension is cut into pieces ([`CUT_BYTES`] after its records).
    pub split: bool,
}

impl Member {
    /// Title memory its records take.
    #[must_use]
    pub fn span(&self) -> u64 {
        u64::from(self.records.saturating_sub(1)) * u64::from(self.stride) + u64::from(self.bytes)
    }

    /// Where its cut dispatches' area starts after its copied records (16-byte aligned).
    #[must_use]
    pub fn cut_at(&self) -> u64 {
        (u64::from(self.records) * u64::from(self.stride)).next_multiple_of(16)
    }

    /// Bytes its copy takes in the scratch buffer (16-byte aligned).
    fn scratch(&self) -> u64 {
        self.cut_at() + if self.split { CUT_BYTES } else { 0 }
    }
}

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
    scratch: Vec<Chunk>,
    jobs: Vec<Chunk>,
}

/// A recording's place in its arena: the chunk in use and the bytes taken in it.
type Cursor = Option<(usize, u64)>;

/// What a recording keeps (`D3d12Rec::own`).
#[derive(Default)]
pub struct ListState {
    /// Planned passes by the index of the work they go before: their executions, and
    /// whether a barrier on title memory goes before them.
    batches: HashMap<usize, (Vec<Member>, bool)>,
    /// Executions already copied: where their records are.
    done: HashMap<usize, (ID3D12Resource, u64)>,
    scratch: Cursor,
    jobs: Cursor,
    /// Scratch chunks written in this recording (their state is indirect arguments).
    written: Vec<bool>,
    /// Where texture-region copies took their rows and jobs ([`super::texcopy`]).
    pub copies: super::texcopy::Cursors,
}

impl ListState {
    pub fn plan(&mut self, batches: Vec<(usize, Vec<Member>, bool)>) {
        self.batches = batches.into_iter().map(|(at, m, o)| (at, (m, o))).collect();
    }
}

/// The list's [`ListState`], made when the recording has none.
pub fn list_state(rec: &mut D3d12Rec) -> &mut ListState {
    if !rec.own.as_ref().is_some_and(|o| o.is::<ListState>()) {
        rec.own = Some(Box::new(ListState::default()));
    }
    rec.own.as_mut().and_then(|o| o.downcast_mut::<ListState>()).expect("made above")
}

/// The pass's kernel, its counter, and the lists' buffers.
pub struct Normaliser {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    counter_va: u64,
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

/// Maps a buffer whole for its life; its address.
fn mapped(res: &ID3D12Resource) -> Result<usize, String> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a CPU-visible buffer of ours, mapped once and never unmapped.
    unsafe { res.Map(0, None, Some(&raw mut p)) }.map_err(|e| e.to_string())?;
    Ok(p as usize)
}

impl Normaliser {
    /// The kernel and the counter. The counter is a CPU-readable buffer the card writes
    /// (a custom heap in system memory, mapped for good); where the device refuses one,
    /// a buffer on the card stands in and the card's counts are not reported.
    pub fn new(device: &ID3D12Device) -> Result<Self, String> {
        let code = compile(NORMALISE, "main", "cs_5_1")?;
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
        let custom = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let counter = match made(device, &custom, 256, uav, D3D12_RESOURCE_STATE_COMMON).and_then(|c| mapped(&c).map(|m| (c, m))) {
            Ok((c, at)) => {
                // SAFETY: the counter's mapped bytes (256), before any pass writes them.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, 4 * CLAMP_WORDS) };
                let keep = c.clone();
                crate::indirect::set_clamp_reader(Box::new(move || {
                    let _alive = &keep;
                    // SAFETY: the counter stays mapped while `keep` holds it; the card
                    // writes the words atomically, so a read sees a whole value.
                    std::array::from_fn(|i| unsafe { std::ptr::read_volatile((at as *const u32).add(i)) })
                }));
                c
            }
            Err(e) => {
                tracing::warn!(error = %e, "no CPU-readable counter for the indirect normalise pass: its counts are not reported");
                let card = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                made(device, &card, 256, uav, D3D12_RESOURCE_STATE_COMMON)?
            }
        };
        // SAFETY: a buffer of ours.
        let counter_va = unsafe { counter.GetGPUVirtualAddress() };
        // The counter lives as long as the process (the reader holds it, or it leaks).
        std::mem::forget(counter);
        Ok(Self {
            root,
            pso,
            counter_va,
            arenas: Mutex::new(HashMap::new()),
        })
    }

    /// Space for `bytes` in the list's buffers of one kind (`jobs`: the job tables, on an
    /// upload heap; else scratch on the card): the chunk's index and resource, its GPU
    /// address, its mapped address, and the offset taken.
    fn take(&self, device: &ID3D12Device, key: usize, cursor: &mut Cursor, jobs: bool, bytes: u64) -> Result<(usize, ID3D12Resource, u64, usize, u64), Skip> {
        let mut arenas = self.arenas.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let arena = arenas.entry(key).or_default();
        let chunks = if jobs { &mut arena.jobs } else { &mut arena.scratch };
        let next = match *cursor {
            Some((i, used)) => {
                let at = used.next_multiple_of(JOB);
                if let Some(c) = chunks.get(i)
                    && at + bytes <= c.bytes
                {
                    *cursor = Some((i, at + bytes));
                    return Ok((i, c.res.clone(), c.va, c.mapped, at));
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
                made(device, &props, size, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ).and_then(|r| mapped(&r).map(|m| (r, m)))
            } else {
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                made(device, &props, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON).map(|r| (r, 0))
            };
            let (res, mapped) = made.map_err(|e| {
                tracing::error!(error = %e, "no buffer for the indirect normalise pass");
                Skip::Unsupported("a buffer for the indirect normalise pass")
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
        Ok((next, c.res.clone(), c.va, c.mapped, 0))
    }

    /// Records a pass over `members` on `rec` (after a barrier on title memory if
    /// `ordered`); where each one's records now are. Members whose records are not on
    /// the card are left out.
    pub fn pass<O: HostObjects>(&self, host: &D3d12Host, rec: &mut D3d12Rec, objects: &O, members: &[Member], ordered: bool) -> Result<Vec<(usize, ID3D12Resource, u64)>, Skip> {
        if rec.kind == HostKind::Copy {
            return Err(Skip::Unsupported("an indirect execution on a list that runs no shader"));
        }
        // Each member's source buffer and GPU address.
        let mut found: Vec<(&Member, usize, u64)> = members
            .iter()
            .filter_map(|m| {
                let (res, _) = objects.locate(m.args, m.span())?;
                let va = objects.gpu_address(m.args)?;
                Some((m, res.as_raw() as usize, va))
            })
            .collect();
        if found.is_empty() {
            return Err(Skip::Missing("indirect arguments on the card"));
        }
        found.sort_by_key(|&(_, buffer, va)| (buffer, va));
        let key = rec.list.as_raw() as usize;
        let device = host.device().clone();
        let total: u64 = found.iter().map(|(m, ..)| m.scratch()).sum();
        let mut state = std::mem::take(list_state(rec));
        let got = self.record(host, rec, &device, key, &mut state, &found, total, ordered);
        *list_state(rec) = state;
        got
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        host: &D3d12Host,
        rec: &mut D3d12Rec,
        device: &ID3D12Device,
        key: usize,
        state: &mut ListState,
        found: &[(&Member, usize, u64)],
        total: u64,
        ordered: bool,
    ) -> Result<Vec<(usize, ID3D12Resource, u64)>, Skip> {
        let (chunk, scratch, scratch_va, _, base) = self.take(device, key, &mut state.scratch, false, total)?;
        let (_, _table, table_va, table_at, jobs_at) = self.take(device, key, &mut state.jobs, true, found.len() as u64 * JOB)?;
        // Jobs, and the dispatches over them: one per source buffer and 4 GiB window.
        let mut out = Vec::with_capacity(found.len());
        let mut dispatches: Vec<(u64, u32, u32)> = Vec::new(); // source base, first job, jobs
        let mut dst = base;
        for (j, &(m, buffer, va)) in found.iter().enumerate() {
            let fits = |b: u64| u32::try_from(va - b + m.span()).is_ok();
            let same = j > 0 && found[j - 1].1 == buffer;
            match dispatches.last_mut() {
                Some((b, _, n)) if same && fits(*b) && *n < GROUPS => *n += 1,
                _ => dispatches.push((va & !3, j as u32, 1)),
            }
            let src_base = dispatches.last().expect("pushed").0;
            let (cut, room) = if m.split { ((dst + m.cut_at()) as u32, crate::indirect::SPLIT_MAX) } else { (0, 0) };
            let job: [u32; 12] = [(va - src_base) as u32, m.records, m.stride, dst as u32, m.work, m.bytes, m.kind, m.elements, cut, room, 0, 0];
            // SAFETY: the job table's mapped bytes, taken for this pass above; the card
            // reads them only once the list runs.
            unsafe {
                let at = (table_at as *mut u8).add((jobs_at + j as u64 * JOB) as usize);
                std::ptr::copy_nonoverlapping(job.as_ptr().cast::<u8>(), at, JOB as usize);
            }
            out.push((m.index, scratch.clone(), dst));
            dst += m.scratch();
        }
        if ordered && let Some(b) = vcs_gpu_back::barrier::title_memory_between(host.model(), rec.kind) {
            host.barriers(rec, &[b]);
        }
        if state.written.len() <= chunk {
            state.written.resize(chunk + 1, false);
        }
        let fresh = !state.written[chunk];
        state.written[chunk] = true;
        barrier(host.model(), rec, &scratch, if fresh { Before::Common } else { Before::Indirect });
        let list = &rec.list;
        // SAFETY: an open list; our own root signature, pipeline and buffers, alive while
        // the list may run (the arena keeps them until the list is recorded again).
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            for &(src, first, n) in &dispatches {
                let constants = [n, first];
                list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                list.SetComputeRootUnorderedAccessView(1, scratch_va);
                list.SetComputeRootUnorderedAccessView(2, src);
                list.SetComputeRootShaderResourceView(3, table_va + jobs_at);
                list.SetComputeRootUnorderedAccessView(4, self.counter_va);
                list.Dispatch(n, 1, 1);
            }
        }
        barrier(host.model(), rec, &scratch, Before::Written);
        crate::indirect::note_normalised(found.iter().map(|(m, ..)| u64::from(m.records)).sum());
        Ok(out)
    }

    /// Where execution `index`'s records are once normalised: copied by the pass
    /// planned for it (recorded now if it starts here), or by a pass of its own.
    pub fn records<O: HostObjects>(&self, host: &D3d12Host, rec: &mut D3d12Rec, objects: &O, index: Option<usize>, alone: &Member) -> Result<(ID3D12Resource, u64), Skip> {
        if let Some(i) = index {
            let state = list_state(rec);
            if let Some(d) = state.done.get(&i) {
                return Ok(d.clone());
            }
            if let Some((members, ordered)) = state.batches.remove(&i) {
                let got = self.pass(host, rec, objects, &members, ordered);
                if let Ok(got) = got {
                    let state = list_state(rec);
                    for (m, res, off) in got {
                        state.done.insert(m, (res, off));
                    }
                    if let Some(d) = state.done.get(&i) {
                        return Ok(d.clone());
                    }
                }
            }
        }
        let got = self.pass(host, rec, objects, std::slice::from_ref(alone), false)?;
        got.into_iter()
            .next()
            .map(|(_, r, o)| (r, o))
            .ok_or(Skip::Missing("indirect arguments on the card"))
    }
}

/// What the scratch buffer was used for before a barrier.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Before {
    /// Nothing in this list (common state).
    Common,
    /// Indirect arguments: it goes to unordered access.
    Indirect,
    /// Just written by the pass: it goes to indirect arguments.
    Written,
}

/// The scratch buffer's barrier on `rec` (module notes).
fn barrier(model: BarrierModel, rec: &D3d12Rec, res: &ID3D12Resource, before: Before) {
    match model {
        BarrierModel::Legacy => {
            let (from, to) = match before {
                Before::Common => (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                Before::Indirect => (D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                Before::Written => (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
            };
            let b = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: a borrowed pointer; `res` outlives the call.
                        pResource: unsafe { std::mem::transmute_copy(res) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: from,
                        StateAfter: to,
                    }),
                },
            };
            // SAFETY: an open list; the resource is alive through the call.
            unsafe { rec.list.ResourceBarrier(&[b]) };
        }
        BarrierModel::Enhanced => {
            let (sb, sa, ab, aa) = match before {
                Before::Common => (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS),
                Before::Indirect => (
                    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                ),
                Before::Written => (
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                ),
            };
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
                Err(e) => tracing::error!(error = %e, "an enhanced host whose list has no Barrier: the scratch buffer's barrier dropped"),
            }
        }
    }
}
