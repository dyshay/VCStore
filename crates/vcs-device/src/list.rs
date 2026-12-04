// The list object's layout and its method places follow VIctory (GPL-3.0),
// crates/victory-gpu/src/list.rs at 3126bff1 (its "newer" table); the methods are new.
//! Command allocators and command lists.
//!
//! **Layout.** The title's inlined code writes packets itself while the list's put
//! pointer is below its limits. Ours are all zero, so every inline check fails and every
//! command reaches a method of the table. What the inlined code still touches whatever
//! the limits sits where it expects it: the type at 0x10, the put pointers at 0x18, the
//! CPU state at 0x140, the two 128-entry root header tables, and the 8-dword pipeline
//! shadow at 0x544 (setting a pipeline copies its packet there before the limit check).
//!
//! **Methods** only append their arguments to the list's stream (`gpu-front`'s
//! [`stream`]), by design; the queue decodes it at submission
//! ([`built`]). Methods with nothing to record on the host (markers, hints, debug state)
//! do nothing; the others the stream does not carry yet log their table offset once
//! (`vcs-res`'s missing slots), so a run shows what to write next.
//!
//! **Copy lists** are the console's DMA lists, with a table of their own.

use std::sync::{Mutex, MutexGuard, PoisonError};

use vcs_gpu_front::stream::{
    self, Bind, Call, DepthView, IndexBuffer, PipelineId, RootSigId, RootValue, Scissor, SignatureId, VertexBuffer,
    Viewport,
};
use std::sync::atomic::{AtomicU32, Ordering};

use vcs_graph::{Call as Call0, Front, List, OpenId, Queue, Subresource};
use vcs_res::object::{self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid};

use crate::memory::{self, MemType};
use crate::resource;

pub const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(0x6102_dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]),
    vcs_res::format::PAGEABLE_IIDS[0],
    vcs_res::format::PAGEABLE_IIDS[1],
    vcs_res::format::PAGEABLE_IIDS[2],
];

/// `ID3D12CommandList`, `ID3D12GraphicsCommandList` .. `8`, the DMA list, and the
/// device child, object and unknown interfaces. The console's ids of versions 4, 5 and
/// 6 differ from the PC's (both are answered; the list is the newest version itself,
/// its table the console's newest).
pub const LIST_IIDS: [Iid; 16] = [
    guid(0x7116_d91c, 0xe7e4, 0x47ce, [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5]),
    guid(0x5b16_0d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]),
    guid(0x5531_03fb, 0x1fe7, 0x4557, [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7]),
    guid(0x38c3_e585, 0xff17, 0x412c, [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28]),
    guid(0x6fda_83a7, 0xb84c, 0x4e38, [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d]),
    guid(0x8754_318e, 0xd3a9, 0x4a51, [0x86, 0x87, 0xc5, 0x25, 0x75, 0x1f, 0x71, 0xbb]),
    guid(0x5505_0859, 0x4024, 0x474c, [0x87, 0xf5, 0x64, 0x72, 0xea, 0xee, 0x44, 0xea]),
    guid(0xc382_7890, 0xe548, 0x4cfa, [0x96, 0xcf, 0x56, 0x89, 0xa9, 0x37, 0x0f, 0x80]),
    guid(0xdd17_1223, 0x8b61, 0x4769, [0x90, 0xe3, 0x16, 0x0c, 0xcd, 0xe4, 0xe2, 0xc1]),
    guid(0xee93_6ef9, 0x599d, 0x4d28, [0x93, 0x8e, 0x23, 0xc4, 0xad, 0x05, 0xce, 0x51]),
    guid(0x30bc_77b9, 0x8379, 0x4b25, [0x95, 0xde, 0xb8, 0x58, 0x8c, 0x42, 0x27, 0x5d]),
    guid(0x905d_b94b, 0xa00c, 0x4140, [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57]),
    guid(0xc4fe_c28f, 0x7966, 0x4e95, [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8]),
    guid(0x8754_318e, 0xd3a9, 0x4541, [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74]),
    guid(0x5505_0859, 0x4024, 0x474c, [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74]),
    guid(0xc382_7890, 0x4024, 0x474c, [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74]),
];

/// Bytes of upload space an allocator takes at a time (`AllocateFromCommandAllocatorX`).
const CHUNK: u64 = 4 << 20;

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
    /// Upload space: chunks taken so far, and the next free byte (chunk, offset).
    chunks: Mutex<(Vec<u64>, usize, u64)>,
}

impl Drop for Allocator {
    fn drop(&mut self) {
        for &c in &lock(&self.chunks).0 {
            memory::free(c, MemType::GraphicsWriteCombined, 16, false, CHUNK);
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn allocator<'a>(this: This) -> &'a Allocator {
    // SAFETY: the title passes one of our allocators.
    unsafe { &*this.cast::<Allocator>() }
}

/// Device method `CreateCommandAllocator(type, iid, out)`.
pub extern "system" fn create_allocator(_: This, kind: u32, iid: *const Iid, out: *mut This) -> HRESULT {
    let a = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
        chunks: Mutex::new((Vec::new(), 0, 0)),
    });
    object::hand_out(ALLOCATOR, a, iid, &ALLOCATOR_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(ALLOCATOR, iid, object::is(iid, &ALLOCATOR_IIDS).then_some(this), out)
}

extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}

/// `Reset`: the upload space is free again (the title has waited for the lists using it).
extern "system" fn allocator_reset(this: This) -> HRESULT {
    let _timed = crate::timing::Timed::new("allocator Reset");
    let mut c = lock(&allocator(this).chunks);
    (c.1, c.2) = (0, 0);
    S_OK
}

/// `SetAllocatorCallbackX` (0x48): answered quietly; its two arguments are kept, so the
/// run's report says whether the title ever registers a callback (a non-zero function)
/// it may rely on being called.
extern "system" fn allocator_callback(_: This, function: u64, context: u64) -> HRESULT {
    object::quiet_with(ALLOCATOR, 0x48 / 8, &[function, context]);
    S_OK
}

static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40 Reset
    f[9] = allocator_callback as *const (); // 0x48 SetAllocatorCallbackX
    Table(f)
};
const _: () = assert!(object::slots(&ALLOCATOR_FUNCTIONS) >= object::console_slots::ALLOCATOR);

/// The layout the title's inlined code reads (module documentation), then ours.
#[repr(C)]
struct CommandList {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits: all zero.
    put: [u64; 5],
    reserved: [u32; 64],
    cpu_state: [u8; 4],
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Room past the console's fields for what newer titles keep there.
    newer: [u32; 256],
    stream: Mutex<Vec<u32>>,
    allocator: Mutex<usize>,
    state: Mutex<Recording>,
}

/// Where a list is between its reset and the card.
#[derive(Default)]
struct Recording {
    closed: bool,
    /// Executed before its close: its number for the graph, and the commands handed over
    /// so far.
    open: Option<(OpenId, usize)>,
}
const _: () = assert!(std::mem::offset_of!(CommandList, kind) == 0x10);
const _: () = assert!(std::mem::offset_of!(CommandList, put) == 0x18);
const _: () = assert!(std::mem::offset_of!(CommandList, cpu_state) == 0x140);
const _: () = assert!(std::mem::offset_of!(CommandList, pipeline_shadow) == 0x544);

fn list<'a>(this: This) -> &'a CommandList {
    // SAFETY: the title passes one of our lists.
    unsafe { &*this.cast::<CommandList>() }
}

fn put(this: This, call: &Call) {
    stream::put(&mut lock(&list(this).stream), call);
}

/// The list's commands as the work graph's, decoded from its whole stream now (each work
/// carries the state it runs with, so any tail of them stands alone).
fn built(this: This) -> List {
    let words = lock(&list(this).stream).clone();
    // Tables on pages the title wrote since the last build are read again.
    crate::layer().registry.refresh_tables();
    let b = vcs_gpu_front::build(&words, &*crate::layer().registry);
    if b.counters.unknown_calls > 0 || b.counters.damaged {
        tracing::warn!(counters = ?b.counters, "a list decoded with calls left out");
    }
    b.list
}

/// Numbers of open lists.
static NEXT_OPEN: AtomicU32 = AtomicU32::new(1);

/// What a submission of a list hands to the graph.
pub enum Submitted {
    /// A closed list.
    Closed(List),
    /// A list executed before its close: the graph's open list and what it holds so far.
    Open(Vec<Call0>),
    /// A null list.
    Nothing,
}

/// The list executed on queue `queue` (module documentation).
pub fn submitted(this: This, queue: Queue) -> Submitted {
    if this.is_null() {
        return Submitted::Nothing;
    }
    let all = built(this);
    let mut r = lock(&list(this).state);
    if r.closed {
        return Submitted::Closed(all);
    }
    let id = OpenId(NEXT_OPEN.fetch_add(1, Ordering::Relaxed));
    r.open = Some((id, all.len()));
    Submitted::Open(vec![
        Call0::ExecuteOpen { queue, list: id },
        Call0::Kickoff { list: id, commands: all },
    ])
}

/// The commands of an open list not handed over yet, and its number.
fn rest(this: This) -> Option<(OpenId, List)> {
    let all = built(this);
    let mut r = lock(&list(this).state);
    let (id, sent) = r.open?;
    r.open = Some((id, all.len()));
    Some((id, all[sent.min(all.len())..].iter().cloned().collect()))
}

/// `KickoffX`: what an open list holds so far goes to the card.
extern "system" fn kickoff(this: This) {
    let _timed = crate::timing::Timed::new("list KickoffX");
    if let Some((list, commands)) = rest(this) {
        crate::layer().front.call(Call0::Kickoff { list, commands });
    }
}

fn make(kind: u32, allocator: This, pipeline: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let table: &'static Table<160> = if kind == 3 { &DMA_FUNCTIONS } else { &FUNCTIONS };
    let l = Box::new(CommandList {
        object: Object::new(table),
        kind,
        put: [0; 5],
        reserved: [0; 64],
        cpu_state: [0; 4],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        stream: Mutex::new(Vec::new()),
        allocator: Mutex::new(allocator as usize),
        state: Mutex::new(Recording::default()),
    });
    let at = std::ptr::from_ref::<CommandList>(&l).cast::<Object>();
    if !pipeline.is_null() {
        set_pipeline(at, pipeline);
    }
    object::hand_out(LIST, l, iid, &LIST_IIDS, out)
}

/// Device method `CreateCommandList(nodes, type, allocator, pipeline, iid, out)`.
pub extern "system" fn create(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    make(kind, allocator, pipeline, iid, out)
}

/// `D3D12XBOX_COMMAND_LIST_DESC`.
#[repr(C)]
pub struct ListDescX {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

/// Device method `CreateCommandListX(desc, allocator, pipeline, iid, out)`.
pub extern "system" fn create_x(_: This, desc: *const ListDescX, allocator: This, pipeline: This, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(d) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(kind = d.kind, flags = d.flags, batch = d.barrier_batch, "command list (console)");
    make(d.kind, allocator, pipeline, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}

extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<CommandList>(this)
}

extern "system" fn list_type(this: This) -> u32 {
    list(this).kind
}

/// `Close`: an open list's last commands go with its close.
extern "system" fn close(this: This) -> HRESULT {
    let _timed = crate::timing::Timed::new("list Close");
    let open = lock(&list(this).state).open.is_some();
    if open && let Some((list, commands)) = rest(this) {
        crate::layer().front.call(Call0::Close { list, commands });
    }
    let mut r = lock(&list(this).state);
    r.closed = true;
    r.open = None;
    S_OK
}

extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    let _timed = crate::timing::Timed::new("list Reset");
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    lock(&list(this).stream).clear();
    *lock(&list(this).state) = Recording::default();
    *lock(&list(this).allocator) = allocator as usize;
    if !pipeline.is_null() {
        set_pipeline(this, pipeline);
    }
    S_OK
}

extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

extern "system" fn draw(this: This, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
    put(this, &Call::Draw {
        vertices,
        instances,
        first_vertex,
        first_instance,
    });
}

extern "system" fn draw_indexed(this: This, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
    put(this, &Call::DrawIndexed {
        indices,
        instances,
        first_index,
        base_vertex,
        first_instance,
    });
}

extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    put(this, &Call::Dispatch { x, y, z });
}

extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    put(this, &Call::DispatchX { x, y, z, flags });
}

/// A mesh dispatch (the list's sixth interface): Y and Z are 1 on the console.
extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    put(this, &Call::DispatchMesh { x, y, z });
}

/// The console's mesh launch: `flags` picks the amplification or the mesh program, with
/// the amplification records' and the payload's addresses. The encoder runs only a plain
/// launch of the mesh program and says why it skips the others.
extern "system" fn dispatch_mesh_x(this: This, x: u32, flags: u64, args: u64, payload: u64) {
    put(this, &Call::DispatchMeshX { x, flags, args, payload });
}

/// A buffer's title address and bytes. Title buffers live in `mem`'s card copy of title
/// memory: the host makes no copy of a buffer (only of textures the card writes), so the
/// encoder finds no host resource for one and a copy naming it by resource was skipped
/// ("copy missing: copy destination").
fn buffer(this: This) -> Option<(u64, u64)> {
    const BUFFER: u32 = 1;
    resource::described(this)
        .filter(|(at, d)| *at != 0 && d.dimension == BUFFER)
        .map(|(at, d)| (at, d.width))
}

/// Between buffers, or with a side not known as a resource: a copy between their
/// addresses (title memory is one address space). Else a copy between resources.
extern "system" fn copy_buffer_region(this: This, dst: This, dst_offset: u64, src: This, src_offset: u64, bytes: u64) {
    match (resource::id(dst), resource::id(src)) {
        (Some(d), Some(s)) if buffer(dst).is_none() || buffer(src).is_none() => put(this, &Call::CopyBuffer {
            dst: d,
            dst_offset,
            src: s,
            src_offset,
            bytes,
        }),
        _ => put(this, &Call::CopyMemory {
            dst: resource::address(dst) + dst_offset,
            src: resource::address(src) + src_offset,
            bytes,
        }),
    }
}

/// Between buffers: a copy of title memory (the smaller of the two, as the bytes both
/// hold). Else a copy between resources (textures whose copies the host keeps).
extern "system" fn copy_resource(this: This, dst: This, src: This) {
    if let (Some((d, d_len)), Some((s, s_len))) = (buffer(dst), buffer(src)) {
        put(this, &Call::CopyMemory { dst: d, src: s, bytes: d_len.min(s_len) });
        return;
    }
    if let (Some(dst), Some(src)) = (resource::id(dst), resource::id(src)) {
        put(this, &Call::CopyResource { dst, src });
    }
}

/// The console's `CopyResource` with flags (0x2b0 in the later layout): the copy alone.
extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// `D3D12_TEXTURE_COPY_LOCATION`: a resource, then a subresource index or a footprint
/// placed in it (`Type` 0 or 1).
#[repr(C)]
struct CopyLocation {
    resource: This,
    kind: u32,
    _pad: u32,
    footprint: resource::PlacedFootprint,
}
const _: () = assert!(size_of::<CopyLocation>() == 48);

/// A copy location as the stream carries it: a texture's subresource, or a footprint at
/// its title address. `None` for a resource the device layer does not know, or a
/// footprint whose bytes it cannot size.
fn copy_place(at: *const CopyLocation) -> Option<stream::CopyPlace> {
    // SAFETY: the title passes a location it holds for the call.
    let l = unsafe { at.as_ref()? };
    if l.kind == 0 {
        // SAFETY: a subresource location's index overlays the footprint's first word.
        let index = l.footprint.offset as u32;
        return Some(stream::CopyPlace::Sub(Subresource::new(resource::id(l.resource)?.0, index)));
    }
    let f = &l.footprint;
    Some(stream::CopyPlace::Placed(stream::Placed {
        address: resource::address(l.resource).checked_add(f.offset)?,
        bytes: resource::placed_bytes(f)?,
        format: f.format,
        width: f.width,
        height: f.height,
        depth: f.depth,
        row_pitch: f.row_pitch,
    }))
}

/// The console's `CopyTextureRegion` with copy flags (0x2a8; the PC form is an inline
/// that passes flags 0): `src`, within `area` if given, to `dst` at texel (x, y, z). The
/// flags are hints for the console's card (compression, metadata) a PC has no use for.
extern "system" fn copy_texture_x(this: This, dst: *const CopyLocation, x: u32, y: u32, z: u32, src: *const CopyLocation, area: *const stream::CopyBox, _flags: u32) {
    let (Some(dst), Some(src)) = (copy_place(dst), copy_place(src)) else {
        if TEXTURE_COPIES_UNKNOWN.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!("a texture-region copy naming a resource the device does not know: dropped (counted at the end)");
        }
        return;
    };
    // SAFETY: null or a box the title holds for the call (`D3D12_BOX`, six words).
    let area = unsafe { area.as_ref() }.copied();
    put(this, &Call::CopyTexture { dst, at: [x, y, z], src, area });
}

/// Texture-region copies with a side the device layer does not know (dropped).
pub static TEXTURE_COPIES_UNKNOWN: AtomicU32 = AtomicU32::new(0);

extern "system" fn copy_memory(this: This, dst: u64, src: u64, bytes: u64, _flags: u32) {
    put(this, &Call::CopyMemory { dst, src, bytes });
}

extern "system" fn fill32(this: This, dst: u64, bytes: u64, value: u32, _flags: u32) {
    put(this, &Call::FillMemory { dst, bytes, value });
}

/// A 64-bit fill whose halves agree is a 32-bit fill; others are not carried yet.
extern "system" fn fill64(this: This, dst: u64, bytes: u64, value: u64, flags: u32) {
    if value as u32 == (value >> 32) as u32 {
        fill32(this, dst, bytes, value as u32, flags);
    } else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!("a 64-bit fill of two different halves: not recorded (first of them)"));
    }
}

/// `BeginQuery(heap, type, index)`: nothing for the host yet ([`crate::query`]).
extern "system" fn begin_query(_: This, heap: This, kind: u32, index: u32) {
    crate::query::begin_or_end(heap, kind, index);
}

/// `EndQuery(heap, type, index)`: nothing for the host yet, counted ([`crate::query::end`]).
extern "system" fn end_query(_: This, heap: This, kind: u32, index: u32) {
    crate::query::end(heap, kind, index);
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: the results as the
/// list's own writes into the buffer ([`crate::query::resolve`]).
extern "system" fn resolve_queries(this: This, heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64) {
    let to = (!buffer.is_null()).then(|| resource::address(buffer));
    for call in crate::query::resolve(heap, kind, first, count, to, offset) {
        put(this, &call);
    }
}

extern "system" fn topology(this: This, t: u32) {
    put(this, &Call::SetTopology(t));
}

extern "system" fn viewports(this: This, count: u32, v: *const [f32; 6]) {
    if v.is_null() {
        return;
    }
    // SAFETY: the title passes `count` viewports.
    let v = unsafe { std::slice::from_raw_parts(v, count as usize) };
    let views = v
        .iter()
        .map(|v| Viewport {
            x: v[0],
            y: v[1],
            width: v[2],
            height: v[3],
            min_depth: v[4],
            max_depth: v[5],
        })
        .collect();
    put(this, &Call::SetViewports(views));
}

extern "system" fn scissors(this: This, count: u32, r: *const [i32; 4]) {
    if r.is_null() {
        return;
    }
    // SAFETY: the title passes `count` rectangles.
    let r = unsafe { std::slice::from_raw_parts(r, count as usize) };
    let rects = r
        .iter()
        .map(|r| Scissor {
            left: r[0],
            top: r[1],
            right: r[2],
            bottom: r[3],
        })
        .collect();
    put(this, &Call::SetScissors(rects));
}

extern "system" fn blend_factor(this: This, f: *const [f32; 4]) {
    // SAFETY: the title passes four floats (null: all one).
    let f = unsafe { f.as_ref() }.copied().unwrap_or([1.0; 4]);
    put(this, &Call::SetBlendFactor(f));
}

extern "system" fn stencil_ref(this: This, r: u32) {
    put(this, &Call::SetStencilRef(r));
}

/// The console's depth bounds setter (min, max): kept as list state, recorded on the host
/// as `OMSetDepthBounds`. A NaN bound is taken as 0, as the console does.
extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    let sane = |v: f32| if v.is_nan() { 0.0 } else { v };
    put(this, &Call::SetDepthBounds([sane(min), sane(max)]));
}

extern "system" fn set_pipeline(this: This, pipeline: This) {
    if pipeline.is_null() {
        return;
    }
    // What the title's inlined code would have copied before its limit check.
    // SAFETY: one of our pipelines: its packet is at 0x10.
    let packet = unsafe { pipeline.cast::<u8>().add(0x10).cast::<[u32; 8]>().read_unaligned() };
    let l = this.cast_mut().cast::<CommandList>();
    // SAFETY: our own list; the title writes this shadow from its thread only.
    unsafe { (*l).pipeline_shadow = packet };
    put(this, &Call::SetPipeline(PipelineId(vcs_res::pipeline_serial(pipeline))));
}

extern "system" fn barrier(this: This, count: u32, _barriers: *const u8) {
    put(this, &Call::Barrier { transitions: count });
}

/// The enhanced barrier `Barrier(group count, groups)`.
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    put(this, &Call::Barrier { transitions: count });
}

fn root_signature(this: This, bind: Bind, root: This) {
    let root = RootSigId(crate::layer().registry.object_number(root as usize));
    put(this, &Call::SetRootSignature { bind, root });
}

extern "system" fn compute_root_signature(this: This, root: This) {
    root_signature(this, Bind::Compute, root);
}

extern "system" fn graphics_root_signature(this: This, root: This) {
    root_signature(this, Bind::Graphics, root);
}

fn root(this: This, bind: Bind, slot: u32, value: RootValue) {
    put(this, &Call::SetRoot { bind, slot, value });
}

extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    root(this, Bind::Compute, slot, RootValue::Table(handle));
}

extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    root(this, Bind::Graphics, slot, RootValue::Table(handle));
}

extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    root(this, Bind::Compute, slot, RootValue::Constants { offset, values: vec![value] });
}

extern "system" fn graphics_constant(this: This, slot: u32, value: u32, offset: u32) {
    root(this, Bind::Graphics, slot, RootValue::Constants { offset, values: vec![value] });
}

fn constants(this: This, bind: Bind, slot: u32, count: u32, values: *const u32, offset: u32) {
    if values.is_null() {
        return;
    }
    // SAFETY: the title passes `count` values.
    let values = unsafe { std::slice::from_raw_parts(values, count as usize) }.to_vec();
    root(this, bind, slot, RootValue::Constants { offset, values });
}

extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, Bind::Compute, slot, count, values, offset);
}

extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, Bind::Graphics, slot, count, values, offset);
}

extern "system" fn compute_cbv(this: This, slot: u32, addr: u64) {
    root(this, Bind::Compute, slot, RootValue::Cbv(addr));
}
extern "system" fn graphics_cbv(this: This, slot: u32, addr: u64) {
    root(this, Bind::Graphics, slot, RootValue::Cbv(addr));
}
extern "system" fn compute_srv(this: This, slot: u32, addr: u64) {
    root(this, Bind::Compute, slot, RootValue::Srv(addr));
}
extern "system" fn graphics_srv(this: This, slot: u32, addr: u64) {
    root(this, Bind::Graphics, slot, RootValue::Srv(addr));
}
extern "system" fn compute_uav(this: This, slot: u32, addr: u64) {
    root(this, Bind::Compute, slot, RootValue::Uav(addr));
}
extern "system" fn graphics_uav(this: This, slot: u32, addr: u64) {
    root(this, Bind::Graphics, slot, RootValue::Uav(addr));
}

/// `D3D12_INDEX_BUFFER_VIEW` and `D3D12_VERTEX_BUFFER_VIEW`: an address, a size, then a
/// format or a stride.
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferView {
    addr: u64,
    bytes: u32,
    last: u32,
}

extern "system" fn index_buffer(this: This, view: *const BufferView) {
    // SAFETY: the title passes a view (null unbinds).
    let ib = unsafe { view.as_ref() }.map(|v| IndexBuffer {
        addr: v.addr,
        bytes: v.bytes,
        format: v.last,
    });
    put(this, &Call::SetIndexBuffer(ib));
}

extern "system" fn vertex_buffers(this: This, first: u32, count: u32, views: *const BufferView) {
    let views = if views.is_null() {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` views.
        unsafe { std::slice::from_raw_parts(views, count as usize) }
            .iter()
            .map(|v| VertexBuffer {
                addr: v.addr,
                bytes: v.bytes,
                stride: v.last,
            })
            .collect()
    };
    put(this, &Call::SetVertexBuffers { first, views });
}

/// `OMSetRenderTargets(count, handles, single range, depth handle)`: the views the
/// title made with our calls, read now (the slots may be written again right after).
extern "system" fn targets(this: This, count: u32, handles: *const u64, single: i32, depth: *const u64) {
    let registry = &crate::layer().registry;
    let mut colors = Vec::new();
    if !handles.is_null() {
        for i in 0..count as usize {
            let h = if single != 0 {
                // SAFETY: one handle, the first of `count` in a row.
                (unsafe { *handles }) + i as u64 * u64::from(crate::heap::RTV_BYTES)
            } else {
                // SAFETY: the title passes `count` handles.
                unsafe { *handles.add(i) }
            };
            if let Some(v) = registry.view(h) {
                colors.push(v);
            }
        }
    }
    // SAFETY: the title passes a depth handle or null.
    let depth = unsafe { depth.as_ref() }.and_then(|&h| registry.view(h)).map(|view| DepthView { view, read_only: false });
    put(this, &Call::SetTargets { colors, depth });
}

extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], _count: u32, _rects: *const u8) {
    let Some(view) = crate::layer().registry.view(handle) else {
        return;
    };
    // SAFETY: the title passes four floats (null: black).
    let color = unsafe { color.as_ref() }.copied().unwrap_or_default();
    put(this, &Call::ClearTarget { view, color });
}

extern "system" fn clear_dsv(this: This, handle: u64, flags: u32, depth: f32, stencil: u8, _count: u32, _rects: *const u8) {
    let Some(view) = crate::layer().registry.view(handle) else {
        return;
    };
    put(this, &Call::ClearDepth { view, flags, depth, stencil });
}

extern "system" fn execute_indirect(this: This, signature: This, max: u32, args: This, offset: u64, count: This, count_offset: u64) {
    if signature.is_null() || args.is_null() {
        return;
    }
    let signature = SignatureId(crate::layer().registry.object_number(signature as usize));
    let count = (!count.is_null()).then(|| resource::address(count) + count_offset);
    put(this, &Call::ExecuteIndirect {
        signature,
        max,
        args: resource::address(args) + offset,
        count,
    });
}

extern "system" fn flush(this: This, flags: u32, _base: u64, _bytes: usize) {
    put(this, &Call::Flush { flags });
}

/// The flush word (`FlushPipelineX`'s, which the stream carries) that does what a top- or
/// bottom-of-pipe sync's flags and control flags ask for. The sync flags name each cache
/// (instruction, scalar, vector, metadata, GL1, GL2), each block flush or invalidation,
/// each partial flush, the prefetch parser waiting for the micro engine and an idle; the
/// flush word has one bit per action at the top of the pipe and one at its bottom, so the
/// same sync bit becomes the top or the bottom one as the call says. Range and margin
/// modifiers, the GL2 volatile and unshared modifiers and the CP-DMA sync have no
/// counterpart: the range is the whole of memory, as the flush word's always is.
#[must_use]
pub const fn flush_of_sync(sync: u32, control: u32, bottom: bool) -> u32 {
    // (sync bits, flush bit at the top, flush bit at the bottom); 0: none there.
    const MAP: [(u32, u32, u32); 18] = [
        (0x0000_0003, 0x2000_0000, 0),           // instruction cache
        (0x0000_0080, 0x0800_0000, 0),           // scalar (constant) cache
        (0x0000_0320, 0x0040_0000, 0x0000_1000), // vector, metadata, GL1: first-level
        (0x0000_4400, 0x0080_0000, 0x0000_2000), // GL2 invalidate (shared or not)
        (0x0000_8010, 0x0004_0000, 0x0000_0800), // GL2 and metadata writeback
        (0x0100_0000, 0x0000_0001, 0),           // base coherency
        (0x4000_0000, 0x0000_0040, 0),           // colour block coherency
        (0x2000_0000, 0x0000_4000, 0),           // depth block coherency
        (0x0200_0000, 0x0200_0000, 0),           // colour block invalidate
        (0x0400_0000, 0x0400_0000, 0),           // depth block invalidate
        (0x0004_0000, 0, 0x0000_0004),           // colour block data
        (0x0008_0000, 0, 0x0000_0008),           // depth block data
        (0x0800_0000, 0, 0x0000_0010),           // colour block metadata
        (0x1000_0000, 0, 0x0000_0020),           // depth block metadata
        (0x0010_0000, 0, 0x0002_0000),           // compute partial flush
        (0x0020_0000, 0, 0x0010_0000),           // vertex partial flush
        (0x0040_0000, 0, 0x0100_0000),           // pixel partial flush
        (0x0080_0000, 0, 0x0000_0400),           // stream-out
    ];
    let mut flush = 0;
    let mut i = 0;
    while i < MAP.len() {
        let (bits, top, bop) = MAP[i];
        if sync & bits != 0 {
            // An action the word has at one end only is kept at that end.
            flush |= match (bottom, top, bop) {
                (true, _, b) if b != 0 => b,
                (false, t, _) if t != 0 => t,
                (_, t, b) => t | b,
            };
        }
        i += 1;
    }
    if sync & 0x40 != 0 {
        flush |= 0x4000_0000; // prefetch parser waits for the micro engine
    }
    if sync & 0x8000_0000 != 0 {
        flush |= 0x0020_0000; // idle
    }
    if !bottom && control & 0x8000_0000 != 0 {
        flush |= 0x8000_0000; // the prefetch parser waits (not only the micro engine)
    }
    if !bottom && control & 0x4000_0000 != 0 {
        flush |= 0x0008_0000; // the constant engine waits
    }
    flush
}

/// `SyncTopOfPipeX(sync flags, control flags, base, bytes)`: cache actions the command
/// processor performs and waits for before it goes on; a flush for the stream
/// ([`flush_of_sync`]).
extern "system" fn sync_top(this: This, sync: u32, control: u32, _base: u64, _bytes: usize) {
    put(this, &Call::Flush { flags: flush_of_sync(sync, control, false) });
}

/// `SyncBottomOfPipeX(sync flags, control flags, base, bytes)`: cache actions after the
/// work before it has finished; a flush for the stream ([`flush_of_sync`]).
extern "system" fn sync_bottom(this: This, sync: u32, control: u32, _base: u64, _bytes: usize) {
    put(this, &Call::Flush { flags: flush_of_sync(sync, control, true) });
}

extern "system" fn write32(this: This, addr: u64, value: u32, flush: u32, flags: u32) {
    put(this, &Call::WriteBottom {
        addr,
        value: u64::from(value),
        wide: false,
        flush,
        flags,
    });
}

extern "system" fn write64(this: This, addr: u64, value: u64, flush: u32, flags: u32) {
    put(this, &Call::WriteBottom {
        addr,
        value,
        wide: true,
        flush,
        flags,
    });
}

extern "system" fn write32_top(this: This, addr: u64, value: u32, flags: u32) {
    put(this, &Call::WriteTop {
        addr,
        value: u64::from(value),
        wide: false,
        flags,
    });
}

extern "system" fn write64_top(this: This, addr: u64, value: u64, flags: u32) {
    put(this, &Call::WriteTop {
        addr,
        value,
        wide: true,
        flags,
    });
}

extern "system" fn write_end_of_shader(this: This, addr: u64, value: u32, stage: u32) {
    put(this, &Call::WriteEndOfStage { addr, value, stage });
}

extern "system" fn wait32(this: This, addr: u64, compare: u32, reference: u32, mask: u32, flags: u32) {
    put(this, &Call::Wait32 {
        addr,
        compare,
        reference,
        mask,
        flags,
    });
}

extern "system" fn wait64(this: This, addr: u64, compare: u32, reference: u64, flags: u32) {
    put(this, &Call::Wait64 {
        addr,
        compare,
        reference,
        flags,
    });
}

/// `AllocateFromCommandAllocatorX(size, alignment)`: upload space from the list's
/// allocator, free again when the allocator is reset.
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let a = *lock(&list(this).allocator);
    if a == 0 || size > CHUNK {
        return std::ptr::null_mut();
    }
    let align = alignment.clamp(16, 64 << 10).next_power_of_two();
    let mut c = lock(&allocator(a as This).chunks);
    loop {
        let (chunk, offset) = (c.1, c.2.next_multiple_of(align));
        if chunk < c.0.len() && offset + size <= CHUNK {
            c.2 = offset + size;
            return (c.0[chunk] + offset) as *mut u8;
        }
        if chunk < c.0.len() {
            (c.1, c.2) = (chunk + 1, 0);
            continue;
        }
        let Some(at) = memory::alloc(CHUNK, MemType::GraphicsWriteCombined, 16, false) else {
            return std::ptr::null_mut();
        };
        c.0.push(at);
        c.2 = 0;
    }
}

/// Methods with nothing for the host to do: markers, events, hints, debug and
/// performance state, shading rates (not applied yet; 0x3f0 and 0x400 are
/// the shading rate and its image, as `VIctory` infers them from the title's calls).
const QUIET: [usize; 22] = [
    0x58, 0x1b8, 0x1c0, 0x1c8, 0x1d0, 0x1d8, 0x1e0, 0x210, 0x218, 0x258, 0x2a0, 0x300, 0x308, 0x310, 0x318,
    0x328, 0x330, 0x338, 0x340, 0x348, 0x3f0, 0x400,
];

/// The most heaps a heap selection is read for ([`set_heaps`]).
const HEAPS_READ: u32 = 4;

/// `SetDescriptorHeaps(count, heaps)` (0x100): answered quietly, as the title's tables
/// name their heap by address. The heaps it names are kept (not where its array lies),
/// so the run's report says whether the title ever switches heaps.
extern "system" fn set_heaps(_: This, count: u32, heaps: *const u64) -> HRESULT {
    let mut args = vec![u64::from(count)];
    if !heaps.is_null() && count <= HEAPS_READ {
        // SAFETY: the title's array of `count` heap pointers, as the method takes it.
        args.extend((0..count as usize).map(|i| unsafe { heaps.add(i).read_unaligned() }));
    }
    object::quiet_with(LIST, 0x100 / 8, &args);
    S_OK
}

/// The sample mask set as list state (0x470): the draws after it carry it, and their host
/// pipeline takes it as its sample mask (`D3D12_SAMPLE_MASK`). The console's bit 0 is the
/// only sample of a one-sample target, so a mask without it turns the draws off. Each
/// distinct mask is logged once, so a run says which ones the title uses.
extern "system" fn sample_mask(this: This, mask: u32) -> HRESULT {
    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    {
        let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
        if !seen.contains(&mask) {
            seen.push(mask);
            tracing::info!(mask = format_args!("{mask:#010x}"), "a list sample mask");
        }
    }
    put(this, &Call::SetSampleMask(mask));
    S_OK
}

const fn list_table() -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < QUIET.len() {
        f[QUIET[i] / 8] = object::quiet_table::<LIST>()[QUIET[i] / 8];
        i += 1;
    }
    f[0x100 / 8] = set_heaps as *const ();
    f[0x470 / 8] = sample_mask as *const ();
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[0x38 / 8] = object::parent_device as *const ();
    f[0x40 / 8] = list_type as *const ();
    f[0x48 / 8] = close as *const ();
    f[0x50 / 8] = reset as *const ();
    f[0x60 / 8] = draw as *const ();
    f[0x68 / 8] = draw_indexed as *const ();
    f[0x70 / 8] = dispatch as *const ();
    f[0x78 / 8] = copy_buffer_region as *const ();
    f[0x88 / 8] = copy_resource as *const ();
    f[0xa0 / 8] = topology as *const ();
    f[0xa8 / 8] = viewports as *const ();
    f[0xb0 / 8] = scissors as *const ();
    f[0xb8 / 8] = blend_factor as *const ();
    f[0xc0 / 8] = stencil_ref as *const ();
    f[0xc8 / 8] = set_pipeline as *const ();
    f[0xd0 / 8] = barrier as *const ();
    f[0xe0 / 8] = begin_query as *const ();
    f[0xe8 / 8] = end_query as *const ();
    f[0xf0 / 8] = resolve_queries as *const ();
    f[0x108 / 8] = compute_root_signature as *const ();
    f[0x110 / 8] = graphics_root_signature as *const ();
    f[0x118 / 8] = compute_table as *const ();
    f[0x120 / 8] = graphics_table as *const ();
    f[0x128 / 8] = compute_constant as *const ();
    f[0x130 / 8] = graphics_constant as *const ();
    f[0x138 / 8] = compute_constants as *const ();
    f[0x140 / 8] = graphics_constants as *const ();
    f[0x148 / 8] = compute_cbv as *const ();
    f[0x150 / 8] = graphics_cbv as *const ();
    f[0x158 / 8] = compute_srv as *const ();
    f[0x160 / 8] = graphics_srv as *const ();
    f[0x168 / 8] = compute_uav as *const ();
    f[0x170 / 8] = graphics_uav as *const ();
    f[0x178 / 8] = index_buffer as *const ();
    f[0x180 / 8] = vertex_buffers as *const ();
    f[0x190 / 8] = targets as *const ();
    f[0x198 / 8] = clear_dsv as *const ();
    f[0x1a0 / 8] = clear_rtv as *const ();
    f[0x1e8 / 8] = execute_indirect as *const ();
    f[0x1f0 / 8] = copy_memory as *const ();
    f[0x1f8 / 8] = fill32 as *const ();
    f[0x200 / 8] = fill64 as *const ();
    f[0x228 / 8] = flush as *const ();
    f[0x230 / 8] = depth_bounds as *const ();
    f[0x238 / 8] = write32 as *const ();
    f[0x240 / 8] = write64 as *const ();
    f[0x248 / 8] = wait32 as *const ();
    f[0x250 / 8] = wait64 as *const ();
    f[0x280 / 8] = dispatch_x as *const ();
    f[0x2a8 / 8] = copy_texture_x as *const ();
    f[0x2b0 / 8] = copy_resource_x as *const ();
    f[0x2d0 / 8] = write32_top as *const ();
    f[0x2d8 / 8] = write64_top as *const ();
    f[0x2e0 / 8] = write_end_of_shader as *const ();
    f[0x2f8 / 8] = kickoff as *const ();
    f[0x320 / 8] = dispatch_mesh_x as *const ();
    f[0x408 / 8] = dispatch_mesh as *const ();
    f[0x418 / 8] = sync_top as *const ();
    f[0x420 / 8] = sync_bottom as *const ();
    f[0x458 / 8] = reset_x as *const ();
    f[0x490 / 8] = barrier_groups as *const ();
    f[0x4a0 / 8] = allocate_upload as *const ();
    f
}

static FUNCTIONS: Table<160> = Table(list_table());
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::LIST);

/// The DMA list: command list base (9), then its own methods.
const fn dma_table() -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<{ object::DMA_LIST }, 160>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[0x38 / 8] = object::parent_device as *const ();
    f[0x40 / 8] = list_type as *const ();
    f[0x48 / 8] = close as *const ();
    f[0x50 / 8] = reset as *const ();
    f[0x58 / 8] = copy_buffer_region as *const ();
    f[0x68 / 8] = copy_resource as *const ();
    f[0x78 / 8] = barrier as *const ();
    f[0x80 / 8] = begin_query as *const ();
    f[0x88 / 8] = end_query as *const ();
    f[0x90 / 8] = resolve_queries as *const ();
    // Markers and events.
    let quiet = object::quiet_table::<{ object::DMA_LIST }>();
    f[0x98 / 8] = quiet[0x98 / 8];
    f[0xa0 / 8] = quiet[0xa0 / 8];
    f[0xa8 / 8] = quiet[0xa8 / 8];
    f[0xb0 / 8] = quiet[0xb0 / 8];
    f[0xb8 / 8] = quiet[0xb8 / 8];
    f[0xc0 / 8] = copy_memory as *const ();
    f[0xc8 / 8] = fill32 as *const ();
    f[0xd0 / 8] = write64 as *const ();
    f[0xd8 / 8] = wait64 as *const ();
    f
}

static DMA_FUNCTIONS: Table<160> = Table(dma_table());

#[cfg(test)]
mod tests {
    use vcs_gpu_front::stream::decode;

    use super::*;

    fn call<F: Copy>(this: This, offset: usize) -> F {
        // SAFETY: one of our objects; its first field is its table.
        let f = unsafe { *(*this.cast::<*const *const ()>()).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Shading rate and its image (0x3f0, 0x400 in the later list layout) set nothing the
    /// host applies yet: answered quietly, not left unanswered.
    #[test]
    fn shading_rates_are_answered() {
        for offset in [0x3f0, 0x400] {
            assert_eq!(FUNCTIONS.0[offset / 8], object::quiet_table::<LIST>()[offset / 8], "{offset:#x}");
        }
    }

    /// A heap selection keeps the heaps it names, not where the title's array of them
    /// lies, and writes nothing to the stream. A sample mask is list state: the draws
    /// after it carry it (`Call::SetSampleMask`), as the host pipeline's sample mask.
    #[test]
    fn heap_selections_keep_their_arguments_and_sample_masks_reach_the_stream() {
        let l = new_list(0);
        let first = [0x1111_0000u64, 0x2222_0000];
        let second = [0x1111_0000u64, 0x2222_0000];
        call::<extern "system" fn(This, u32, *const u64) -> HRESULT>(l, 0x100)(l, 2, first.as_ptr());
        call::<extern "system" fn(This, u32, *const u64) -> HRESULT>(l, 0x100)(l, 2, second.as_ptr());
        assert!(calls_of(l).is_empty());
        let all = object::unanswered();
        let of = |what: &str| all.iter().find(|u| u.object == "command list" && u.what.starts_with(what)).unwrap_or_else(|| panic!("{all:?}"));
        let heaps = of("method 0x100");
        assert!(heaps.quiet);
        assert!(heaps.args.contains(&(vec![2, 0x1111_0000, 0x2222_0000], 2)), "one set for two arrays: {:?}", heaps.args);
        assert_ne!(FUNCTIONS.0[0x470 / 8], object::quiet_table::<LIST>()[0x470 / 8], "no longer quiet");
        call::<extern "system" fn(This, u32) -> HRESULT>(l, 0x470)(l, 0xffff_ffff);
        call::<extern "system" fn(This, u32) -> HRESULT>(l, 0x470)(l, 0x1);
        assert_eq!(
            calls_of(l),
            vec![Call::SetSampleMask(0xffff_ffff), Call::SetSampleMask(1)],
            "each mask reaches the draws after it"
        );
    }

    fn calls_of(l: This) -> Vec<Call> {
        let words = lock(&list(l).stream).clone();
        decode(&words).expect("decodes").calls.into_iter().map(|(_, c)| c).collect()
    }

    fn new_list(kind: u32) -> This {
        let mut a = std::ptr::null();
        assert_eq!(create_allocator(std::ptr::null(), kind, &ALLOCATOR_IIDS[0], &mut a), S_OK);
        let mut l = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 0, kind, a, std::ptr::null(), &LIST_IIDS[1], &mut l), S_OK);
        l
    }

    /// Calls through the console's places reach the stream in order, with the console's
    /// argument order (draws: vertex count first; waits with their mask).
    #[test]
    fn methods_at_their_places_write_the_stream() {
        let l = new_list(0);
        // The limits are zero: every inline check fails.
        // SAFETY: the put pointers at 0x18.
        assert_eq!(unsafe { l.cast::<u8>().add(0x18).cast::<[u64; 5]>().read() }, [0; 5]);
        call::<extern "system" fn(This, u32, u32, u32, u32)>(l, 0x60)(l, 3, 1, 0, 0);
        call::<extern "system" fn(This, u64, u32, u32, u32, u32)>(l, 0x248)(l, 0x1000, 3, 1, 0xff, 0);
        call::<extern "system" fn(This, u64, u32, u32, u32)>(l, 0x238)(l, 0x2000, 7, 0, 0);
        call::<extern "system" fn(This, u32, u32, u32, u32)>(l, 0x280)(l, 2, 1, 1, 4);
        call::<extern "system" fn(This, u32, u32, u32)>(l, 0x408)(l, 6, 1, 1);
        call::<extern "system" fn(This, u32, u64, u64, u64)>(l, 0x320)(l, 3, 0, 0, 0x1_0000_0010);
        let calls = calls_of(l);
        assert_eq!(
            calls,
            vec![
                Call::Draw {
                    vertices: 3,
                    instances: 1,
                    first_vertex: 0,
                    first_instance: 0
                },
                Call::Wait32 {
                    addr: 0x1000,
                    compare: 3,
                    reference: 1,
                    mask: 0xff,
                    flags: 0
                },
                Call::WriteBottom {
                    addr: 0x2000,
                    value: 7,
                    wide: false,
                    flush: 0,
                    flags: 0
                },
                Call::DispatchX { x: 2, y: 1, z: 1, flags: 4 },
                Call::DispatchMesh { x: 6, y: 1, z: 1 },
                Call::DispatchMeshX { x: 3, flags: 0, args: 0, payload: 0x1_0000_0010 },
            ]
        );
        // Reset empties it.
        let a = *lock(&list(l).allocator) as This;
        assert_eq!(call::<extern "system" fn(This, This, This) -> HRESULT>(l, 0x50)(l, a, std::ptr::null()), S_OK);
        assert!(lock(&list(l).stream).is_empty());
        assert_eq!(call::<extern "system" fn(This) -> u32>(l, 0x40)(l), 0);
    }

    /// The depth bounds setter (0x230) writes its min and max to the stream; a NaN bound
    /// is taken as 0.
    #[test]
    fn depth_bounds_reach_the_stream() {
        assert_ne!(FUNCTIONS.0[0x230 / 8], object::quiet_table::<LIST>()[0x230 / 8], "no longer quiet");
        let l = new_list(0);
        let set = call::<extern "system" fn(This, f32, f32)>(l, 0x230);
        set(l, 0.25, 0.75);
        set(l, f32::NAN, 1.0);
        assert_eq!(calls_of(l), vec![Call::SetDepthBounds([0.25, 0.75]), Call::SetDepthBounds([0.0, 1.0])]);
    }

    /// A list executed before its close hands its commands over at the execution, at
    /// each kickoff and at its close, each once.
    #[test]
    fn lists_executed_before_their_close_hand_over_their_commands_once() {
        let l = new_list(0);
        call::<extern "system" fn(This, u32, u32, u32)>(l, 0x70)(l, 1, 1, 1);
        let Submitted::Open(calls) = submitted(l, Queue::GRAPHICS) else {
            panic!("an open list");
        };
        let Call0::Kickoff { list: id, commands } = &calls[1] else {
            panic!("its commands so far");
        };
        assert!(matches!(calls[0], Call0::ExecuteOpen { list, .. } if list == *id));
        let first = commands.len();
        assert!(first > 0);
        call::<extern "system" fn(This, u32, u32, u32)>(l, 0x70)(l, 2, 1, 1);
        let (_, more) = rest(l).expect("open");
        assert!(!more.is_empty() && more.len() <= first, "only what came after");
        assert!(rest(l).expect("open").1.is_empty(), "nothing twice");
        assert_eq!(call::<extern "system" fn(This) -> HRESULT>(l, 0x48)(l), S_OK);
        assert!(matches!(submitted(l, Queue::GRAPHICS), Submitted::Closed(_)));
    }

    /// The title asks a list for the console's later versions (4, 5, 6) by their
    /// console ids: the list itself answers, a new reference to the same object.
    #[test]
    fn lists_answer_to_the_consoles_later_versions() {
        let l = new_list(0);
        let query = call::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(l, 0);
        for iid in &LIST_IIDS[13..] {
            let mut out = std::ptr::null();
            assert_eq!(query(l, iid, &mut out), S_OK);
            assert_eq!(out, l);
        }
        // Version 6, by the console's id.
        let six = guid(0xc382_7890, 0x4024, 0x474c, [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74]);
        assert!(LIST_IIDS.contains(&six));
    }

    /// Query calls sit at the console's places in both tables; a resolve writes its
    /// results into the buffer at its address plus the offset, as the list's own calls.
    #[test]
    fn resolves_write_into_the_buffer_from_either_table() {
        let desc = crate::query::QueryHeapDesc { kind: 1, count: 4, nodes: 1 };
        let mut h = std::ptr::null();
        assert_eq!(crate::query::create(std::ptr::null(), &desc, &crate::query::QUERY_HEAP_IIDS[0], &mut h), S_OK);
        let props = resource::HeapProperties { kind: 3, ..Default::default() };
        let d = resource::ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: 64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let mut b = std::ptr::null();
        assert_eq!(resource::create_committed(std::ptr::null(), &props, 0, &d, 0, std::ptr::null(), &resource::RESOURCE_IIDS[0], &mut b), S_OK);
        let at = resource::address(b);
        for (kind, begin, resolve) in [(0, 0xe0, 0xf0), (3, 0x80, 0x90)] {
            let l = new_list(kind);
            call::<extern "system" fn(This, This, u32, u32)>(l, begin + 8)(l, h, 2, 1);
            call::<extern "system" fn(This, This, u32, u32, u32, This, u64)>(l, resolve)(l, h, 2, 1, 2, b, 8);
            let calls = calls_of(l);
            assert_eq!(calls.len(), 2, "end records nothing; two results");
            assert!(matches!(calls[0], Call::WriteBottom { addr, wide: true, flags: stream::WRITE_GPU_TIMESTAMP, .. } if addr == at + 8));
            assert!(matches!(calls[1], Call::WriteBottom { addr, .. } if addr == at + 16));
        }
    }

    /// Copy lists are DMA lists: their copy and 64-bit write sit at the DMA table's places.
    #[test]
    fn copy_lists_use_the_dma_table() {
        let l = new_list(3);
        call::<extern "system" fn(This, u64, u64, u64, u32)>(l, 0xc0)(l, 0x10, 0x20, 64, 0);
        call::<extern "system" fn(This, u64, u64, u32, u32)>(l, 0xd0)(l, 0x30, 5, 0, 0);
        let calls = calls_of(l);
        assert_eq!(calls[0], Call::CopyMemory { dst: 0x10, src: 0x20, bytes: 64 });
        assert!(matches!(calls[1], Call::WriteBottom { addr: 0x30, value: 5, wide: true, .. }));
    }

    /// A committed buffer of `bytes`, in title memory.
    fn buffer_of(bytes: u64) -> This {
        let props = resource::HeapProperties { kind: 1, ..Default::default() };
        let d = resource::ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: bytes,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let mut b = std::ptr::null();
        let iid = &resource::RESOURCE_IIDS[0];
        let made = resource::create_committed(std::ptr::null(), &props, 0, &d, 0, std::ptr::null(), iid, &mut b);
        assert_eq!(made, S_OK);
        b
    }

    /// Title buffers live in `mem`'s card copy of title memory (the host makes no copy of
    /// a buffer), so copies between buffers are copies of title memory at their
    /// addresses: as `CopyResource` and `CopyBufferRegion`, and as the console's
    /// `CopyResourceX` (0x2b0 in the later layout).
    #[test]
    fn copies_between_buffers_are_copies_of_title_memory() {
        let (dst, src) = (buffer_of(256), buffer_of(256));
        let (d, s) = (resource::address(dst), resource::address(src));
        assert!(d != 0 && s != 0);
        let l = new_list(0);
        call::<extern "system" fn(This, This, u64, This, u64, u64)>(l, 0x78)(l, dst, 8, src, 16, 32);
        call::<extern "system" fn(This, This, This)>(l, 0x88)(l, dst, src);
        call::<extern "system" fn(This, This, This, u32)>(l, 0x2b0)(l, dst, src, 0);
        let calls = calls_of(l);
        assert_eq!(calls[0], Call::CopyMemory { dst: d + 8, src: s + 16, bytes: 32 });
        assert_eq!(calls[1], Call::CopyMemory { dst: d, src: s, bytes: 256 });
        assert_eq!(calls[2], Call::CopyMemory { dst: d, src: s, bytes: 256 });
    }

    /// A committed 64x64 RGBA texture with 3 mips that the card may write.
    fn texture_of() -> This {
        let props = resource::HeapProperties { kind: 1, ..Default::default() };
        let d = resource::ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 3,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0x4,
        };
        let mut t = std::ptr::null();
        let made = resource::create_committed(std::ptr::null(), &props, 0, &d, 0, std::ptr::null(), &resource::RESOURCE_IIDS[0], &mut t);
        assert_eq!(made, S_OK);
        t
    }

    /// The console's texture-region copy (0x2a8, which its plain `CopyTextureRegion`
    /// calls with flags 0) reaches the stream: a subresource side as the texture's
    /// subresource, a placed side at its title address with the bytes its rows cover, the
    /// box when one is given. Unanswered, every such copy was dropped.
    #[test]
    fn texture_region_copies_reach_the_stream() {
        let (tex, buf) = (texture_of(), buffer_of(0x1_0000));
        let t = resource::id(tex).expect("a texture the device knows").0;
        let b = resource::address(buf);
        let at = |resource, kind, footprint| CopyLocation { resource, kind, _pad: 0, footprint };
        let foot = resource::PlacedFootprint { offset: 0x200, format: 28, width: 16, height: 8, depth: 1, row_pitch: 256 };
        let sub = |index: u64| resource::PlacedFootprint { offset: index, format: 0, width: 0, height: 0, depth: 0, row_pitch: 0 };
        let (up, mip1) = (at(buf, 1, foot), at(tex, 0, sub(1)));
        let area = stream::CopyBox { left: 0, top: 0, front: 0, right: 16, bottom: 8, back: 1 };
        let l = new_list(0);
        type CopyX = extern "system" fn(This, *const CopyLocation, u32, u32, u32, *const CopyLocation, *const stream::CopyBox, u32);
        call::<CopyX>(l, 0x2a8)(l, &mip1, 8, 4, 0, &up, &area, 0);
        call::<CopyX>(l, 0x2a8)(l, &up, 0, 0, 0, &mip1, std::ptr::null(), 0);
        let placed = stream::CopyPlace::Placed(stream::Placed {
            address: b + 0x200,
            bytes: 256 * 7 + 16 * 4,
            format: 28,
            width: 16,
            height: 8,
            depth: 1,
            row_pitch: 256,
        });
        let mip = stream::CopyPlace::Sub(Subresource::new(t, 1));
        assert_eq!(
            calls_of(l),
            vec![
                Call::CopyTexture { dst: mip, at: [8, 4, 0], src: placed, area: Some(area) },
                Call::CopyTexture { dst: placed, at: [0; 3], src: mip, area: None },
            ]
        );
    }

    /// Top- and bottom-of-pipe syncs reach the stream as flushes whose actions the work
    /// graph knows: a top sync that invalidates and writes back GL2 and the first-level
    /// caches is a barrier that invalidates and flushes; a bottom sync of partial flushes
    /// only orders execution (no cache action).
    #[test]
    fn syncs_at_their_places_become_flushes() {
        use vcs_graph::ConsoleActions;
        let l = new_list(0);
        let top = 0x8000 | 0x4000 | 0x200 | 0x100 | 0x80 | 0x40; // GL2 wb+inv, GL1, GL0, K$, PFP sync ME
        call::<extern "system" fn(This, u32, u32, u64, usize)>(l, 0x420)(l, 0x0070_0000, 0, 0, 0);
        call::<extern "system" fn(This, u32, u32, u64, usize)>(l, 0x418)(l, top, 0x8002_0000, 0, 0);
        let calls = calls_of(l);
        assert_eq!(
            calls,
            vec![
                Call::Flush { flags: 0x0002_0000 | 0x0010_0000 | 0x0100_0000 },
                Call::Flush { flags: 0x0004_0000 | 0x0080_0000 | 0x0040_0000 | 0x0800_0000 | 0x4000_0000 | 0x8000_0000 },
            ]
        );
        let Call::Flush { flags } = calls[1] else { unreachable!() };
        let actions = vcs_gpu_front::build::actions_of(flags);
        assert_eq!(actions, ConsoleActions(ConsoleActions::CACHE_FLUSH.0 | ConsoleActions::CACHE_INVALIDATE.0));
        let Call::Flush { flags } = calls[0] else { unreachable!() };
        assert!(vcs_gpu_front::build::actions_of(flags).is_empty());
        // The same cache bit lands at the end of the pipe the call names.
        assert_eq!(flush_of_sync(0x8000, 0, true), 0x800);
        assert_eq!(flush_of_sync(0x0004_0000 | 0x8000_0000, 0, true), 0x4 | 0x0020_0000);
        assert_eq!(flush_of_sync(0x0200_0000, 0x4000_0000, false), 0x0200_0000 | 0x0008_0000);
    }

    /// Upload space comes from the allocator and is reused after its reset.
    #[test]
    fn upload_space_is_reused_after_a_reset() {
        let l = new_list(0);
        let a = call::<extern "system" fn(This, u64, u64) -> *mut u8>(l, 0x4a0)(l, 100, 256);
        let b = call::<extern "system" fn(This, u64, u64) -> *mut u8>(l, 0x4a0)(l, 100, 256);
        assert!(!a.is_null() && (a as u64).is_multiple_of(256));
        assert_eq!(b as u64, a as u64 + 256);
        let alloc = *lock(&list(l).allocator) as This;
        assert_eq!(allocator_reset(alloc), S_OK);
        let c = call::<extern "system" fn(This, u64, u64) -> *mut u8>(l, 0x4a0)(l, 100, 256);
        assert_eq!(c, a);
    }

    /// Setting a pipeline copies its packet into the shadow at 0x544, as the title's
    /// inlined code does before its limit check.
    #[test]
    fn the_pipeline_shadow_holds_the_packet() {
        let l = new_list(0);
        let fake = [0u8; 0x40];
        let mut p = fake;
        p[0x10..0x14].copy_from_slice(&0xC004_FE00u32.to_le_bytes());
        p[0x24..0x28].copy_from_slice(&9u32.to_le_bytes());
        set_pipeline(l, p.as_ptr().cast());
        assert_eq!(list(l).pipeline_shadow[0], 0xC004_FE00);
        assert_eq!(calls_of(l), vec![Call::SetPipeline(PipelineId(9))]);
    }
}
