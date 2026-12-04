//! The title's command lists as a stream of calls.
//!
//! On the console a list call writes a few words into the list's memory and the card
//! reads them when the list runs. `VCStore` keeps the console's put limits at zero, so
//! the title's inlined recording code never writes command buffers of its own: every
//! command reaches the list's method, which only **appends its arguments** to this
//! stream. Workers decode it later ([`decode`]), while the title still records.
//!
//! Each call is one header word, the call's code in the low 16 bits and the count of
//! words after it in the high 16, then its arguments: 32-bit values as one word, 64-bit
//! values as two (low first), arrays as a count then their items. A reader that meets a
//! code it does not know skips the call by its count. The header's shape follows
//! `VIctory`'s written-down list calls (`crates/victory-gpu/src/list/thin.rs` at
//! 3126bff1, a 64-bit stream of the title's object pointers); this stream is new: it
//! names objects by the numbers the device layer gave them and holds no pointer.
//!
//! What the calls mean on the console:
//!
//! - **Memory waits** stop the list until `(value at address & mask) compare reference`
//!   holds; the compare uses the host API's comparison codes (1 never .. 8 always); a
//!   64-bit wait has no mask. The engine chosen for the wait (the flags) changes when
//!   the console's front end stops, not what is waited for: the host has one engine.
//! - **Value writes** put a value (or a GPU or system clock reading, for the 64-bit
//!   bottom-of-pipe forms) at an address once the work before has reached a point: the
//!   top of the pipe, the end of one shader stage, or the bottom of the pipe (all shader
//!   and back-end work done, the work's memory writes not necessarily visible yet).
//!   A cache action may come with a bottom-of-pipe write.
//! - **Indirect execution** reads `min(max, count)` records (the count read from memory
//!   when a count address is given, else exactly `max`), one per stride, each laid out
//!   as its command signature says ([`crate::indirect`]).

use vcs_graph::Subresource;

use crate::words::{Put, Short, Take};

/// A pipeline state the device layer made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PipelineId(pub u32);

/// A root signature the device layer made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RootSigId(pub u32);

/// A command signature (the record layout of indirect execution).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SignatureId(pub u32);

/// Which root arguments a call sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bind {
    Graphics,
    Compute,
}

/// One root argument.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RootValue {
    /// 32-bit constants from `offset` on.
    Constants { offset: u32, values: Vec<u32> },
    /// A constant buffer, a read-only buffer, a read-write buffer at an address.
    Cbv(u64),
    Srv(u64),
    Uav(u64),
    /// A descriptor table: the GPU handle of its first slot in a title heap.
    Table(u64),
}

/// A render target or depth view, as the device layer read it at the call (the view's
/// slot may be written again right after).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetView {
    pub sub: Subresource,
    /// The host format (`DXGI_FORMAT`).
    pub format: u32,
}

/// The depth view of a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthView {
    pub view: TargetView,
    /// Bound for depth tests only: no depth write.
    pub read_only: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndexBuffer {
    pub addr: u64,
    pub bytes: u32,
    /// `DXGI_FORMAT_R16_UINT` or `DXGI_FORMAT_R32_UINT`.
    pub format: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexBuffer {
    pub addr: u64,
    pub bytes: u32,
    pub stride: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Scissor {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

/// Depth and stencil clear flags.
pub const CLEAR_DEPTH: u32 = 1;
pub const CLEAR_STENCIL: u32 = 2;

/// Value-write flags of the 64-bit bottom-of-pipe forms: a clock reading instead of the
/// value.
pub const WRITE_GPU_TIMESTAMP: u32 = 1;
pub const WRITE_SYSTEM_TIMESTAMP: u32 = 2;
/// The same for top-of-pipe writes (their flag word lays the bits out differently).
pub const TOP_GPU_TIMESTAMP: u32 = 4;
pub const TOP_SYSTEM_TIMESTAMP: u32 = 8;

/// One list call.
#[derive(Clone, Debug, PartialEq)]
pub enum Call {
    SetPipeline(PipelineId),
    SetRootSignature {
        bind: Bind,
        root: RootSigId,
    },
    SetRoot {
        bind: Bind,
        slot: u32,
        value: RootValue,
    },
    SetTopology(u32),
    SetIndexBuffer(Option<IndexBuffer>),
    SetVertexBuffers {
        first: u32,
        views: Vec<VertexBuffer>,
    },
    SetTargets {
        colors: Vec<TargetView>,
        depth: Option<DepthView>,
    },
    SetViewports(Vec<Viewport>),
    SetScissors(Vec<Scissor>),
    SetStencilRef(u32),
    SetBlendFactor([f32; 4]),
    /// The depth bounds, min then max: the draws of a pipeline that enables the depth
    /// bounds test pass only where the depth already stored lies within them.
    SetDepthBounds([f32; 2]),
    /// The sample mask the list set (`OMSetSampleMaskX`): the host pipeline of the draws
    /// after it carries it as its sample mask, so each mask gets its own pipeline.
    SetSampleMask(u32),
    Draw {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    /// A dispatch with the console's initiator flags (ordered append and others): the
    /// host has no such flags, so it runs as a plain dispatch.
    DispatchX {
        x: u32,
        y: u32,
        z: u32,
        flags: u32,
    },
    /// A mesh dispatch: groups of the bound pipeline's mesh program. The console's is
    /// one-dimensional (Y and Z must be 1).
    DispatchMesh {
        x: u32,
        y: u32,
        z: u32,
    },
    /// The console's mesh launch with its extra fields: `flags` 1 launches the
    /// amplification program (writing records at `args`), 0 the mesh program, with its
    /// payload read from `payload` when that is not 0.
    DispatchMeshX {
        x: u32,
        flags: u64,
        args: u64,
        payload: u64,
    },
    CopyBuffer {
        dst: vcs_graph::ResourceId,
        dst_offset: u64,
        src: vcs_graph::ResourceId,
        src_offset: u64,
        bytes: u64,
    },
    CopyResource {
        dst: vcs_graph::ResourceId,
        src: vcs_graph::ResourceId,
    },
    /// A texture region copied (`CopyTextureRegion`, and the console's form of it with
    /// copy flags): `src` (within `area` if given) to `dst` at texel `at`.
    CopyTexture {
        dst: CopyPlace,
        at: [u32; 3],
        src: CopyPlace,
        area: Option<CopyBox>,
    },
    /// Bytes copied between two addresses of title memory.
    CopyMemory {
        dst: u64,
        src: u64,
        bytes: u64,
    },
    /// A range of title memory filled with a 32-bit value (`bytes` a multiple of 4).
    FillMemory {
        dst: u64,
        bytes: u64,
        value: u32,
    },
    ClearTarget {
        view: TargetView,
        color: [f32; 4],
    },
    ClearDepth {
        view: TargetView,
        flags: u32,
        depth: f32,
        stencil: u8,
    },
    /// A resource barrier with `transitions` transitions. The host transitions come from
    /// the accesses around it (`vcs_graph::states`), so only that it was there is kept.
    Barrier {
        transitions: u32,
    },
    /// A cache flush or invalidation with the console's flush flags.
    Flush {
        flags: u32,
    },
    Wait32 {
        addr: u64,
        compare: u32,
        reference: u32,
        mask: u32,
        flags: u32,
    },
    Wait64 {
        addr: u64,
        compare: u32,
        reference: u64,
        flags: u32,
    },
    /// A bottom-of-pipe value write, 32 or 64 bits (`wide`), with a cache action
    /// (`flush`, the console's flush flags) and write flags (timestamps).
    WriteBottom {
        addr: u64,
        value: u64,
        wide: bool,
        flush: u32,
        flags: u32,
    },
    /// A top-of-pipe value write, with its own flag layout.
    WriteTop {
        addr: u64,
        value: u64,
        wide: bool,
        flags: u32,
    },
    /// A 32-bit write once one shader stage of the work before is done.
    WriteEndOfStage {
        addr: u64,
        value: u32,
        stage: u32,
    },
    ExecuteIndirect {
        signature: SignatureId,
        max: u32,
        /// The address of the first record.
        args: u64,
        /// The address of the 32-bit count, if any.
        count: Option<u64>,
    },
}

/// Call codes.
pub mod op {
    pub const SET_PIPELINE: u16 = 1;
    pub const SET_ROOT_SIGNATURE: u16 = 2;
    pub const SET_ROOT: u16 = 3;
    pub const SET_TOPOLOGY: u16 = 4;
    pub const SET_INDEX_BUFFER: u16 = 5;
    pub const SET_VERTEX_BUFFERS: u16 = 6;
    pub const SET_TARGETS: u16 = 7;
    pub const SET_VIEWPORTS: u16 = 8;
    pub const SET_SCISSORS: u16 = 9;
    pub const SET_STENCIL_REF: u16 = 10;
    pub const SET_BLEND_FACTOR: u16 = 11;
    pub const SET_DEPTH_BOUNDS: u16 = 12;
    pub const SET_SAMPLE_MASK: u16 = 13;
    pub const DRAW: u16 = 20;
    pub const DRAW_INDEXED: u16 = 21;
    pub const DISPATCH: u16 = 22;
    pub const DISPATCH_X: u16 = 23;
    pub const EXECUTE_INDIRECT: u16 = 24;
    pub const DISPATCH_MESH: u16 = 25;
    pub const DISPATCH_MESH_X: u16 = 26;
    pub const COPY_BUFFER: u16 = 30;
    pub const COPY_RESOURCE: u16 = 31;
    pub const COPY_TEXTURE: u16 = 36;
    pub const COPY_MEMORY: u16 = 32;
    pub const FILL_MEMORY: u16 = 33;
    pub const CLEAR_TARGET: u16 = 34;
    pub const CLEAR_DEPTH: u16 = 35;
    pub const BARRIER: u16 = 40;
    pub const FLUSH: u16 = 41;
    pub const WAIT32: u16 = 50;
    pub const WAIT64: u16 = 51;
    pub const WRITE_BOTTOM: u16 = 52;
    pub const WRITE_TOP: u16 = 53;
    pub const WRITE_END_OF_STAGE: u16 = 54;
}

/// One side of a texture-region copy: a texture's subresource, or a subresource laid out
/// in title memory as the copyable footprints give it (rows `row_pitch` bytes apart from
/// `address`; `bytes` from `address` to the end of the last row).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CopyPlace {
    Sub(Subresource),
    Placed(Placed),
}

/// A subresource's place in title memory (`D3D12_PLACED_SUBRESOURCE_FOOTPRINT`, with the
/// buffer's address and offset added together).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Placed {
    pub address: u64,
    pub bytes: u64,
    /// `DXGI_FORMAT`.
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

/// The source region of a texture-region copy (`D3D12_BOX`): texels `[left, right)`,
/// `[top, bottom)`, `[front, back)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CopyBox {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

fn put_place(p: &mut Put, c: &CopyPlace) {
    match c {
        CopyPlace::Sub(s) => {
            p.u32(0).u32(s.resource.0).u32(s.index);
        }
        CopyPlace::Placed(f) => {
            p.u32(1).u64(f.address).u64(f.bytes).u32(f.format).u32(f.width).u32(f.height).u32(f.depth).u32(f.row_pitch);
        }
    }
}

fn take_place(t: &mut Take<'_>) -> Result<CopyPlace, Short> {
    Ok(match t.u32()? {
        0 => CopyPlace::Sub(Subresource::new(t.u32()?, t.u32()?)),
        _ => CopyPlace::Placed(Placed {
            address: t.u64()?,
            bytes: t.u64()?,
            format: t.u32()?,
            width: t.u32()?,
            height: t.u32()?,
            depth: t.u32()?,
            row_pitch: t.u32()?,
        }),
    })
}

const fn bind_word(b: Bind) -> u32 {
    match b {
        Bind::Graphics => 0,
        Bind::Compute => 1,
    }
}

fn put_target(p: &mut Put, v: &TargetView) {
    p.u32(v.sub.resource.0).u32(v.sub.index).u32(v.format);
}

fn take_target(t: &mut Take<'_>) -> Result<TargetView, Short> {
    Ok(TargetView {
        sub: Subresource::new(t.u32()?, t.u32()?),
        format: t.u32()?,
    })
}

/// Appends `call` to a list's stream.
#[allow(clippy::too_many_lines)]
pub fn put(stream: &mut Vec<u32>, call: &Call) {
    let mut p = Put::default();
    let code = match call {
        Call::SetPipeline(id) => {
            p.u32(id.0);
            op::SET_PIPELINE
        }
        Call::SetRootSignature { bind, root } => {
            p.u32(bind_word(*bind)).u32(root.0);
            op::SET_ROOT_SIGNATURE
        }
        Call::SetRoot { bind, slot, value } => {
            p.u32(bind_word(*bind)).u32(*slot);
            match value {
                RootValue::Constants { offset, values } => {
                    p.u32(0).u32(*offset).u32(values.len() as u32);
                    for v in values {
                        p.u32(*v);
                    }
                }
                RootValue::Cbv(a) => {
                    p.u32(1).u64(*a);
                }
                RootValue::Srv(a) => {
                    p.u32(2).u64(*a);
                }
                RootValue::Uav(a) => {
                    p.u32(3).u64(*a);
                }
                RootValue::Table(h) => {
                    p.u32(4).u64(*h);
                }
            }
            op::SET_ROOT
        }
        Call::SetTopology(t) => {
            p.u32(*t);
            op::SET_TOPOLOGY
        }
        Call::SetIndexBuffer(ib) => {
            if let Some(ib) = ib {
                p.u64(ib.addr).u32(ib.bytes).u32(ib.format);
            }
            op::SET_INDEX_BUFFER
        }
        Call::SetVertexBuffers { first, views } => {
            p.u32(*first).u32(views.len() as u32);
            for v in views {
                p.u64(v.addr).u32(v.bytes).u32(v.stride);
            }
            op::SET_VERTEX_BUFFERS
        }
        Call::SetTargets { colors, depth } => {
            p.u32(colors.len() as u32);
            for c in colors {
                put_target(&mut p, c);
            }
            p.bool(depth.is_some());
            if let Some(d) = depth {
                put_target(&mut p, &d.view);
                p.bool(d.read_only);
            }
            op::SET_TARGETS
        }
        Call::SetViewports(vs) => {
            p.u32(vs.len() as u32);
            for v in vs {
                p.f32(v.x).f32(v.y).f32(v.width).f32(v.height).f32(v.min_depth).f32(v.max_depth);
            }
            op::SET_VIEWPORTS
        }
        Call::SetScissors(rs) => {
            p.u32(rs.len() as u32);
            for r in rs {
                p.i32(r.left).i32(r.top).i32(r.right).i32(r.bottom);
            }
            op::SET_SCISSORS
        }
        Call::SetStencilRef(v) => {
            p.u32(*v);
            op::SET_STENCIL_REF
        }
        Call::SetBlendFactor(f) => {
            for v in f {
                p.f32(*v);
            }
            op::SET_BLEND_FACTOR
        }
        Call::SetDepthBounds([min, max]) => {
            p.f32(*min).f32(*max);
            op::SET_DEPTH_BOUNDS
        }
        Call::SetSampleMask(mask) => {
            p.u32(*mask);
            op::SET_SAMPLE_MASK
        }
        Call::Draw {
            vertices,
            instances,
            first_vertex,
            first_instance,
        } => {
            p.u32(*vertices).u32(*instances).u32(*first_vertex).u32(*first_instance);
            op::DRAW
        }
        Call::DrawIndexed {
            indices,
            instances,
            first_index,
            base_vertex,
            first_instance,
        } => {
            p.u32(*indices)
                .u32(*instances)
                .u32(*first_index)
                .i32(*base_vertex)
                .u32(*first_instance);
            op::DRAW_INDEXED
        }
        Call::Dispatch { x, y, z } => {
            p.u32(*x).u32(*y).u32(*z);
            op::DISPATCH
        }
        Call::DispatchX { x, y, z, flags } => {
            p.u32(*x).u32(*y).u32(*z).u32(*flags);
            op::DISPATCH_X
        }
        Call::DispatchMesh { x, y, z } => {
            p.u32(*x).u32(*y).u32(*z);
            op::DISPATCH_MESH
        }
        Call::DispatchMeshX { x, flags, args, payload } => {
            p.u32(*x).u64(*flags).u64(*args).u64(*payload);
            op::DISPATCH_MESH_X
        }
        Call::CopyBuffer {
            dst,
            dst_offset,
            src,
            src_offset,
            bytes,
        } => {
            p.u32(dst.0).u64(*dst_offset).u32(src.0).u64(*src_offset).u64(*bytes);
            op::COPY_BUFFER
        }
        Call::CopyResource { dst, src } => {
            p.u32(dst.0).u32(src.0);
            op::COPY_RESOURCE
        }
        Call::CopyTexture { dst, at, src, area } => {
            put_place(&mut p, dst);
            p.u32(at[0]).u32(at[1]).u32(at[2]);
            put_place(&mut p, src);
            match area {
                Some(b) => p.u32(1).u32(b.left).u32(b.top).u32(b.front).u32(b.right).u32(b.bottom).u32(b.back),
                None => p.u32(0),
            };
            op::COPY_TEXTURE
        }
        Call::CopyMemory { dst, src, bytes } => {
            p.u64(*dst).u64(*src).u64(*bytes);
            op::COPY_MEMORY
        }
        Call::FillMemory { dst, bytes, value } => {
            p.u64(*dst).u64(*bytes).u32(*value);
            op::FILL_MEMORY
        }
        Call::ClearTarget { view, color } => {
            put_target(&mut p, view);
            for c in color {
                p.f32(*c);
            }
            op::CLEAR_TARGET
        }
        Call::ClearDepth {
            view,
            flags,
            depth,
            stencil,
        } => {
            put_target(&mut p, view);
            p.u32(*flags).f32(*depth).u32(u32::from(*stencil));
            op::CLEAR_DEPTH
        }
        Call::Barrier { transitions } => {
            p.u32(*transitions);
            op::BARRIER
        }
        Call::Flush { flags } => {
            p.u32(*flags);
            op::FLUSH
        }
        Call::Wait32 {
            addr,
            compare,
            reference,
            mask,
            flags,
        } => {
            p.u64(*addr).u32(*compare).u32(*reference).u32(*mask).u32(*flags);
            op::WAIT32
        }
        Call::Wait64 {
            addr,
            compare,
            reference,
            flags,
        } => {
            p.u64(*addr).u32(*compare).u64(*reference).u32(*flags);
            op::WAIT64
        }
        Call::WriteBottom {
            addr,
            value,
            wide,
            flush,
            flags,
        } => {
            p.u64(*addr).u64(*value).bool(*wide).u32(*flush).u32(*flags);
            op::WRITE_BOTTOM
        }
        Call::WriteTop {
            addr,
            value,
            wide,
            flags,
        } => {
            p.u64(*addr).u64(*value).bool(*wide).u32(*flags);
            op::WRITE_TOP
        }
        Call::WriteEndOfStage { addr, value, stage } => {
            p.u64(*addr).u32(*value).u32(*stage);
            op::WRITE_END_OF_STAGE
        }
        Call::ExecuteIndirect {
            signature,
            max,
            args,
            count,
        } => {
            p.u32(signature.0).u32(*max).u64(*args).bool(count.is_some());
            p.u64(count.unwrap_or(0));
            op::EXECUTE_INDIRECT
        }
    };
    debug_assert!(u16::try_from(p.len()).is_ok(), "a call longer than its header can say");
    stream.push(u32::from(code) | ((p.len() as u32) << 16));
    stream.extend_from_slice(&p.0);
}

/// Why a stream could not be read past a point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeError {
    /// The word where the call that failed begins.
    pub at: usize,
    /// Its code.
    pub code: u16,
}

/// A stream read back: its calls, each with the word it begins at, and how many calls
/// of unknown code were skipped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Decoded {
    pub calls: Vec<(usize, Call)>,
    pub unknown: u32,
}

/// Reads a whole stream. A call whose words are fewer than its code needs, or whose
/// count runs past the stream, stops the reading there.
pub fn decode(stream: &[u32]) -> Result<Decoded, (Decoded, DecodeError)> {
    let mut out = Decoded::default();
    let mut at = 0;
    while at < stream.len() {
        let header = stream[at];
        let code = (header & 0xFFFF) as u16;
        let len = (header >> 16) as usize;
        let err = DecodeError { at, code };
        let Some(body) = stream.get(at + 1..at + 1 + len) else {
            return Err((out, err));
        };
        match decode_one(code, body) {
            Ok(Some(call)) => out.calls.push((at, call)),
            Ok(None) => out.unknown += 1,
            Err(Short) => return Err((out, err)),
        }
        at += 1 + len;
    }
    Ok(out)
}

const fn bind_of(w: u32) -> Result<Bind, Short> {
    match w {
        0 => Ok(Bind::Graphics),
        1 => Ok(Bind::Compute),
        _ => Err(Short),
    }
}

#[allow(clippy::too_many_lines)]
fn decode_one(code: u16, body: &[u32]) -> Result<Option<Call>, Short> {
    let mut t = Take::new(body);
    let call = match code {
        op::SET_PIPELINE => Call::SetPipeline(PipelineId(t.u32()?)),
        op::SET_ROOT_SIGNATURE => Call::SetRootSignature {
            bind: bind_of(t.u32()?)?,
            root: RootSigId(t.u32()?),
        },
        op::SET_ROOT => {
            let bind = bind_of(t.u32()?)?;
            let slot = t.u32()?;
            let value = match t.u32()? {
                0 => {
                    let offset = t.u32()?;
                    let n = t.count(1)?;
                    let values = (0..n).map(|_| t.u32()).collect::<Result<_, _>>()?;
                    RootValue::Constants { offset, values }
                }
                1 => RootValue::Cbv(t.u64()?),
                2 => RootValue::Srv(t.u64()?),
                3 => RootValue::Uav(t.u64()?),
                4 => RootValue::Table(t.u64()?),
                _ => return Err(Short),
            };
            Call::SetRoot { bind, slot, value }
        }
        op::SET_TOPOLOGY => Call::SetTopology(t.u32()?),
        op::SET_INDEX_BUFFER => Call::SetIndexBuffer(if t.left() == 0 {
            None
        } else {
            Some(IndexBuffer {
                addr: t.u64()?,
                bytes: t.u32()?,
                format: t.u32()?,
            })
        }),
        op::SET_VERTEX_BUFFERS => {
            let first = t.u32()?;
            let n = t.count(4)?;
            let views = (0..n)
                .map(|_| {
                    Ok(VertexBuffer {
                        addr: t.u64()?,
                        bytes: t.u32()?,
                        stride: t.u32()?,
                    })
                })
                .collect::<Result<_, Short>>()?;
            Call::SetVertexBuffers { first, views }
        }
        op::SET_TARGETS => {
            let n = t.count(3)?;
            let colors = (0..n).map(|_| take_target(&mut t)).collect::<Result<_, _>>()?;
            let depth = if t.bool()? {
                Some(DepthView {
                    view: take_target(&mut t)?,
                    read_only: t.bool()?,
                })
            } else {
                None
            };
            Call::SetTargets { colors, depth }
        }
        op::SET_VIEWPORTS => {
            let n = t.count(6)?;
            let vs = (0..n)
                .map(|_| {
                    Ok(Viewport {
                        x: t.f32()?,
                        y: t.f32()?,
                        width: t.f32()?,
                        height: t.f32()?,
                        min_depth: t.f32()?,
                        max_depth: t.f32()?,
                    })
                })
                .collect::<Result<_, Short>>()?;
            Call::SetViewports(vs)
        }
        op::SET_SCISSORS => {
            let n = t.count(4)?;
            let rs = (0..n)
                .map(|_| {
                    Ok(Scissor {
                        left: t.i32()?,
                        top: t.i32()?,
                        right: t.i32()?,
                        bottom: t.i32()?,
                    })
                })
                .collect::<Result<_, Short>>()?;
            Call::SetScissors(rs)
        }
        op::SET_STENCIL_REF => Call::SetStencilRef(t.u32()?),
        op::SET_BLEND_FACTOR => Call::SetBlendFactor([t.f32()?, t.f32()?, t.f32()?, t.f32()?]),
        op::SET_DEPTH_BOUNDS => Call::SetDepthBounds([t.f32()?, t.f32()?]),
        op::SET_SAMPLE_MASK => Call::SetSampleMask(t.u32()?),
        op::DRAW => Call::Draw {
            vertices: t.u32()?,
            instances: t.u32()?,
            first_vertex: t.u32()?,
            first_instance: t.u32()?,
        },
        op::DRAW_INDEXED => Call::DrawIndexed {
            indices: t.u32()?,
            instances: t.u32()?,
            first_index: t.u32()?,
            base_vertex: t.i32()?,
            first_instance: t.u32()?,
        },
        op::DISPATCH => Call::Dispatch {
            x: t.u32()?,
            y: t.u32()?,
            z: t.u32()?,
        },
        op::DISPATCH_X => Call::DispatchX {
            x: t.u32()?,
            y: t.u32()?,
            z: t.u32()?,
            flags: t.u32()?,
        },
        op::DISPATCH_MESH => Call::DispatchMesh {
            x: t.u32()?,
            y: t.u32()?,
            z: t.u32()?,
        },
        op::DISPATCH_MESH_X => Call::DispatchMeshX {
            x: t.u32()?,
            flags: t.u64()?,
            args: t.u64()?,
            payload: t.u64()?,
        },
        op::COPY_BUFFER => Call::CopyBuffer {
            dst: vcs_graph::ResourceId(t.u32()?),
            dst_offset: t.u64()?,
            src: vcs_graph::ResourceId(t.u32()?),
            src_offset: t.u64()?,
            bytes: t.u64()?,
        },
        op::COPY_RESOURCE => Call::CopyResource {
            dst: vcs_graph::ResourceId(t.u32()?),
            src: vcs_graph::ResourceId(t.u32()?),
        },
        op::COPY_TEXTURE => Call::CopyTexture {
            dst: take_place(&mut t)?,
            at: [t.u32()?, t.u32()?, t.u32()?],
            src: take_place(&mut t)?,
            area: match t.u32()? {
                0 => None,
                _ => Some(CopyBox {
                    left: t.u32()?,
                    top: t.u32()?,
                    front: t.u32()?,
                    right: t.u32()?,
                    bottom: t.u32()?,
                    back: t.u32()?,
                }),
            },
        },
        op::COPY_MEMORY => Call::CopyMemory {
            dst: t.u64()?,
            src: t.u64()?,
            bytes: t.u64()?,
        },
        op::FILL_MEMORY => Call::FillMemory {
            dst: t.u64()?,
            bytes: t.u64()?,
            value: t.u32()?,
        },
        op::CLEAR_TARGET => Call::ClearTarget {
            view: take_target(&mut t)?,
            color: [t.f32()?, t.f32()?, t.f32()?, t.f32()?],
        },
        op::CLEAR_DEPTH => Call::ClearDepth {
            view: take_target(&mut t)?,
            flags: t.u32()?,
            depth: t.f32()?,
            stencil: t.u32()? as u8,
        },
        op::BARRIER => Call::Barrier {
            transitions: t.u32()?,
        },
        op::FLUSH => Call::Flush { flags: t.u32()? },
        op::WAIT32 => Call::Wait32 {
            addr: t.u64()?,
            compare: t.u32()?,
            reference: t.u32()?,
            mask: t.u32()?,
            flags: t.u32()?,
        },
        op::WAIT64 => Call::Wait64 {
            addr: t.u64()?,
            compare: t.u32()?,
            reference: t.u64()?,
            flags: t.u32()?,
        },
        op::WRITE_BOTTOM => Call::WriteBottom {
            addr: t.u64()?,
            value: t.u64()?,
            wide: t.bool()?,
            flush: t.u32()?,
            flags: t.u32()?,
        },
        op::WRITE_TOP => Call::WriteTop {
            addr: t.u64()?,
            value: t.u64()?,
            wide: t.bool()?,
            flags: t.u32()?,
        },
        op::WRITE_END_OF_STAGE => Call::WriteEndOfStage {
            addr: t.u64()?,
            value: t.u32()?,
            stage: t.u32()?,
        },
        op::EXECUTE_INDIRECT => {
            let signature = SignatureId(t.u32()?);
            let max = t.u32()?;
            let args = t.u64()?;
            let has = t.bool()?;
            let count = t.u64()?;
            Call::ExecuteIndirect {
                signature,
                max,
                args,
                count: has.then_some(count),
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(call))
}

#[cfg(test)]
mod tests {
    use vcs_graph::ResourceId;

    use super::*;

    fn every_call() -> Vec<Call> {
        let tv = TargetView {
            sub: Subresource::new(3, 1),
            format: 28,
        };
        vec![
            Call::SetPipeline(PipelineId(9)),
            Call::SetRootSignature {
                bind: Bind::Compute,
                root: RootSigId(4),
            },
            Call::SetRoot {
                bind: Bind::Graphics,
                slot: 2,
                value: RootValue::Constants {
                    offset: 1,
                    values: vec![5, 6, 7],
                },
            },
            Call::SetRoot {
                bind: Bind::Compute,
                slot: 0,
                value: RootValue::Uav(0x1_0000_0040),
            },
            Call::SetRoot {
                bind: Bind::Compute,
                slot: 1,
                value: RootValue::Table(0xABCD_0000_0020),
            },
            Call::SetRoot {
                bind: Bind::Graphics,
                slot: 3,
                value: RootValue::Cbv(0x40),
            },
            Call::SetRoot {
                bind: Bind::Graphics,
                slot: 4,
                value: RootValue::Srv(0x80),
            },
            Call::SetTopology(4),
            Call::SetIndexBuffer(Some(IndexBuffer {
                addr: 0x2000,
                bytes: 600,
                format: 57,
            })),
            Call::SetIndexBuffer(None),
            Call::SetVertexBuffers {
                first: 1,
                views: vec![VertexBuffer {
                    addr: 0x3000,
                    bytes: 64,
                    stride: 16,
                }],
            },
            Call::SetTargets {
                colors: vec![tv, tv],
                depth: Some(DepthView {
                    view: tv,
                    read_only: true,
                }),
            },
            Call::SetTargets {
                colors: vec![],
                depth: None,
            },
            Call::SetViewports(vec![Viewport {
                x: 0.0,
                y: 0.0,
                width: 64.0,
                height: 32.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }]),
            Call::SetScissors(vec![Scissor {
                left: 0,
                top: -1,
                right: 64,
                bottom: 32,
            }]),
            Call::SetStencilRef(3),
            Call::SetBlendFactor([0.5, 0.25, 1.0, 0.0]),
            Call::SetDepthBounds([0.25, 0.75]),
            Call::SetSampleMask(0xffff_0000),
            Call::Draw {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            Call::DrawIndexed {
                indices: 6,
                instances: 2,
                first_index: 1,
                base_vertex: -4,
                first_instance: 7,
            },
            Call::Dispatch { x: 1, y: 2, z: 3 },
            Call::DispatchX {
                x: 4,
                y: 5,
                z: 6,
                flags: 1,
            },
            Call::DispatchMesh { x: 7, y: 1, z: 1 },
            Call::DispatchMeshX {
                x: 9,
                flags: 1,
                args: 1 << 36,
                payload: 0x1_0000_0010,
            },
            Call::CopyBuffer {
                dst: ResourceId(1),
                dst_offset: 16,
                src: ResourceId(2),
                src_offset: 1 << 33,
                bytes: 256,
            },
            Call::CopyResource {
                dst: ResourceId(5),
                src: ResourceId(6),
            },
            Call::CopyTexture {
                dst: CopyPlace::Sub(Subresource::new(5, 3)),
                at: [16, 8, 0],
                src: CopyPlace::Placed(Placed {
                    address: 1 << 34,
                    bytes: 0x1_0040,
                    format: 28,
                    width: 64,
                    height: 64,
                    depth: 1,
                    row_pitch: 256,
                }),
                area: Some(CopyBox { left: 0, top: 0, front: 0, right: 32, bottom: 16, back: 1 }),
            },
            Call::CopyTexture {
                dst: CopyPlace::Placed(Placed {
                    address: 0x9000,
                    bytes: 1024,
                    format: 71,
                    width: 16,
                    height: 16,
                    depth: 1,
                    row_pitch: 256,
                }),
                at: [0, 0, 0],
                src: CopyPlace::Sub(Subresource::new(7, 0)),
                area: None,
            },
            Call::CopyMemory {
                dst: 0x5000,
                src: 0x6000,
                bytes: 128,
            },
            Call::FillMemory {
                dst: 0x7000,
                bytes: 64,
                value: 0xDEAD_BEEF,
            },
            Call::ClearTarget {
                view: tv,
                color: [1.0, 0.0, 0.5, 1.0],
            },
            Call::ClearDepth {
                view: tv,
                flags: CLEAR_DEPTH | CLEAR_STENCIL,
                depth: 1.0,
                stencil: 0x7F,
            },
            Call::Barrier { transitions: 2 },
            Call::Flush { flags: 0x0080_0000 },
            Call::Wait32 {
                addr: 0x1000,
                compare: 3,
                reference: 1,
                mask: 0xFF,
                flags: 1,
            },
            Call::Wait64 {
                addr: 0x1008,
                compare: 7,
                reference: 1 << 40,
                flags: 0,
            },
            Call::WriteBottom {
                addr: 0x1000,
                value: 1,
                wide: false,
                flush: 0x2000,
                flags: 0,
            },
            Call::WriteTop {
                addr: 0x1010,
                value: 9,
                wide: true,
                flags: 0,
            },
            Call::WriteEndOfStage {
                addr: 0x1018,
                value: 2,
                stage: 1,
            },
            Call::ExecuteIndirect {
                signature: SignatureId(2),
                max: 16,
                args: 0x9000,
                count: Some(0x9F00),
            },
            Call::ExecuteIndirect {
                signature: SignatureId(3),
                max: 1,
                args: 0x9000,
                count: None,
            },
        ]
    }

    #[test]
    fn every_call_reads_back_as_written() {
        let calls = every_call();
        let mut stream = Vec::new();
        for c in &calls {
            put(&mut stream, c);
        }
        let decoded = decode(&stream).expect("whole stream");
        assert_eq!(decoded.unknown, 0);
        let back: Vec<Call> = decoded.calls.into_iter().map(|(_, c)| c).collect();
        assert_eq!(back, calls);
    }

    #[test]
    fn an_unknown_code_is_skipped_by_its_count() {
        let mut stream = Vec::new();
        put(&mut stream, &Call::SetTopology(4));
        stream.extend_from_slice(&[0x3E7 | (2 << 16), 1, 2]);
        put(&mut stream, &Call::SetStencilRef(1));
        let d = decode(&stream).expect("read");
        assert_eq!(d.unknown, 1);
        assert_eq!(d.calls.len(), 2);
        assert_eq!(d.calls[1], (5, Call::SetStencilRef(1)));
    }

    #[test]
    fn a_short_call_stops_the_reading_where_it_begins() {
        let mut stream = Vec::new();
        put(&mut stream, &Call::SetTopology(4));
        // A dispatch that says it has two words: three are needed.
        stream.extend_from_slice(&[u32::from(op::DISPATCH) | (2 << 16), 1, 1]);
        let (partial, err) = decode(&stream).expect_err("short");
        assert_eq!(partial.calls.len(), 1);
        assert_eq!(err, DecodeError { at: 2, code: op::DISPATCH });
        // A count past the end of the stream.
        let (_, err) = decode(&[u32::from(op::DRAW) | (40 << 16), 1]).expect_err("past the end");
        assert_eq!(err.at, 0);
    }
}
