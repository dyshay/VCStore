//! [`HostCommands`] on Direct3D 12: dispatches, draws (indexed or not), indirect
//! execution, copies, fills and clears, recorded into the segment's list.
//!
//! What the host has made for the title's objects comes through [`HostObjects`]: the
//! pipeline states, root and command signatures (the resource side), where title memory
//! lies on the card (`mem`'s card side), and the host handle of a descriptor table
//! (`desc`). Title resources the graph tracks are `vcs_gpu_back::d3d12::D3d12Host`'s
//! registered resources: their transitions are already recorded before a work runs.
//!
//! Render-target and depth views are made at recording into heaps of this module that
//! the shader never sees: Direct3D 12 reads such views when the command is recorded,
//! so a slot may be used again by the next recording once the call has returned (the
//! heap's lock is held over the call).
//!
//! **Copies and fills inside title memory** run as small compute passes over root
//! read-write views ([`KERNELS`]) on direct and compute lists. Title memory on the card
//! is one buffer (`mem`'s card side), and a copy within one buffer cannot be a host copy:
//! the buffer would have to be a copy source and a copy destination at once. As read-write
//! views, both ends stay in one state. A barrier between unordered accesses follows each
//! pass, so the next work sees its bytes. Copy lists, which run no shader, copy with the
//! host's copy when the two ends lie in different buffers, and refuse otherwise (counted).
//!
//! **Indirect executions** read records a normalise pass copied and bounded on the card
//! first ([`normalise`]), planned per segment ([`crate::meshclamp`]). **Mesh dispatches**
//! (`VCSTORE_MESH_INDIRECT`): direct ones run on the list's sixth interface.

use std::sync::{Arc, Mutex};

use vcs_gpu_back::d3d12::{D3d12Host, D3d12Rec};
use vcs_graph::Access;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN};
use windows::core::Interface;

use std::sync::OnceLock;

use vcs_gpu_back::{BarrierModel, Host, HostBarrier, HostKind};
use vcs_gpu_back::resources::{host_format, view_format};
use vcs_gpu_back::barrier::{Access as BAccess, Sync as BSync};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::core::PCSTR;

use crate::binding::{self, Binding, RootView, TableAsk, ViewKind, ViewUse};
use crate::encode::{HostCommands, Skip};
use crate::stream::{Bind, Call, DepthView, PipelineId, RootSigId, RootValue, SignatureId, TargetView};
use crate::work::{State, Work};

/// A host pipeline: its state, its root signature, and where it takes the title's root
/// arguments.
#[derive(Clone)]
pub struct HostPipeline {
    pub pso: ID3D12PipelineState,
    /// The pipeline's own root signature (the translated shaders'), with its
    /// [`Binding`]; `None`: the root signature the title set, whose parameters are the
    /// title's slots.
    pub root: Option<(ID3D12RootSignature, Arc<Binding>)>,
}

/// The host objects made for the title's, and where title memory lies on the card.
pub trait HostObjects: Send + Sync + 'static {
    /// The host pipeline of the title's pipeline `id`, or why there is none now (being
    /// made: never waited for here).
    fn pipeline(&self, id: PipelineId) -> Result<HostPipeline, Skip>;
    /// The host pipeline for a draw whose list set its sample mask to `mask` (`None`:
    /// the list set none). D3D12 takes the sample mask with the pipeline, so each mask
    /// gets a pipeline of its own. Default: [`HostObjects::pipeline`].
    fn pipeline_with_mask(&self, id: PipelineId, _mask: Option<u32>) -> Result<HostPipeline, Skip> {
        self.pipeline(id)
    }
    /// The host root signature of the title's root signature `id` (pipelines with no
    /// [`Binding`]).
    fn root_signature(&self, id: RootSigId) -> Option<ID3D12RootSignature>;
    /// The host command signature of the title's signature `id`, with the console
    /// signature it was made from, or why there is none ([`crate::indirect::HostSignatures`]).
    fn command_signature(&self, id: SignatureId) -> Result<(ID3D12CommandSignature, crate::indirect::Signature), Skip>;
    /// The card's copy of title bytes `[addr, addr + len)`: a buffer and the offset of
    /// `addr` in it. One range lies within one buffer.
    fn locate(&self, addr: u64, len: u64) -> Option<(ID3D12Resource, u64)>;
    /// The host GPU address of the card's copy of title address `addr`.
    fn gpu_address(&self, addr: u64) -> Option<u64>;
    /// The host handle of the title's descriptor table `handle`, bound at root `slot`
    /// (pipelines with no [`Binding`]).
    fn table(&self, bind: Bind, slot: u32, handle: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE>;
    /// The byte offset, in the view heap the host's lists are opened with, of descriptor
    /// table `handle` read and written as `ask` says (translated shaders index that heap
    /// directly): in the title's order where the host mirrors the title's heap in place,
    /// else a table of the host's own, whose hold on the host's slots is pushed to `held`
    /// (given its fence when the list is submitted). Default: no such heap.
    fn table_offset(&self, _handle: u64, _ask: &TableAsk, _held: &mut Vec<u64>) -> Result<u32, Skip> {
        Err(Skip::Missing("the title's view heap on the host"))
    }
    /// A one-view table in the view heap the lists are opened with, of the title's buffer
    /// at `address` (to the end of the title resource that holds it) as a root view of
    /// `kind` takes it: bound from the 16-byte boundary below `address` if `biased` (the
    /// shader adds the rest). Its hold on the host's slot is pushed to `held`. Default:
    /// none.
    fn root_table(&self, _kind: ViewKind, _address: u64, _biased: bool, _held: &mut Vec<u64>) -> Result<D3D12_GPU_DESCRIPTOR_HANDLE, Skip> {
        Err(Skip::Missing("a one-view table for a root view (the title's view heap on the host)"))
    }
    /// The descriptor at title address `at` (a slot of the title's view heap) is written
    /// through by a shader: its host view must take writes. Default: nothing.
    fn writable(&self, _at: u64) {}
    /// The buffer view at title address `at` (a slot of the title's view heap) a program
    /// writes through, as the heap holds it now: the title memory declared written and
    /// what the view shows; `None` for an image, a null or an invalid slot. Default: none.
    fn written_view(&self, _at: u64) -> Option<crate::encode::TableWrite> {
        None
    }
    /// The title memory the buffer views of the descriptor tables in `args` show, as the
    /// title's heap holds them now: what a work reads there must be on the card. Default:
    /// none.
    fn table_spans(&self, _args: &[(u32, RootValue)]) -> Vec<vcs_mem::Span> {
        Vec::new()
    }
    /// The title memory the buffer views of the first `entries` entries of the
    /// descriptor table at `handle` show, as the title's heap holds them now. Default:
    /// what [`table_spans`](Self::table_spans) gives for the table.
    fn table_buffers(&self, handle: u64, _entries: u32) -> Vec<vcs_mem::Span> {
        self.table_spans(&[(0, RootValue::Table(handle))])
    }
    /// The title memory every buffer view of the title's heap shows (as the last check
    /// placed them), for works whose programs pick buffers from the whole heap
    /// ([`crate::binding::Binding::whole_heap`]). Default: none.
    fn heap_buffers(&self) -> Option<Arc<Vec<vcs_mem::Span>>> {
        None
    }
    /// The console signature the title made as `id`, whether or not the host runs it
    /// (for the indirect census). Default: none.
    fn console_signature(&self, _id: SignatureId) -> Option<crate::indirect::Signature> {
        None
    }
    /// Reads title memory at `addr` into `out` as the CPU sees it now (bytes the card
    /// wrote may not be there yet); false if it cannot. Default: cannot.
    fn read_title(&self, _addr: u64, _out: &mut [u8]) -> bool {
        false
    }
    /// The title address of the buffer view whose descriptor is at title address `at` (a
    /// slot of the title's view heap), read as the CPU sees the heap now
    /// ([`read_title`](Self::read_title)): `None` for a null view, an image or invalid
    /// words. Err if the slot cannot be read.
    fn view_address(&self, at: u64) -> Result<Option<u64>, Skip> {
        let mut slot = [0u8; 32];
        if !self.read_title(at, &mut slot) {
            return Err(Skip::Missing("the title's view heap as the CPU sees it"));
        }
        Ok(vcs_desc::buffer_address(vcs_desc::decode::view_words(&slot)))
    }
    /// The stages of the title's pipeline `id`, for diagnostics. Default: none.
    fn pipeline_stages(&self, _id: PipelineId) -> Option<String> {
        None
    }
}

/// What a draw takes as input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Inputs {
    /// Vertex buffers.
    Vertices,
    /// Vertex buffers and the index buffer.
    Indexed,
    /// Neither: a mesh dispatch, under a mesh pipeline.
    Mesh,
}

/// The host's description of one indirect argument.
#[must_use]
pub fn host_argument(a: crate::indirect::HostArgument) -> D3D12_INDIRECT_ARGUMENT_DESC {
    use crate::indirect::HostArgument as H;
    let mut d = D3D12_INDIRECT_ARGUMENT_DESC::default();
    d.Type = match a {
        H::Draw => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        H::DrawIndexed => D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
        H::Dispatch => D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        H::DispatchMesh => D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
        H::VertexBuffer { slot } => {
            d.Anonymous.VertexBuffer.Slot = slot;
            D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW
        }
        H::IndexBuffer => D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
        H::Constant { root, offset, count } => {
            d.Anonymous.Constant.RootParameterIndex = root;
            d.Anonymous.Constant.DestOffsetIn32BitValues = offset;
            d.Anonymous.Constant.Num32BitValuesToSet = count;
            D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT
        }
        H::Cbv { root } => {
            d.Anonymous.ConstantBufferView.RootParameterIndex = root;
            D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW
        }
        H::Srv { root } => {
            d.Anonymous.ShaderResourceView.RootParameterIndex = root;
            D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW
        }
        H::Uav { root } => {
            d.Anonymous.UnorderedAccessView.RootParameterIndex = root;
            D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW
        }
    };
    d
}

/// A host command signature of `args` with records `stride` bytes apart, with no root
/// arguments (so no root signature); `None` if the host refuses it.
#[must_use]
pub fn make_command_signature(device: &ID3D12Device, args: &[crate::indirect::HostArgument], stride: u32) -> Option<ID3D12CommandSignature> {
    let descs: Vec<_> = args.iter().map(|&a| host_argument(a)).collect();
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: u32::try_from(descs.len()).ok()?,
        pArgumentDescs: descs.as_ptr(),
        NodeMask: 0,
    };
    let mut out: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description whose arguments outlive the call; no root arguments.
    match unsafe { device.CreateCommandSignature(&raw const desc, None::<&ID3D12RootSignature>, &raw mut out) } {
        Ok(()) => out,
        Err(e) => {
            tracing::warn!(%e, stride, ?args, "CreateCommandSignature failed");
            None
        }
    }
}

/// The reason a work is skipped when title memory is not on the card.
pub const NO_CARD_COPY: Skip = Skip::Missing("title memory on the card");

/// [`binding::Values`] through the host objects, keeping the holds of the tables made.
struct ValuesOf<'a, O>(&'a O, std::cell::RefCell<&'a mut Vec<u64>>);

impl<O: HostObjects> binding::Values for ValuesOf<'_, O> {
    fn table_offset(&self, handle: u64, ask: &TableAsk) -> Result<u32, Skip> {
        let mut held = self.1.borrow_mut();
        let before = held.len();
        let r = self.0.table_offset(handle, ask, &mut held);
        // Where the table went (`crate::marker`): a hold pushed means a run of the ring.
        let ring = held.len() > before;
        crate::marker::add(|t| {
            use std::fmt::Write as _;
            let at = match &r {
                Ok(o) => format!("{} {}", if ring { "ring" } else { "direct" }, o / 32),
                Err(e) => format!("not bound ({e})"),
            };
            let _ = write!(t, " table {handle:#x}: {at}, {}{}", ask.entries, if ask.exact { "" } else { "+" });
            if !ask.written.is_empty() {
                let _ = write!(t, " written {:?}", ask.written);
            }
        });
        r
    }
    fn gpu_address(&self, addr: u64) -> Result<u64, Skip> {
        self.0.gpu_address(addr).ok_or(NO_CARD_COPY)
    }
    fn view_address(&self, at: u64) -> Result<Option<u64>, Skip> {
        self.0.view_address(at)
    }
}

/// Where a root view of a translated pipeline is bound.
enum RootAt {
    /// A root descriptor at this host address.
    Address(u64),
    /// A one-view table.
    Table(D3D12_GPU_DESCRIPTOR_HANDLE),
}

/// Render-target views in a heap of this module.
pub const TARGET_VIEWS: u32 = 1024;
/// Depth views likewise.
pub const DEPTH_VIEWS: u32 = 256;
/// Bytes a fill may write (with immediate writes, one per 32-bit word).
pub const FILL_MAX: u64 = 64 * 1024;

struct ViewHeap {
    /// Kept alive: the handles point into it.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    count: u32,
    next: u32,
}

impl ViewHeap {
    fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32) -> Result<Self, Skip> {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: count,
            ..Default::default()
        };
        // SAFETY: plain object creation; the start and increment are read from it.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&raw const desc)
                .map_err(|_| Skip::Unsupported("a target view heap"))?;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let step = device.GetDescriptorHandleIncrementSize(kind) as usize;
            Ok(Self {
                _heap: heap,
                start,
                step,
                count,
                next: 0,
            })
        }
    }

    fn take(&mut self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let i = self.next;
        self.next = (self.next + 1) % self.count;
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + i as usize * self.step,
        }
    }
}

struct Views {
    rtv: ViewHeap,
    dsv: ViewHeap,
}

/// The compute passes that copy and fill title memory: `words` 32-bit words, one per
/// thread, between two root read-write views (the fill writes `value` and binds its
/// destination twice).
pub const KERNELS: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1)"
cbuffer K : register(b0) { uint words; uint value; };
RWByteAddressBuffer dst : register(u0);
RWByteAddressBuffer src : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy(uint3 i : SV_DispatchThreadID) { if (i.x < words) dst.Store(i.x * 4, src.Load(i.x * 4)); }
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void fill(uint3 i : SV_DispatchThreadID) { if (i.x < words) dst.Store(i.x * 4, value); }
"#;

/// Words one pass moves at most (65,535 groups of 64).
const PASS_WORDS: u64 = 65_535 * 64;

struct Kernels {
    root: ID3D12RootSignature,
    copy: ID3D12PipelineState,
    fill: ID3D12PipelineState,
}

/// HLSL compiled with the system's shader compiler (`d3dcompiler_47`).
pub fn compile(source: &str, entry: &str, target: &str) -> Result<Vec<u8>, String> {
    let entry = format!("{entry}\0");
    let target = format!("{target}\0");
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let r = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR(entry.as_ptr()),
            PCSTR(target.as_ptr()),
            0,
            0,
            &raw mut code,
            Some(&raw mut errors),
        )
    };
    let bytes = |b: &ID3DBlob| {
        // SAFETY: a blob's own bytes.
        unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec() }
    };
    match (r, code) {
        (Ok(()), Some(c)) => Ok(bytes(&c)),
        _ => Err(errors.map_or_else(|| "no message".into(), |e| String::from_utf8_lossy(&bytes(&e)).into_owned())),
    }
}

fn kernels(device: &ID3D12Device) -> Result<Kernels, String> {
    let copy = compile(KERNELS, "copy", "cs_5_1")?;
    let fill = compile(KERNELS, "fill", "cs_5_1")?;
    // SAFETY: plain object creation from the shaders' own root signature.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &copy).map_err(|e| e.to_string())?;
        let pso = |code: &[u8]| -> Result<ID3D12PipelineState, String> {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            device.CreateComputePipelineState(&raw const desc).map_err(|e| e.to_string())
        };
        Ok(Kernels {
            copy: pso(&copy)?,
            fill: pso(&fill)?,
            root,
        })
    }
}

/// Shader-visible heaps of this module's own: a view heap of one null slot, for lists
/// the host opened without the title's, and the sampler heap every list binds. A root
/// signature whose shaders index the heaps directly (every translated pipeline's) may
/// only be set once a view heap and a sampler heap are bound; until `desc` fills the
/// host's view heap with the title's descriptors, the view heap stands in (a shader
/// that reads it reads nulls).
///
/// **Our sampler heap holds [`OWN_SAMPLERS`] samplers, every one the default** (point
/// filtering, clamped, every level), and stands in until `desc` places the title's
/// samplers on the host's sampler heap (`D3d12Host::sampler_heap`), which is bound
/// instead once set. Translated shaders pick a sampler by an index they compute from the
/// title's data and clamp it only to the sampler heap's direct bound
/// (`vcs_shader::emit::direct_bounds`: 1024 by default), as if the title's samplers were
/// laid out on a host heap of every host's size (`vcs_desc::HOST_SAMPLERS`), so each
/// index must find a sampler: with a heap of one, every index from 1 read past the heap's
/// end, which is undefined, and an NVIDIA card hung on the first frame that drew with
/// such an index (a device removed by a timeout, at a 30-index draw with no loop).
struct OwnHeaps {
    views: ID3D12DescriptorHeap,
    samplers: ID3D12DescriptorHeap,
}

/// Samplers in [`OwnHeaps`]'s sampler heap: every host's shader-visible sampler heap size
/// (`vcs_desc::HOST_SAMPLERS`), past any bound translated shaders clamp a sampler index to.
pub const OWN_SAMPLERS: u32 = 2048;

fn own_heaps(device: &ID3D12Device) -> Result<OwnHeaps, String> {
    let heap = |kind, n| {
        let desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: n,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: plain object creation.
        unsafe { device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&raw const desc) }.map_err(|e| e.to_string())
    };
    let views = heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1)?;
    let samplers = heap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, OWN_SAMPLERS)?;
    let null = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let sampler = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    // SAFETY: the slots of our heaps (`OWN_SAMPLERS` samplers, one stride apart); a null
    // view needs no resource.
    unsafe {
        device.CreateShaderResourceView(None, Some(&raw const null), views.GetCPUDescriptorHandleForHeapStart());
        let start = samplers.GetCPUDescriptorHandleForHeapStart();
        let stride = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
        for k in 0..OWN_SAMPLERS as usize {
            device.CreateSampler(&raw const sampler, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + k * stride });
        }
    }
    Ok(OwnHeaps { views, samplers })
}

/// Records works on a [`D3d12Host`].
pub struct D3d12Commands<O> {
    objects: O,
    views: Mutex<Option<Views>>,
    kernels: OnceLock<Option<Kernels>>,
    heaps: OnceLock<Option<OwnHeaps>>,
    normaliser: OnceLock<Option<normalise::Normaliser>>,
    copier: OnceLock<Option<texcopy::Copier>>,
    /// Whether mesh dispatches run (`None`: `VCSTORE_MESH_INDIRECT` says).
    mesh: Option<bool>,
    composition: compose::Composition,
    /// The command signatures of cut indirect dispatches ([`Cut`]), by root signature
    /// (its address, kept alive here), user-data parameter and first offset dword.
    cut_signatures: Mutex<Vec<CutSignature>>,
    /// Whether the host takes depth bounds (`D3D12_OPTIONS2`), asked once.
    depth_bounds: OnceLock<bool>,
}

/// How a dispatch past the host's groups per dimension runs as several
/// ([`crate::indirect::dispatch_chunks`]): its programs read no group id, or read it with
/// the offset at these dwords.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    Plain,
    Offset(binding::GroupOffset),
}

/// A command signature of cut indirect dispatches: (root signature, its address,
/// parameter, first dword) and the signature. Records are the group offset then the
/// counts (24 bytes); a signature with no offset reads the counts alone, from 12 bytes in.
type CutSignature = (Option<ID3D12RootSignature>, usize, u32, u32, ID3D12CommandSignature);

/// The reason a dispatch past the host's groups per dimension is skipped.
const TOO_MANY_GROUPS: Skip = Skip::Unsupported("more groups in one dimension than the host runs, under a program that takes no group offset");

impl<O: HostObjects> D3d12Commands<O> {
    pub const fn new(objects: O) -> Self {
        Self {
            objects,
            views: Mutex::new(None),
            kernels: OnceLock::new(),
            heaps: OnceLock::new(),
            normaliser: OnceLock::new(),
            copier: OnceLock::new(),
            mesh: None,
            composition: compose::Composition::new(),
            cut_signatures: Mutex::new(Vec::new()),
            depth_bounds: OnceLock::new(),
        }
    }

    /// Whether the host's device takes depth bounds; without them `OMSetDepthBounds` is
    /// not called (the pipelines are then made without the test, see `vcs-res`).
    fn depth_bounds(&self, host: &D3d12Host) -> bool {
        *self.depth_bounds.get_or_init(|| {
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: the structure the feature asks for, of its own size.
            let ok = unsafe {
                host.device().CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS2,
                    std::ptr::from_mut(&mut o).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>() as u32,
                )
            }
            .is_ok();
            ok && o.DepthBoundsTestSupported.as_bool()
        })
    }

    /// How a dispatch under `state`'s compute pipeline runs when the host must cut it
    /// ([`Cut`]); `None` when it cannot be cut exactly: a pipeline of the host's own (its
    /// programs' group ids are not known), or one whose programs read their group id
    /// with no offset to give.
    fn cut(&self, state: &State) -> Option<(ID3D12RootSignature, Cut)> {
        let p = self.objects.pipeline(state.pipeline?).ok()?;
        let (root, b) = p.root?;
        if b.mesh {
            return None;
        }
        match b.group_ids() {
            binding::GroupIds::Unread => Some((root, Cut::Plain)),
            binding::GroupIds::Offset(o) => Some((root, Cut::Offset(o))),
            binding::GroupIds::Fixed => None,
        }
    }

    /// [`Self::cut`] for an indirect execution of `console` (bound for compute): only a
    /// dispatch signature that sets nothing else, whose offset dwords one argument sets.
    fn indirect_cut(&self, bind: Option<Bind>, state: &State, console: &crate::indirect::Signature) -> Option<(ID3D12RootSignature, Cut)> {
        if bind != Some(Bind::Compute) || console.work() != Some(crate::indirect::WorkKind::Dispatch) {
            return None;
        }
        let (args, _) = console.host_for(false).ok()?;
        if args != [crate::indirect::HostArgument::Dispatch] {
            return None;
        }
        let (root, cut) = self.cut(state)?;
        match cut {
            Cut::Offset(o) if o.consecutive().is_none() => None,
            c => Some((root, c)),
        }
    }

    /// The command signature of cut indirect dispatches under `root` ([`CutSignature`]),
    /// made the first time; with the bytes to skip in each record.
    fn cut_signature(&self, device: &ID3D12Device, root: &ID3D12RootSignature, cut: Cut) -> Result<(ID3D12CommandSignature, u64), Skip> {
        use crate::indirect::HostArgument;
        let (key, param, first) = match cut {
            Cut::Plain => (0, 0, 0),
            Cut::Offset(o) => (root.as_raw() as usize, o.param, o.consecutive().ok_or(TOO_MANY_GROUPS)?),
        };
        let mut made = self.cut_signatures.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((.., sig)) = made.iter().find(|(_, k, p, f, _)| (*k, *p, *f) == (key, param, first)) {
            return Ok((sig.clone(), if key == 0 { 12 } else { 0 }));
        }
        let (args, with) = match cut {
            Cut::Plain => (vec![HostArgument::Dispatch], None),
            Cut::Offset(_) => (vec![HostArgument::Constant { root: param, offset: first, count: 3 }, HostArgument::Dispatch], Some(root)),
        };
        let descs: Vec<_> = args.iter().map(|&a| host_argument(a)).collect();
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 24,
            NumArgumentDescs: descs.len() as u32,
            pArgumentDescs: descs.as_ptr(),
            NodeMask: 0,
        };
        let mut out: Option<ID3D12CommandSignature> = None;
        // SAFETY: a description whose arguments outlive the call; the root signature is
        // the one its executions run under.
        unsafe { device.CreateCommandSignature(&raw const desc, with, &raw mut out) }.map_err(|e| {
            tracing::error!(error = %e, "no command signature for cut indirect dispatches");
            Skip::Unsupported("a command signature for cut indirect dispatches")
        })?;
        let sig = out.ok_or(Skip::Unsupported("a command signature for cut indirect dispatches"))?;
        made.push((with.cloned(), key, param, first, sig.clone()));
        Ok((sig, if key == 0 { 12 } else { 0 }))
    }

    /// Mesh dispatches run, or not, whatever `VCSTORE_MESH_INDIRECT` says (tests).
    #[must_use]
    pub const fn with_mesh(mut self, on: bool) -> Self {
        self.mesh = Some(on);
        self
    }

    fn mesh(&self) -> bool {
        self.mesh.unwrap_or_else(crate::indirect::mesh_indirect)
    }

    /// Binds a view heap and a sampler heap on `rec`, once per list, before any root
    /// signature of a draw or dispatch is set (module [`OwnHeaps`]): the host's heaps
    /// when it has them, else ours.
    fn heaps(&self, host: &D3d12Host, rec: &mut D3d12Rec) -> Result<(), Skip> {
        if rec.heaps_set || rec.kind == HostKind::Copy {
            return Ok(());
        }
        let own = self
            .heaps
            .get_or_init(|| {
                own_heaps(host.device())
                    .inspect_err(|e| tracing::error!(error = %e, "no shader-visible heaps of our own"))
                    .ok()
            })
            .as_ref()
            .ok_or(Skip::Unsupported("shader-visible heaps"))?;
        let views = host.view_heap().unwrap_or_else(|| own.views.clone());
        let samplers = host.sampler_heap().unwrap_or_else(|| own.samplers.clone());
        // SAFETY: an open list of ours; the heaps live as long as the host and we do.
        unsafe { rec.list.SetDescriptorHeaps(&[Some(views), Some(samplers)]) };
        rec.heaps_set = true;
        Ok(())
    }

    fn kernels(&self, host: &D3d12Host) -> Result<&Kernels, Skip> {
        self.kernels
            .get_or_init(|| {
                kernels(host.device())
                    .inspect_err(|e| tracing::error!(error = %e, "the copy and fill passes did not build"))
                    .ok()
            })
            .as_ref()
            .ok_or(Skip::Unsupported("the copy and fill passes"))
    }

    /// A pass of `kernel` over `words` words from `dst` (and `src`), in chunks a dispatch
    /// can hold, each followed by a barrier between unordered accesses.
    fn pass(
        &self,
        host: &D3d12Host,
        rec: &mut D3d12Rec,
        fill: Option<u32>,
        dst: u64,
        src: u64,
        words: u64,
    ) -> Result<(), Skip> {
        let kernels = self.kernels(host)?;
        let o = &self.objects;
        let mut done = 0;
        while done < words {
            let count = (words - done).min(PASS_WORDS);
            let to = o.gpu_address(dst + 4 * done).ok_or(Skip::Missing("title memory on the card"))?;
            let from = o.gpu_address(src + 4 * done).ok_or(Skip::Missing("title memory on the card"))?;
            let constants = [count as u32, fill.unwrap_or(0)];
            // SAFETY: an open list; our own root signature and pipelines, alive with us.
            unsafe {
                let list = &rec.list;
                list.SetComputeRootSignature(&kernels.root);
                list.SetPipelineState(if fill.is_some() { &kernels.fill } else { &kernels.copy });
                list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                list.SetComputeRootUnorderedAccessView(1, to);
                list.SetComputeRootUnorderedAccessView(2, from);
                list.Dispatch(count.div_ceil(64) as u32, 1, 1);
            }
            let barrier = match host.model() {
                BarrierModel::Legacy => HostBarrier::Uav,
                BarrierModel::Enhanced => HostBarrier::Global {
                    sync_before: BSync::COMPUTE_SHADING,
                    sync_after: BSync::ALL,
                    access_before: BAccess::UNORDERED_ACCESS,
                    access_after: BAccess::COMMON,
                },
            };
            host.barriers(rec, &[barrier]);
            done += count;
        }
        Ok(())
    }

    pub const fn objects(&self) -> &O {
        &self.objects
    }

    fn views<'a>(
        &'a self,
        host: &D3d12Host,
    ) -> Result<std::sync::MutexGuard<'a, Option<Views>>, Skip> {
        let mut v = self.views.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if v.is_none() {
            let d = host.device();
            *v = Some(Views {
                rtv: ViewHeap::new(d, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGET_VIEWS)?,
                dsv: ViewHeap::new(d, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, DEPTH_VIEWS)?,
            });
        }
        Ok(v)
    }

    /// Sets the pipeline, its root signature and the root arguments of `bind`; returns
    /// the pipeline's binding (`None`: the title's slots are the host's parameters). The
    /// holds of the host tables made for it go to `held`. A mesh pipeline runs only
    /// mesh dispatches (`mesh`), and a mesh dispatch only a mesh pipeline.
    fn roots(&self, list: &ID3D12GraphicsCommandList, state: &State, bind: Bind, mesh: bool, held: &mut Vec<u64>) -> Result<Option<Arc<Binding>>, Skip> {
        let o = &self.objects;
        let id = state.pipeline.ok_or(Skip::Missing("pipeline (none set)"))?;
        // The sample mask is graphics state: a compute pipeline never carries one.
        let pipeline = o.pipeline_with_mask(id, (bind == Bind::Graphics).then_some(state.sample_mask).flatten())?;
        crate::marker::add(|t| {
            use std::fmt::Write as _;
            let shaders = pipeline.root.as_ref().map_or("", |(_, b)| b.name.as_str());
            let _ = write!(t, " pipeline {} [{shaders}]", id.0);
        });
        let compute = bind == Bind::Compute;
        let (root, binding) = if let Some((root, binding)) = pipeline.root {
            (root, Some(binding))
        } else {
            let root = state.root_signature(bind).ok_or(Skip::Missing("root signature"))?;
            (o.root_signature(root).ok_or(Skip::Missing("root signature"))?, None)
        };
        if let Some(b) = &binding {
            if b.stages.is_empty() {
                return Err(Skip::Unsupported("a host pipeline with no stage"));
            }
            if b.mesh && !mesh {
                return Err(Skip::Unsupported("a mesh pipeline under a draw or a dispatch"));
            }
        }
        if mesh && !binding.as_ref().is_some_and(|b| b.mesh) {
            return Err(Skip::Unsupported("a mesh dispatch under a pipeline with no mesh stage"));
        }
        // SAFETY: an open list of ours; objects the host keeps alive until the list has
        // run (the resource side holds them for the title's lifetime of the object).
        unsafe {
            if compute {
                list.SetComputeRootSignature(&root);
            } else {
                list.SetGraphicsRootSignature(&root);
            }
            list.SetPipelineState(&pipeline.pso);
        }
        match &binding {
            Some(b) => self.translated(list, state, bind, b, held)?,
            None => self.plain(list, state, bind)?,
        }
        Ok(binding)
    }

    /// The title's root arguments at the host's parameters of the same index.
    fn plain(&self, list: &ID3D12GraphicsCommandList, state: &State, bind: Bind) -> Result<(), Skip> {
        let o = &self.objects;
        let compute = bind == Bind::Compute;
        for (slot, value) in state.root_args(bind) {
            let slot = *slot;
            let va = |a: u64| o.gpu_address(a).ok_or(NO_CARD_COPY);
            match value {
                RootValue::Constants { offset, values } => {
                    let (n, p) = (values.len() as u32, values.as_ptr().cast());
                    // SAFETY: an open list; the constants are read during the call.
                    unsafe {
                        if compute {
                            list.SetComputeRoot32BitConstants(slot, n, p, *offset);
                        } else {
                            list.SetGraphicsRoot32BitConstants(slot, n, p, *offset);
                        }
                    }
                }
                RootValue::Cbv(a) => set_view(list, compute, ViewKind::Cbv, slot, va(*a)?),
                RootValue::Srv(a) => set_view(list, compute, ViewKind::Srv, slot, va(*a)?),
                RootValue::Uav(a) => set_view(list, compute, ViewKind::Uav, slot, va(*a)?),
                RootValue::Table(h) => {
                    let t = o
                        .table(bind, slot, *h)
                        .ok_or(Skip::Missing("descriptor table"))?;
                    // SAFETY: an open list; a handle in the heap the list is opened with.
                    unsafe {
                        if compute {
                            list.SetComputeRootDescriptorTable(slot, t);
                        } else {
                            list.SetGraphicsRootDescriptorTable(slot, t);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The title's root arguments where the translated shaders read them: each stage's
    /// user data, and its root views ([`binding`]).
    fn translated(&self, list: &ID3D12GraphicsCommandList, state: &State, bind: Bind, b: &Binding, held: &mut Vec<u64>) -> Result<(), Skip> {
        let o = &self.objects;
        let compute = bind == Bind::Compute;
        let args = state.root_args(bind);
        // Everything is found before anything is set: a work skipped records nothing
        // but its pipeline (the host tables made before the skip are still held, and
        // given their fence with the list's).
        let mut stages = Vec::with_capacity(b.stages.len());
        for stage in &b.stages {
            let values = binding::user_values(stage, args, &ValuesOf(o, std::cell::RefCell::new(&mut *held)))?;
            let views = stage
                .views
                .iter()
                .map(|v| Ok((v, self.root_view(args, v, held)?)))
                .collect::<Result<Vec<_>, Skip>>()?;
            stages.push((stage.user, values, views));
        }
        // Table entries the stages write through: their slots take writes.
        for stage in &b.stages {
            for &(slot, entry) in &stage.table_uavs {
                if let Some(RootValue::Table(handle)) = args.get(&slot) {
                    o.writable(handle + u64::from(entry) * 32);
                }
            }
        }
        for (user, values, views) in stages {
            if let Some((param, dwords)) = user {
                // SAFETY: an open list; `values` holds `dwords` values and outlives the call.
                unsafe {
                    if compute {
                        list.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        list.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            for (v, at) in views {
                match at {
                    RootAt::Address(gpu) => set_view(list, compute, v.kind, v.param, gpu),
                    // SAFETY: an open list; a handle in the heap the list is opened with.
                    RootAt::Table(t) => unsafe {
                        if compute {
                            list.SetComputeRootDescriptorTable(v.param, t);
                        } else {
                            list.SetGraphicsRootDescriptorTable(v.param, t);
                        }
                    },
                }
            }
        }
        Ok(())
    }

    /// Where a root view of a translated pipeline is bound.
    fn root_view(&self, args: &std::collections::BTreeMap<u32, RootValue>, v: &RootView, held: &mut Vec<u64>) -> Result<RootAt, Skip> {
        let address = match v.use_ {
            ViewUse::Ours(gpu) => return Ok(RootAt::Address(gpu)),
            ViewUse::Unsupported(what) => return Err(Skip::Unsupported(what)),
            ViewUse::Title => match args.get(&v.slot) {
                Some(RootValue::Cbv(a) | RootValue::Srv(a) | RootValue::Uav(a)) => *a,
                _ => return Err(Skip::Missing("a root view the shader reads (not set)")),
            },
        };
        if v.table {
            // A one-view table: a slot in the shader-visible heap the lists are opened
            // with, which `desc` fills.
            let r = self.objects.root_table(v.kind, address, v.biased, held);
            crate::marker::add(|t| {
                use std::fmt::Write as _;
                let at = r.as_ref().map_or_else(|e| format!("not bound ({e})"), |h| format!("gpu {:#x}", h.ptr));
                let _ = write!(t, " one-view {:?} param {} {address:#x}: {at}", v.kind, v.param);
            });
            return r.map(RootAt::Table);
        }
        let gpu = self.objects.gpu_address(address).ok_or(NO_CARD_COPY)?;
        // Raw read-write views, and biased ones, from the 16 bytes below; the shader adds
        // the rest.
        Ok(RootAt::Address(if v.biased || v.kind == ViewKind::Uav { gpu & !15 } else { gpu }))
    }

    /// Graphics state, targets included; `then` records the draw while the target heap
    /// is held.
    fn graphics(
        &self,
        host: &D3d12Host,
        list: &ID3D12GraphicsCommandList,
        state: &State,
        inputs: Inputs,
        held: &mut Vec<u64>,
        then: impl FnOnce(),
    ) -> Result<(), Skip> {
        let mesh = inputs == Inputs::Mesh;
        let indexed = inputs == Inputs::Indexed;
        // A mask that keeps none of the target's samples draws nothing: the console's
        // sample mask clears whole draws this way (a one-sample target keeps sample 0
        // alone), and the host leaves them out before a pipeline is made for the mask.
        if !keeps_sample(state.sample_mask.unwrap_or(u32::MAX), target_samples(host, state).unwrap_or(1)) {
            return Err(Skip::Unsupported("a sample mask that keeps none of the target's samples"));
        }
        let layout = self.roots(list, state, Bind::Graphics, mesh, held)?;
        let (topology, exact) = binding::host_topology(state.topology);
        if !exact && !mesh {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(topology = state.topology, "a console topology drawn as a triangle list (logged once)");
            }
        }
        if !mesh && state.topology == binding::RECTANGLES && !layout.as_ref().is_some_and(|b| b.rects) {
            return Err(Skip::Unsupported("rectangles under a pipeline made without its rectangle stage"));
        }
        let o = &self.objects;
        let va = |a: u64| o.gpu_address(a).ok_or(Skip::Missing("title memory on the card"));
        let ib = match (indexed, state.index) {
            (false, _) => None,
            (true, None) => return Err(Skip::Missing("index buffer")),
            (true, Some(ib)) => Some(D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: va(ib.addr)?,
                SizeInBytes: ib.bytes,
                Format: DXGI_FORMAT(ib.format as i32),
            }),
        };
        if let Some(ib) = &ib {
            crate::marker::add(|t| {
                use std::fmt::Write as _;
                let _ = write!(t, " indices {} bytes format {}", ib.SizeInBytes, ib.Format.0);
            });
        }
        let mut vbs = Vec::new();
        for (slot, v) in state.vertex.iter().filter(|_| !mesh) {
            vbs.push((
                *slot,
                D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: va(v.addr)?,
                    SizeInBytes: v.bytes,
                    StrideInBytes: v.stride,
                },
            ));
        }
        let viewports: Vec<D3D12_VIEWPORT> = state
            .viewports
            .iter()
            .map(|v| D3D12_VIEWPORT {
                TopLeftX: v.x,
                TopLeftY: v.y,
                Width: v.width,
                Height: v.height,
                MinDepth: v.min_depth,
                MaxDepth: v.max_depth,
            })
            .collect();
        let scissors: Vec<RECT> = state
            .scissors
            .iter()
            .map(|s| RECT {
                left: s.left,
                top: s.top,
                right: s.right,
                bottom: s.bottom,
            })
            .collect();
        let mut guard = self.views(host)?;
        let views = guard.as_mut().expect("made above");
        let mut colors = Vec::with_capacity(state.colors.len());
        for c in &state.colors {
            colors.push(target_view(host, &mut views.rtv, c)?);
        }
        let depth = match state.depth {
            Some(d) => Some(depth_view(host, &mut views.dsv, &d)?),
            None => None,
        };
        // SAFETY: an open list of ours; the views were written just now and are read by
        // this call, under the heap's lock; arrays outlive the calls.
        unsafe {
            if !mesh {
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(topology as i32));
            }
            if let Some(ib) = &ib {
                list.IASetIndexBuffer(Some(std::ptr::from_ref(ib)));
            }
            for (slot, v) in &vbs {
                list.IASetVertexBuffers(*slot, Some(std::slice::from_ref(v)));
            }
            if !viewports.is_empty() {
                list.RSSetViewports(&viewports);
            }
            if !scissors.is_empty() {
                list.RSSetScissorRects(&scissors);
            }
            list.OMSetStencilRef(state.stencil_ref);
            list.OMSetBlendFactor(Some(&state.blend));
            // The bounds count only under a depth target, where every draw sets them: a
            // draw without one leaves the list's bounds to the next that has one.
            if depth.is_some()
                && self.depth_bounds(host)
                && let Ok(l1) = list.cast::<ID3D12GraphicsCommandList1>()
            {
                let [min, max] = state.depth_bounds;
                l1.OMSetDepthBounds(min, max);
            }
            list.OMSetRenderTargets(
                colors.len() as u32,
                (!colors.is_empty()).then_some(colors.as_ptr()),
                false,
                depth.as_ref().map(std::ptr::from_ref),
            );
        }
        then();
        drop(guard);
        Ok(())
    }
}

/// The note of the work being recorded (`crate::marker`, when on), with `op`: the list is
/// named after its segment, the note goes to it as a marker just before the call (a
/// breadcrumb context string in device-removed reports), and to the report's notes.
fn mark(list: &ID3D12GraphicsCommandList, op: &Call) {
    let Some((name, text)) = crate::marker::take(op) else {
        return;
    };
    // A string of UTF-16 units with its terminator: the marker form with metadata 0.
    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    // SAFETY: an open list of ours; the string outlives the calls, which copy it.
    unsafe {
        let _ = list.SetName(&windows::core::HSTRING::from(name.as_str()));
        list.SetMarker(0, Some(wide.as_ptr().cast()), (wide.len() * 2) as u32);
    }
    vcs_gpu_back::removed::note(&name, &text);
}

/// Sets root view `param` of `kind` at host address `gpu`.
fn set_view(list: &ID3D12GraphicsCommandList, compute: bool, kind: ViewKind, param: u32, gpu: u64) {
    // SAFETY: an open list of ours; the address is in a buffer the host keeps until the
    // list has run.
    unsafe {
        match (compute, kind) {
            (false, ViewKind::Cbv) => list.SetGraphicsRootConstantBufferView(param, gpu),
            (false, ViewKind::Srv) => list.SetGraphicsRootShaderResourceView(param, gpu),
            (false, ViewKind::Uav) => list.SetGraphicsRootUnorderedAccessView(param, gpu),
            (true, ViewKind::Cbv) => list.SetComputeRootConstantBufferView(param, gpu),
            (true, ViewKind::Srv) => list.SetComputeRootShaderResourceView(param, gpu),
            (true, ViewKind::Uav) => list.SetComputeRootUnorderedAccessView(param, gpu),
        }
    }
}

fn unknown(what: &'static str) -> impl Fn(windows::core::Error) -> Skip {
    move |_| Skip::Unsupported(what)
}

/// The array slice and mip of sub-resource `sub` of a texture of `mips` mips.
const fn mip_slice(sub: u32, mips: u32) -> (u32, u32) {
    let mips = if mips == 0 { 1 } else { mips };
    (sub % mips, sub / mips)
}

/// How many samples the targets a draw of `state` writes have (the most among them;
/// they must agree); `None` without one the host holds.
fn target_samples(host: &D3d12Host, state: &State) -> Option<u32> {
    let ids = state
        .colors
        .iter()
        .map(|c| c.sub.resource)
        .chain(state.depth.map(|d| d.view.sub.resource));
    let mut samples: Option<u32> = None;
    for id in ids {
        let Some(res) = host.resource(id) else { continue };
        // SAFETY: a live resource of the host's.
        let count = unsafe { res.GetDesc() }.SampleDesc.Count.max(1);
        samples = Some(samples.map_or(count, |n| n.max(count)));
    }
    samples
}

/// Whether `mask` keeps at least one sample of a target of `samples` samples: D3D12
/// keeps sample `i` when bit `i` is set, and a one-sample target keeps sample 0 alone.
const fn keeps_sample(mask: u32, samples: u32) -> bool {
    let samples = if samples == 0 { 1 } else { samples };
    let bits = match 1u32.checked_shl(samples) {
        Some(bits) => bits - 1,
        None => u32::MAX,
    };
    mask & bits != 0
}

fn target_view(host: &D3d12Host, heap: &mut ViewHeap, view: &TargetView) -> Result<D3D12_CPU_DESCRIPTOR_HANDLE, Skip> {
    let res = host
        .resource(view.sub.resource)
        .ok_or(Skip::Missing("render target"))?;
    // SAFETY: a live resource of the host's.
    let d = unsafe { res.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return Err(Skip::Unsupported("a render target that is not a 2-D texture"));
    }
    if d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 == 0 {
        return Err(Skip::Unsupported("a render target whose host copy cannot be drawn to (a depth buffer, or its format)"));
    }
    let (mip, slice) = mip_slice(view.sub.index, u32::from(d.MipLevels));
    // The console's own formats name the host format its resource was made with, and a
    // format the card does not draw to the stand-in its texture was made in (#189).
    let format = if view.format == 0 { d.Format } else { DXGI_FORMAT(view_format(view.format, d.Format.0 as u32) as i32) };
    // A texture made typeless is drawn to in its family's typed member.
    let format = vcs_gpu_back::d3d12::target_format(format, false);
    vcs_gpu_back::d3d12::target_view_ok(&res, format, mip, slice, false).map_err(Skip::Unsupported)?;
    let desc = if d.SampleDesc.Count > 1 {
        D3D12_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_RTV {
                    FirstArraySlice: slice,
                    ArraySize: 1,
                },
            },
        }
    } else {
        D3D12_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                    MipSlice: mip,
                    FirstArraySlice: slice,
                    ArraySize: 1,
                    PlaneSlice: 0,
                },
            },
        }
    };
    let at = heap.take();
    // SAFETY: a slot of our heap, written under its lock.
    unsafe { host.device().CreateRenderTargetView(&res, Some(&raw const desc), at) };
    Ok(at)
}

fn depth_view(host: &D3d12Host, heap: &mut ViewHeap, view: &DepthView) -> Result<D3D12_CPU_DESCRIPTOR_HANDLE, Skip> {
    let res = host
        .resource(view.view.sub.resource)
        .ok_or(Skip::Missing("depth target"))?;
    // SAFETY: a live resource of the host's.
    let d = unsafe { res.GetDesc() };
    if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count > 1 {
        return Err(Skip::Unsupported("a depth target that is not a single-sampled 2-D texture"));
    }
    if d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 == 0 {
        return Err(Skip::Unsupported("a depth target whose host copy is no depth buffer"));
    }
    let (mip, slice) = mip_slice(view.view.sub.index, u32::from(d.MipLevels));
    let format = if view.view.format == 0 || view.view.format == DXGI_FORMAT_UNKNOWN.0 as u32 {
        d.Format
    } else {
        DXGI_FORMAT(host_format(view.view.format) as i32)
    };
    let format = vcs_gpu_back::d3d12::target_format(format, true);
    vcs_gpu_back::d3d12::target_view_ok(&res, format, mip, slice, true).map_err(Skip::Unsupported)?;
    let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
        Flags: if view.read_only {
            D3D12_DSV_FLAG_READ_ONLY_DEPTH
        } else {
            D3D12_DSV_FLAG_NONE
        },
        Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                MipSlice: mip,
                FirstArraySlice: slice,
                ArraySize: 1,
            },
        },
    };
    let at = heap.take();
    // SAFETY: a slot of our heap, written under its lock.
    unsafe { host.device().CreateDepthStencilView(&res, Some(&raw const desc), at) };
    Ok(at)
}

impl<O: HostObjects> HostCommands<D3d12Host> for D3d12Commands<O> {
    fn table_writes(&self, work: &Work) -> Vec<vcs_mem::Span> {
        self.table_write_views(work).into_iter().filter_map(|v| v.span).collect()
    }

    fn table_write_views(&self, work: &Work) -> Vec<crate::encode::TableWrite> {
        let (Some(bind), Some(p)) = (work.bind, work.state.pipeline) else { return Vec::new() };
        let Ok(HostPipeline { root: Some((_, binding)), .. }) = self.objects.pipeline(p) else { return Vec::new() };
        let args = work.state.root_args(bind);
        binding
            .stages
            .iter()
            .flat_map(|s| s.table_uavs.iter())
            .filter_map(|&(slot, entry)| match args.get(&slot) {
                Some(RootValue::Table(handle)) => self.objects.written_view(handle + u64::from(entry) * 32),
                _ => None,
            })
            .collect()
    }

    fn kept_on_card(&self, work: &Work) -> crate::encode::KeptOnCard {
        use crate::encode::KeptOnCard;
        let (Some(bind), Some(p)) = (work.bind, work.state.pipeline) else { return KeptOnCard::default() };
        match self.objects.pipeline(p) {
            Ok(HostPipeline { root: Some((_, binding)), .. }) if binding.by_address => {
                let args = work.state.root_args(bind);
                let roots: Vec<u64> = args
                    .values()
                    .filter_map(|v| match v {
                        RootValue::Uav(a) => Some(*a),
                        _ => None,
                    })
                    .collect();
                let constants: Vec<&[u32]> = args
                    .values()
                    .filter_map(|v| match v {
                        RootValue::Constants { offset: 0, values } => Some(values.as_slice()),
                        _ => None,
                    })
                    .collect();
                let groups = match work.op {
                    Call::Dispatch { x, y, z } | Call::DispatchX { x, y, z, .. } => [x, y, z],
                    _ => [0; 3],
                };
                let size_output = crate::encode::is_size_output(groups, &constants);
                // A diagnostic: where these programs point (the run's 5-second line).
                crate::byaddr::note(&roots, &crate::byaddr::pointers(&constants), size_output);
                let limit = if size_output { crate::encode::KEPT_ON_CARD } else { 0 };
                KeptOnCard { by_address: true, roots, limit }
            }
            _ => KeptOnCard::default(),
        }
    }

    fn table_reads(&self, work: &Work) -> Vec<vcs_mem::Span> {
        let Some(bind) = work.bind else { return Vec::new() };
        let args: Vec<(u32, RootValue)> = work
            .state
            .root_args(bind)
            .iter()
            .filter(|(_, v)| matches!(v, RootValue::Table(_)))
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        if args.is_empty() {
            return Vec::new();
        }
        // As many entries of each table as the pipeline's programs read: a program loads
        // descriptors from wherever its table holds them, not from its first few entries.
        match work.state.pipeline.map(|p| self.objects.pipeline(p)) {
            Some(Ok(HostPipeline { root: Some((_, binding)), .. })) => binding
                .tables_read(work.state.root_args(bind))
                .into_iter()
                .flat_map(|(handle, entries)| self.objects.table_buffers(handle, entries))
                .collect(),
            _ => self.objects.table_spans(&args),
        }
    }

    fn whole_heap_reads(&self, work: &Work) -> Option<Arc<Vec<vcs_mem::Span>>> {
        // Programs that pick buffers from the whole heap may read any of them.
        let p = work.state.pipeline?;
        match self.objects.pipeline(p) {
            Ok(HostPipeline { root: Some((_, binding)), .. }) if binding.whole_heap => self.objects.heap_buffers(),
            _ => None,
        }
    }

    fn record(&self, host: &D3d12Host, rec: &mut D3d12Rec, work: &Work, _: &[Access], held: &mut Vec<u64>) -> Result<(), Skip> {
        self.record_work(host, rec, work, held)
    }

    fn compose(&self, host: &D3d12Host, rec: &mut D3d12Rec, _queue: vcs_graph::Queue, planes: &[vcs_graph::Plane]) {
        self.composition.record(host, rec, planes);
    }

    /// Every segment with an indirect execution is planned (its records are bounded on
    /// the card).
    fn plans(&self) -> bool {
        true
    }

    /// Plans the segment's normalise passes ([`crate::meshclamp`]).
    fn begin(&self, _host: &D3d12Host, rec: &mut D3d12Rec, works: &[Option<(usize, Work)>]) {
        use crate::meshclamp::{Item, Writes};
        if rec.kind == HostKind::Copy {
            return;
        }
        let o = &self.objects;
        let mut members = std::collections::HashMap::new();
        let mut items = Vec::with_capacity(works.len());
        let mut any = false;
        for w in works {
            let Some((index, work)) = w else {
                items.push(Item { index: 0, records: None, writes: Writes::Unknown });
                continue;
            };
            let member = match work.op {
                Call::ExecuteIndirect { signature, max, args, .. } => o.command_signature(signature).ok().and_then(|(_, c)| {
                    let split = self.indirect_cut(work.bind, &work.state, &c).is_some();
                    member(*index, &c, max, args, &work.state, split)
                }),
                _ => None,
            };
            let records = member.as_ref().and_then(|m| vcs_mem::Span::at(m.args, m.span()));
            any |= records.is_some();
            // A program whose writes through tables are not listed (the title's root
            // signature), or whose pipeline is not known yet, may write anything.
            let open = work.bind.is_some()
                && work
                    .state
                    .pipeline
                    .is_none_or(|p| !matches!(o.pipeline(p), Ok(HostPipeline { root: Some(_), .. })));
            let writes = if open {
                Writes::Unknown
            } else {
                let mut w = work.memory.writes.clone();
                w.extend_from_slice(&work.memory.unnamed);
                w.extend(self.table_writes(work));
                Writes::Known(w)
            };
            if let Some(m) = member {
                members.insert(*index, m);
            }
            items.push(Item { index: *index, records, writes });
        }
        if !any {
            return;
        }
        let batches = crate::meshclamp::plan(items)
            .into_iter()
            .map(|b| {
                let m = b.members.iter().filter_map(|i| members.get(i).cloned()).collect();
                (b.at, m, b.ordered)
            })
            .collect();
        normalise::list_state(rec).plan(batches);
    }
}

/// The normalise pass's view of an indirect execution of `console` (`max` records from
/// `args`, under `state`), when its record has its work at a known place; `split`: its
/// dispatches past the host's groups per dimension are cut ([`Cut`]).
fn member(index: usize, console: &crate::indirect::Signature, max: u32, args: u64, state: &State, split: bool) -> Option<normalise::Member> {
    use crate::indirect::{Argument, WorkKind};
    let work = console.work()?;
    // The indices of the bound index buffer, unless a record sets its own.
    let elements = match (work, state.index) {
        (WorkKind::DrawIndexed, Some(ib)) if !console.args.contains(&Argument::IndexBuffer) => match ib.format {
            R16_UINT => ib.bytes / 2,
            R32_UINT => ib.bytes / 4,
            _ => u32::MAX,
        },
        _ => u32::MAX,
    };
    Some(normalise::Member {
        index,
        args,
        records: crate::indirect::command_count(max, None).max(1),
        stride: console.stride,
        bytes: console.record_bytes()?,
        work: console.work_offset()?,
        kind: crate::indirect::job_kind(work),
        elements,
        split,
    })
}

/// `DXGI_FORMAT_R16_UINT` and `DXGI_FORMAT_R32_UINT`, as index buffers name them.
const R16_UINT: u32 = 57;
const R32_UINT: u32 = 42;

impl<O: HostObjects> D3d12Commands<O> {
    fn normaliser(&self, host: &D3d12Host) -> Result<&normalise::Normaliser, Skip> {
        self.normaliser
            .get_or_init(|| {
                normalise::Normaliser::new(host.device())
                    .inspect_err(|e| tracing::error!(error = %e, "the indirect normalise pass did not build"))
                    .ok()
            })
            .as_ref()
            .ok_or(Skip::Unsupported("the indirect normalise pass"))
    }

    /// The indirect census (always on, log only; `crate::indirect::Census`): the first
    /// executions of each signature with their record's work dwords as the CPU reads
    /// them, and the first execution under each pipeline with its stages. Asking for the
    /// pipeline queues its host pipeline (a refused translation then shows in the log)
    /// even when the signature is refused and nothing binds it.
    fn census(&self, signature: SignatureId, state: &State, args: u64) {
        let census = crate::indirect::census();
        let first = state.pipeline.filter(|&p| census.first_pipeline(p));
        let sample = census.sample(signature);
        if first.is_none() && sample.is_none() {
            return;
        }
        let o = &self.objects;
        let host = |p: PipelineId| match o.pipeline(p) {
            Ok(HostPipeline { root: Some((_, b)), .. }) => format!("ready (mesh {})", b.mesh),
            Ok(HostPipeline { root: None, .. }) => "ready (title root signature)".to_owned(),
            Err(e) => e.to_string(),
        };
        if let Some(p) = first {
            let stages = o.pipeline_stages(p);
            tracing::info!(
                pipeline = p.0,
                signature = signature.0,
                stages = stages.as_deref().unwrap_or("unknown"),
                host = host(p),
                "indirect census: a pipeline under indirect execution"
            );
        }
        if let Some(n) = sample {
            let console = o.console_signature(signature);
            let at = console.as_ref().and_then(crate::indirect::Signature::work_offset).unwrap_or(0);
            let mut b = [0u8; 12];
            let words = o.read_title(args + u64::from(at), &mut b).then(|| {
                let w = |i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                [w(0), w(1), w(2)]
            });
            tracing::info!(
                signature = signature.0,
                n,
                stride = console.as_ref().map(|s| s.stride),
                args = ?console.as_ref().map(|s| &s.args),
                ?words,
                pipeline = state.pipeline.map(|p| p.0),
                host = state.pipeline.map(host),
                "indirect census: an execution's record (CPU view)"
            );
        }
    }

    #[allow(clippy::too_many_lines)]
    fn record_work(&self, host: &D3d12Host, rec: &mut D3d12Rec, work: &Work, held: &mut Vec<u64>) -> Result<(), Skip> {
        if matches!(
            work.op,
            Call::Dispatch { .. }
                | Call::DispatchX { .. }
                | Call::DispatchMesh { .. }
                | Call::DispatchMeshX { .. }
                | Call::Draw { .. }
                | Call::DrawIndexed { .. }
                | Call::ExecuteIndirect { .. }
        ) {
            // Heaps before root signatures (those of translated pipelines index them).
            self.heaps(host, rec)?;
        }
        let list = &rec.list.clone();
        let o = &self.objects;
        let state = &work.state;
        let shaders = rec.kind != HostKind::Copy;
        match work.op {
            Call::Dispatch { x, y, z } | Call::DispatchX { x, y, z, .. } => {
                // Past the host's groups in a dimension, the dispatch runs as several, each
                // told the group it starts at.
                let cut = if [x, y, z].iter().any(|&n| n > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) {
                    Some(self.cut(state).ok_or(TOO_MANY_GROUPS)?.1)
                } else {
                    None
                };
                self.roots(list, state, Bind::Compute, false, held)?;
                mark(list, &work.op);
                match cut {
                    // SAFETY: an open list with its compute state set just now.
                    None => unsafe { list.Dispatch(x, y, z) },
                    Some(cut) => {
                        let offset = |at: [u32; 3]| {
                            if let Cut::Offset(o) = cut {
                                for (d, &w) in o.words.iter().enumerate() {
                                    // SAFETY: an open list; a dword of the stage's user data.
                                    unsafe { list.SetComputeRoot32BitConstant(o.param, at[d], w) };
                                }
                            }
                        };
                        for (at, n) in crate::indirect::dispatch_chunks([x, y, z]) {
                            offset(at);
                            // SAFETY: as above, with the piece's offset set.
                            unsafe { list.Dispatch(n[0], n[1], n[2]) };
                        }
                        offset([0; 3]);
                    }
                }
            }
            Call::DispatchMesh { .. } | Call::DispatchMeshX { .. } => {
                let x = crate::indirect::direct_mesh(&work.op, self.mesh())?;
                let l6: ID3D12GraphicsCommandList6 = list.cast().map_err(unknown("mesh dispatches"))?;
                // SAFETY: an open list with its graphics state set by `graphics`.
                self.graphics(host, list, state, Inputs::Mesh, held, || unsafe {
                    mark(list, &work.op);
                    l6.DispatchMesh(x, 1, 1);
                })?;
            }
            Call::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => {
                // SAFETY: as above, with the graphics state set by `graphics`.
                self.graphics(host, list, state, Inputs::Vertices, held, || unsafe {
                    mark(list, &work.op);
                    list.DrawInstanced(vertices, instances, first_vertex, first_instance);
                })?;
            }
            Call::DrawIndexed {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => {
                // SAFETY: as above.
                self.graphics(host, list, state, Inputs::Indexed, held, || unsafe {
                    mark(list, &work.op);
                    list.DrawIndexedInstanced(indices, instances, first_index, base_vertex, first_instance);
                })?;
            }
            Call::ExecuteIndirect {
                signature,
                max,
                args,
                count,
            } => {
                self.census(signature, state, args);
                let (sig, console) = o.command_signature(signature)?;
                // Every record the execution may read lies in the one buffer it is given.
                let n = crate::indirect::command_count(max, None).max(1);
                let span = u64::from(n - 1) * u64::from(console.stride) + u64::from(console.record_bytes().unwrap_or(console.stride));
                let kind = console.work();
                // Every record the execution may read lies in the title memory it names.
                o.locate(args, span).ok_or(Skip::Missing("indirect arguments on the card"))?;
                // The records as a normalise pass copied them, bounded on the card.
                let index = crate::encode::recording_index();
                let cut = self.indirect_cut(work.bind, state, &console);
                let member = member(index.unwrap_or(0), &console, max, args, state, cut.is_some()).ok_or(Skip::Unsupported("an indirect signature of unknown layout"))?;
                let (a, a_off) = self.normaliser(host)?.records(host, rec, o, index, &member)?;
                let c = match count {
                    Some(c) => Some(o.locate(c, 4).ok_or(Skip::Missing("indirect count on the card"))?),
                    None => None,
                };
                // SAFETY: an open list; objects alive until it has run.
                let run = || unsafe {
                    mark(list, &work.op);
                    list.ExecuteIndirect(
                        &sig,
                        crate::indirect::command_count(max, None),
                        &a,
                        a_off,
                        c.as_ref().map(|(r, _)| r),
                        c.as_ref().map_or(0, |(_, off)| *off),
                    );
                };
                match work.bind {
                    Some(Bind::Compute) => {
                        self.roots(list, state, Bind::Compute, false, held)?;
                        run();
                        if let Some((root, cut)) = cut {
                            // The records the pass cut, as several dispatches each, after the
                            // execution (`normalise::NORMALISE`): as many as its count says.
                            let (sig, skip) = self.cut_signature(host.device(), &root, cut)?;
                            let area = a_off + member.cut_at();
                            // SAFETY: an open list under `root`; the scratch buffer is alive
                            // until the list has run, in the indirect-argument state.
                            unsafe { list.ExecuteIndirect(&sig, crate::indirect::SPLIT_MAX, &a, area + 16 + skip, &a, area) };
                        }
                    }
                    Some(Bind::Graphics) if kind == Some(crate::indirect::WorkKind::DispatchMesh) => {
                        self.graphics(host, list, state, Inputs::Mesh, held, run)?;
                    }
                    Some(Bind::Graphics) => {
                        let inputs = if state.index.is_some() { Inputs::Indexed } else { Inputs::Vertices };
                        self.graphics(host, list, state, inputs, held, run)?;
                    }
                    None => return Err(Skip::Unsupported("an indirect signature with no draw or dispatch")),
                }
            }
            Call::CopyBuffer {
                dst,
                dst_offset,
                src,
                src_offset,
                bytes,
            } => {
                let d = host.resource(dst).ok_or(Skip::Missing("copy destination"))?;
                let s = host.resource(src).ok_or(Skip::Missing("copy source"))?;
                // SAFETY: queries of resources the host keeps.
                let (dd, sd) = unsafe { (d.GetDesc(), s.GetDesc()) };
                vcs_gpu_back::d3d12::buffer_copy_ok(&dd, dst_offset, &sd, src_offset, bytes).map_err(Skip::Unsupported)?;
                // SAFETY: an open list; resources the host keeps.
                unsafe { list.CopyBufferRegion(&d, dst_offset, &s, src_offset, bytes) };
            }
            Call::CopyResource { dst, src } => {
                let d = host.resource(dst).ok_or(Skip::Missing("copy destination"))?;
                let s = host.resource(src).ok_or(Skip::Missing("copy source"))?;
                // SAFETY: queries of resources the host keeps.
                let (dd, sd) = unsafe { (d.GetDesc(), s.GetDesc()) };
                vcs_gpu_back::d3d12::copy_ok(&dd, &sd).map_err(Skip::Unsupported)?;
                // SAFETY: as above.
                unsafe { list.CopyResource(&d, &s) };
            }
            Call::CopyTexture { dst, at, src, area } => {
                self.copy_texture(host, rec, (dst, at), src, area, shaders)?;
            }
            Call::CopyMemory { dst, src, bytes } => {
                if bytes == 0 {
                    return Ok(());
                }
                let (d, d_off) = o.locate(dst, bytes).ok_or(Skip::Missing("title memory on the card"))?;
                let (s, s_off) = o.locate(src, bytes).ok_or(Skip::Missing("title memory on the card"))?;
                let words = [dst, src, bytes].iter().all(|v| v.is_multiple_of(4));
                if shaders && words {
                    if dst < src + bytes && src < dst + bytes {
                        return Err(Skip::Unsupported("a copy whose ends overlap"));
                    }
                    self.pass(host, rec, None, dst, src, bytes / 4)?;
                } else if d == s {
                    return Err(Skip::Unsupported("a copy within one buffer on a list that runs no shader, or not in whole words"));
                } else {
                    // SAFETY: as above.
                    unsafe { list.CopyBufferRegion(&d, d_off, &s, s_off, bytes) };
                }
            }
            Call::FillMemory { dst, bytes, value } => {
                if bytes > FILL_MAX {
                    return Err(Skip::Unsupported("a fill larger than immediate writes cover"));
                }
                if !bytes.is_multiple_of(4) || !dst.is_multiple_of(4) {
                    return Err(Skip::Unsupported("a fill not made of whole 32-bit words"));
                }
                if shaders {
                    self.pass(host, rec, Some(value), dst, dst, bytes / 4)?;
                    return Ok(());
                }
                let base = o.gpu_address(dst).ok_or(Skip::Missing("title memory on the card"))?;
                let params: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = (0..bytes / 4)
                    .map(|i| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
                        Dest: base + 4 * i,
                        Value: value,
                    })
                    .collect();
                let l2: ID3D12GraphicsCommandList2 = list.cast().map_err(unknown("immediate writes"))?;
                // SAFETY: an open list; `params` outlives the call.
                unsafe { l2.WriteBufferImmediate(params.len() as u32, params.as_ptr(), None) };
            }
            Call::ClearTarget { view, color } => {
                let mut guard = self.views(host)?;
                let views = guard.as_mut().expect("made above");
                let at = target_view(host, &mut views.rtv, &view)?;
                // SAFETY: an open list; the view was written just now, under the lock.
                unsafe { list.ClearRenderTargetView(at, &color, None) };
            }
            Call::ClearDepth {
                view,
                flags,
                depth,
                stencil,
            } => {
                let mut guard = self.views(host)?;
                let views = guard.as_mut().expect("made above");
                let at = depth_view(
                    host,
                    &mut views.dsv,
                    &DepthView {
                        view,
                        read_only: false,
                    },
                )?;
                let mut f = D3D12_CLEAR_FLAGS(0);
                if flags & crate::stream::CLEAR_DEPTH != 0 {
                    f |= D3D12_CLEAR_FLAG_DEPTH;
                }
                if flags & crate::stream::CLEAR_STENCIL != 0 {
                    f |= D3D12_CLEAR_FLAG_STENCIL;
                }
                // SAFETY: as above.
                unsafe { list.ClearDepthStencilView(at, f, depth, stencil, None) };
            }
            _ => return Err(Skip::Unsupported("not a work")),
        }
        Ok(())
    }
}

impl<O: HostObjects> D3d12Commands<O> {
    /// The copy kernels of texture-region copies ([`texcopy`]).
    fn copier(&self, host: &D3d12Host) -> Result<&texcopy::Copier, Skip> {
        self.copier
            .get_or_init(|| {
                texcopy::Copier::new(host.device())
                    .inspect_err(|e| tracing::error!(error = %e, "the texture-region copy pass did not build"))
                    .ok()
            })
            .as_ref()
            .ok_or(Skip::Unsupported("the texture-region copy pass"))
    }

    /// A texture-region copy (`CopyTextureRegion`): as D3D12 takes it, else through a
    /// buffer between formats of one element size; into a texture the card only reads, it
    /// also lands in title memory ([`texcopy`]).
    fn copy_texture(&self, host: &D3d12Host, rec: &mut D3d12Rec, (dst, at): (crate::stream::CopyPlace, [u32; 3]), src: crate::stream::CopyPlace, area: Option<crate::stream::CopyBox>, shaders: bool) -> Result<(), Skip> {
        use crate::stream::CopyPlace;
        use vcs_gpu_back::d3d12::texcopy as back;
        let o = &self.objects;
        let (d, d_side) = copy_place(host, o, dst, "texture copy destination")?;
        let (s, s_side) = copy_place(host, o, src, "texture copy source")?;
        let area = area.map(|b| D3D12_BOX { left: b.left, top: b.top, front: b.front, right: b.right, bottom: b.bottom, back: b.back });
        // SAFETY: queries of resources the host keeps.
        let (dd, sd) = unsafe { (d.GetDesc(), s.GetDesc()) };
        let (dc, sc) = (d_side.side(&dd), s_side.side(&sd));
        let direct = vcs_gpu_back::d3d12::texture_copy_ok(dc, at, sc, area.as_ref());
        // Into a texture the card only reads: its landing in title memory, by elements and
        // rows (`None`: another texture, or a footprint).
        let none = back::Rows { offset: 0, row_pitch: 0, depth_pitch: 0 };
        let read_only = match dst {
            CopyPlace::Sub(sub) if texcopy::land_on() => host.landing(sub.resource, sub.index, at, [0; 3], none).map(|_| sub),
            _ => None,
        };
        let host_mips = u32::from(dd.MipLevels.max(1));
        if read_only.is_some() && !shaders {
            texcopy::not_landed("a list that runs no shader");
        }
        let lands = read_only.filter(|_| shaders);
        let landing = |elements: [u32; 3], rows: back::Rows| {
            let sub = lands?;
            match host.landing(sub.resource, sub.index, at, elements, rows)? {
                // The host's subresources split by its own mip count: another count than
                // the layout's would put the copy in another mip.
                Ok(l) if l.mips != host_mips => {
                    texcopy::not_landed("a mip count other than the host copy's");
                    texcopy::said(host, sub.resource.0, sub.index, host_mips, at, &l);
                    None
                }
                Ok(l) if !l.whole && !texcopy::land_partial() => {
                    texcopy::not_landed("a copy of part of its subresource (VCSTORE_TEXCOPY_LAND=1 lands it)");
                    None
                }
                Ok(l) => {
                    texcopy::said(host, sub.resource.0, sub.index, host_mips, at, &l);
                    Some(l)
                }
                Err(why) => {
                    texcopy::not_landed(why);
                    None
                }
            }
        };
        let refused = |why: &'static str| {
            if why == vcs_gpu_back::d3d12::COPY_FORMATS
                || why == "a texture-region copy between formats of other element sizes"
                || why == "a texture-region copy of a format with no layout"
            {
                back::refused_pair(dd.Format.0 as u32, sd.Format.0 as u32);
            }
            Skip::Unsupported(why)
        };
        // Between textures D3D12 does not copy between, or into a texture the card only
        // reads (its rows then land): through a buffer.
        let buffered = match direct {
            Err(why) => why == vcs_gpu_back::d3d12::COPY_FORMATS,
            Ok(()) => lands.is_some(),
        };
        if buffered && let (CopyPlace::Sub(ds), CopyPlace::Sub(ss)) = (dst, src) {
            let plan = match back::through(dc, at, sc, area.as_ref()) {
                Ok(plan) => Some(plan),
                // A copy D3D12 takes as it is, into a texture the card only reads, that the
                // buffer refuses (a format with no element layout, as depth textures have
                // on the host): made as it is, its rows not landed. Before, the whole copy
                // was skipped.
                Err(why) if direct.is_ok() => {
                    texcopy::not_landed(why);
                    None
                }
                Err(why) => return Err(refused(why)),
            };
            if let Some(plan) = plan {
                let pitch = plan.src_rows.RowPitch;
                let land = landing(plan.elements, back::Rows { offset: 0, row_pitch: pitch, depth_pitch: pitch * plan.elements[1] });
                let landed = self.copier(host)?.through(host, rec, o, (&d, ds.index, at), (&s, ss.index), &plan, land.as_ref())?;
                if landed && let Some(l) = land {
                    crate::encode::note_landed(l.span);
                    host.landed(ds.resource, l.mip);
                }
                return Ok(());
            }
        }
        direct.map_err(refused)?;
        let (dl, sl) = (d_side.location(&d), s_side.location(&s));
        // SAFETY: an open list; both locations borrow resources alive for the call
        // and the list's run (the host keeps its textures and the card's copy of
        // title memory).
        unsafe { rec.list.CopyTextureRegion(&raw const dl, at[0], at[1], at[2], &raw const sl, area.as_ref().map(std::ptr::from_ref)) };
        // From a footprint in title memory: its rows land as they are there.
        if let (Some(_), CopyPlace::Placed(p)) = (lands, src)
            && let Some((n, b)) = back::element(p.format)
        {
            let (lo, hi) = match area {
                Some(a) => ([a.left, a.top, a.front], [a.right, a.bottom, a.back]),
                None => ([0; 3], [p.width, p.height, p.depth]),
            };
            let elements = [(hi[0] - lo[0]).div_ceil(b), (hi[1] - lo[1]).div_ceil(b), hi[2] - lo[2]];
            let depth_pitch = p.row_pitch * p.height.div_ceil(b);
            let offset = lo[2] * depth_pitch + lo[1] / b * p.row_pitch + lo[0] / b * n;
            if let Some(l) = landing(elements, back::Rows { offset, row_pitch: p.row_pitch, depth_pitch })
                && let Some(from) = o.gpu_address(p.address)
                && let Ok(copier) = self.copier(host)
                && copier.land(host, rec, o, &l, from).is_ok()
            {
                crate::encode::note_landed(l.span);
                if let CopyPlace::Sub(sub) = dst {
                    host.landed(sub.resource, l.mip);
                }
            }
        }
        Ok(())
    }
}

pub mod compose;
pub mod normalise;
pub mod texcopy;

/// One side of a texture-region copy on the host: a subresource of the resource, or a
/// footprint placed in it.
enum PlaceSide {
    Sub(u32),
    Placed(D3D12_PLACED_SUBRESOURCE_FOOTPRINT),
}

impl PlaceSide {
    /// The side as the copy check takes it, with `desc` the resource's description.
    const fn side<'a>(&'a self, desc: &'a D3D12_RESOURCE_DESC) -> vcs_gpu_back::d3d12::CopySide<'a> {
        match self {
            Self::Sub(index) => vcs_gpu_back::d3d12::CopySide::Texture(desc, *index),
            Self::Placed(f) => vcs_gpu_back::d3d12::CopySide::Placed(f.Offset, &f.Footprint),
        }
    }

    /// The copy location of this side in `resource`, borrowing it (no reference taken:
    /// the caller keeps `resource` alive while the location is used).
    fn location(&self, resource: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
        let (kind, at) = match self {
            Self::Sub(index) => (D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *index }),
            Self::Placed(f) => (D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *f }),
        };
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer in a `ManuallyDrop`, never released through it.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: kind,
            Anonymous: at,
        }
    }
}

/// The host resource of a texture-region copy's side: a texture the host keeps, or the
/// card's copy of the title memory a placed footprint lies in.
fn copy_place<O: HostObjects>(host: &D3d12Host, o: &O, p: crate::stream::CopyPlace, what: &'static str) -> Result<(ID3D12Resource, PlaceSide), Skip> {
    match p {
        crate::stream::CopyPlace::Sub(sub) => Ok((host.resource(sub.resource).ok_or(Skip::Missing(what))?, PlaceSide::Sub(sub.index))),
        crate::stream::CopyPlace::Placed(f) => {
            let (buffer, offset) = o.locate(f.address, f.bytes.max(1)).ok_or(Skip::Missing("title memory on the card"))?;
            Ok((
                buffer,
                PlaceSide::Placed(D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(f.format as i32),
                        Width: f.width,
                        Height: f.height,
                        Depth: f.depth,
                        RowPitch: f.row_pitch,
                    },
                }),
            ))
        }
    }
}

#[cfg(test)]
mod tests;
