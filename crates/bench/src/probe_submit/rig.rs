//! What the probe sets up before the first frame: title memory (real pages of this
//! process, described to `mem` as one section mapped once), `mem` behind its shared
//! front as `vcstore run` builds it, the device, the card's copy of title memory, the
//! render target, the descriptor tables, and two trivial pipelines compiled at start.

use std::sync::Arc;

use vcs_gpu_back::d3d12::{CardSpace, D3d12Host, buffer, texture};
use vcs_gpu_back::mem_bridge::Taken;
use vcs_gpu_back::{MemOver, Tap};
use vcs_gpu_front::Skip;
use vcs_gpu_front::d3d12::{HostObjects, HostPipeline, compile};
use vcs_gpu_front::stream::{Bind, PipelineId, RootSigId, SignatureId};
use vcs_mem::{
    AlwaysCopy, Attrs, Backing, ClassMem, CpuCaching, FakeCard, GpuAccess, PhysSpan, Protection,
    SharedHandle, SharedMem, Span, UseHint,
};
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G32_FLOAT, DXGI_SAMPLE_DESC,
};
use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VIRTUAL_ALLOCATION_TYPE, VirtualAlloc};

/// `MEM_WRITE_WATCH`.
const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = VIRTUAL_ALLOCATION_TYPE(0x0020_0000);
use windows::core::PCSTR;

use super::workload::{
    INDICES, Layout, MESH_BYTES, MESHES, Shape, TABLE_HANDLE, TABLES, VERTEX_BYTES, VIEW_BYTES, VIEWS,
};
use crate::rng::Rng;

/// Which `mem` runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemKind {
    /// "Always copy", the oracle (`vcstore run --mem-oracle`).
    Copy,
    /// `ClassMem` with the Windows guards, what `vcstore run` uses.
    Classes,
}

impl MemKind {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Copy => "copy",
            Self::Classes => "classes",
        }
    }
}

/// The section that stands for title memory.
const SECTION: u64 = 1;

/// Title memory: committed pages of this process, write-watched (the HLE asks for
/// write-watch at allocation wherever it can).
pub fn title_memory(bytes: u64) -> Result<u64, String> {
    // SAFETY: fresh pages of our own, never freed (the process ends with the probe).
    let at = unsafe { VirtualAlloc(None, bytes as usize, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) };
    if at.is_null() {
        return Err(format!("VirtualAlloc of {} MB failed", bytes >> 20));
    }
    Ok(at as u64)
}

/// Writes `bytes` at title address `at` (the title's CPU store).
pub fn store(at: u64, bytes: &[u8]) {
    // SAFETY: `at` lies in the title memory of this probe, committed read-write (a guard
    // of `mem`'s may be on it: the store faults and the handler opens it, as for the
    // title).
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
}

/// The title's first contents: meshes of small triangles, textures and uploads with a
/// pattern.
pub fn fill(layout: &Layout) {
    let mut rng = Rng::new(0x5eed);
    let mut f = || (rng.below(1 << 20) as f32 / (1 << 20) as f32) * 2.0 - 1.0;
    for m in 0..MESHES {
        let at = layout.meshes.start + m * MESH_BYTES;
        let vertices = (VERTEX_BYTES / 8) as usize;
        let mut v = Vec::with_capacity(vertices * 8);
        let mut center = (0.0, 0.0);
        for k in 0..vertices {
            if k % 3 == 0 {
                center = (f() * 40.0, f() * 40.0);
            }
            for c in [center.0 + f() * 1.5, center.1 + f() * 1.5] {
                v.extend_from_slice(&f32::to_le_bytes(c));
            }
        }
        store(at, &v);
        let idx: Vec<u8> = (0..INDICES).flat_map(|j| ((j % vertices as u32) as u16).to_le_bytes()).collect();
        store(at + VERTEX_BYTES, &idx);
    }
    let pattern: Vec<u8> = (0..VIEW_BYTES).map(|i| (i * 7) as u8).collect();
    let mut at = layout.textures.start;
    while at < layout.stream.end {
        store(at, &pattern);
        at += VIEW_BYTES;
    }
}

/// `mem` as `vcstore run` builds it (`crates/vcstore/src/core.rs`, `memory`), over the
/// probe's title memory, described as one section mapped once, each part with the
/// attributes the title would give it. The fault handler's sink is set (once per
/// process).
///
/// `lean`: the probe's card side ([`super::card::LeanCard`]) instead of the program's
/// card side kept in RAM.
pub fn memory(kind: MemKind, lean: bool, layout: &Layout) -> Result<(Arc<SharedMem>, Taken), String> {
    fn over<C: vcs_mem::CardMemory + Send + 'static>(kind: MemKind, card: C) -> Box<dyn vcs_mem::Mem + Send> {
        let title = vcs_mem::win::ProcessTitle;
        match kind {
            MemKind::Copy => Box::new(AlwaysCopy::new(title, card)),
            MemKind::Classes => Box::new(ClassMem::new(title, card, vcs_mem::win::WinGuards::new(), vcs_mem::Config::default())),
        }
    }
    let (mem, taken) = if lean {
        let (tap, taken) = Tap::new(super::card::NullCard, false);
        (over(kind, super::card::LeanCard::new(tap)), taken)
    } else {
        let (tap, taken) = Tap::new(FakeCard::default(), true);
        (over(kind, tap), taken)
    };
    let shared = SharedMem::new(mem);
    if !vcs_mem::win::set_sink(Arc::clone(&shared)) {
        return Err("the fault handler's sink was set already (one variant per process)".into());
    }
    let all = layout.all();
    let a = |gpu, hint| Attrs {
        gpu,
        hint,
        ..Attrs::default()
    };
    let parts = [
        (
            layout.labels,
            Attrs {
                gpu_uncached: true,
                cpu: CpuCaching::Cached,
                ..a(GpuAccess::ReadWrite, UseHint::Labels)
            },
        ),
        (layout.ring, a(GpuAccess::Read, UseHint::Constants)),
        (layout.meshes, a(GpuAccess::Read, UseHint::Buffer)),
        (layout.textures, a(GpuAccess::Read, UseHint::Texture)),
        (layout.stream, a(GpuAccess::Read, UseHint::Texture)),
        (layout.outs, a(GpuAccess::ReadWrite, UseHint::Buffer)),
        (layout.target, a(GpuAccess::ReadWrite, UseHint::RenderTarget)),
    ];
    shared
        .with(|m| -> Result<(), vcs_mem::MemError> {
            m.reserve(all)?;
            m.section_created(SECTION, all.len())?;
            m.map_view(all, SECTION, 0, Protection::READ_WRITE)?;
            for (span, attrs) in parts {
                m.set_attrs(span, attrs)?;
            }
            Ok(())
        })
        .map_err(|e| format!("mem refused the title memory: {e}"))?;
    Ok((shared, taken))
}

/// The bridge the back end takes.
pub type Bridge = MemOver<SharedHandle>;

/// The card's copy of title memory: one buffer, the section's offset 0 at its start.
#[derive(Clone)]
pub struct Card {
    pub buffer: ID3D12Resource,
    pub base: u64,
    pub len: u64,
    va: u64,
}

impl CardSpace for Card {
    fn locate(&self, phys: PhysSpan) -> Option<(ID3D12Resource, u64)> {
        (phys.backing == Backing::Section(SECTION) && phys.span.end <= self.len).then(|| (self.buffer.clone(), phys.span.start))
    }
}

/// A root signature and the pipeline made with it.
type Pso = (ID3D12RootSignature, ID3D12PipelineState);

/// What the commands need from the host: pipelines, root signatures, title memory on
/// the card and the tables in the view heap.
pub struct Objects {
    card: Card,
    gfx: Pso,
    compute: Pso,
    tables: D3D12_GPU_DESCRIPTOR_HANDLE,
    step: u64,
}

// SAFETY: D3D12 objects are free-threaded; the handles are plain values.
unsafe impl Send for Objects {}
// SAFETY: as above.
unsafe impl Sync for Objects {}

impl HostObjects for Objects {
    fn pipeline(&self, id: PipelineId) -> Result<HostPipeline, Skip> {
        // The title's root signatures (no translated shaders): `root` is `None`.
        let pso = match id.0 {
            1 => self.gfx.1.clone(),
            2 => self.compute.1.clone(),
            _ => return Err(Skip::Missing("pipeline")),
        };
        Ok(HostPipeline { pso, root: None })
    }
    fn root_signature(&self, id: RootSigId) -> Option<ID3D12RootSignature> {
        match id.0 {
            1 => Some(self.gfx.0.clone()),
            2 => Some(self.compute.0.clone()),
            _ => None,
        }
    }
    fn command_signature(&self, _: SignatureId) -> Result<(ID3D12CommandSignature, vcs_gpu_front::Signature), Skip> {
        Err(vcs_gpu_front::indirect::NEVER_MADE)
    }
    fn locate(&self, addr: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        let c = &self.card;
        (addr >= c.base && addr + len <= c.base + c.len).then(|| (c.buffer.clone(), addr - c.base))
    }
    fn gpu_address(&self, addr: u64) -> Option<u64> {
        let c = &self.card;
        (c.base..c.base + c.len).contains(&addr).then(|| c.va + addr - c.base)
    }
    fn table(&self, _: Bind, _: u32, handle: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let t = handle.checked_sub(TABLE_HANDLE)? / 0x100;
        (t < u64::from(TABLES)).then(|| D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.tables.ptr + t * u64::from(VIEWS) * self.step,
        })
    }
}

const GFX_HLSL: &str = r#"
#define RS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT), CBV(b0), DescriptorTable(SRV(t0, numDescriptors=4))"
cbuffer C : register(b0) { float4 tint; float4 offs; };
ByteAddressBuffer tex[4] : register(t0);
struct VO { float4 p : SV_Position; };
[RootSignature(RS)]
VO vs(float2 p : POSITION) { VO o; o.p = float4(p * 0.02 + offs.xy, 0.5, 1); return o; }
[RootSignature(RS)]
float4 ps(VO i) : SV_Target { uint v = tex[0].Load(0) ^ tex[3].Load(64); return tint + (v & 1) * 0.001; }
"#;

const CS_HLSL: &str = r#"
#define RS "CBV(b0), UAV(u0), DescriptorTable(SRV(t0, numDescriptors=4))"
cbuffer C : register(b0) { uint4 k; };
RWByteAddressBuffer o : register(u0);
ByteAddressBuffer tex[4] : register(t0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void cs(uint i : SV_DispatchThreadID) { o.Store(i * 4, tex[1].Load((i * 4) & 0xFFFC) + k.x); }
"#;

fn bytecode(code: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: code.as_ptr().cast(),
        BytecodeLength: code.len(),
    }
}

fn pipelines(
    device: &ID3D12Device,
) -> Result<(Pso, Pso), String> {
    let vs = compile(GFX_HLSL, "vs", "vs_5_1")?;
    let ps = compile(GFX_HLSL, "ps", "ps_5_1")?;
    let cs = compile(CS_HLSL, "cs", "cs_5_1")?;
    let semantic = b"POSITION\0";
    let input = [D3D12_INPUT_ELEMENT_DESC {
        SemanticName: PCSTR(semantic.as_ptr()),
        SemanticIndex: 0,
        Format: DXGI_FORMAT_R32G32_FLOAT,
        InputSlot: 0,
        AlignedByteOffset: 0,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        InstanceDataStepRate: 0,
    }];
    let e = |e: windows::core::Error| e.to_string();
    // SAFETY: plain object creation from the shaders' own root signatures; every pointer
    // in the descriptions outlives the calls.
    unsafe {
        let groot: ID3D12RootSignature = device.CreateRootSignature(0, &vs).map_err(e)?;
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let mut formats = [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN; 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&groot),
            VS: bytecode(&vs),
            PS: bytecode(&ps),
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: input.as_ptr(),
                NumElements: input.len() as u32,
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let gpso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&raw const desc).map_err(e)?;
        let croot: ID3D12RootSignature = device.CreateRootSignature(0, &cs).map_err(e)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&croot),
            CS: bytecode(&cs),
            ..Default::default()
        };
        let cpso: ID3D12PipelineState = device.CreateComputePipelineState(&raw const desc).map_err(e)?;
        Ok(((groot, gpso), (croot, cpso)))
    }
}

/// The device side of the probe.
pub struct Device {
    pub host: Arc<D3d12Host>,
    pub objects: Objects,
    pub target: ID3D12Resource,
}

/// The device, the card's copy of title memory, the target, the tables and pipelines.
pub fn device(layout: &Layout, shape: &Shape) -> Result<Device, String> {
    let device = vcs_gpu_back::d3d12::create_device(false, false).map_err(|e| e.to_string())?;
    let host = Arc::new(D3d12Host::new(&device, false).map_err(|e| e.to_string())?);
    let all = layout.all();
    let card_buffer = buffer(&device, all.len(), D3D12_HEAP_TYPE_DEFAULT).map_err(|e| e.to_string())?;
    // SAFETY: a live buffer.
    let va = unsafe { card_buffer.GetGPUVirtualAddress() };
    let card = Card {
        buffer: card_buffer,
        base: all.start,
        len: all.len(),
        va,
    };
    host.set_card_space(Box::new(card.clone()));
    let target = texture(&device, shape.width, shape.height, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COMMON)
        .map_err(|e| e.to_string())?;
    let (gfx, compute) = pipelines(&device)?;
    // The tables: raw views of the card's copy of title memory.
    let n = TABLES * VIEWS;
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: n,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: plain object creation, then views written into our own heap's slots.
    let (heap, tables, step) = unsafe {
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&raw const desc).map_err(|e| e.to_string())?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        for t in 0..TABLES {
            for v in 0..VIEWS {
                let span: Span = layout.view(t, v);
                let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: (span.start - all.start) / 4,
                            NumElements: (span.len() / 4) as u32,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + (t * VIEWS + v) as usize * step,
                };
                device.CreateShaderResourceView(&card.buffer, Some(&raw const srv), at);
            }
        }
        let gpu = heap.GetGPUDescriptorHandleForHeapStart();
        (heap, gpu, step as u64)
    };
    host.set_view_heap(Some(heap));
    Ok(Device {
        host,
        objects: Objects {
            card,
            gfx,
            compute,
            tables,
            step,
        },
        target,
    })
}
