//! The composition of a present: each plane's shown part drawn, back to front, into the
//! presenter's output (`D3d12Host::output`), which the presenter then copies into the
//! swap chain's back buffer.
//!
//! A plane is the host copy of a title texture (back buffers are textures the card
//! writes, so they have one), in the shader-resource state the graph put it in for the
//! composition. Its part `source` (the whole of it when empty) is drawn over the output
//! rectangle its placement names, scaled by the sampler (bilinear), whatever the two sizes
//! and formats: a title that renders at 3840 x 2160 is shown in a smaller window. The
//! first plane is opaque; the ones over it blend by their alpha. Before the planes the
//! output is cleared to black, so a part no plane covers shows nothing old.

use std::sync::Mutex;

use vcs_gpu_back::d3d12::{D3d12Host, D3d12Rec};
use vcs_graph::{Plane, Rect};
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};

use super::compile;

/// The composition's shaders: a triangle over the viewport, reading the plane's part.
pub const COMPOSE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, visibility=SHADER_VISIBILITY_PIXEL, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"
cbuffer K : register(b0) { float4 part; };
Texture2DArray<float4> plane : register(t0);
SamplerState linear_clamp : register(s0);
struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    float2 t = float2((id << 1) & 2, id & 2);
    V o;
    o.pos = float4(t.x * 2 - 1, 1 - t.y * 2, 0, 1);
    o.uv = lerp(part.xy, part.zw, t);
    return o;
}
[RootSignature(RS)]
float4 opaque(V i) : SV_Target { return float4(plane.SampleLevel(linear_clamp, float3(i.uv, 0), 0).rgb, 1); }
[RootSignature(RS)]
float4 over(V i) : SV_Target { return plane.SampleLevel(linear_clamp, float3(i.uv, 0), 0); }
"#;

/// Views of planes, used in turn: more than the planes of the frames a queue can hold.
const SLOTS: u32 = 64;

/// The composition's objects, made once, and its pipelines per output format.
pub struct Composer {
    root: ID3D12RootSignature,
    vs: Vec<u8>,
    opaque: Vec<u8>,
    over: Vec<u8>,
    /// Per output format: the opaque and the blending pipeline.
    pipelines: Vec<(DXGI_FORMAT, ID3D12PipelineState, ID3D12PipelineState)>,
    views: ID3D12DescriptorHeap,
    targets: ID3D12DescriptorHeap,
    step: u32,
    next: u32,
}

// SAFETY: D3D12 objects are free-threaded; the composer is used under its mutex.
unsafe impl Send for Composer {}

impl Composer {
    /// # Errors
    /// If a shader does not compile or an object cannot be made.
    pub fn new(device: &ID3D12Device) -> Result<Self, String> {
        let vs = compile(COMPOSE, "vs", "vs_5_1")?;
        let opaque = compile(COMPOSE, "opaque", "ps_5_1")?;
        let over = compile(COMPOSE, "over", "ps_5_1")?;
        let heap = |kind, count, flags| {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: count, Flags: flags, NodeMask: 0 };
            // SAFETY: plain object creation.
            unsafe { device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&raw const desc) }.map_err(|e| e.to_string())
        };
        // SAFETY: plain object creation from the shader's own root signature.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &vs) }.map_err(|e| e.to_string())?;
        Ok(Self {
            root,
            vs,
            opaque,
            over,
            pipelines: Vec::new(),
            views: heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, SLOTS, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?,
            targets: heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?,
            // SAFETY: a plain query.
            step: unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) },
            next: 0,
        })
    }

    fn pipelines(&mut self, device: &ID3D12Device, format: DXGI_FORMAT) -> Result<(ID3D12PipelineState, ID3D12PipelineState), String> {
        if let Some((_, a, b)) = self.pipelines.iter().find(|p| p.0 == format) {
            return Ok((a.clone(), b.clone()));
        }
        let make = |ps: &[u8], blend: bool| -> Result<ID3D12PipelineState, String> {
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer, alive over the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&self.root) },
                VS: D3D12_SHADER_BYTECODE { pShaderBytecode: self.vs.as_ptr().cast(), BytecodeLength: self.vs.len() },
                PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            let target = &mut desc.BlendState.RenderTarget[0];
            target.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            if blend {
                target.BlendEnable = true.into();
                target.SrcBlend = D3D12_BLEND_SRC_ALPHA;
                target.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
                target.BlendOp = D3D12_BLEND_OP_ADD;
                target.SrcBlendAlpha = D3D12_BLEND_ONE;
                target.DestBlendAlpha = D3D12_BLEND_ZERO;
                target.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            }
            // SAFETY: a full description whose pointers live over the call.
            unsafe { device.CreateGraphicsPipelineState(&raw const desc) }.map_err(|e| e.to_string())
        };
        let (a, b) = (make(&self.opaque, false)?, make(&self.over, true)?);
        self.pipelines.push((format, a.clone(), b.clone()));
        Ok((a, b))
    }

    fn slot(&mut self) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {
        let i = self.next;
        self.next = (self.next + 1) % SLOTS;
        let off = u64::from(i) * u64::from(self.step);
        // SAFETY: plain queries of a heap of ours.
        unsafe {
            let cpu = self.views.GetCPUDescriptorHandleForHeapStart();
            let gpu = self.views.GetGPUDescriptorHandleForHeapStart();
            (D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + off as usize }, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu.ptr + off })
        }
    }

    /// Records the composition of `planes` into `host`'s output on `rec`; what it could
    /// not draw is returned (a plane with no host copy, a format the host cannot read).
    pub fn record(&mut self, host: &D3d12Host, rec: &mut D3d12Rec, planes: &[Plane]) -> Result<(), &'static str> {
        let output = host.output().ok_or("no presenter output")?;
        let device = host.device();
        // SAFETY: a resource of ours.
        let out = unsafe { output.GetDesc() };
        let (opaque, over) = self.pipelines(device, out.Format).map_err(|e| {
            tracing::error!(error = %e, "the composition's pipelines did not build");
            "the composition's pipelines"
        })?;
        let list = &rec.list;
        // SAFETY: a heap of ours with one slot.
        let rtv = unsafe { self.targets.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: an open list of ours; the output is a render target in that state
        // (the presenter leaves it so); descriptors are read when recorded.
        unsafe {
            device.CreateRenderTargetView(&output, None, rtv);
            list.ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 1.0], None);
            list.OMSetRenderTargets(1, Some(&raw const rtv), false, None);
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetGraphicsRootSignature(&self.root);
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        }
        // Another heap is bound now: an encoder recording after us binds its own again.
        rec.heaps_set = false;
        let mut missing = None;
        for (k, p) in planes.iter().enumerate() {
            let Some(res) = host.resource(p.sub.resource) else {
                missing = Some("a plane with no host copy");
                continue;
            };
            // SAFETY: a resource of the host's.
            let d = unsafe { res.GetDesc() };
            if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count > 1 || d.Format == DXGI_FORMAT_UNKNOWN {
                missing = Some("a plane that is not a single-sampled 2-D texture");
                continue;
            }
            let mips = u32::from(d.MipLevels.max(1));
            let (mip, slice) = (p.sub.index % mips, p.sub.index / mips);
            let (w, h) = ((d.Width >> mip).max(1) as f32, (d.Height >> mip).max(1) as f32);
            let part = uv_part(p.source, w, h);
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: d.Format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            let (cpu, gpu) = self.slot();
            let (ow, oh) = (out.Width as f32, out.Height as f32);
            let at = p.placement;
            let viewport = D3D12_VIEWPORT {
                TopLeftX: at.left * ow,
                TopLeftY: at.top * oh,
                Width: (at.right - at.left) * ow,
                Height: (at.bottom - at.top) * oh,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let scissor = windows::Win32::Foundation::RECT { left: 0, top: 0, right: out.Width as i32, bottom: out.Height as i32 };
            // SAFETY: an open list of ours; the plane's host copy is alive while the
            // title's resource is, in the shader-resource state the graph put it in.
            unsafe {
                device.CreateShaderResourceView(&res, Some(&raw const view), cpu);
                list.SetPipelineState(if k == 0 { &opaque } else { &over });
                list.SetGraphicsRoot32BitConstants(0, 4, part.as_ptr().cast(), 0);
                list.SetGraphicsRootDescriptorTable(1, gpu);
                list.RSSetViewports(&[viewport]);
                list.RSSetScissorRects(&[scissor]);
                list.DrawInstanced(3, 1, 0, 0);
            }
        }
        missing.map_or(Ok(()), Err)
    }
}

/// The part of a `w` x `h` texture `source` shows, in texture coordinates (left, top,
/// right, bottom); an empty rectangle shows the whole of it.
#[must_use]
pub fn uv_part(source: Rect, w: f32, h: f32) -> [f32; 4] {
    if source.right <= source.left || source.bottom <= source.top {
        return [0.0, 0.0, 1.0, 1.0];
    }
    [source.left as f32 / w, source.top as f32 / h, source.right as f32 / w, source.bottom as f32 / h]
}

/// The composer, made on first use.
enum Made {
    Not,
    /// It could not be made (said once).
    Failed,
    Ready(Box<Composer>),
}

/// The composer, made on first use, and what the recorded works drew into since the
/// last composition (colour targets by resource, works each): the account a present
/// logs of its planes.
pub struct Composition(Mutex<Made>, Mutex<Account>);

#[derive(Default)]
struct Account {
    /// Works that wrote each colour target since the last composition: how many, and
    /// the first few (kind, the host copy written).
    wrote: std::collections::BTreeMap<u32, (u64, Vec<String>)>,
    compositions: u64,
    /// Read-backs of a plane and of the output, read some compositions later.
    probes: Vec<Probe>,
    /// Resources presented as planes so far.
    planes: std::collections::BTreeSet<u32>,
    /// Pipelines looked at ([`Composition::first_look`]).
    looked: std::collections::BTreeSet<u32>,
    /// Measures of draws, read at their composition.
    draws: Vec<super::probe::DrawProbe>,
}

/// A copy of a texture's first subresource into a read-back buffer, recorded in a
/// composition's list; read once `due` compositions have been recorded (well after its
/// list has run).
struct Probe {
    buffer: ID3D12Resource,
    foot: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: u32,
    what: &'static str,
    composition: u64,
    due: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Probe {}

/// Records a copy of subresource `sub` of `res` (in the copy-source state) into a new
/// read-back buffer.
fn read_back(host: &D3d12Host, rec: &mut D3d12Rec, res: &ID3D12Resource, sub: u32, what: &'static str, n: u64) -> Option<Probe> {
    let device = host.device();
    // SAFETY: a resource of ours.
    let d = unsafe { res.GetDesc() };
    let mut foot = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut total = 0u64;
    // SAFETY: one entry each.
    unsafe { device.GetCopyableFootprints(&raw const d, sub, 1, 0, Some(&raw mut foot), Some(&raw mut rows), None, Some(&raw mut total)) };
    let buffer = vcs_gpu_back::d3d12::buffer(device, total.max(256), D3D12_HEAP_TYPE_READBACK).ok()?;
    let dst = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer; the buffer outlives the list's run (kept in the probe).
        pResource: unsafe { std::mem::transmute_copy(&buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: foot },
    };
    let src = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above, for the source.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
    };
    // SAFETY: an open list of ours; both locations are alive.
    unsafe { rec.list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None) };
    Some(Probe { buffer, foot, rows, what, composition: n, due: n + PROBE_LAG })
}

impl Probe {
    fn log(&self) {
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours whose copy has run (compositions later).
        if unsafe { self.buffer.Map(0, None, Some(&raw mut p)) }.is_err() {
            return;
        }
        let f = self.foot.Footprint;
        let len = f.RowPitch as usize * self.rows as usize;
        // SAFETY: the mapped buffer holds the footprint's rows.
        let data = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) };
        let (lanes, nonzero) = lanes(data, f.Width as usize, f.Height as usize, f.RowPitch as usize);
        // SAFETY: mapped above.
        unsafe { self.buffer.Unmap(0, None) };
        tracing::info!(
            composition = self.composition,
            format = f.Format.0,
            width = f.Width,
            height = f.Height,
            ?lanes,
            nonzero_bytes = format_args!("{:.4}", nonzero),
            "{}: per byte lane of 4-byte texels (min, max, mean)",
            self.what
        );
    }
}

/// Compositions after its own a probe is read at.
const PROBE_LAG: u64 = 8;

/// Per byte lane of 4-byte texels: (min, max, mean); with the share of bytes not zero.
#[must_use]
pub fn lanes(data: &[u8], width: usize, rows: usize, pitch: usize) -> ([(u8, u8, f64); 4], f64) {
    let mut lo = [u8::MAX; 4];
    let mut hi = [0u8; 4];
    let mut sum = [0u64; 4];
    let (mut nonzero, mut all) = (0u64, 0u64);
    for r in 0..rows {
        let Some(row) = data.get(r * pitch..r * pitch + width * 4) else { break };
        for (i, &b) in row.iter().enumerate() {
            let k = i % 4;
            lo[k] = lo[k].min(b);
            hi[k] = hi[k].max(b);
            sum[k] += u64::from(b);
            nonzero += u64::from(b != 0);
            all += 1;
        }
    }
    let n = (all / 4).max(1) as f64;
    let mut out = [(0u8, 0u8, 0.0f64); 4];
    for k in 0..4 {
        out[k] = (lo[k], hi[k], sum[k] as f64 / n);
    }
    (out, nonzero as f64 / all.max(1) as f64)
}

/// Whether composition `n` (from 0) logs its account: the first ones, then one in 30.
const fn says(n: u64) -> bool {
    n < 4 || n.is_multiple_of(30)
}

impl Default for Composition {
    fn default() -> Self {
        Self::new()
    }
}

impl Composition {
    #[must_use]
    pub const fn new() -> Self {
        Self(Mutex::new(Made::Not), Mutex::new(Account { wrote: std::collections::BTreeMap::new(), compositions: 0, probes: Vec::new(), planes: std::collections::BTreeSet::new(), looked: std::collections::BTreeSet::new(), draws: Vec::new() }))
    }

    /// The composition at which something recorded now may be read back.
    pub fn later(&self) -> u64 {
        self.1.lock().unwrap_or_else(std::sync::PoisonError::into_inner).compositions + PROBE_LAG
    }

    /// A draw's measure, read at its composition.
    pub fn add_draw_probe(&self, p: super::probe::DrawProbe) {
        self.1.lock().unwrap_or_else(std::sync::PoisonError::into_inner).draws.push(p);
    }

    /// Whether `resource` was presented as a plane.
    pub fn is_plane(&self, resource: u32) -> bool {
        self.1.lock().unwrap_or_else(std::sync::PoisonError::into_inner).planes.contains(&resource)
    }

    /// Whether pipeline `serial` records its first work now (then never again).
    pub fn first_use(&self, serial: u32) -> bool {
        static SEEN: Mutex<std::collections::BTreeSet<u32>> = Mutex::new(std::collections::BTreeSet::new());
        SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(serial)
    }

    /// Whether pipeline `serial` is looked at for the first time (then never again).
    pub fn first_look(&self, serial: u32) -> bool {
        self.1.lock().unwrap_or_else(std::sync::PoisonError::into_inner).looked.insert(serial)
    }

    /// A recorded work wrote colour target `resource` (`what`: the work and the host copy
    /// it wrote).
    pub fn wrote(&self, resource: u32, what: String) {
        let mut a = self.1.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let e = a.wrote.entry(resource).or_default();
        e.0 += 1;
        if e.1.len() < 8 {
            e.1.push(what);
        }
    }

    /// Records `planes` into the host's output (module documentation).
    pub fn record(&self, host: &D3d12Host, rec: &mut D3d12Rec, planes: &[Plane]) {
        let probe = self.account(host, planes);
        let mut c = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if matches!(*c, Made::Not) {
            *c = match Composer::new(host.device()) {
                Ok(m) => Made::Ready(Box::new(m)),
                Err(e) => {
                    tracing::error!(error = %e, "no composition: presents show nothing");
                    Made::Failed
                }
            };
        }
        let Made::Ready(composer) = &mut *c else { return };
        if let Err(what) = composer.record(host, rec, planes) {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(what, "a plane not composed (logged once)");
            }
        }
        drop(c);
        if let Some(n) = probe {
            self.probe(host, rec, planes, n);
        }
    }

    /// Records read-backs of the first plane (as the composition read it) and of the
    /// output (as the composition left it), logged [`PROBE_LAG`] compositions later.
    fn probe(&self, host: &D3d12Host, rec: &mut D3d12Rec, planes: &[Plane], n: u64) {
        use vcs_gpu_back::{Host, HostKind, ResKind};
        use vcs_graph::{Barrier, State, Target};
        let mut made = Vec::new();
        if let Some(p) = planes.first()
            && let Some(res) = host.resource(p.sub.resource)
        {
            // The plane is a shader resource for the composition (the graph's state): to a
            // copy source and back, as the graph's own barriers are made.
            let bar = |to_copy: bool| {
                let (before, after) = if to_copy { (State::SHADER_RESOURCE, State::COPY_SOURCE) } else { (State::COPY_SOURCE, State::SHADER_RESOURCE) };
                vcs_gpu_back::barrier::translate(host.model(), &Barrier { target: Target::Sub(p.sub), before, after }, ResKind::Texture, HostKind::Direct)
            };
            host.barriers(rec, &[bar(true)]);
            made.extend(read_back(host, rec, &res, p.sub.index, "the plane, as the composition read it", n));
            host.barriers(rec, &[bar(false)]);
        }
        if let Some(output) = host.output() {
            let t = |before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: a borrowed pointer; the output outlives the list's run.
                        pResource: unsafe { std::mem::transmute_copy(&output) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            };
            // SAFETY: an open list of ours; the output is the presenter's, a render target
            // between calls (legacy transitions, as the presenter makes them).
            unsafe { rec.list.ResourceBarrier(&[t(D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]) };
            made.extend(read_back(host, rec, &output, 0, "the output, as the composition left it", n));
            // SAFETY: as above.
            unsafe { rec.list.ResourceBarrier(&[t(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]) };
        }
        self.1.lock().unwrap_or_else(std::sync::PoisonError::into_inner).probes.extend(made);
    }
}

impl Composition {
    /// Logs, now and then, each plane's resource, its host copy and how many recorded
    /// works drew into it since the last composition (and into other targets).
    /// Returns the composition's number when it is one that logs (and probes).
    fn account(&self, host: &D3d12Host, planes: &[Plane]) -> Option<u64> {
        let mut a = self.1.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let wrote = std::mem::take(&mut a.wrote);
        let n = a.compositions;
        a.compositions += 1;
        for p in planes {
            a.planes.insert(p.sub.resource.0);
        }
        // Probes recorded long enough ago are read now.
        let due: Vec<Probe> = {
            let (now, later): (Vec<Probe>, Vec<Probe>) = std::mem::take(&mut a.probes).into_iter().partition(|p| p.due <= n);
            a.probes = later;
            now
        };
        let draws: Vec<super::probe::DrawProbe> = {
            let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut a.draws).into_iter().partition(|p| p.due <= n);
            a.draws = later;
            now
        };
        drop(a);
        for p in due {
            p.log();
        }
        for d in draws {
            d.log();
        }
        if !says(n) {
            return None;
        }
        let others: u64 = wrote.iter().filter(|(r, _)| !planes.iter().any(|p| p.sub.resource.0 == **r)).map(|(_, w)| w.0).sum();
        if planes.is_empty() {
            tracing::info!(composition = n, others, "a present with no plane");
        }
        for p in planes {
            let copy = host.resource(p.sub.resource).map(|r| {
                // SAFETY: a resource of the host's.
                let d = unsafe { r.GetDesc() };
                (d.Width, d.Height, d.Format.0, d.Flags.0, format!("{:#x}", windows::core::Interface::as_raw(&r) as usize))
            });
            let works = wrote.get(&p.sub.resource.0).map(|w| w.1.clone()).unwrap_or_default();
            tracing::info!(
                composition = n,
                resource = p.sub.resource.0,
                sub = p.sub.index,
                ?copy,
                drawn = wrote.get(&p.sub.resource.0).map_or(0, |w| w.0),
                ?works,
                other_targets = others,
                source = ?p.source,
                placement = ?p.placement,
                "a present's plane: its host copy (width, height, format, flags, object) and the recorded works that wrote it since the last present (the first few: kind, host copy written)"
            );
        }
        Some(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_lanes_are_measured_over_the_rows_only() {
        // Two rows of two texels, pitch 12 (4 bytes of padding a row, which count not).
        let data = [10, 0, 0, 255, 30, 0, 0, 255, 9, 9, 9, 9, 50, 2, 0, 255, 70, 0, 0, 255, 9, 9, 9, 9];
        let (l, nonzero) = lanes(&data, 2, 2, 12);
        assert_eq!((l[0].0, l[0].1), (10, 70));
        assert!((l[0].2 - 40.0).abs() < 1e-9);
        assert_eq!((l[1].0, l[1].1, l[2].1, l[3].0), (0, 2, 0, 255));
        assert!((nonzero - 9.0 / 16.0).abs() < 1e-9);
    }

    #[test]
    fn a_plane_s_part_is_in_texture_coordinates() {
        let r = |left, top, right, bottom| Rect { left, top, right, bottom };
        let near = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        assert!(near(uv_part(r(0, 0, 0, 0), 3840.0, 2160.0), [0.0, 0.0, 1.0, 1.0]), "empty: the whole");
        assert!(near(uv_part(r(0, 0, 1920, 1080), 3840.0, 2160.0), [0.0, 0.0, 0.5, 0.5]));
        assert!(near(uv_part(r(960, 540, 3840, 2160), 3840.0, 2160.0), [0.25, 0.25, 1.0, 1.0]));
    }
}
