//! The Direct3D 12 commands. The first test needs no device; the others run only with
//! `VCSTORE_TEST_DEVICE` set (`1`: the default adapter, `warp`: WARP), with the debug
//! layer when the system has it, and check what the card wrote by reading it back.

use std::time::Duration;

use vcs_gpu_back::d3d12::{buffer, create_device, texture};
use vcs_gpu_back::{Host, HostKind, HostQueueId, ResKind};
use vcs_graph::{ResourceId, Subresource};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

use super::*;
use crate::stream::{Scissor, Viewport};
use crate::work::Footprint;

#[test]
fn sub_resources_name_their_mip_and_slice() {
    assert_eq!(mip_slice(0, 1), (0, 0));
    assert_eq!(mip_slice(5, 3), (2, 1));
    assert_eq!(mip_slice(4, 0), (0, 4), "no mip count reads as one mip");
}

/// Device tests one at a time: a process gets one device per adapter, and its debug
/// messages are shared by every test that made it.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn device() -> Option<(ID3D12Device, std::sync::MutexGuard<'static, ()>)> {
    let v = std::env::var("VCSTORE_TEST_DEVICE").ok()?;
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = create_device(v.eq_ignore_ascii_case("warp"), true).expect("a device");
    if let Ok(q) = device.cast::<ID3D12InfoQueue>() {
        // SAFETY: the device's own message queue.
        unsafe { q.ClearStoredMessages() };
    }
    Some((device, guard))
}

/// Title memory at `BASE` on the card: one buffer.
const BASE: u64 = 0x10_0000;
const LEN: u64 = 1 << 16;

struct Objects {
    memory: ID3D12Resource,
    root: Option<ID3D12RootSignature>,
    pipeline: Option<ID3D12PipelineState>,
    /// The pipeline takes its root arguments as translated shaders do (its root
    /// signature is `root`).
    binding: Option<std::sync::Arc<crate::binding::Binding>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Objects {}
// SAFETY: as above.
unsafe impl Sync for Objects {}

impl HostObjects for Objects {
    fn pipeline(&self, _: PipelineId) -> Result<HostPipeline, Skip> {
        let pso = self.pipeline.clone().ok_or(Skip::Missing("pipeline"))?;
        let root = match &self.binding {
            Some(b) => Some((self.root.clone().ok_or(Skip::Missing("root signature"))?, b.clone())),
            None => None,
        };
        Ok(HostPipeline { pso, root })
    }
    fn root_signature(&self, _: RootSigId) -> Option<ID3D12RootSignature> {
        self.root.clone()
    }
    fn command_signature(&self, _: SignatureId) -> Option<ID3D12CommandSignature> {
        None
    }
    fn locate(&self, addr: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        (addr >= BASE && addr + len <= BASE + LEN).then(|| (self.memory.clone(), addr - BASE))
    }
    fn gpu_address(&self, addr: u64) -> Option<u64> {
        // SAFETY: a live buffer.
        (BASE..BASE + LEN).contains(&addr).then(|| unsafe { self.memory.GetGPUVirtualAddress() } + addr - BASE)
    }
    fn table(&self, _: Bind, _: u32, _: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        None
    }
}

struct Rig {
    device: ID3D12Device,
    host: D3d12Host,
    queue: HostQueueId,
}

impl Rig {
    fn new(device: ID3D12Device) -> Self {
        let host = D3d12Host::new(&device, false).expect("host");
        let queue = host
            .create_queue(HostKind::Direct, vcs_gpu_back::HostPriority::Normal)
            .expect("queue");
        Self { device, host, queue }
    }

    /// Records with `f` into a list, runs it and waits for it.
    fn run(&self, f: impl FnOnce(&mut D3d12Rec)) {
        let mut rec = self.host.open(HostKind::Direct).expect("open");
        f(&mut rec);
        let list = self.host.close(rec).expect("close");
        let v = self.host.execute(self.queue, vec![list]).expect("execute");
        let fence = self.host.queue_fence(self.queue);
        assert!(self.host.wait_cpu(&[(fence, v)], Duration::from_secs(10)).expect("wait"), "the list ran");
        let errors = self.host.debug_errors();
        assert!(errors.is_empty(), "{errors:#?}");
    }

    /// The first `n` bytes of a buffer (in the common state).
    fn read_buffer(&self, from: &ID3D12Resource, offset: u64, n: u64) -> Vec<u8> {
        let back = buffer(&self.device, n, D3D12_HEAP_TYPE_READBACK).expect("readback");
        // SAFETY: open lists of ours.
        self.run(|rec| unsafe { rec.list.CopyBufferRegion(&back, 0, from, offset, n) });
        map(&back, n as usize)
    }
}

fn map(back: &ID3D12Resource, n: usize) -> Vec<u8> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a readback buffer of at least `n` bytes, mapped for the copy only.
    unsafe {
        back.Map(0, None, Some(&raw mut p)).expect("map");
        let out = std::slice::from_raw_parts(p.cast::<u8>(), n).to_vec();
        back.Unmap(0, None);
        out
    }
}

fn work(bind: Option<Bind>, state: State, op: Call) -> Work {
    Work {
        bind,
        state,
        op,
        memory: Footprint::default(),
    }
}

fn compile(source: &str, entry: &str, target: &str) -> Vec<u8> {
    super::compile(source, entry, target).unwrap_or_else(|e| panic!("compile failed: {e}"))
}

fn bytecode(code: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: code.as_ptr().cast(),
        BytecodeLength: code.len(),
    }
}

/// Copies between resources and title memory, a fill, and a render-target clear.
#[test]
fn copies_fills_and_clears_reach_the_card() {
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let a = buffer(&device, 256, D3D12_HEAP_TYPE_DEFAULT).expect("a");
    let b = buffer(&device, 256, D3D12_HEAP_TYPE_DEFAULT).expect("b");
    rig.host.register(ResourceId(1), &a, ResKind::Buffer);
    rig.host.register(ResourceId(2), &b, ResKind::Buffer);
    let commands = D3d12Commands::new(Objects {
        memory: memory.clone(),
        root: None,
        pipeline: None,
        binding: None,
    });
    let rec = |w: Work| {
        rig.run(|r| commands.record(&rig.host, r, &w, &[]).expect("recorded"));
    };
    // Fill title memory, copy it into a resource, that resource into another, and back
    // into title memory further on.
    rec(work(None, State::default(), Call::FillMemory { dst: BASE, bytes: 64, value: 0xA5A5_0001 }));
    rec(work(None, State::default(), Call::CopyMemory { dst: BASE + 0x100, src: BASE, bytes: 64 }));
    let bytes = rig.read_buffer(&memory, 0x100, 64);
    assert!(bytes.chunks(4).all(|c| c == 0xA5A5_0001u32.to_le_bytes()), "fill then copy in title memory");
    rec(work(
        None,
        State::default(),
        Call::CopyBuffer { dst: ResourceId(1), dst_offset: 16, src: ResourceId(2), src_offset: 0, bytes: 32 },
    ));
    rec(work(None, State::default(), Call::CopyResource { dst: ResourceId(2), src: ResourceId(1) }));
    assert_eq!(rig.read_buffer(&b, 0, 256).len(), 256);

    // A clear of a render target, read back.
    let rt = texture(&device, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_RENDER_TARGET).expect("rt");
    rig.host.register(ResourceId(3), &rt, ResKind::Texture);
    let view = TargetView { sub: Subresource::new(3, 0), format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32 };
    rec(work(None, State::default(), Call::ClearTarget { view, color: [1.0, 0.0, 0.0, 1.0] }));
    let pixel = read_texture(&rig, &rt, 16, 16);
    assert_eq!(&pixel[..4], &[255, 0, 0, 255]);
}

/// The first pixel row of a 16 x 16 RGBA8 texture in the render-target state.
fn read_texture(rig: &Rig, rt: &ID3D12Resource, w: u32, h: u32) -> Vec<u8> {
    let pitch = 256u32;
    let back = buffer(&rig.device, u64::from(pitch * h), D3D12_HEAP_TYPE_READBACK).expect("readback");
    rig.run(|rec| {
        // SAFETY: open lists of ours; the locations borrow live resources.
        unsafe {
            rec.list.ResourceBarrier(&[transition(rt, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&back),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: w,
                            Height: h,
                            Depth: 1,
                            RowPitch: pitch,
                        },
                    },
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(rt),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            rec.list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None);
            rec.list.ResourceBarrier(&[transition(rt, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        }
    });
    map(&back, (pitch * h) as usize)
}

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the caller keeps the resource alive.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

const CS: &str = r#"
cbuffer K : register(b0) { uint add; };
RWByteAddressBuffer o : register(u0);
[RootSignature("RootConstants(num32BitConstants=1, b0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) { o.Store(i * 4, i * 3 + add); }
"#;

/// A dispatch with its root constants and a root read-write view into title memory.
#[test]
fn a_dispatch_writes_title_memory_through_its_root_view() {
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let code = compile(CS, "main", "cs_5_1");
    // SAFETY: plain object creation from the shader's own root signature.
    let (root, pipeline) = unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: bytecode(&code),
            ..Default::default()
        };
        let p: ID3D12PipelineState = device.CreateComputePipelineState(&raw const desc).expect("pipeline");
        (root, p)
    };
    let commands = D3d12Commands::new(Objects {
        memory: memory.clone(),
        root: Some(root),
        pipeline: Some(pipeline),
        binding: None,
    });
    let mut state = State::default();
    for c in [
        Call::SetRootSignature { bind: Bind::Compute, root: RootSigId(1) },
        Call::SetPipeline(PipelineId(1)),
        Call::SetRoot { bind: Bind::Compute, slot: 0, value: RootValue::Constants { offset: 0, values: vec![7] } },
        Call::SetRoot { bind: Bind::Compute, slot: 1, value: RootValue::Uav(BASE + 0x200) },
    ] {
        state.apply(&c);
    }
    let w = work(Some(Bind::Compute), state, Call::Dispatch { x: 2, y: 1, z: 1 });
    rig.run(|r| commands.record(&rig.host, r, &w, &[]).expect("recorded"));
    let bytes = rig.read_buffer(&memory, 0x200, 128 * 4);
    for i in 0..128u32 {
        let v = u32::from_le_bytes(bytes[4 * i as usize..4 * i as usize + 4].try_into().unwrap());
        assert_eq!(v, i * 3 + 7, "word {i}");
    }
}

const VS: &str = r#"
cbuffer K : register(b0) { float4 colour; };
[RootSignature("RootConstants(num32BitConstants=4, b0)")]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 ps() : SV_Target { return colour; }
"#;

/// A draw of a full-screen triangle into a render target, its colour a root constant.
#[test]
fn a_draw_fills_its_render_target() {
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let vs = compile(VS, "vs", "vs_5_1");
    let ps = compile(VS, "ps", "ps_5_1");
    // SAFETY: plain object creation from the shader's own root signature.
    let (root, pipeline) = unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs).expect("root");
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: bytecode(&vs),
            PS: bytecode(&ps),
            SampleMask: u32::MAX,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let p: ID3D12PipelineState = device.CreateGraphicsPipelineState(&raw const desc).expect("pipeline");
        (root, p)
    };
    let commands = D3d12Commands::new(Objects {
        memory,
        root: Some(root),
        pipeline: Some(pipeline),
        binding: None,
    });
    let rt = texture(&device, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_RENDER_TARGET).expect("rt");
    rig.host.register(ResourceId(3), &rt, ResKind::Texture);
    let view = TargetView { sub: Subresource::new(3, 0), format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32 };
    let mut state = State::default();
    for c in [
        Call::SetRootSignature { bind: Bind::Graphics, root: RootSigId(1) },
        Call::SetPipeline(PipelineId(1)),
        Call::SetRoot {
            bind: Bind::Graphics,
            slot: 0,
            value: RootValue::Constants { offset: 0, values: [0.0f32, 1.0, 0.0, 1.0].map(f32::to_bits).to_vec() },
        },
        Call::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32),
        Call::SetTargets { colors: vec![view], depth: None },
        Call::SetViewports(vec![Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]),
        Call::SetScissors(vec![Scissor { left: 0, top: 0, right: 16, bottom: 16 }]),
    ] {
        state.apply(&c);
    }
    let w = work(Some(Bind::Graphics), state, Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 });
    rig.run(|r| commands.record(&rig.host, r, &w, &[]).expect("recorded"));
    let pixels = read_texture(&rig, &rt, 16, 16);
    assert_eq!(&pixels[..4], &[0, 255, 0, 255]);
    assert_eq!(&pixels[256 * 8 + 4 * 8..256 * 8 + 4 * 8 + 4], &[0, 255, 0, 255]);
}

const CBV_TO_UAV: &str = r#"
cbuffer K : register(b0) { uint4 v[16]; };
RWByteAddressBuffer o : register(u0);
[RootSignature("CBV(b0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) { o.Store(i * 4, v[i / 4][i % 4] + 1); }
"#;

/// `mem`'s card space: the test's title-memory buffer, title address `BASE` at offset 0.
struct CardBuffer(ID3D12Resource);

impl vcs_gpu_back::d3d12::CardSpace for CardBuffer {
    fn locate(&self, phys: vcs_mem::PhysSpan) -> Option<(ID3D12Resource, u64)> {
        Some((self.0.clone(), phys.span.start))
    }
}

/// A `mem` that stages `bytes` at title address `BASE` once, for the first submission
/// that reads there.
struct StageOnce {
    bytes: Vec<u8>,
    done: std::sync::atomic::AtomicBool,
}

impl vcs_gpu_back::MemBridge for StageOnce {
    fn submit(&self, seq: u64, memory: &vcs_gpu_back::MemUse, _: &[vcs_graph::WriteLabel]) -> Vec<std::sync::Arc<vcs_mem::Staging>> {
        let reads_base = memory.reads.iter().any(|s| s.start <= BASE && BASE < s.end);
        if !reads_base || self.done.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return Vec::new();
        }
        let mut st = vcs_mem::Staging::new(vcs_mem::Fence(seq));
        let to = vcs_mem::PhysSpan::new(vcs_mem::Backing::Section(1), vcs_mem::Span::new(0, self.bytes.len() as u64));
        st.push(to, &self.bytes);
        vec![std::sync::Arc::new(st)]
    }

    fn passed(&self, _: u64, _: &[vcs_graph::WriteLabel], _: &dyn Fn(vcs_graph::TimeSource) -> u64) {}
}

/// Title memory on the card in one segment: `mem`'s upload of the bytes the first
/// dispatch reads as a constant buffer, that dispatch writing them (plus one) through a
/// read-write view, and a second dispatch reading those as a constant buffer and writing
/// further on. The upload runs in a call of its own before the segment; inside the
/// segment, a barrier orders the write before the read of the same bytes. Both barrier
/// models, the debug layer clean.
fn upload_cbv_and_uav_in_one_segment(force_legacy: bool) {
    use std::sync::Arc;

    use vcs_gpu_back::{Backend, BackendConfig, Recorder};
    use vcs_graph::fake::FakeMemory;
    use vcs_graph::{Command, Config, Frame, List, Queue, Runner};
    use vcs_mem::Span;

    use crate::FrontEncoder;

    let Some((device, _one)) = device() else { return };
    let host = Arc::new(D3d12Host::new(&device, force_legacy).expect("host"));
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    host.set_card_space(Box::new(CardBuffer(memory.clone())));
    let code = compile(CBV_TO_UAV, "main", "cs_5_1");
    // SAFETY: plain object creation from the shader's own root signature.
    let (root, pipeline) = unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: bytecode(&code),
            ..Default::default()
        };
        let p: ID3D12PipelineState = device.CreateComputePipelineState(&raw const desc).expect("pipeline");
        (root, p)
    };
    let encoder = FrontEncoder::new(D3d12Commands::new(Objects {
        memory: memory.clone(),
        root: Some(root),
        pipeline: Some(pipeline),
        binding: None,
    }));
    let uploaded: Vec<u8> = (0..64u32).flat_map(|i| (i * 10).to_le_bytes()).collect();
    let bridge = Arc::new(StageOnce {
        bytes: uploaded,
        done: std::sync::atomic::AtomicBool::new(false),
    });
    let backend = Backend::new(Arc::clone(&host), bridge, BackendConfig::default());
    let waits = Arc::new(FakeMemory::default());
    let mut runner = Runner::new(
        Arc::new(Recorder::new(Arc::clone(&host), encoder)),
        backend,
        waits,
        Config {
            workers: 2,
            watchdog: Duration::from_secs(2),
            hang: Some(Duration::from_secs(10)),
            label_fence: false,
        },
    );
    let dispatch = |cbv: u64, uav: u64| {
        let mut state = State::default();
        for c in [
            Call::SetRootSignature { bind: Bind::Compute, root: RootSigId(1) },
            Call::SetPipeline(PipelineId(1)),
            Call::SetRoot { bind: Bind::Compute, slot: 0, value: RootValue::Cbv(cbv) },
            Call::SetRoot { bind: Bind::Compute, slot: 1, value: RootValue::Uav(uav) },
        ] {
            state.apply(&c);
        }
        let footprint = Footprint {
            reads: vec![Span::new(cbv, cbv + 256)],
            writes: vec![Span::new(uav, uav + 256)],
            unnamed: Vec::new(),
        };
        Command::Work {
            words: Work::words(&state, Some(Bind::Compute), &Call::Dispatch { x: 1, y: 1, z: 1 }, &footprint),
            accesses: Vec::new(),
        }
    };
    let list: List = vec![dispatch(BASE, BASE + 0x200), dispatch(BASE + 0x200, BASE + 0x400)].into();
    let mut frame = Frame::new();
    frame.execute(Queue::GRAPHICS, &[list]);
    let report = runner.run_frame(&frame);
    assert!(report.stuck.is_none() && report.refused.is_none());
    runner.queues_mut().flush_all();
    let lander = runner.queues().lander();
    assert!(lander.wait_landed(lander.last(), Duration::from_secs(10)), "the segment ran");
    let c = runner.queues().counters();
    assert_eq!(c.errors, 0, "{c:?}: {:?}", runner.queues().last_error());
    assert_eq!(c.stagings, 1, "the upload");
    assert_eq!(c.title_barriers, 1, "the write before the read of the same bytes");
    let errors = host.debug_errors();
    assert!(errors.is_empty(), "debug layer: {errors:#?}");

    let rig = Rig::new(device.clone());
    let bytes = rig.read_buffer(&memory, 0x400, 256);
    for i in 0..64u32 {
        let v = u32::from_le_bytes(bytes[4 * i as usize..4 * i as usize + 4].try_into().unwrap());
        assert_eq!(v, i * 10 + 2, "word {i}: uploaded, plus one in each dispatch");
    }
}

#[test]
fn an_upload_a_cbv_read_and_a_uav_write_share_title_memory_in_one_segment() {
    upload_cbv_and_uav_in_one_segment(false);
}

#[test]
fn an_upload_a_cbv_read_and_a_uav_write_share_title_memory_in_one_segment_legacy() {
    upload_cbv_and_uav_in_one_segment(true);
}

/// A clear of a render target the title made is recorded once the device layer told the
/// host of it: the host's copy is found under the title's number, and a view in one of
/// the console's own formats names the host format the copy was made with.
#[test]
fn clears_of_title_targets_are_recorded() {
    use vcs_gpu_back::{TitleResourceDesc, TitleResources};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let commands = D3d12Commands::new(Objects { memory, root: None, pipeline: None, binding: None });
    let target = |format| TitleResourceDesc {
        dimension: 3,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        flags: 0x1,
    };
    for (id, format) in [(7, 28u32), (8, 116)] {
        rig.host.created(ResourceId(id), &target(format)).expect("made");
        let view = TargetView { sub: Subresource::new(id, 0), format };
        let w = work(None, State::default(), Call::ClearTarget { view, color: [0.0; 4] });
        let rt = rig.host.resource(ResourceId(id)).expect("registered");
        rig.run(|r| {
            // The graph's barrier from the common state the title's resources start in.
            // SAFETY: an open list of ours; the resource is live.
            unsafe { r.list.ResourceBarrier(&[transition(&rt, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]) };
            commands.record(&rig.host, r, &w, &[]).expect("recorded");
        });
    }
}
