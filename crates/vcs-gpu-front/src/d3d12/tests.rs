//! The Direct3D 12 commands. The first test needs no device; the others run only with
//! `VCSTORE_TEST_DEVICE` set (`1`: the default adapter, `warp`: WARP), with the debug
//! layer when the system has it, and check what the card wrote by reading it back.

use std::time::Duration;

use vcs_gpu_back::d3d12::{buffer, create_device, texture};
use vcs_gpu_back::{Host, HostKind, HostQueueId, ResKind};
use vcs_graph::{ResourceId, Subresource};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};

use super::*;
use crate::stream::{Scissor, Viewport};
use crate::work::Footprint;

/// The sampler heap every list binds holds a sampler at every index a translated shader
/// can compute: its clamp goes to the direct bound (1024 by default), so a heap of one
/// sampler was read past its end (an NVIDIA card hung on it).
#[test]
fn the_sampler_heap_holds_every_index_a_translated_shader_reads() {
    let Some((device, _one)) = device() else {
        return;
    };
    let own = own_heaps(&device).expect("our heaps");
    // SAFETY: a live heap of ours.
    let desc = unsafe { own.samplers.GetDesc() };
    assert_eq!(desc.Type, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    assert_eq!(desc.NumDescriptors, OWN_SAMPLERS);
    assert!(desc.NumDescriptors > 1024, "the translator's default sampler bound must be a slot");
}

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
    device_with_debug(true)
}

fn device_with_debug(debug: bool) -> Option<(ID3D12Device, std::sync::MutexGuard<'static, ()>)> {
    let v = std::env::var("VCSTORE_TEST_DEVICE").ok()?;
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = create_device(v.eq_ignore_ascii_case("warp"), debug).expect("a device");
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
    fn command_signature(&self, _: SignatureId) -> Result<(ID3D12CommandSignature, crate::indirect::Signature), Skip> {
        Err(crate::indirect::NEVER_MADE)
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
        rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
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

/// A texture-region copy from title memory into a texture the host keeps, and from it
/// back into title memory elsewhere, lands each texel where it was; a footprint at the
/// console's 256-byte placement, which D3D12 refuses, is skipped with its reason.
#[test]
fn texture_region_copies_go_through_title_memory() {
    use crate::stream::{CopyBox, CopyPlace, Placed};
    use vcs_gpu_back::{TitleResourceDesc, TitleResources};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let commands = D3d12Commands::new(Objects { memory: memory.clone(), root: None, pipeline: None, binding: None });
    let desc = TitleResourceDesc { dimension: 3, width: 32, height: 16, depth_or_array_size: 1, mip_levels: 2, format: 28, sample_count: 1, flags: 0x4, layout: 0, address: 0 };
    rig.host.created(ResourceId(9), &desc).expect("made");
    // 16 x 8 texels, one word each, at a 256-byte pitch.
    let texel = |x: u32, y: u32| 0x0100_0000 * (y + 1) + x;
    let mut words = vec![0u32; 64 * 8];
    for y in 0..8 {
        for x in 0..16 {
            words[(y * 64 + x) as usize] = texel(x, y);
        }
    }
    put_on_card(&rig, &memory, 0x200, &words);
    let placed = |address| CopyPlace::Placed(Placed { address, bytes: 256 * 7 + 64, format: 28, width: 16, height: 8, depth: 1, row_pitch: 256 });
    let mip1 = CopyPlace::Sub(Subresource::new(9, 1));
    let rec = |op: Call| {
        let w = work(None, State::default(), op);
        let mut out = Ok(());
        rig.run(|r| out = commands.record(&rig.host, r, &w, &[], &mut Vec::new()));
        out
    };
    // Into mip 1 (16 x 8) whole, then its left half back out at 0x1000.
    rec(Call::CopyTexture { dst: mip1, at: [0; 3], src: placed(BASE + 0x200), area: None }).expect("an upload");
    let half = CopyBox { left: 0, top: 0, front: 0, right: 8, bottom: 8, back: 1 };
    rec(Call::CopyTexture { dst: placed(BASE + 0x1000), at: [0; 3], src: mip1, area: Some(half) }).expect("a read-back");
    let back = rig.read_buffer(&memory, 0x1000, 256 * 8);
    for y in 0..8u32 {
        for x in 0..8u32 {
            let at = (y * 256 + x * 4) as usize;
            assert_eq!(u32::from_le_bytes(back[at..at + 4].try_into().unwrap()), texel(x, y), "texel ({x}, {y})");
        }
    }
    let refused = rec(Call::CopyTexture { dst: mip1, at: [0; 3], src: placed(BASE + 0x100), area: None });
    assert_eq!(refused, Err(Skip::Unsupported("a texture-region copy placed off the PC's 512-byte placement")));
    let unknown = rec(Call::CopyTexture { dst: CopyPlace::Sub(Subresource::new(10, 0)), at: [0; 3], src: placed(BASE + 0x200), area: None });
    assert_eq!(unknown, Err(Skip::Missing("texture copy destination")));
}

/// Blocks a card compressed into 64-bit texels and copied into a BC1 texture (one texel
/// a block, as D3D12 reinterprets them) land block for block: uploaded into the
/// uncompressed texture, copied across, and read back out of the compressed one.
#[test]
fn compressed_blocks_copy_into_a_compressed_texture() {
    use crate::stream::{CopyPlace, Placed};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_R32G32_UINT};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let commands = D3d12Commands::new(Objects { memory: memory.clone(), root: None, pipeline: None, binding: None });
    let plain = |w: u32, format| {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(w),
            Height: w,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: a plain texture in the common state.
        unsafe { device.CreateCommittedResource(&raw const heap, D3D12_HEAP_FLAG_NONE, &raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &raw mut r) }.expect("a texture");
        r.expect("made")
    };
    let (blocks, bc1) = (plain(4, DXGI_FORMAT_R32G32_UINT), plain(16, DXGI_FORMAT_BC1_UNORM));
    rig.host.register(ResourceId(11), &blocks, ResKind::Texture);
    rig.host.register(ResourceId(12), &bc1, ResKind::Texture);
    // 4 x 4 blocks of 8 bytes, a row of blocks 256 bytes apart.
    let mut words = vec![0u32; 64 * 4];
    for row in 0..4u32 {
        for i in 0..8u32 {
            words[(row * 64 + i) as usize] = 0xB100_0000 | (row << 8) | i;
        }
    }
    put_on_card(&rig, &memory, 0x200, &words);
    let placed = |address, format| CopyPlace::Placed(Placed { address, bytes: 256 * 3 + 32, format, width: 4, height: 4, depth: 1, row_pitch: 256 });
    let placed_bc = |address| CopyPlace::Placed(Placed { address, bytes: 256 * 3 + 32, format: DXGI_FORMAT_BC1_UNORM.0 as u32, width: 16, height: 16, depth: 1, row_pitch: 256 });
    // Each copy after the transitions the graph makes for it (its accesses: the textures
    // start common, a destination then a source): recorded alone, a texture left as a
    // copy's destination is not a source for the next.
    let rec = |moves: &[(u32, vcs_graph::State, vcs_graph::State)], op: Call| {
        let w = work(None, State::default(), op);
        let barriers: Vec<_> = moves.iter().map(|&(id, before, after)| sub_to(&rig, Subresource::new(id, 0), before, after)).collect();
        rig.run(|r| {
            rig.host.barriers(r, &barriers);
            commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded");
        });
    };
    let (common, dest, source) = (vcs_graph::State::COMMON, vcs_graph::State::COPY_DEST, vcs_graph::State::COPY_SOURCE);
    rec(&[(11, common, dest)], Call::CopyTexture { dst: CopyPlace::Sub(Subresource::new(11, 0)), at: [0; 3], src: placed(BASE + 0x200, DXGI_FORMAT_R32G32_UINT.0 as u32), area: None });
    rec(&[(11, dest, source), (12, common, dest)], Call::CopyTexture { dst: CopyPlace::Sub(Subresource::new(12, 0)), at: [0; 3], src: CopyPlace::Sub(Subresource::new(11, 0)), area: None });
    rec(&[(12, dest, source)], Call::CopyTexture { dst: placed_bc(BASE + 0x1000), at: [0; 3], src: CopyPlace::Sub(Subresource::new(12, 0)), area: None });
    let back = rig.read_buffer(&memory, 0x1000, 256 * 4);
    for row in 0..4usize {
        let got: Vec<u32> = back[row * 256..row * 256 + 32].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, words[row * 64..row * 64 + 8], "row of blocks {row}");
    }
}

/// A plain 2D texture of one mip in the common state.
fn plain_texture(device: &ID3D12Device, w: u32, h: u32, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: a plain texture in the common state.
    unsafe { device.CreateCommittedResource(&raw const heap, D3D12_HEAP_FLAG_NONE, &raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &raw mut r) }.expect("a texture");
    r.expect("made")
}

/// Blocks of a BC1 texture copied into a BC4 one (8-byte blocks both, two families D3D12
/// does not copy between) go through a buffer, block for block: uploaded into the BC1
/// texture, copied across, and read back out of the BC4 one (#177).
#[test]
fn copies_between_formats_d3d12_refuses_go_through_a_buffer() {
    use crate::stream::{CopyPlace, Placed};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_FORMAT_BC4_UNORM};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let commands = D3d12Commands::new(Objects { memory: memory.clone(), root: None, pipeline: None, binding: None });
    let (bc1, bc4) = (plain_texture(&device, 16, 16, DXGI_FORMAT_BC1_UNORM), plain_texture(&device, 16, 16, DXGI_FORMAT_BC4_UNORM));
    rig.host.register(ResourceId(31), &bc1, ResKind::Texture);
    rig.host.register(ResourceId(32), &bc4, ResKind::Texture);
    let mut words = vec![0u32; 64 * 4];
    for row in 0..4u32 {
        for i in 0..8u32 {
            words[(row * 64 + i) as usize] = 0xC400_0000 | (row << 8) | i;
        }
    }
    put_on_card(&rig, &memory, 0x200, &words);
    let placed = |address, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT| CopyPlace::Placed(Placed { address, bytes: 256 * 3 + 32, format: format.0 as u32, width: 16, height: 16, depth: 1, row_pitch: 256 });
    let rec = |moves: &[(u32, vcs_graph::State, vcs_graph::State)], op: Call| {
        let w = work(None, State::default(), op);
        let barriers: Vec<_> = moves.iter().map(|&(id, before, after)| sub_to(&rig, Subresource::new(id, 0), before, after)).collect();
        rig.run(|r| {
            rig.host.barriers(r, &barriers);
            commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded");
        });
    };
    let (common, dest, source) = (vcs_graph::State::COMMON, vcs_graph::State::COPY_DEST, vcs_graph::State::COPY_SOURCE);
    rec(&[(31, common, dest)], Call::CopyTexture { dst: CopyPlace::Sub(Subresource::new(31, 0)), at: [0; 3], src: placed(BASE + 0x200, DXGI_FORMAT_BC1_UNORM), area: None });
    rec(&[(31, dest, source), (32, common, dest)], Call::CopyTexture { dst: CopyPlace::Sub(Subresource::new(32, 0)), at: [0; 3], src: CopyPlace::Sub(Subresource::new(31, 0)), area: None });
    rec(&[(32, dest, source)], Call::CopyTexture { dst: placed(BASE + 0x1000, DXGI_FORMAT_BC4_UNORM), at: [0; 3], src: CopyPlace::Sub(Subresource::new(32, 0)), area: None });
    let back = rig.read_buffer(&memory, 0x1000, 256 * 4);
    for row in 0..4usize {
        let got: Vec<u32> = back[row * 256..row * 256 + 32].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, words[row * 64..row * 64 + 8], "row of blocks {row}");
    }
}

/// A copy into a texture the card only reads also writes its texels into the texture's
/// title memory on the card, in its console layout (4 KiB standard swizzle here): from a
/// footprint in title memory, and from another texture (through a buffer). Its host copy
/// holds them too (#177; `VCSTORE_TEXCOPY_LAND`).
#[test]
fn copies_into_a_texture_the_card_only_reads_land_in_its_title_memory() {
    use crate::stream::{CopyBox, CopyPlace, Placed};
    use vcs_gpu_back::d3d12::texcopy::Rows;
    use vcs_gpu_back::{TitleResourceDesc, TitleResources};
    let Some((device, _one)) = device() else { return };
    // Both copies land, the partial ones too (`VCSTORE_TEXCOPY_LAND=1`).
    super::texcopy::LAND_IN_TESTS.store(true, std::sync::atomic::Ordering::Relaxed);
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let commands = D3d12Commands::new(Objects { memory: memory.clone(), root: None, pipeline: None, binding: None });
    let (ro, plain) = (ResourceId(21), ResourceId(22));
    let at_title = BASE + 0x4000;
    let desc = TitleResourceDesc { dimension: 3, width: 64, height: 16, depth_or_array_size: 1, mip_levels: 1, format: 28, sample_count: 1, flags: 0, layout: 0x105, address: at_title };
    rig.host.created(ro, &desc).expect("told");
    let texture_ro = rig.host.read_only_copy(ro).expect("a host copy");
    let src = plain_texture(&device, 16, 8, DXGI_FORMAT_R8G8B8A8_UNORM);
    rig.host.register(plain, &src, ResKind::Texture);
    // 16 x 8 texels at a 256-byte pitch; the plain texture holds others.
    let texel = |x: u32, y: u32, k: u32| 0x0100_0000 * (y + 1) + (k << 16) + x;
    let rows = |k: u32| {
        let mut words = vec![0u32; 64 * 8];
        for y in 0..8 {
            for x in 0..16 {
                words[(y * 64 + x) as usize] = texel(x, y, k);
            }
        }
        words
    };
    put_on_card(&rig, &memory, 0x200, &rows(1));
    // Each 2 KiB of rows apart from the other's (0x200..0xA00, 0x2000..0x2800).
    put_on_card(&rig, &memory, 0x2000, &rows(2));
    let placed = |address| CopyPlace::Placed(Placed { address, bytes: 256 * 7 + 64, format: 28, width: 16, height: 8, depth: 1, row_pitch: 256 });
    let rec = |moves: &[(ResourceId, vcs_graph::State, vcs_graph::State)], op: Call| {
        let w = work(None, State::default(), op);
        let barriers: Vec<_> = moves.iter().map(|&(id, before, after)| sub_to(&rig, Subresource { resource: id, index: 0 }, before, after)).collect();
        rig.run(|r| {
            rig.host.barriers(r, &barriers);
            commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded");
        });
    };
    let (common, dest, source) = (vcs_graph::State::COMMON, vcs_graph::State::COPY_DEST, vcs_graph::State::COPY_SOURCE);
    let into_ro = CopyPlace::Sub(Subresource { resource: ro, index: 0 });
    // From a footprint, at (8, 4).
    rec(&[(ro, common, dest)], Call::CopyTexture { dst: into_ro, at: [8, 4, 0], src: placed(BASE + 0x200), area: None });
    // From a texture, at (40, 8), its left half.
    rec(&[(plain, common, dest)], Call::CopyTexture { dst: CopyPlace::Sub(Subresource { resource: plain, index: 0 }), at: [0; 3], src: placed(BASE + 0x2000), area: None });
    let half = CopyBox { left: 0, top: 0, front: 0, right: 8, bottom: 8, back: 1 };
    rec(&[(plain, dest, source)], Call::CopyTexture { dst: into_ro, at: [40, 8, 0], src: CopyPlace::Sub(Subresource { resource: plain, index: 0 }), area: Some(half) });
    // 64 x 16 texels of 4 bytes in 4 KiB blocks of 32 x 32: two blocks, 8 KiB.
    let title = rig.read_buffer(&memory, 0x4000, 0x2000);
    let word = |at: u64| u32::from_le_bytes(title[at as usize..at as usize + 4].try_into().unwrap());
    let none = Rows { offset: 0, row_pitch: 256, depth_pitch: 2048 };
    let first = rig.host.landing(ro, 0, [8, 4, 0], [16, 8, 1], none).expect("read only").expect("a landing");
    let second = rig.host.landing(ro, 0, [40, 8, 0], [8, 8, 1], none).expect("read only").expect("a landing");
    for y in 0..8 {
        for x in 0..16 {
            assert_eq!(word(vcs_gpu_back::d3d12::texcopy::tiled_offset(&first.words, x, y, 0)), texel(x, y, 1), "from the footprint: ({x}, {y})");
            if x < 8 {
                assert_eq!(word(vcs_gpu_back::d3d12::texcopy::tiled_offset(&second.words, x, y, 0)), texel(x, y, 2), "from the texture: ({x}, {y})");
            }
        }
    }
    assert_eq!(first.span, vcs_mem::Span::at(at_title, 0x2000).expect("a span"), "the slice's bytes are declared written");
    // The host copy holds them: its rows read back out into title memory.
    let whole = CopyPlace::Placed(Placed { address: BASE + 0x8000, bytes: 256 * 15 + 256, format: 28, width: 64, height: 16, depth: 1, row_pitch: 256 });
    rec(&[(ro, dest, source)], Call::CopyTexture { dst: whole, at: [0; 3], src: into_ro, area: None });
    let back = rig.read_buffer(&memory, 0x8000, 256 * 16);
    let at = |x: u32, y: u32| u32::from_le_bytes(back[(y * 256 + x * 4) as usize..(y * 256 + x * 4 + 4) as usize].try_into().unwrap());
    assert_eq!(at(8, 4), texel(0, 0, 1));
    assert_eq!(at(23, 11), texel(15, 7, 1));
    assert_eq!(at(47, 15), texel(7, 7, 2));
    drop(texture_ro);
}

/// A copy into a texture the card only reads, of a format with no element layout to land
/// its rows by (32-bit typeless here, as depth textures are on the host), is made as D3D12
/// takes it: its host copy holds the texels, though they are not landed in title memory.
/// Before, the copy went through a buffer for its landing, which refused the format, and
/// the whole copy was skipped.
#[test]
fn a_copy_into_a_read_only_texture_of_a_format_with_no_layout_is_still_made() {
    use crate::stream::{CopyPlace, Placed};
    use vcs_gpu_back::{TitleResourceDesc, TitleResources};
    let Some((device, _one)) = device() else { return };
    super::texcopy::LAND_IN_TESTS.store(true, std::sync::atomic::Ordering::Relaxed);
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let commands = D3d12Commands::new(Objects { memory: memory.clone(), root: None, pipeline: None, binding: None });
    let (ro, plain) = (ResourceId(31), ResourceId(32));
    let desc = TitleResourceDesc { dimension: 3, width: 64, height: 16, depth_or_array_size: 1, mip_levels: 1, format: 39, sample_count: 1, flags: 0, layout: 0x105, address: BASE + 0x4000 };
    rig.host.created(ro, &desc).expect("told");
    let texture_ro = rig.host.read_only_copy(ro).expect("a host copy");
    let src = plain_texture(&device, 64, 16, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS);
    rig.host.register(plain, &src, ResKind::Texture);
    let words: Vec<u32> = (0..64 * 16).map(|i| 0x5000_0000 + i).collect();
    put_on_card(&rig, &memory, 0x8000, &words);
    let placed = |address| CopyPlace::Placed(Placed { address, bytes: 256 * 16, format: 39, width: 64, height: 16, depth: 1, row_pitch: 256 });
    let rec = |moves: &[(ResourceId, vcs_graph::State, vcs_graph::State)], op: Call| -> Result<(), Skip> {
        let w = work(None, State::default(), op);
        let barriers: Vec<_> = moves.iter().map(|&(id, before, after)| sub_to(&rig, Subresource { resource: id, index: 0 }, before, after)).collect();
        let mut out = Ok(());
        rig.run(|r| {
            rig.host.barriers(r, &barriers);
            out = commands.record(&rig.host, r, &w, &[], &mut Vec::new());
        });
        out
    };
    let (common, dest, source) = (vcs_graph::State::COMMON, vcs_graph::State::COPY_DEST, vcs_graph::State::COPY_SOURCE);
    let (into_plain, into_ro) = (CopyPlace::Sub(Subresource { resource: plain, index: 0 }), CopyPlace::Sub(Subresource { resource: ro, index: 0 }));
    rec(&[(plain, common, dest)], Call::CopyTexture { dst: into_plain, at: [0; 3], src: placed(BASE + 0x8000), area: None }).expect("into the plain texture");
    rec(&[(plain, dest, source), (ro, common, dest)], Call::CopyTexture { dst: into_ro, at: [0; 3], src: into_plain, area: None }).expect("copied, not skipped");
    rec(&[(ro, dest, source)], Call::CopyTexture { dst: placed(BASE + 0xc000), at: [0; 3], src: into_ro, area: None }).expect("read back");
    let back = rig.read_buffer(&memory, 0xc000, 256 * 16);
    let got: Vec<u32> = back.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got, words, "the host copy holds the texels");
    drop(texture_ro);
}

/// The depth plane of a depth-stencil texture (32-bit depth, 8-bit stencil) copied into
/// a 32-bit typeless texture, as host depth textures are, goes through 32-bit rows: D3D12
/// copies no texture of one into one of the other. Before, the buffer refused both
/// formats and the copy was skipped.
#[test]
fn a_depth_plane_is_copied_into_a_32_bit_texture() {
    use crate::stream::{CopyPlace, Placed};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_TYPELESS};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let commands = D3d12Commands::new(Objects { memory: memory.clone(), root: None, pipeline: None, binding: None });
    let (depth_id, plain_id) = (ResourceId(41), ResourceId(42));
    let (w, h) = (64u32, 16u32);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32G8X24_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a depth-stencil texture in the common state.
    unsafe { device.CreateCommittedResource(&raw const heap, D3D12_HEAP_FLAG_NONE, &raw const desc, D3D12_RESOURCE_STATE_COMMON, None, &raw mut made) }.expect("a depth texture");
    let depth = made.expect("made");
    rig.host.register(depth_id, &depth, ResKind::Texture);
    let plain = plain_texture(&device, w, h, DXGI_FORMAT_R32_TYPELESS);
    rig.host.register(plain_id, &plain, ResKind::Texture);
    // Depths in [0, 1), as 32-bit floats, into the depth plane from rows on the card.
    let words: Vec<u32> = (0..w * h).map(|i| (i as f32 / 1024.0).to_bits()).collect();
    put_on_card(&rig, &memory, 0x8000, &words);
    let (common, dest, source) = (vcs_graph::State::COMMON, vcs_graph::State::COPY_DEST, vcs_graph::State::COPY_SOURCE);
    let footprint = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32_TYPELESS, Width: w, Height: h, Depth: 1, RowPitch: 256 };
    let loc = |res: &ID3D12Resource, at: D3D12_TEXTURE_COPY_LOCATION_0, kind| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer in a `ManuallyDrop`, never released through it.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Type: kind,
        Anonymous: at,
    };
    rig.run(|r| {
        rig.host.barriers(r, &[sub_to(&rig, Subresource { resource: depth_id, index: 0 }, common, dest)]);
        let into = loc(&depth, D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 }, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX);
        let from = loc(&memory, D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0x8000, Footprint: footprint } }, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT);
        // SAFETY: an open list of ours; both locations borrow live resources.
        unsafe { r.list.CopyTextureRegion(&raw const into, 0, 0, 0, &raw const from, None) };
    });
    let rec = |moves: &[(ResourceId, vcs_graph::State, vcs_graph::State)], op: Call| -> Result<(), Skip> {
        let w = work(None, State::default(), op);
        let barriers: Vec<_> = moves.iter().map(|&(id, before, after)| sub_to(&rig, Subresource { resource: id, index: 0 }, before, after)).collect();
        let mut out = Ok(());
        rig.run(|r| {
            rig.host.barriers(r, &barriers);
            out = commands.record(&rig.host, r, &w, &[], &mut Vec::new());
        });
        out
    };
    let (into_plain, from_depth) = (CopyPlace::Sub(Subresource { resource: plain_id, index: 0 }), CopyPlace::Sub(Subresource { resource: depth_id, index: 0 }));
    rec(&[(depth_id, dest, source), (plain_id, common, dest)], Call::CopyTexture { dst: into_plain, at: [0; 3], src: from_depth, area: None }).expect("copied, not skipped");
    let out = CopyPlace::Placed(Placed { address: BASE + 0xc000, bytes: 256 * u64::from(h), format: 39, width: w, height: h, depth: 1, row_pitch: 256 });
    rec(&[(plain_id, dest, source)], Call::CopyTexture { dst: out, at: [0; 3], src: into_plain, area: None }).expect("read back");
    let back = rig.read_buffer(&memory, 0xc000, 256 * u64::from(h));
    let got: Vec<u32> = back.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(got, words, "the depths reached the 32-bit texture");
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
    rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    let bytes = rig.read_buffer(&memory, 0x200, 128 * 4);
    for i in 0..128u32 {
        let v = u32::from_le_bytes(bytes[4 * i as usize..4 * i as usize + 4].try_into().unwrap());
        assert_eq!(v, i * 3 + 7, "word {i}");
    }
}

/// [`Objects`] with the title's command signatures, made on the host through
/// [`crate::indirect::HostSignatures`] as a run makes them.
struct WithSignatures {
    objects: Objects,
    device: ID3D12Device,
    console: std::collections::HashMap<SignatureId, crate::indirect::Signature>,
    host: crate::indirect::HostSignatures<ID3D12CommandSignature>,
    /// Title memory as the CPU reads it: bytes from an address (none: unreadable).
    cpu: Option<(u64, Vec<u8>)>,
}

impl HostObjects for WithSignatures {
    fn pipeline(&self, id: PipelineId) -> Result<HostPipeline, Skip> {
        self.objects.pipeline(id)
    }
    fn root_signature(&self, id: RootSigId) -> Option<ID3D12RootSignature> {
        self.objects.root_signature(id)
    }
    fn command_signature(&self, id: SignatureId) -> Result<(ID3D12CommandSignature, crate::indirect::Signature), Skip> {
        self.host.get(id, || self.console.get(&id).cloned(), |args, stride| make_command_signature(&self.device, args, stride))
    }
    fn locate(&self, addr: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        self.objects.locate(addr, len)
    }
    fn gpu_address(&self, addr: u64) -> Option<u64> {
        self.objects.gpu_address(addr)
    }
    fn table(&self, bind: Bind, slot: u32, handle: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        self.objects.table(bind, slot, handle)
    }
    fn console_signature(&self, id: SignatureId) -> Option<crate::indirect::Signature> {
        self.console.get(&id).cloned()
    }
    fn read_title(&self, addr: u64, out: &mut [u8]) -> bool {
        let Some((at, bytes)) = &self.cpu else { return false };
        let Some(from) = addr.checked_sub(*at).and_then(|o| usize::try_from(o).ok()) else { return false };
        match bytes.get(from..from + out.len()) {
            Some(b) => {
                out.copy_from_slice(b);
                true
            }
            None => false,
        }
    }
}

/// An indirect dispatch of the console's `DispatchX` record (three counts and a flags
/// word, 16 bytes) read from title memory on the card: the title's signature is made on
/// the host and the dispatch runs as many groups as the record says. Before host command
/// signatures were made, every indirect execution was skipped.
#[test]
fn an_indirect_dispatch_runs_the_groups_its_record_names() {
    use crate::indirect::{Argument, Signature};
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
    // The record: two groups, then a flags word the host does not read.
    let record: Vec<u8> = [2u32, 1, 1, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    let upload = buffer(&device, 16, D3D12_HEAP_TYPE_UPLOAD).expect("upload");
    // SAFETY: an upload buffer of 16 bytes, mapped for the write only.
    unsafe {
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&raw mut p)).expect("map");
        std::ptr::copy_nonoverlapping(record.as_ptr(), p.cast::<u8>(), 16);
        upload.Unmap(0, None);
    }
    // SAFETY: an open list of ours.
    rig.run(|r| unsafe { r.list.CopyBufferRegion(&memory, 0x100, &upload, 0, 16) });
    let id = SignatureId(17);
    let commands = D3d12Commands::new(WithSignatures {
        objects: Objects {
            memory: memory.clone(),
            root: Some(root),
            pipeline: Some(pipeline),
            binding: None,
        },
        device: device.clone(),
        console: [(id, Signature { stride: 16, args: vec![Argument::DispatchX] })].into(),
        host: crate::indirect::HostSignatures::default(),
        cpu: None,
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
    let op = Call::ExecuteIndirect { signature: id, max: 1, args: BASE + 0x100, count: None };
    let w = work(Some(Bind::Compute), state, op);
    rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    let bytes = rig.read_buffer(&memory, 0x200, 192 * 4);
    for i in 0..192u32 {
        let v = u32::from_le_bytes(bytes[4 * i as usize..4 * i as usize + 4].try_into().unwrap());
        let want = if i < 128 { i * 3 + 7 } else { 0 };
        assert_eq!(v, want, "word {i}: two groups of 64, no more");
    }
}

/// A mesh program of our own: group `x` of a dispatch fills the quarter-wide column `x`
/// of the target (two triangles), its root signature empty.
const MESH_MS: &str = r#"
struct V { float4 p : SV_Position; };
[RootSignature("RootFlags(0)")]
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(uint3 g : SV_GroupID, out vertices V v[4], out indices uint3 t[2]) {
    SetMeshOutputCounts(4, 2);
    float l = -1.0 + g.x * 0.5;
    float r = l + 0.5;
    v[0].p = float4(l, -1, 0, 1);
    v[1].p = float4(r, -1, 0, 1);
    v[2].p = float4(l, 1, 0, 1);
    v[3].p = float4(r, 1, 0, 1);
    t[0] = uint3(0, 1, 2);
    t[1] = uint3(1, 3, 2);
}
"#;
const MESH_PS: &str = "float4 main() : SV_Target { return float4(0, 1, 0, 1); }";

/// The PC shader compiler (`VCSTORE_PC_DXC`, else the newest Windows SDK's), for shader
/// model 6.5 programs FXC cannot compile.
fn dxc(src: &str, profile: &str) -> Option<Vec<u8>> {
    let exe = match std::env::var_os("VCSTORE_PC_DXC") {
        Some(p) => std::path::PathBuf::from(p),
        None => vcs_shader::emit::validator::Validator::default_path()?.with_file_name("dxc.exe"),
    };
    if !exe.exists() {
        return None;
    }
    let dir = std::env::temp_dir().join(format!("vcs-gpu-front-mesh-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let (hlsl, out) = (dir.join(format!("{profile}.hlsl")), dir.join(format!("{profile}.dxil")));
    std::fs::write(&hlsl, src).ok()?;
    let status = std::process::Command::new(exe)
        .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
        .arg(&out)
        .arg(&hlsl)
        .status()
        .ok()?;
    assert!(status.success(), "dxc failed for {profile}");
    std::fs::read(out).ok()
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

/// The pipeline-state stream of [`mesh_pipeline`].
#[repr(C)]
struct MeshStream {
    root: Sub<*mut std::ffi::c_void>,
    ms: Sub<D3D12_SHADER_BYTECODE>,
    ps: Sub<D3D12_SHADER_BYTECODE>,
    blend: Sub<D3D12_BLEND_DESC>,
    mask: Sub<u32>,
    raster: Sub<D3D12_RASTERIZER_DESC>,
    depth: Sub<D3D12_DEPTH_STENCIL_DESC>,
    targets: Sub<D3D12_RT_FORMAT_ARRAY>,
    samples: Sub<DXGI_SAMPLE_DESC>,
    topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
}

/// A mesh pipeline drawing [`MESH_MS`] in green into one RGBA8 target, with its root
/// signature; `None` where the device has no mesh shaders or no compiler is found.
fn mesh_pipeline(device: &ID3D12Device) -> Option<(ID3D12RootSignature, ID3D12PipelineState)> {
    let mut o7 = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    // SAFETY: a query into a struct of the size given.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS7,
            std::ptr::from_mut(&mut o7).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>() as u32,
        )
    }
    .is_ok();
    if !ok || o7.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
        eprintln!("no mesh shaders on this device; skipped");
        return None;
    }
    let (Some(ms), Some(ps)) = (dxc(MESH_MS, "ms_6_5"), dxc(MESH_PS, "ps_6_5")) else {
        eprintln!("no dxc.exe; skipped");
        return None;
    };
    // SAFETY: the root signature the mesh program carries.
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &ms) }.expect("root");
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    let raster = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_NONE,
        DepthClipEnable: true.into(),
        ..Default::default()
    };
    let mut targets = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
    targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let mut stream = MeshStream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, bytecode(&ms)),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, bytecode(&ps)),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, raster),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, D3D12_DEPTH_STENCIL_DESC::default()),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE),
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<MeshStream>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
    };
    let d2: ID3D12Device2 = device.cast().expect("device 2");
    // SAFETY: the stream holds whole subobjects pointing at live data.
    let pso: ID3D12PipelineState = unsafe { d2.CreatePipelineState(&raw const desc) }.expect("mesh pipeline");
    Some((root, pso))
}

/// What [`mesh_rig`] gives a test: the rig, the title memory, the commands' maker, the
/// target and its view, and the state of a mesh draw into it.
struct MeshRig {
    rig: Rig,
    memory: ID3D12Resource,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    rt: ID3D12Resource,
    view: TargetView,
    state: State,
}

/// The signature id of [`MeshRig`]'s title signature: one mesh dispatch, 12 bytes.
const MESH_SIG: SignatureId = SignatureId(17);

impl MeshRig {
    fn commands(&self, mesh_stage: bool) -> D3d12Commands<WithSignatures> {
        use crate::indirect::{Argument, Signature};
        let binding = crate::binding::Binding { stages: vec![crate::binding::StageBinding::default()], mesh: mesh_stage, ..Default::default() };
        D3d12Commands::new(WithSignatures {
            objects: Objects {
                memory: self.memory.clone(),
                root: Some(self.root.clone()),
                pipeline: Some(self.pso.clone()),
                binding: Some(std::sync::Arc::new(binding)),
            },
            device: self.rig.device.clone(),
            console: [(MESH_SIG, Signature { stride: 12, args: vec![Argument::DispatchMesh] })].into(),
            host: crate::indirect::HostSignatures::new(true),
            cpu: None,
        })
        .with_mesh(true)
    }

    /// Writes `words` into title memory on the card at `BASE + at` (the CPU never sees
    /// them, as with records the card wrote).
    fn put(&self, at: u64, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let upload = buffer(&self.rig.device, bytes.len() as u64, D3D12_HEAP_TYPE_UPLOAD).expect("upload");
        // SAFETY: an upload buffer of that size, mapped for the write only.
        unsafe {
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&raw mut p)).expect("map");
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
            upload.Unmap(0, None);
        }
        // SAFETY: an open list of ours.
        self.rig.run(|r| unsafe { r.list.CopyBufferRegion(&self.memory, at, &upload, 0, bytes.len() as u64) });
    }

    /// Clears the target, records `works` with `c` (each must record), and returns which
    /// of the target's four columns are green.
    fn draw(&self, c: &D3d12Commands<WithSignatures>, works: &[Work]) -> [bool; 4] {
        let clear = work(None, State::default(), Call::ClearTarget { view: self.view, color: [0.0; 4] });
        self.rig.run(|r| c.record(&self.rig.host, r, &clear, &[], &mut Vec::new()).expect("cleared"));
        self.rig.run(|r| {
            for w in works {
                c.record(&self.rig.host, r, w, &[], &mut Vec::new()).expect("recorded");
            }
        });
        self.columns()
    }

    fn columns(&self) -> [bool; 4] {
        let row = read_texture(&self.rig, &self.rt, 16, 16);
        let px = |x: usize| &row[4 * x..4 * x + 4];
        let col = |i: usize| {
            let on = px(4 * i) == [0, 255, 0, 255];
            assert!(on || px(4 * i) == [0, 0, 0, 0], "column {i}: {:?}", px(4 * i));
            on
        };
        [col(0), col(1), col(2), col(3)]
    }

    fn indirect(&self, at: u64) -> Work {
        work(Some(Bind::Graphics), self.state.clone(), Call::ExecuteIndirect { signature: MESH_SIG, max: 1, args: BASE + at, count: None })
    }
}

/// A rig for mesh draws, `None` where the device has no mesh shaders or no compiler is
/// found.
fn mesh_rig() -> Option<(MeshRig, std::sync::MutexGuard<'static, ()>)> {
    let (device, one) = device()?;
    let (root, pso) = mesh_pipeline(&device)?;
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let rt = texture(&device, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_RENDER_TARGET).expect("rt");
    rig.host.register(ResourceId(3), &rt, ResKind::Texture);
    let view = TargetView { sub: Subresource::new(3, 0), format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32 };
    let mut state = State::default();
    for c in [
        Call::SetPipeline(PipelineId(1)),
        Call::SetTargets { colors: vec![view], depth: None },
        Call::SetViewports(vec![Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]),
        Call::SetScissors(vec![Scissor { left: 0, top: 0, right: 16, bottom: 16 }]),
    ] {
        state.apply(&c);
    }
    Some((MeshRig { rig, memory, root, pso, rt, view, state }, one))
}

/// An indirect mesh dispatch (`VCSTORE_MESH_INDIRECT`): the title's 12-byte mesh
/// signature is made on the host, and its record, written on the card (the CPU never
/// sees it), runs under the bound mesh pipeline as the normalise pass made it: X groups,
/// Y and Z taken as 1 whatever they hold, nothing at all when X is past 65,535. Nothing
/// hangs (each list is waited for), the debug layer says nothing, and the card counts
/// the records it changed. The mesh signature under a pipeline with no mesh stage is
/// refused.
#[test]
fn indirect_mesh_records_are_made_safe_on_the_card() {
    let Some((m, _one)) = mesh_rig() else { return };
    let c = m.commands(true);

    // Two groups: the left half. (The pass, made now, reports the card's counts.)
    m.put(0x100, &[2, 1, 1]);
    assert_eq!(m.draw(&c, &[m.indirect(0x100)]), [true, true, false, false]);
    let before = crate::indirect::clamps();

    // Garbage in Y and Z: three groups all the same.
    m.put(0x100, &[3, 0xdead_beef, 7]);
    assert_eq!(m.draw(&c, &[m.indirect(0x100)]), [true, true, true, false], "Y and Z taken as 1");

    // X past the host's limit: nothing runs.
    m.put(0x100, &[70_000, 1, 1]);
    assert_eq!(m.draw(&c, &[m.indirect(0x100)]), [false; 4], "X past 65,535 zeroed");

    let after = crate::indirect::clamps();
    assert_eq!((after.records - before.records, after.passes - before.passes), (2, 2));
    if let (Some(a), Some(b)) = (after.card, before.card) {
        assert_eq!((a[0] - b[0], a[1] - b[1]), (1, 1), "the card counted the X it zeroed and the Y and Z it forced");
    }

    // A mesh dispatch under a pipeline with no mesh stage.
    let c = m.commands(false);
    let mut refused = None;
    m.rig.run(|r| refused = c.record(&m.rig.host, r, &m.indirect(0x100), &[], &mut Vec::new()).err());
    assert_eq!(refused, Some(Skip::Unsupported("a mesh dispatch under a pipeline with no mesh stage")));
}

/// The indirect mesh executions of one segment whose records no work before them writes
/// share one normalise pass, recorded before the first; each still reads its own
/// records. Run through the encoder as the recorder runs a segment (`begin`, then each
/// work with its index).
#[test]
fn a_segment_s_mesh_executions_share_one_pass() {
    use vcs_gpu_back::Encoder as _;
    let Some((m, _one)) = mesh_rig() else { return };
    let e = crate::FrontEncoder::new(m.commands(true));
    // One group, then two more groups past the limit (nothing), then two groups.
    m.put(0x100, &[1, 5, 5, 70_000, 1, 1, 2, 1, 1]);
    let clear = work(None, State::default(), Call::ClearTarget { view: m.view, color: [0.0; 4] });
    m.rig.run(|r| e.commands().record(&m.rig.host, r, &clear, &[], &mut Vec::new()).expect("cleared"));
    let segment = vcs_graph::SegmentId { submission: 1, position: 0, part: 0 };
    let words: Vec<Vec<u32>> = [0x100, 0x10c, 0x118]
        .iter()
        .map(|&at| {
            let w = m.indirect(at);
            Work::words(&w.state, w.bind, &w.op, &w.memory)
        })
        .collect();
    let encode_works: Vec<vcs_gpu_back::record::EncodeWork<'_>> = words
        .iter()
        .enumerate()
        .map(|(index, words)| vcs_gpu_back::record::EncodeWork { segment, queue: vcs_graph::Queue::GRAPHICS, index, words, accesses: &[] })
        .collect();
    let before = crate::indirect::clamps();
    m.rig.run(|r| {
        let ahead: Vec<_> = encode_works
            .iter()
            .map(|w| vcs_gpu_back::Ahead::Work(vcs_gpu_back::record::EncodeWork { words: w.words, ..*w }))
            .collect();
        assert!(e.plans());
        e.begin(&m.rig.host, r, &ahead);
        for w in &encode_works {
            e.encode(&m.rig.host, r, w, &mut vcs_gpu_back::MemUse::default());
        }
    });
    let after = crate::indirect::clamps();
    assert_eq!(e.counters().skipped, 0, "every execution recorded");
    assert_eq!((after.records - before.records, after.passes - before.passes), (3, 1), "one pass for the three");
    assert_eq!(m.columns(), [true, true, false, false], "the first's one group and the third's two");
}

/// A direct mesh dispatch draws its groups; the console's launch with fields of its own
/// runs only as a plain launch of the mesh program, and one with a payload is refused
/// with its reason.
#[test]
fn a_direct_mesh_dispatch_draws() {
    let Some((m, _one)) = mesh_rig() else { return };
    let c = m.commands(true);
    let direct = |op| work(Some(Bind::Graphics), m.state.clone(), op);
    assert_eq!(m.draw(&c, &[direct(Call::DispatchMesh { x: 3, y: 1, z: 1 })]), [true, true, true, false]);
    let plain = Call::DispatchMeshX { x: 1, flags: 0, args: 0, payload: 0 };
    assert_eq!(m.draw(&c, &[direct(plain)]), [true, false, false, false]);
    let payload = direct(Call::DispatchMeshX { x: 1, flags: 0, args: 0, payload: BASE });
    let mut refused = None;
    m.rig.run(|r| refused = c.record(&m.rig.host, r, &payload, &[], &mut Vec::new()).err());
    assert_eq!(refused, Some(Skip::Unsupported("a mesh launch with a payload")));
    let off = m.commands(true).with_mesh(false);
    let mut refused = None;
    m.rig.run(|r| refused = off.record(&m.rig.host, r, &direct(Call::DispatchMesh { x: 1, y: 1, z: 1 }), &[], &mut Vec::new()).err());
    assert_eq!(refused, Some(Skip::Unsupported("a mesh dispatch (VCSTORE_MESH_INDIRECT off)")));
}

/// Title memory written on the card at `BASE + at` (the CPU never sees it, as with
/// records the card wrote).
fn put_on_card(rig: &Rig, memory: &ID3D12Resource, at: u64, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let upload = buffer(&rig.device, bytes.len() as u64, D3D12_HEAP_TYPE_UPLOAD).expect("upload");
    // SAFETY: an upload buffer of that size, mapped for the write only.
    unsafe {
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&raw mut p)).expect("map");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
        upload.Unmap(0, None);
    }
    // SAFETY: an open list of ours.
    rig.run(|r| unsafe { r.list.CopyBufferRegion(memory, at, &upload, 0, bytes.len() as u64) });
}

/// The card's counts of the normalise pass, by reason (zeros where they cannot be read).
fn card_clamps() -> [u32; crate::indirect::CLAMP_WORDS] {
    crate::indirect::clamps().card.unwrap_or_default()
}

/// Indirect dispatches whose records hold garbage (a dimension past 65,535, or more
/// groups in all than the bound) run nothing: the card is not left spinning on them (each
/// list is waited for, the debug layer says nothing), and the card counts each record it
/// zeroed. A good record still runs its groups.
#[test]
fn garbage_indirect_dispatches_run_nothing_and_are_counted() {
    use crate::indirect::{Argument, Signature};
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
    let id = SignatureId(17);
    let commands = D3d12Commands::new(WithSignatures {
        objects: Objects { memory: memory.clone(), root: Some(root), pipeline: Some(pipeline), binding: None },
        device: device.clone(),
        console: [(id, Signature { stride: 16, args: vec![Argument::DispatchX] })].into(),
        host: crate::indirect::HostSignatures::default(),
        cpu: None,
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
    let w = work(Some(Bind::Compute), state, Call::ExecuteIndirect { signature: id, max: 1, args: BASE + 0x100, count: None });
    let words = |n: u64| {
        let b = rig.read_buffer(&memory, 0x200, n * 4);
        (0..n as usize).map(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())).collect::<Vec<_>>()
    };

    // A good record: one group of 64 (the pass, made now, reports the card's counts).
    put_on_card(&rig, &memory, 0x100, &[1, 1, 1, 0]);
    rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    assert_eq!(words(128)[63], 63 * 3 + 7);
    assert_eq!(words(128)[64], 0, "one group, no more");
    let before = card_clamps();

    // A big dispatch that is no fault: past 2^24 groups, it runs (the bound was 2^24).
    put_on_card(&rig, &memory, 0x100, &[1, 4097, 4096, 0]);
    rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    let unchanged = card_clamps();
    assert_eq!(unchanged[..6], before[..6], "past 2^24 groups ran: nothing zeroed");

    for garbage in [[0xdead_beef, 0xdead_beef, 0xdead_beef, 0], [65_536, 1, 1, 0], [65_535, 65_535, 65_535, 0]] {
        put_on_card(&rig, &memory, 0x100, &garbage);
        rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
        assert!(words(256)[64..].iter().all(|&v| v == 0), "{garbage:x?}: nothing ran");
    }
    let after = card_clamps();
    if crate::indirect::clamps().card.is_some() {
        assert_eq!((after[2] - before[2], after[3] - before[3]), (2, 1), "two dispatches past a dimension, one past the groups, counted on the card");
        assert_eq!(after[6..9], [65_535, 65_535, 65_535], "the last dispatch zeroed, as its record held it");
    }
}

/// A program in the translated shaders' binding scheme that reads its group id: user
/// data (`b0`) is the group offset (X, Y, Z), the title's root read-write view at slot 1
/// is `u0`. Group `i` (its id plus the offset) sets bit `i` of a bitmap from byte 16 and
/// counts itself at byte 0; a group off the X axis counts at byte 4.
const GROUPS_CS: &str = r#"
cbuffer U : register(b0) { uint3 offset; };
RWByteAddressBuffer o : register(u0);
[RootSignature("RootConstants(num32BitConstants=3, b0), UAV(u0)")]
[numthreads(1, 1, 1)]
void main(uint3 g : SV_GroupID) {
    uint3 i = g + offset;
    o.InterlockedOr(16 + (i.x / 32) * 4, 1u << (i.x % 32));
    o.InterlockedAdd(0, 1);
    if (i.y != 0 || i.z != 0) o.InterlockedAdd(4, 1);
}
"#;

/// Groups of the dispatches past the host's 65,535 per dimension (a title's indirect
/// dispatch was seen with this many in X).
const MANY_GROUPS: u32 = 115_200;

/// [`Objects`] whose pipeline runs [`GROUPS_CS`], with the binding of a translated one
/// (`translated`) or as a pipeline of the host's own.
fn groups_objects(device: &ID3D12Device, memory: &ID3D12Resource, translated: bool) -> Objects {
    use crate::binding::{RootView, StageBinding, UserWord, ViewKind, ViewUse, Word};
    let code = compile(GROUPS_CS, "main", "cs_5_1");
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
    let binding = crate::binding::Binding {
        stages: vec![StageBinding {
            user: Some((0, 3)),
            words: (0..3u8).map(|a| UserWord { index: u32::from(a), slot: 0, dword: u32::from(a), word: Word::GroupOffset { axis: a } }).collect(),
            views: vec![RootView { slot: 1, param: 1, kind: ViewKind::Uav, table: false, biased: false, use_: ViewUse::Title }],
            ..StageBinding::default()
        }],
        rects: false,
        mesh: false,
        whole_heap: false,
        by_address: false,
        name: String::new(),
    };
    Objects {
        memory: memory.clone(),
        root: Some(root),
        pipeline: Some(pipeline),
        binding: translated.then(|| std::sync::Arc::new(binding)),
    }
}

/// The compute state of a [`GROUPS_CS`] dispatch: its root view at `BASE + 0x200`.
fn groups_state() -> State {
    let mut state = State::default();
    for c in [
        Call::SetRootSignature { bind: Bind::Compute, root: RootSigId(1) },
        Call::SetPipeline(PipelineId(1)),
        Call::SetRoot { bind: Bind::Compute, slot: 1, value: RootValue::Uav(BASE + 0x200) },
    ] {
        state.apply(&c);
    }
    state
}

/// What [`GROUPS_CS`] wrote at `BASE + 0x200`: groups run, groups off the X axis, and
/// the groups below `n` whose bit is not set.
fn groups_run(rig: &Rig, memory: &ID3D12Resource, n: u32) -> (u32, u32, Vec<u32>) {
    let b = rig.read_buffer(memory, 0x200, 16 + u64::from(n.div_ceil(32)) * 4);
    let w = |i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    let missing = (0..n).filter(|&i| w(4 + i as usize / 32) & (1 << (i % 32)) == 0).collect();
    (w(0), w(1), missing)
}

/// A direct dispatch of 115,200 groups in X runs every group once: as two dispatches
/// (65,535 and 49,665 groups), the second told it starts at group 65,535. Under a
/// pipeline of the host's own (its programs' group ids are not known) it is skipped.
#[test]
fn a_dispatch_past_65535_groups_runs_every_group() {
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let op = Call::Dispatch { x: MANY_GROUPS, y: 1, z: 1 };
    let own = D3d12Commands::new(groups_objects(&device, &memory, false));
    let mut refused = None;
    rig.run(|r| refused = own.record(&rig.host, r, &work(Some(Bind::Compute), groups_state(), op.clone()), &[], &mut Vec::new()).err());
    assert_eq!(refused, Some(TOO_MANY_GROUPS));
    let commands = D3d12Commands::new(groups_objects(&device, &memory, true));
    rig.run(|r| commands.record(&rig.host, r, &work(Some(Bind::Compute), groups_state(), op.clone()), &[], &mut Vec::new()).expect("recorded"));
    let (run, stray, missing) = groups_run(&rig, &memory, MANY_GROUPS);
    assert_eq!(missing, [0u32; 0], "every group ran");
    assert_eq!((run, stray), (MANY_GROUPS, 0), "each group once, on the X axis");
}

/// An indirect dispatch whose record names 115,200 groups in X runs every group once: the
/// normalise pass zeroes the record and cuts it into two dispatches, which run after the
/// execution with their group offsets set by a command signature of their own. The card
/// counts the record cut, not zeroed.
#[test]
fn an_indirect_dispatch_past_65535_groups_runs_every_group() {
    use crate::indirect::{Argument, CUT_WORD, Signature};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let id = SignatureId(17);
    let commands = D3d12Commands::new(WithSignatures {
        objects: groups_objects(&device, &memory, true),
        device: device.clone(),
        console: [(id, Signature { stride: 16, args: vec![Argument::DispatchX] })].into(),
        host: crate::indirect::HostSignatures::default(),
        cpu: None,
    });
    put_on_card(&rig, &memory, 0x100, &[MANY_GROUPS, 1, 1, 0]);
    let before = card_clamps();
    let w = work(Some(Bind::Compute), groups_state(), Call::ExecuteIndirect { signature: id, max: 1, args: BASE + 0x100, count: None });
    rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    let (run, stray, missing) = groups_run(&rig, &memory, MANY_GROUPS);
    assert_eq!(missing, [0u32; 0], "every group ran");
    assert_eq!((run, stray), (MANY_GROUPS, 0), "each group once, on the X axis");
    let after = card_clamps();
    if crate::indirect::clamps().card.is_some() {
        assert_eq!(after[CUT_WORD] - before[CUT_WORD], 1, "the record counted as cut");
        assert_eq!(after[2], before[2], "not as zeroed");
    }
}

/// Indirect indexed draws: a count past the bound index buffer is cut to the indices it
/// holds from the first index (the triangle still draws), and garbage counts draw nothing,
/// with no hang. The card counts each reason.
#[test]
fn indexed_indirect_draws_stay_in_their_index_buffer() {
    use crate::indirect::{Argument, Signature};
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
    let id = SignatureId(18);
    let commands = D3d12Commands::new(WithSignatures {
        objects: Objects { memory: memory.clone(), root: Some(root), pipeline: Some(pipeline), binding: None },
        device: device.clone(),
        console: [(id, Signature { stride: 20, args: vec![Argument::DrawIndexed] })].into(),
        host: crate::indirect::HostSignatures::default(),
        cpu: None,
    });
    let rt = texture(&device, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_RENDER_TARGET).expect("rt");
    rig.host.register(ResourceId(3), &rt, ResKind::Texture);
    let view = TargetView { sub: Subresource::new(3, 0), format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32 };
    // Three 32-bit indices: one full-screen triangle.
    put_on_card(&rig, &memory, 0x300, &[0, 1, 2]);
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
        Call::SetIndexBuffer(Some(crate::stream::IndexBuffer { addr: BASE + 0x300, bytes: 12, format: 42 })),
        Call::SetTargets { colors: vec![view], depth: None },
        Call::SetViewports(vec![Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]),
        Call::SetScissors(vec![Scissor { left: 0, top: 0, right: 16, bottom: 16 }]),
    ] {
        state.apply(&c);
    }
    let w = work(Some(Bind::Graphics), state, Call::ExecuteIndirect { signature: id, max: 1, args: BASE + 0x100, count: None });
    let clear = work(None, State::default(), Call::ClearTarget { view, color: [0.0; 4] });
    let draw = |record: &[u32]| {
        put_on_card(&rig, &memory, 0x100, record);
        rig.run(|r| commands.record(&rig.host, r, &clear, &[], &mut Vec::new()).expect("cleared"));
        rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
        read_texture(&rig, &rt, 16, 16)[..4].to_vec()
    };

    // Three indices: the triangle (the pass, made now, reports the card's counts).
    assert_eq!(draw(&[3, 1, 0, 0, 0]), [0, 255, 0, 255]);
    let before = card_clamps();
    // Six indices from a buffer of three: cut to three, the triangle still drawn.
    assert_eq!(draw(&[6, 1, 0, 0, 0]), [0, 255, 0, 255]);
    // Garbage: cut to three, then three times that many instances is past the bound.
    assert_eq!(draw(&[0xdead_beef, 0xdead_beef, 0, 0, 0]), [0, 0, 0, 0], "nothing drawn");
    let after = card_clamps();
    if crate::indirect::clamps().card.is_some() {
        assert_eq!((after[5] - before[5], after[4] - before[4]), (2, 1), "two counts cut to the buffer, one draw zeroed");
        assert_eq!(after[9..11], [0xdead_beef, 0xdead_beef], "the last draw zeroed, as its record held it");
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
    rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    let pixels = read_texture(&rig, &rt, 16, 16);
    assert_eq!(&pixels[..4], &[0, 255, 0, 255]);
    assert_eq!(&pixels[256 * 8 + 4 * 8..256 * 8 + 4 * 8 + 4], &[0, 255, 0, 255]);
}

/// The [`Objects`] of [`a_sample_mask_that_keeps_no_sample_skips_its_draw`], noting the
/// masks the encoder asks for a pipeline under.
struct Asked {
    inner: Objects,
    masks: std::sync::Mutex<Vec<Option<u32>>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Asked {}
// SAFETY: as above.
unsafe impl Sync for Asked {}

impl HostObjects for Asked {
    fn pipeline(&self, id: PipelineId) -> Result<HostPipeline, Skip> {
        self.inner.pipeline(id)
    }
    fn pipeline_with_mask(&self, id: PipelineId, mask: Option<u32>) -> Result<HostPipeline, Skip> {
        self.masks.lock().unwrap().push(mask);
        self.inner.pipeline(id)
    }
    fn root_signature(&self, id: RootSigId) -> Option<ID3D12RootSignature> {
        self.inner.root_signature(id)
    }
    fn command_signature(&self, id: SignatureId) -> Result<(ID3D12CommandSignature, crate::indirect::Signature), Skip> {
        self.inner.command_signature(id)
    }
    fn locate(&self, addr: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        self.inner.locate(addr, len)
    }
    fn gpu_address(&self, addr: u64) -> Option<u64> {
        self.inner.gpu_address(addr)
    }
    fn table(&self, bind: Bind, slot: u32, handle: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        self.inner.table(bind, slot, handle)
    }
}

/// A draw under a list sample mask that keeps no sample of its one-sample target is
/// skipped with its own reason and writes nothing; one that keeps sample 0 draws. Each
/// mask asks for its own host pipeline (D3D12 takes the mask with the pipeline).
#[test]
fn a_sample_mask_that_keeps_no_sample_skips_its_draw() {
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
    let objects = Asked {
        inner: Objects { memory, root: Some(root), pipeline: Some(pipeline), binding: None },
        masks: std::sync::Mutex::new(Vec::new()),
    };
    let commands = D3d12Commands::new(objects);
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
    // A known clear first: the skipped draw may change nothing.
    let clear = work(None, State::default(), Call::ClearTarget { view, color: [0.0, 0.0, 0.0, 0.0] });
    rig.run(|r| commands.record(&rig.host, r, &clear, &[], &mut Vec::new()).expect("cleared"));
    let draw = |state: &State| {
        let w = work(Some(Bind::Graphics), state.clone(), Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 });
        let mut out = Ok(());
        rig.run(|r| out = commands.record(&rig.host, r, &w, &[], &mut Vec::new()));
        out
    };
    // The upper sixteen samples: sample 0 of the one-sample target is clear, so nothing is
    // drawn, and the pipeline is asked for under that mask.
    state.apply(&Call::SetSampleMask(0xffff_0000));
    assert_eq!(
        draw(&state),
        Err(Skip::Unsupported("a sample mask that keeps none of the target's samples"))
    );
    let pixels = read_texture(&rig, &rt, 16, 16);
    assert_eq!(&pixels[..4], &[0, 0, 0, 0], "a mask clearing every sample draws nothing");
    // Masks that keep sample 0 draw; each is asked for by itself.
    for mask in [1, 3] {
        state.apply(&Call::SetSampleMask(mask));
        draw(&state).expect("drawn");
    }
    let pixels = read_texture(&rig, &rt, 16, 16);
    assert_eq!(&pixels[..4], &[0, 255, 0, 255]);
    // The mask that kept nothing asked for no pipeline at all: its draws never reach one,
    // and no do-nothing pipeline is made. Each mask that does asks for its own.
    assert_eq!(
        *commands.objects().masks.lock().unwrap(),
        vec![Some(1), Some(3)],
        "two masks, two host pipelines"
    );
}

/// The pipeline-state stream of [`a_draw_passes_only_within_its_depth_bounds`]: [`VS`]
/// into one RGBA8 target over a D32 depth target, the depth test off and the depth
/// bounds test on.
#[repr(C)]
struct BoundsStream {
    root: Sub<*mut std::ffi::c_void>,
    vs: Sub<D3D12_SHADER_BYTECODE>,
    ps: Sub<D3D12_SHADER_BYTECODE>,
    blend: Sub<D3D12_BLEND_DESC>,
    mask: Sub<u32>,
    raster: Sub<D3D12_RASTERIZER_DESC>,
    depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
    targets: Sub<D3D12_RT_FORMAT_ARRAY>,
    dsv: Sub<DXGI_FORMAT>,
    samples: Sub<DXGI_SAMPLE_DESC>,
    topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
}

/// A depth target the host's depth views accept: D32, depth-stencil only.
fn depth_texture(device: &ID3D12Device, w: u32, h: u32) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_D32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain resource creation.
    unsafe {
        device.CreateCommittedResource(&raw const props, D3D12_HEAP_FLAG_NONE, &raw const desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, None, &raw mut out)
    }
    .expect("depth target");
    out.expect("depth target")
}

/// A full-screen draw under a pipeline with the depth bounds test, over a depth target
/// holding 0.5: with bounds that leave 0.5 out the target is untouched; with bounds that
/// hold it, the draw fills it. The bounds are list state the draw's work carries.
#[test]
fn a_draw_passes_only_within_its_depth_bounds() {
    let Some((device, _one)) = device() else { return };
    let mut o2 = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
    // SAFETY: a query into a struct of the size given.
    let ok = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS2, std::ptr::from_mut(&mut o2).cast(), size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS2>() as u32)
    }
    .is_ok();
    if !ok || !o2.DepthBoundsTestSupported.as_bool() {
        eprintln!("no depth bounds test on this device; skipped");
        return;
    }
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let vs = compile(VS, "vs", "vs_5_1");
    let ps = compile(VS, "ps", "ps_5_1");
    // SAFETY: the shader's own root signature.
    let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &vs) }.expect("root");
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    let raster = D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE_SOLID, CullMode: D3D12_CULL_MODE_NONE, DepthClipEnable: true.into(), ..Default::default() };
    let mut targets = D3D12_RT_FORMAT_ARRAY { NumRenderTargets: 1, ..Default::default() };
    targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let depth = D3D12_DEPTH_STENCIL_DESC1 { DepthEnable: false.into(), DepthBoundsTestEnable: true.into(), ..Default::default() };
    let mut stream = BoundsStream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, bytecode(&vs)),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, bytecode(&ps)),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, blend),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, u32::MAX),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, raster),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, DXGI_FORMAT_D32_FLOAT),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE),
    };
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<BoundsStream>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
    };
    let d2: ID3D12Device2 = device.cast().expect("device 2");
    // SAFETY: the stream holds whole subobjects pointing at live data.
    let pipeline: ID3D12PipelineState = unsafe { d2.CreatePipelineState(&raw const desc) }.expect("pipeline");
    let commands = D3d12Commands::new(Objects { memory, root: Some(root), pipeline: Some(pipeline), binding: None });
    let rt = texture(&device, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_RENDER_TARGET).expect("rt");
    let ds = depth_texture(&device, 16, 16);
    rig.host.register(ResourceId(3), &rt, ResKind::Texture);
    rig.host.register(ResourceId(4), &ds, ResKind::Texture);
    let view = TargetView { sub: Subresource::new(3, 0), format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32 };
    let dview = TargetView { sub: Subresource::new(4, 0), format: 0 };
    let rec = |w: Work| rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    rec(work(None, State::default(), Call::ClearTarget { view, color: [0.0; 4] }));
    rec(work(None, State::default(), Call::ClearDepth { view: dview, flags: crate::stream::CLEAR_DEPTH, depth: 0.5, stencil: 0 }));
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
        Call::SetTargets { colors: vec![view], depth: Some(DepthView { view: dview, read_only: false }) },
        Call::SetViewports(vec![Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]),
        Call::SetScissors(vec![Scissor { left: 0, top: 0, right: 16, bottom: 16 }]),
        Call::SetDepthBounds([0.6, 1.0]),
    ] {
        state.apply(&c);
    }
    let draw = Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 };
    rec(work(Some(Bind::Graphics), state.clone(), draw.clone()));
    let pixels = read_texture(&rig, &rt, 16, 16);
    assert_eq!(&pixels[256 * 8 + 4 * 8..256 * 8 + 4 * 8 + 4], &[0, 0, 0, 0], "a depth of 0.5 outside [0.6, 1] is not drawn");
    state.apply(&Call::SetDepthBounds([0.4, 0.6]));
    rec(work(Some(Bind::Graphics), state, draw));
    let pixels = read_texture(&rig, &rt, 16, 16);
    assert_eq!(&pixels[256 * 8 + 4 * 8..256 * 8 + 4 * 8 + 4], &[0, 255, 0, 255], "a depth of 0.5 inside [0.4, 0.6] is drawn");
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
        layout: 0,
        address: 0,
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
            commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded");
        });
    }
}

/// A clear of both aspects of a depth/stencil target transitions both D3D12 planes before
/// `ClearDepthStencilView`, under either barrier model.
fn clear_depth_stencil_with_barriers(force_legacy: bool, debug: bool) {
    use std::sync::Arc;

    use crate::build;
    use crate::encode::FrontEncoder;
    use crate::objects::FakeObjects;
    use crate::stream;
    use vcs_gpu_back::fake::FakeBridge;
    use vcs_gpu_back::resources::{TitleResourceDesc, TitleResources};
    use vcs_gpu_back::{Backend, BackendConfig, Recorder};
    use vcs_graph::fake::FakeMemory;
    use vcs_graph::{Command, Config, Frame, Queue, Runner, State};
    use vcs_mem::Span;

    let Some((device, _one)) = device_with_debug(debug) else {
        return;
    };
    let id = ResourceId(31);
    let host = Arc::new(D3d12Host::new(&device, force_legacy).expect("host"));
    host.created(
        id,
        &TitleResourceDesc {
            dimension: 3,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_D24_UNORM_S8_UINT.0 as u32,
            sample_count: 1,
            flags: 0x2,
            layout: 0,
            address: 0x10_0000,
        },
    )
    .expect("depth/stencil resource");

    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let encoder = FrontEncoder::new(D3d12Commands::new(Objects {
        memory,
        root: None,
        pipeline: None,
        binding: None,
    }));
    let stats = encoder.stats();
    let waits = Arc::new(FakeMemory::default());
    let backend = Backend::new(
        Arc::clone(&host),
        Arc::new(FakeBridge::new(Arc::clone(&waits))),
        BackendConfig::default(),
    );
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
    runner.declare(id, 2, State::COMMON);

    let view = TargetView {
        sub: Subresource::new(id.0, 0),
        format: DXGI_FORMAT_D24_UNORM_S8_UINT.0 as u32,
    };
    let call = Call::ClearDepth {
        view,
        flags: stream::CLEAR_DEPTH | stream::CLEAR_STENCIL,
        depth: 1.0,
        stencil: 0,
    };
    let mut calls = Vec::new();
    stream::put(&mut calls, &call);
    let objects = FakeObjects::new();
    objects.resource_with_planes(
        id.0,
        Span::new(0x10_0000, 0x10_1000),
        ResKind::Texture,
        2,
        1,
    );
    let built = build::build(&calls, &objects);
    let Command::Work { accesses, .. } = &built.list[0] else {
        panic!("the depth/stencil clear is a work");
    };
    assert_eq!(
        accesses,
        &[
            vcs_graph::Access::new(Subresource::new(id.0, 0), State::DEPTH_WRITE),
            vcs_graph::Access::new(Subresource::new(id.0, 1), State::DEPTH_WRITE),
        ]
    );

    let lists = [built.list];
    let mut frame = Frame::new();
    frame.execute(Queue::GRAPHICS, &lists);
    let report = runner.run_frame(&frame);
    assert!(report.stuck.is_none() && report.refused.is_none());
    runner.queues_mut().flush_all();
    let lander = runner.queues().lander();
    assert!(
        lander.wait_landed(lander.last(), Duration::from_secs(10)),
        "the clear ran"
    );
    let counters = runner.queues().counters();
    assert_eq!(
        counters.errors,
        0,
        "{counters:?}: {:?}",
        runner.queues().last_error()
    );
    assert_eq!(stats.counters().recorded, 1, "the DSV clear was recorded");
    if debug {
        assert!(
            host.debug_errors().is_empty(),
            "debug layer: {:#?}",
            host.debug_errors()
        );
    }
}

#[test]
fn device_clears_both_depth_stencil_planes_with_enhanced_barriers() {
    clear_depth_stencil_with_barriers(false, true);
}

#[test]
fn device_clears_both_depth_stencil_planes_with_legacy_barriers() {
    clear_depth_stencil_with_barriers(true, true);
}

#[test]
fn device_clears_both_depth_stencil_planes_with_enhanced_barriers_without_debug_layer() {
    clear_depth_stencil_with_barriers(false, false);
}

#[test]
fn device_clears_both_depth_stencil_planes_with_legacy_barriers_without_debug_layer() {
    clear_depth_stencil_with_barriers(true, false);
}

/// A work as it reaches the encoder in a run: the title's calls written into a list's
/// stream, decoded, gathered into the work's state, and read back from its words.
fn from_stream(calls: &[Call], bind: Bind, op: &Call) -> Work {
    let mut stream = Vec::new();
    for c in calls {
        crate::stream::put(&mut stream, c);
    }
    let decoded = crate::stream::decode(&stream).unwrap_or_else(|_| panic!("the stream decodes"));
    let mut state = State::default();
    for (_, c) in &decoded.calls {
        state.apply(c);
    }
    Work::read(&Work::words(&state, Some(bind), op, &Footprint::default())).expect("the work reads back")
}

/// A compute program as the console's compiler hands it over (registers, code,
/// metadata): one wave32 thread that stores the two root constants in s2-s3 at bytes 0
/// and 4 of the root read-write view whose address is in s0-s1.
fn console_store_program() -> Vec<u8> {
    let code: [u32; 12] = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0301, // s_mov_b32 s5, s1
        0xBE86_03C1, // s_mov_b32 s6, -1
        0xBE87_03FF, // s_mov_b32 s7, (a raw buffer's last word)
        0x1101_4FAC,
        0x7E02_0202, // v_mov_b32 v1, s2
        0x7E04_0203, // v_mov_b32 v2, s3
        0xE070_0000, // buffer_store_dword v1, off, s[4:7], 0
        0x8001_0100,
        0xE070_0004, // buffer_store_dword v2, off, s[4:7], 0 offset:4
        0x8001_0200,
        0xBF81_0000, // s_endpgm
    ];
    let code: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    // Registers: one thread, wave32, four user registers.
    let mut packet = vec![0u8; 0x1c];
    packet[0x0c..0x0e].copy_from_slice(&1u16.to_le_bytes());
    packet[0x0e..0x10].copy_from_slice(&1u16.to_le_bytes());
    packet[0x10..0x12].copy_from_slice(&1u16.to_le_bytes());
    packet[0x12..0x14].copy_from_slice(&(1u16 << 4).to_le_bytes());
    packet[0x18..0x1c].copy_from_slice(&(4u32 << 1).to_le_bytes());
    // Metadata (version 3): a root read-write view at root parameter 0 (s0-s1), two
    // root constants at parameter 1 (s2-s3).
    let record = |kind: u8, root: u8, dwords: u8, user: u8, slot: u8| {
        let mut r = [0u8; 32];
        r[0] = 0x41;
        r[4] = kind;
        r[5] = root;
        r[16..20].copy_from_slice(&4u32.to_le_bytes());
        r[20] = dwords;
        r[21] = user;
        r[22] = slot;
        r[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        r
    };
    let mut meta = vec![0u8; 0x38];
    meta[0] = 3;
    meta.extend(record(3, 1, 4, 0, 0));
    meta.extend(record(2, 0, 2, 2, 1));
    let mut end = [0u8; 32];
    end[0] = 0x43;
    meta.extend(end);
    let size = (meta.len() - 0x14) as u32;
    meta[4..8].copy_from_slice(&size.to_le_bytes());
    vcs_shader::loose_compute(&packet, &code, &meta).expect("a container")
}

/// Where the translator's own test host's root signature takes the arguments: user
/// data of each stage at its own parameter (in stage order), root views after them as
/// root descriptors, by slot then kind (`vcs_shader::emit::host::Host::root_signature_for`).
fn test_host_binding(stages: &[&vcs_shader::emit::HostShader]) -> crate::binding::Binding {
    use crate::binding::{Binding, RootView, StageBinding, UserWord, ViewKind, ViewUse, Word};
    let mut views: Vec<(u8, u8)> = stages
        .iter()
        .flat_map(|s| {
            s.root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(s.root_srvs.iter().map(|&r| (r, 1)))
                .chain(s.root_uavs.iter().map(|&r| (r, 2)))
        })
        .collect();
    views.sort_unstable();
    views.dedup();
    let first_view = stages.len() as u32;
    Binding {
        stages: stages
            .iter()
            .enumerate()
            .map(|(i, s)| StageBinding {
                user: Some((i as u32, s.user_data_dwords().max(1))),
                words: s
                    .user_data
                    .iter()
                    .map(|u| UserWord {
                        index: u.index,
                        slot: u32::from(u.slot),
                        dword: u.dword,
                        word: match u.root {
                            vcs_shader::RootType::Constants => Word::Constant,
                            vcs_shader::RootType::Table => Word::Table,
                            _ => Word::Zero,
                        },
                    })
                    .collect(),
                views: views
                    .iter()
                    .enumerate()
                    .filter(|(_, (slot, kind))| match kind {
                        0 => s.root_cbvs.contains(slot),
                        1 => s.root_srvs.contains(slot),
                        _ => s.root_uavs.contains(slot),
                    })
                    .map(|(n, &(slot, kind))| RootView {
                        slot: u32::from(slot),
                        param: first_view + n as u32,
                        kind: [ViewKind::Cbv, ViewKind::Srv, ViewKind::Uav][usize::from(kind)],
                        table: false,
                        biased: false,
                        use_: ViewUse::Title,
                    })
                    .collect(),
                table_uavs: Vec::new(),
                tables: Vec::new(),
                picks: Vec::new(),
            })
            .collect(),
        rects: false,
        mesh: false,
        whole_heap: false,
        by_address: false,
        name: String::new(),
    }
}

/// A dispatch of a translated console program, from the title's calls in a list's
/// stream: its root constants reach the program's user data and its root read-write
/// view the card's copy of title memory, where the program writes them.
#[test]
fn a_translated_dispatch_writes_title_memory_through_a_root_uav() {
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let cs = vcs_shader::emit::translate(&console_store_program()).expect("the program translates");
    assert_eq!(cs.root_uavs, [0], "parameter 0 is a root read-write view");
    let host = vcs_shader::emit::host::Host { device: device.clone() };
    let (root, pipeline) = host.compute_pipeline(&cs).expect("a host pipeline");
    let commands = D3d12Commands::new(Objects {
        memory: memory.clone(),
        root: Some(root),
        pipeline: Some(pipeline),
        binding: Some(std::sync::Arc::new(test_host_binding(&[&cs]))),
    });
    let w = from_stream(
        &[
            Call::SetPipeline(PipelineId(9)),
            Call::SetRoot { bind: Bind::Compute, slot: 0, value: RootValue::Uav(BASE + 0x300) },
            Call::SetRoot { bind: Bind::Compute, slot: 1, value: RootValue::Constants { offset: 1, values: vec![0xB0B0_0002] } },
            Call::SetRoot { bind: Bind::Compute, slot: 1, value: RootValue::Constants { offset: 0, values: vec![0xA0A0_0001] } },
            // Graphics arguments do not reach a dispatch.
            Call::SetRoot { bind: Bind::Graphics, slot: 1, value: RootValue::Constants { offset: 0, values: vec![7, 7] } },
        ],
        Bind::Compute,
        &Call::Dispatch { x: 1, y: 1, z: 1 },
    );
    rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    let bytes = rig.read_buffer(&memory, 0x300, 8);
    assert_eq!(&bytes[..4], &0xA0A0_0001u32.to_le_bytes());
    assert_eq!(&bytes[4..], &0xB0B0_0002u32.to_le_bytes());
}

/// A pixel stage in the translated shaders' binding scheme: its colour is user data
/// (`b0` in space 0), dwords 0-3 of the title's root constants at parameter 2.
const USER_PS: &str = r"
cbuffer UserData : register(b0, space0) { uint4 colour; };
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 ps() : SV_Target { return asfloat(colour); }
";

/// A draw from the title's calls in a list's stream, into the host copy of a render
/// target the title made: the pipeline's own root signature (user data per stage, as
/// translated shaders take it), the title's root constants put where the pixel stage
/// reads them, the target, viewport and scissor; the colour lands in the title's target.
#[test]
fn a_draw_with_user_data_fills_a_title_render_target() {
    use vcs_gpu_back::{TitleResourceDesc, TitleResources};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    // The stages as the translator describes them: the vertex stage reads no user data,
    // the pixel stage four dwords of root parameter 2.
    let stage = |stage, words: u32| vcs_shader::emit::HostShader {
        stage,
        dxil: Vec::new(),
        user_data: (0..words)
            .map(|i| vcs_shader::emit::UserData { index: i, slot: 2, root: vcs_shader::RootType::Constants, dword: i })
            .collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        ray_queries: vcs_shader::emit::RayQueries::default(),
    };
    let (vs_s, ps_s) = (stage(vcs_shader::HwStage::Vs, 0), stage(vcs_shader::HwStage::Ps, 4));
    let host = vcs_shader::emit::host::Host { device: device.clone() };
    let root = host
        .root_signature_for(&[(&vs_s, D3D12_SHADER_VISIBILITY_VERTEX), (&ps_s, D3D12_SHADER_VISIBILITY_PIXEL)])
        .expect("root signature");
    let vs = compile(USER_PS, "vs", "vs_5_1");
    let ps = compile(USER_PS, "ps", "ps_5_1");
    // SAFETY: plain object creation; the root signature outlives the call.
    let pipeline = unsafe {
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
        device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&raw const desc).expect("pipeline")
    };
    let commands = D3d12Commands::new(Objects {
        memory,
        root: Some(root),
        pipeline: Some(pipeline),
        binding: Some(std::sync::Arc::new(test_host_binding(&[&vs_s, &ps_s]))),
    });
    // The title's render target, as the device layer tells the host of it.
    let id = 21;
    rig.host
        .created(
            ResourceId(id),
            &TitleResourceDesc {
                dimension: 3,
                width: 16,
                height: 16,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
                sample_count: 1,
                flags: 0x1,
                layout: 0,
                address: 0,
            },
        )
        .expect("made");
    let rt = rig.host.resource(ResourceId(id)).expect("registered");
    let view = TargetView { sub: Subresource::new(id, 0), format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32 };
    let w = from_stream(
        &[
            Call::SetPipeline(PipelineId(3)),
            Call::SetRoot {
                bind: Bind::Graphics,
                slot: 2,
                value: RootValue::Constants { offset: 0, values: [0.0f32, 1.0, 1.0, 1.0].map(f32::to_bits).to_vec() },
            },
            Call::SetTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32),
            Call::SetTargets { colors: vec![view], depth: None },
            Call::SetViewports(vec![Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }]),
            Call::SetScissors(vec![Scissor { left: 0, top: 0, right: 16, bottom: 16 }]),
        ],
        Bind::Graphics,
        &Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 },
    );
    rig.run(|r| {
        // The graph's barrier from the common state the title's resources start in.
        // SAFETY: an open list of ours; the resource is live.
        unsafe { r.list.ResourceBarrier(&[transition(&rt, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]) };
        commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded");
    });
    let pixels = read_texture(&rig, &rt, 16, 16);
    assert_eq!(&pixels[..4], &[0, 255, 255, 255]);
    assert_eq!(&pixels[256 * 12 + 4 * 12..256 * 12 + 4 * 12 + 4], &[0, 255, 255, 255]);
}

/// A work whose pipeline the host does not have, whose root view has no card copy, or
/// whose root view the title did not set, is skipped with its reason.
#[test]
fn works_the_host_cannot_bind_yet_are_skipped_with_their_reason() {
    use crate::binding::{Binding, RootView, StageBinding, ViewKind, ViewUse};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    let none = D3d12Commands::new(Objects { memory: memory.clone(), root: None, pipeline: None, binding: None });
    let dispatch = |calls: &[Call]| from_stream(calls, Bind::Compute, &Call::Dispatch { x: 1, y: 1, z: 1 });
    let code = compile(CS, "main", "cs_5_1");
    // SAFETY: plain object creation from the shader's own root signature.
    let (root, pipeline) = unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: bytecode(&code),
            ..Default::default()
        };
        (root, device.CreateComputePipelineState::<ID3D12PipelineState>(&raw const desc).expect("pipeline"))
    };
    let binding = Binding {
        stages: vec![StageBinding {
            user: Some((0, 1)),
            words: Vec::new(),
            views: vec![RootView { slot: 3, param: 1, kind: ViewKind::Uav, table: false, biased: false, use_: ViewUse::Title }],
            table_uavs: Vec::new(),
            tables: Vec::new(),
            picks: Vec::new(),
        }],
        rects: false,
        mesh: false,
        whole_heap: false,
        by_address: false,
        name: String::new(),
    };
    let some = D3d12Commands::new(Objects {
        memory,
        root: Some(root),
        pipeline: Some(pipeline),
        binding: Some(std::sync::Arc::new(binding)),
    });
    let mut rec = rig.host.open(HostKind::Direct).expect("open");
    let pipeline_only = [Call::SetPipeline(PipelineId(1))];
    assert_eq!(none.record(&rig.host, &mut rec, &dispatch(&pipeline_only), &[], &mut Vec::new()), Err(Skip::Missing("pipeline")));
    let outside = [
        Call::SetPipeline(PipelineId(1)),
        Call::SetRoot { bind: Bind::Compute, slot: 3, value: RootValue::Uav(BASE + LEN + 64) },
    ];
    assert_eq!(some.record(&rig.host, &mut rec, &dispatch(&outside), &[], &mut Vec::new()), Err(NO_CARD_COPY));
    assert_eq!(
        some.record(&rig.host, &mut rec, &dispatch(&pipeline_only), &[], &mut Vec::new()),
        Err(Skip::Missing("a root view the shader reads (not set)"))
    );
    drop(rig.host.close(rec).expect("close"));
}

/// A program that takes a table entry's buffer address as a pointer, in the translated
/// shaders' binding scheme: the address in user data (b0, two dwords), title memory by
/// address through a root view at `BASE` (t0), the word read there stored at u0 with the
/// high half.
const VIEW_ADDRESS_CS: &str = r#"
cbuffer UserData : register(b0) { uint lo; uint hi; };
ByteAddressBuffer m : register(t0);
RWByteAddressBuffer o : register(u0);
[RootSignature("RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)")]
[numthreads(1, 1, 1)]
void main() { o.Store2(0, uint2(m.Load(lo - 0x100000), hi)); }
"#;

/// The address of a buffer view in a descriptor table, which a program reads through
/// (`vcs_shader::emit::USER_VIEW_ADDRESS`), is filled from the descriptor the title's
/// heap holds at the entry: its 48-bit address, not the stride above it. Before, every
/// work under such a program was skipped ("the address of a view in a descriptor
/// table").
#[test]
fn a_program_reads_through_the_address_of_a_table_entry() {
    use crate::binding::{Binding, RootView, StageBinding, UserWord, ViewKind, ViewUse, Word};
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let memory = buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory");
    put_on_card(&rig, &memory, 0x400, &[0xC0DE_1234]);
    let code = compile(VIEW_ADDRESS_CS, "main", "cs_5_1");
    // SAFETY: plain object creation from the shader's own root signature.
    let (root, pipeline) = unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: bytecode(&code),
            ..Default::default()
        };
        (root, device.CreateComputePipelineState::<ID3D12PipelineState>(&raw const desc).expect("pipeline"))
    };
    // The address of entry 1 (dword 8) of the table at root parameter 2.
    let address = |index, high| UserWord { index, slot: 2, dword: 8, word: Word::ViewAddress { high } };
    let view = |slot, param, kind| RootView { slot, param, kind, table: false, biased: false, use_: ViewUse::Title };
    let binding = Binding {
        stages: vec![StageBinding {
            user: Some((0, 2)),
            words: vec![address(0, false), address(1, true)],
            views: vec![view(0, 1, ViewKind::Srv), view(1, 2, ViewKind::Uav)],
            table_uavs: Vec::new(),
            tables: Vec::new(),
            picks: Vec::new(),
        }],
        rects: false,
        mesh: false,
        whole_heap: false,
        by_address: false,
        name: String::new(),
    };
    // The title's view heap as the CPU sees it: entry 0 null, entry 1 a raw buffer view
    // of 64 bytes at `BASE + 0x400`, stride 16 above its address.
    let heap_at: u64 = 0x8000_0000;
    let mut heap = vec![0u8; 64];
    for (k, w) in [(BASE + 0x400) as u32, 16 << 16, 64, 3 << 28].iter().enumerate() {
        heap[32 + 4 * k..36 + 4 * k].copy_from_slice(&w.to_le_bytes());
    }
    let commands = D3d12Commands::new(WithSignatures {
        objects: Objects { memory: memory.clone(), root: Some(root), pipeline: Some(pipeline), binding: Some(std::sync::Arc::new(binding)) },
        device: device.clone(),
        console: std::collections::HashMap::new(),
        host: crate::indirect::HostSignatures::default(),
        cpu: Some((heap_at, heap)),
    });
    let w = from_stream(
        &[
            Call::SetPipeline(PipelineId(1)),
            Call::SetRoot { bind: Bind::Compute, slot: 0, value: RootValue::Srv(BASE) },
            Call::SetRoot { bind: Bind::Compute, slot: 1, value: RootValue::Uav(BASE + 0x200) },
            Call::SetRoot { bind: Bind::Compute, slot: 2, value: RootValue::Table(heap_at) },
        ],
        Bind::Compute,
        &Call::Dispatch { x: 1, y: 1, z: 1 },
    );
    rig.run(|r| commands.record(&rig.host, r, &w, &[], &mut Vec::new()).expect("recorded"));
    let bytes = rig.read_buffer(&memory, 0x200, 8);
    assert_eq!(&bytes[..4], &0xC0DE_1234u32.to_le_bytes(), "the word at the entry's address");
    assert_eq!(&bytes[4..], &[0; 4], "the address's high half, without the stride");
}

/// The console program of the dispatch test translates (no device needed): its root
/// read-write view is a host root view, its constants two dwords of user data.
#[test]
fn the_console_store_program_translates() {
    let cs = vcs_shader::emit::translate(&console_store_program()).expect("the program translates");
    assert_eq!(cs.root_uavs, [0]);
    let words: Vec<_> = cs.user_data.iter().map(|u| (u.slot, u.dword, u.root)).collect();
    assert!(words.contains(&(1, 0, vcs_shader::RootType::Constants)), "{words:?}");
    assert!(words.contains(&(1, 1, vcs_shader::RootType::Constants)), "{words:?}");
}

/// A present's composition: a 32 x 32 plane, red on its left half and green on its
/// right, drawn scaled into a 16 x 16 output (the title's size is not the window's); the
/// output, cleared first, shows both halves.
#[test]
fn a_composition_draws_its_plane_scaled_into_the_output() {
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    let plane = texture(&device, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COMMON).expect("plane");
    let output = texture(&device, 16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_RENDER_TARGET).expect("output");
    rig.host.register(ResourceId(1), &plane, ResKind::Texture);
    rig.host.set_output(Some(output.clone()));
    let commands = D3d12Commands::new(Objects {
        memory: buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory"),
        root: None,
        pipeline: None,
        binding: None,
    });
    // Green, then the left half red, straight on the host copy; then read by shaders.
    rig.run(|r| {
        let mut heap = ViewHeap::new(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1).expect("rtv heap");
        let rtv = heap.take();
        let half = windows::Win32::Foundation::RECT { left: 0, top: 0, right: 16, bottom: 32 };
        rig.host.barriers(r, &[plane_to(&rig, vcs_graph::State::COMMON, vcs_graph::State::RENDER_TARGET)]);
        // SAFETY: an open list of ours; the plane is a render target.
        unsafe {
            device.CreateRenderTargetView(&plane, None, rtv);
            r.list.ClearRenderTargetView(rtv, &[0.0, 1.0, 0.0, 1.0], None);
            r.list.ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], Some(&[half]));
        }
        rig.host.barriers(r, &[plane_to(&rig, vcs_graph::State::RENDER_TARGET, vcs_graph::State::SHADER_RESOURCE)]);
    });
    let planes = [vcs_graph::Plane {
        sub: Subresource::new(1, 0),
        source: vcs_graph::Rect { left: 0, top: 0, right: 32, bottom: 32 },
        placement: vcs_graph::Placement::FULL,
        scaling: vcs_graph::Scaling::Default,
        token: 0,
    }];
    // Nine compositions: the first's read-backs of the plane and the output (as the
    // graph leaves a plane: a shader resource) are read at the ninth; the debug layer
    // says nothing of their barriers.
    for _ in 0..9 {
        rig.run(|r| HostCommands::compose(&commands, &rig.host, r, vcs_graph::Queue::GRAPHICS, &planes));
    }
    let row = read_texture(&rig, &output, 16, 16);
    assert_eq!(&row[..4], &[255, 0, 0, 255], "the left half: red");
    assert_eq!(&row[15 * 4..16 * 4], &[0, 255, 0, 255], "the right half: green");
    let errors = rig.host.debug_errors();
    assert!(errors.is_empty(), "debug layer: {errors:#?}");
}

/// The composition through the real presentation and capture: a red plane composed
/// into the swap chain's output, presented, and the frame captured as the run's captures
/// are (from the output, on the presenting list) is red, not the black the output was
/// cleared to.
#[test]
fn a_composed_plane_is_what_the_capture_shows() {
    use std::sync::{Arc, Mutex};

    use vcs_gpu_back::d3d12::{CaptureSink, Readback, SwapChain};
    use vcs_gpu_back::{PresentOutcome, Presenter};
    use windows::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW};
    struct Keep(Arc<Mutex<Vec<Readback>>>);
    impl CaptureSink for Keep {
        fn wanted(&mut self) -> bool {
            true
        }
        fn taken(&mut self, r: Readback) {
            self.0.lock().unwrap().push(r);
        }
    }
    let Some((device, _one)) = device() else { return };
    let rig = Rig::new(device.clone());
    // SAFETY: a plain window of a system class, destroyed at the end.
    let hwnd = unsafe {
        CreateWindowExW(WINDOW_EX_STYLE(0), windows::core::w!("STATIC"), windows::core::w!("vcs-gpu-front capture"), WS_OVERLAPPEDWINDOW, 0, 0, 64, 32, None, None, None, None)
    }
    .expect("window");
    let mut chain = SwapChain::new(&rig.host, rig.queue, hwnd, 64, 32, DXGI_FORMAT_R8G8B8A8_UNORM).expect("swap chain");
    assert!(rig.host.output().is_some(), "the chain gives the host its output");
    let plane = texture(&device, 128, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COMMON).expect("plane");
    rig.host.register(ResourceId(1), &plane, ResKind::Texture);
    rig.run(|r| {
        let mut heap = ViewHeap::new(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1).expect("rtv heap");
        let rtv = heap.take();
        rig.host.barriers(r, &[plane_to(&rig, vcs_graph::State::COMMON, vcs_graph::State::RENDER_TARGET)]);
        // SAFETY: an open list of ours; the plane is a render target.
        unsafe {
            device.CreateRenderTargetView(&plane, None, rtv);
            r.list.ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 1.0], None);
        }
        rig.host.barriers(r, &[plane_to(&rig, vcs_graph::State::RENDER_TARGET, vcs_graph::State::SHADER_RESOURCE)]);
    });
    let commands = D3d12Commands::new(Objects {
        memory: buffer(&device, LEN, D3D12_HEAP_TYPE_DEFAULT).expect("memory"),
        root: None,
        pipeline: None,
        binding: None,
    });
    let planes = [vcs_graph::Plane {
        sub: Subresource::new(1, 0),
        source: vcs_graph::Rect { left: 0, top: 0, right: 0, bottom: 0 },
        placement: vcs_graph::Placement::FULL,
        scaling: vcs_graph::Scaling::Default,
        token: 0,
    }];
    rig.run(|r| HostCommands::compose(&commands, &rig.host, r, vcs_graph::Queue::GRAPHICS, &planes));
    let kept = Arc::new(Mutex::new(Vec::new()));
    chain.set_capture(Some(Box::new(Keep(Arc::clone(&kept)))));
    assert!(matches!(chain.present(&rig.host, rig.queue, &planes), PresentOutcome::Shown { .. }));
    let r = kept.lock().unwrap().pop().expect("a capture");
    let start = std::time::Instant::now();
    while rig.host.queue_completed(r.queue) < r.value {
        assert!(start.elapsed() < Duration::from_secs(10), "the copy finishes");
        std::thread::sleep(Duration::from_millis(2));
    }
    let rgba = r.rgba().expect("maps");
    assert_eq!((r.width, r.height), (64, 32));
    assert_eq!(&rgba[..4], &[255, 0, 0, 255], "the captured frame shows the plane");
    assert_eq!(&rgba[rgba.len() - 4..], &[255, 0, 0, 255]);
    chain.close(&rig.host, rig.queue).expect("closes");
    // SAFETY: our window.
    unsafe {
        let _ = DestroyWindow(hwnd);
    }
    let errors = rig.host.debug_errors();
    assert!(errors.is_empty(), "debug layer: {errors:#?}");
}

/// Plane 1 from `before` to `after`, as the graph's barriers are made on this host.
fn plane_to(rig: &Rig, before: vcs_graph::State, after: vcs_graph::State) -> vcs_gpu_back::HostBarrier {
    sub_to(rig, Subresource::new(1, 0), before, after)
}

/// Texture sub-resource `sub` from `before` to `after`, as the graph's barriers are made
/// on this host.
fn sub_to(rig: &Rig, sub: Subresource, before: vcs_graph::State, after: vcs_graph::State) -> vcs_gpu_back::HostBarrier {
    let b = vcs_graph::Barrier { target: vcs_graph::Target::Sub(sub), before, after };
    vcs_gpu_back::barrier::translate(rig.host.model(), &b, ResKind::Texture, HostKind::Direct)
}
