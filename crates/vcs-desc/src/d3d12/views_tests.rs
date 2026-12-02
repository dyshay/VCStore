//! Views the title's path writes, read by the card: the encoder's words in title memory,
//! checked at submission, made into host views by [`ViewMaker`] and read by a dispatch.
//! Only with `VCSTORE_TEST_DEVICE` set (agents never run these).

#![allow(clippy::wildcard_imports)]

use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR};

use super::*;
use crate::encode::{
    self, ALL, BUFFER_RAW, BufferRange, ResDim, Resource, SamplerDesc, Shape, ViewDesc,
};
use crate::formats::dxgi;
use crate::heap::{DescHeap, Layout, TitleHeap};
use crate::interp::FakeTitle;
use crate::ring::Fence;
use crate::samplers::{SamplerHeap, SamplerLayout, TitleSamplerHeap};
use crate::views::HostResource;

static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn device() -> Option<(ID3D12Device, std::sync::MutexGuard<'static, ()>)> {
    std::env::var_os("VCSTORE_TEST_DEVICE")?;
    let guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the default adapter.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &raw mut device) }.ok()?;
    Some((device?, guard))
}

/// Title addresses of the test's resources and heaps.
const TEXTURE_AT: u64 = 0x1000_0000;
const BUFFER_AT: u64 = 0x2000_0000;
const VIEW_HEAP_AT: u64 = 0x100_0000;
const SAMPLER_HEAP_AT: u64 = 0x200_0000;

fn committed(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain resource creation.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            std::ptr::from_ref(desc),
            state,
            None,
            &raw mut out,
        )
    }
    .expect("resource");
    out.expect("resource")
}

fn buffer(device: &ID3D12Device, bytes: u64, heap: D3D12_HEAP_TYPE) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let state = match heap {
        D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
        _ => D3D12_RESOURCE_STATE_COMMON,
    };
    committed(device, &desc, heap, state)
}

fn upload(device: &ID3D12Device, bytes: &[u8]) -> ID3D12Resource {
    let b = buffer(device, bytes.len() as u64, D3D12_HEAP_TYPE_UPLOAD);
    let mut p = std::ptr::null_mut();
    // SAFETY: an upload buffer of `bytes.len()` bytes, mapped for the copy only.
    unsafe {
        b.Map(0, None, Some(&raw mut p)).expect("map");
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
        b.Unmap(0, None);
    }
    b
}

fn compile(source: &str) -> Vec<u8> {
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
            PCSTR(c"main".as_ptr().cast()),
            PCSTR(c"cs_5_1".as_ptr().cast()),
            0,
            0,
            &raw mut code,
            Some(&raw mut errors),
        )
    };
    let bytes = |b: &ID3DBlob| {
        // SAFETY: a blob's own bytes.
        unsafe {
            std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                .to_vec()
        }
    };
    match (r, code) {
        (Ok(()), Some(c)) => bytes(&c),
        _ => panic!(
            "compile: {}",
            errors.map_or_else(String::new, |e| String::from_utf8_lossy(&bytes(&e))
                .into_owned())
        ),
    }
}

/// A queue, a list and a fence; each run waits for its list.
struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: std::cell::Cell<u64>,
}

impl Rig {
    fn new(device: &ID3D12Device) -> Self {
        // SAFETY: plain object creation.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("queue");
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("allocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &alloc,
                    None::<&ID3D12PipelineState>,
                )
                .expect("list");
            list.Close().expect("close");
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            Self {
                device: device.clone(),
                queue,
                alloc,
                list,
                fence,
                value: std::cell::Cell::new(0),
            }
        }
    }

    fn run(&self, f: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: our list, reset once the last run finished.
        unsafe {
            self.alloc.Reset().expect("reset");
            self.list
                .Reset(&self.alloc, None::<&ID3D12PipelineState>)
                .expect("reset");
            f(&self.list);
            self.list.Close().expect("close");
            self.queue
                .ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>().expect("list"))]);
            let v = self.value.get() + 1;
            self.value.set(v);
            self.queue.Signal(&self.fence, v).expect("signal");
            let start = Instant::now();
            while self.fence.GetCompletedValue() < v {
                assert!(start.elapsed() < Duration::from_secs(10), "the list ran");
                std::thread::yield_now();
            }
        }
    }

    /// The first `n` bytes of a buffer in the common state.
    fn read(&self, from: &ID3D12Resource, n: u64) -> Vec<u8> {
        let back = buffer(&self.device, n, D3D12_HEAP_TYPE_READBACK);
        // SAFETY: an open list of ours.
        self.run(|l| unsafe { l.CopyBufferRegion(&back, 0, from, 0, n) });
        let mut p = std::ptr::null_mut();
        // SAFETY: a readback buffer of `n` bytes, mapped for the read only.
        unsafe {
            back.Map(0, None, Some(&raw mut p)).expect("map");
            let out = std::slice::from_raw_parts(p.cast::<u8>(), n as usize).to_vec();
            back.Unmap(0, None);
            out
        }
    }

    /// A compute pipeline and its root signature, from HLSL with its own root signature.
    fn pipeline(&self, source: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
        let code = compile(source);
        // SAFETY: plain object creation from the shader's own root signature.
        unsafe {
            let root: ID3D12RootSignature =
                self.device.CreateRootSignature(0, &code).expect("root");
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            let p = self
                .device
                .CreateComputePipelineState(&raw const desc)
                .expect("pipeline");
            (root, p)
        }
    }
}

fn barrier(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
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

/// A 4x4 RGBA8 texture whose texel i holds (i, 2i, 3i, 255 - i), ready to be read.
fn texture(rig: &Rig) -> (ID3D12Resource, [[u8; 4]; 16]) {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 4,
        Height: 4,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let t = committed(
        &rig.device,
        &desc,
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let texels: [[u8; 4]; 16] = std::array::from_fn(|i| {
        let i = i as u8;
        [i, 2 * i, 3 * i, 255 - i]
    });
    let mut rows = vec![0u8; 256 * 4];
    for (i, t) in texels.iter().enumerate() {
        let at = (i / 4) * 256 + (i % 4) * 4;
        rows[at..at + 4].copy_from_slice(t);
    }
    let src = upload(&rig.device, &rows);
    rig.run(|l| {
        // SAFETY: borrowed pointers to live resources; an open list.
        unsafe {
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&t),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&src),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            l.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const from, None);
            l.ResourceBarrier(&[barrier(
                &t,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            )]);
        }
    });
    (t, texels)
}

/// The host resources the test's title addresses name.
struct Resources(Vec<(ID3D12Resource, HostResource, u64)>);

impl Resolve for Resources {
    fn resolve(&self, address: u64) -> Option<(ID3D12Resource, HostResource)> {
        self.0
            .iter()
            .find(|(_, h, len)| (h.address..h.address + len).contains(&address))
            .map(|(r, h, _)| (r.clone(), *h))
    }

    fn buffer(&self, address: u64) -> Option<(ID3D12Resource, HostResource)> {
        self.0
            .iter()
            .find(|(_, h, len)| h.texture.is_none() && (h.address..h.address + len).contains(&address))
            .map(|(r, h, _)| (r.clone(), *h))
    }
}

fn texture_resource() -> Resource {
    Resource {
        address: TEXTURE_AT,
        dim: ResDim::Tex2d,
        width: 4,
        height: 4,
        depth_or_array: 1,
        mips: 1,
        format: dxgi::R8G8B8A8_UNORM,
        samples: 1,
        tiling: 0,
        stencil_offset: None,
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn unorm(f: f32) -> u8 {
    (f * 255.0).round() as u8
}

const LOAD: &str = r#"
Texture2D<float4> t : register(t0);
RWByteAddressBuffer o : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), UAV(u0)")]
[numthreads(16, 1, 1)]
void main(uint i : SV_DispatchThreadID) { o.Store4(i * 16, asuint(t.Load(int3(i % 4, i / 4, 0)))); }
"#;

/// A texture view the encoder wrote into the title's heap, with a swizzle (red and blue
/// swapped, alpha forced to one), is read by a dispatch through the host view made from
/// its words at submission.
#[test]
fn a_texture_view_written_by_the_title_path_is_read_on_the_card() {
    let Some((device, _one)) = device() else {
        return;
    };
    let rig = Rig::new(&device);
    let (tex, texels) = texture(&rig);
    let out = buffer(&device, 16 * 16, D3D12_HEAP_TYPE_DEFAULT);
    let resources = Resources(vec![(
        tex.clone(),
        HostResource {
            address: TEXTURE_AT,
            bytes: 0,
            texture: Some(dxgi::R8G8B8A8_UNORM),
        },
        1 << 16,
    )]);
    let mut host = D3d12Host::new(
        &device,
        PORTABLE_VIEWS,
        64,
        ViewMaker { resolve: resources },
    )
    .expect("heaps");
    let layout = Layout::new(PORTABLE_VIEWS, Layout::DIRECT_DEFAULT).expect("layout");
    let mut heap = DescHeap::new(layout, &mut host);
    let mut title = FakeTitle::new();
    title.map(VIEW_HEAP_AT..VIEW_HEAP_AT + 64 * 32);
    let r = texture_resource();
    // r <- b, g <- g, b <- r, a <- 1
    let view = ViewDesc {
        mapping: 2 | 1 << 3 | 5 << 9 | 1 << 12,
        ..ViewDesc::whole(&r)
    };
    let words = encode::view_words(&r, &view).expect("words");
    title.write_words(VIEW_HEAP_AT + 5 * 32, &words);
    let id = heap.register(TitleHeap {
        base: VIEW_HEAP_AT,
        slots: 64,
    });
    heap.check_at_submission(&mut title, &mut host);
    let bound = heap
        .table(
            id,
            VIEW_HEAP_AT + 5 * 32,
            &[Usage::Srv],
            Fence(1),
            &mut host,
        )
        .expect("table");
    assert_eq!(heap.counters().no_view, 0, "{:?}", heap.counters());
    let (root, pipeline) = rig.pipeline(LOAD);
    rig.run(|l| {
        // SAFETY: an open list; live objects.
        unsafe {
            l.SetDescriptorHeaps(&[Some(host.heap().clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pipeline);
            l.SetComputeRootDescriptorTable(0, host.gpu(bound.first()));
            l.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            l.Dispatch(1, 1, 1);
        }
    });
    let got = floats(&rig.read(&out, 256));
    for (i, t) in texels.iter().enumerate() {
        let c = &got[4 * i..4 * i + 4];
        assert_eq!(
            [unorm(c[0]), unorm(c[1]), unorm(c[2]), unorm(c[3])],
            [t[2], t[1], t[0], 255],
            "texel {i}"
        );
    }
}

const RAW: &str = r#"
ByteAddressBuffer b : register(t0);
RWByteAddressBuffer o : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), UAV(u0)")]
[numthreads(16, 1, 1)]
void main(uint i : SV_DispatchThreadID) { o.Store(i * 4, b.Load(i * 4)); }
"#;

/// A raw buffer view the encoder wrote, starting 256 bytes into its buffer, is read by a
/// dispatch from its first byte.
#[test]
fn a_buffer_view_written_by_the_title_path_is_read_on_the_card() {
    let Some((device, _one)) = device() else {
        return;
    };
    let rig = Rig::new(&device);
    let words: Vec<u8> = (0..1024u32).flat_map(|k| (k * 7).to_le_bytes()).collect();
    let data = buffer(&device, 4096, D3D12_HEAP_TYPE_DEFAULT);
    let src = upload(&device, &words);
    // SAFETY: an open list; live buffers.
    rig.run(|l| unsafe { l.CopyBufferRegion(&data, 0, &src, 0, 4096) });
    let out = buffer(&device, 64, D3D12_HEAP_TYPE_DEFAULT);
    let resources = Resources(vec![(
        data.clone(),
        HostResource {
            address: BUFFER_AT,
            bytes: 4096,
            texture: None,
        },
        4096,
    )]);
    let mut host = D3d12Host::new(
        &device,
        PORTABLE_VIEWS,
        64,
        ViewMaker { resolve: resources },
    )
    .expect("heaps");
    let layout = Layout::new(PORTABLE_VIEWS, Layout::DIRECT_DEFAULT).expect("layout");
    let mut heap = DescHeap::new(layout, &mut host);
    let mut title = FakeTitle::new();
    title.map(VIEW_HEAP_AT..VIEW_HEAP_AT + 64 * 32);
    let r = Resource {
        address: BUFFER_AT,
        dim: ResDim::Buffer,
        width: 4096,
        height: 1,
        depth_or_array: 1,
        mips: 1,
        format: 0,
        samples: 1,
        tiling: 0,
        stencil_offset: None,
    };
    let view = ViewDesc {
        format: dxgi::R32_TYPELESS,
        shape: Shape::Buffer(BufferRange {
            first: 64,
            count: 16,
            stride: 0,
            flags: BUFFER_RAW,
        }),
        ..ViewDesc::whole(&r)
    };
    title.write_words(VIEW_HEAP_AT, &encode::view_words(&r, &view).expect("words"));
    let id = heap.register(TitleHeap {
        base: VIEW_HEAP_AT,
        slots: 64,
    });
    heap.check_at_submission(&mut title, &mut host);
    let bound = heap
        .table(id, VIEW_HEAP_AT, &[Usage::SrvRaw], Fence(1), &mut host)
        .expect("table");
    let (root, pipeline) = rig.pipeline(RAW);
    rig.run(|l| {
        // SAFETY: an open list; live objects.
        unsafe {
            l.SetDescriptorHeaps(&[Some(host.heap().clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pipeline);
            l.SetComputeRootDescriptorTable(0, host.gpu(bound.first()));
            l.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            l.Dispatch(1, 1, 1);
        }
    });
    let got = rig.read(&out, 64);
    for i in 0..16u32 {
        let at = 4 * i as usize;
        let v = u32::from_le_bytes([got[at], got[at + 1], got[at + 2], got[at + 3]]);
        assert_eq!(v, (64 + i) * 7, "word {i}");
    }
}

/// A buffer view of memory a texture also holds (a title decompressing into a texture's
/// bytes) is made in the buffer holding them, not refused as a buffer view of a texture.
#[test]
fn a_buffer_view_of_a_textures_memory_reads_the_buffer_holding_it() {
    let Some((device, _one)) = device() else {
        return;
    };
    let rig = Rig::new(&device);
    let words: Vec<u8> = (0..1024u32).flat_map(|k| (k * 7).to_le_bytes()).collect();
    let data = buffer(&device, 4096, D3D12_HEAP_TYPE_DEFAULT);
    let src = upload(&device, &words);
    // SAFETY: an open list; live buffers.
    rig.run(|l| unsafe { l.CopyBufferRegion(&data, 0, &src, 0, 4096) });
    let out = buffer(&device, 64, D3D12_HEAP_TYPE_DEFAULT);
    // A texture holds the address first, as the title's textures do on the card.
    let (tex, _) = texture(&rig);
    let resources = Resources(vec![
        (
            tex,
            HostResource {
                address: BUFFER_AT,
                bytes: 0,
                texture: Some(dxgi::R8G8B8A8_UNORM),
            },
            4096,
        ),
        (
        data.clone(),
        HostResource {
            address: BUFFER_AT,
            bytes: 4096,
            texture: None,
        },
        4096,
        ),
    ]);
    let mut host = D3d12Host::new(
        &device,
        PORTABLE_VIEWS,
        64,
        ViewMaker { resolve: resources },
    )
    .expect("heaps");
    let layout = Layout::new(PORTABLE_VIEWS, Layout::DIRECT_DEFAULT).expect("layout");
    let mut heap = DescHeap::new(layout, &mut host);
    let mut title = FakeTitle::new();
    title.map(VIEW_HEAP_AT..VIEW_HEAP_AT + 64 * 32);
    let r = Resource {
        address: BUFFER_AT,
        dim: ResDim::Buffer,
        width: 4096,
        height: 1,
        depth_or_array: 1,
        mips: 1,
        format: 0,
        samples: 1,
        tiling: 0,
        stencil_offset: None,
    };
    let view = ViewDesc {
        format: dxgi::R32_TYPELESS,
        shape: Shape::Buffer(BufferRange {
            first: 64,
            count: 16,
            stride: 0,
            flags: BUFFER_RAW,
        }),
        ..ViewDesc::whole(&r)
    };
    title.write_words(VIEW_HEAP_AT, &encode::view_words(&r, &view).expect("words"));
    let id = heap.register(TitleHeap {
        base: VIEW_HEAP_AT,
        slots: 64,
    });
    heap.check_at_submission(&mut title, &mut host);
    let bound = heap
        .table(id, VIEW_HEAP_AT, &[Usage::SrvRaw], Fence(1), &mut host)
        .expect("table");
    let (root, pipeline) = rig.pipeline(RAW);
    rig.run(|l| {
        // SAFETY: an open list; live objects.
        unsafe {
            l.SetDescriptorHeaps(&[Some(host.heap().clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pipeline);
            l.SetComputeRootDescriptorTable(0, host.gpu(bound.first()));
            l.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            l.Dispatch(1, 1, 1);
        }
    });
    let got = rig.read(&out, 64);
    for i in 0..16u32 {
        let at = 4 * i as usize;
        let v = u32::from_le_bytes([got[at], got[at + 1], got[at + 2], got[at + 3]]);
        assert_eq!(v, (64 + i) * 7, "word {i}");
    }
}

const SAMPLE: &str = r#"
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWByteAddressBuffer o : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(Sampler(s0)), UAV(u0)")]
[numthreads(1, 1, 1)]
void main() {
    o.Store4(0, asuint(t.SampleLevel(s, float2(-2.0, -2.0), 0)));
    o.Store4(16, asuint(t.SampleLevel(s, float2(0.375, 0.125), 0)));
}
"#;

/// A sampler the encoder wrote (point filter, border addressing with a colour from the
/// border colour table) samples a texture view the encoder wrote: outside the texture it
/// reads the border colour, inside the texel it points at.
#[test]
fn a_sampler_written_by_the_title_path_samples_on_the_card() {
    let Some((device, _one)) = device() else {
        return;
    };
    let rig = Rig::new(&device);
    let (tex, texels) = texture(&rig);
    let out = buffer(&device, 32, D3D12_HEAP_TYPE_DEFAULT);
    let resources = Resources(vec![(
        tex.clone(),
        HostResource {
            address: TEXTURE_AT,
            bytes: 0,
            texture: Some(dxgi::R8G8B8A8_UNORM),
        },
        1 << 16,
    )]);
    let mut host = D3d12Host::new(
        &device,
        PORTABLE_VIEWS,
        64,
        ViewMaker { resolve: resources },
    )
    .expect("heaps");
    let layout = Layout::new(PORTABLE_VIEWS, Layout::DIRECT_DEFAULT).expect("layout");
    let mut heap = DescHeap::new(layout, &mut host);
    let mut samplers = SamplerHeap::new(SamplerLayout::default(), &mut host);
    let mut title = FakeTitle::new();
    title.map(VIEW_HEAP_AT..VIEW_HEAP_AT + 64 * 32);
    title.map(SAMPLER_HEAP_AT..SAMPLER_HEAP_AT + 64 * 16);
    let r = texture_resource();
    let view = ViewDesc {
        first_mip: 0,
        mips: ALL,
        ..ViewDesc::whole(&r)
    };
    title.write_words(VIEW_HEAP_AT, &encode::view_words(&r, &view).expect("words"));
    let border = [0.25, 0.5, 0.75, 1.0];
    let s = encode::sampler(&SamplerDesc {
        filter: 0,
        address: [4; 3],
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison: 1,
        border,
        min_lod: 0.0,
        max_lod: 1000.0,
    });
    title.write_words(SAMPLER_HEAP_AT + 16, &s.encode());
    let id = heap.register(TitleHeap {
        base: VIEW_HEAP_AT,
        slots: 64,
    });
    let sid = samplers.register(TitleSamplerHeap {
        base: SAMPLER_HEAP_AT,
        slots: 64,
    });
    heap.check_at_submission(&mut title, &mut host);
    samplers.check_at_submission(&mut title, &mut host);
    let views = heap
        .table(id, VIEW_HEAP_AT, &[Usage::Srv], Fence(1), &mut host)
        .expect("table");
    let sampled = samplers
        .table(sid, SAMPLER_HEAP_AT + 16, 1, Fence(1), &mut host)
        .expect("sampler table");
    let (root, pipeline) = rig.pipeline(SAMPLE);
    rig.run(|l| {
        // SAFETY: an open list; live objects.
        unsafe {
            l.SetDescriptorHeaps(&[Some(host.heap().clone()), Some(host.sampler_heap().clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pipeline);
            l.SetComputeRootDescriptorTable(0, host.gpu(views.first()));
            l.SetComputeRootDescriptorTable(1, host.sampler_gpu(sampled.first()));
            l.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
            l.Dispatch(1, 1, 1);
        }
    });
    let got = floats(&rig.read(&out, 32));
    // The card returns the border colour at the texture format's precision (8 bits per
    // channel here: 0.25 comes back as 64/255), so compare within one step of it.
    for (g, b) in got[..4].iter().zip(&border) {
        assert!((g - b).abs() <= 1.0 / 255.0, "the border colour outside: {:?} vs {border:?}", &got[..4]);
    }
    let inside: Vec<u8> = got[4..].iter().map(|&f| unorm(f)).collect();
    assert_eq!(inside, texels[1], "texel (1, 0) inside");
}

/// The ninth boot's removed device: the title's 8-bit single-channel view of a texture
/// the host made as A8 was made as an R8 view, which D3D12 refuses. It is made as an A8
/// view now (the card's channel read from alpha), and the device lives.
#[test]
fn an_r8_view_of_an_a8_texture_is_made_as_a8() {
    let Some((device, _one)) = device() else {
        return;
    };
    let tex = committed(
        &device,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        },
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON,
    );
    let resources = Resources(vec![(
        tex,
        HostResource { address: TEXTURE_AT, bytes: 0, texture: Some(dxgi::A8_UNORM) },
        1 << 16,
    )]);
    let mut host = D3d12Host::new(&device, PORTABLE_VIEWS, 64, ViewMaker { resolve: resources }).expect("heaps");
    let layout = Layout::new(PORTABLE_VIEWS, Layout::DIRECT_DEFAULT).expect("layout");
    let mut heap = DescHeap::new(layout, &mut host);
    let mut title = FakeTitle::new();
    title.map(VIEW_HEAP_AT..VIEW_HEAP_AT + 64 * 32);
    let r = Resource { format: dxgi::R8_UNORM, ..texture_resource() };
    let words = encode::view_words(&r, &ViewDesc::whole(&r)).expect("words");
    title.write_words(VIEW_HEAP_AT + 5 * 32, &words);
    let id = heap.register(TitleHeap { base: VIEW_HEAP_AT, slots: 64 });
    heap.set_direct(Some(id));
    heap.check_at_submission(&mut title, &mut host);
    // SAFETY: a device of ours.
    let alive = unsafe { device.GetDeviceRemovedReason() }.is_ok();
    assert!(alive, "the device was removed");
    assert_eq!(heap.counters().no_view, 0, "{:?}", heap.counters());
    assert_eq!(heap.counters().direct_views, 1, "{:?}", heap.counters());
}

const TABLE: &str = r#"
ByteAddressBuffer b : register(t0);
Texture2D<float4> t : register(t1);
RWByteAddressBuffer o : register(u0);
[RootSignature("DescriptorTable(SRV(t0, numDescriptors = 2)), UAV(u0)")]
[numthreads(16, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    o.Store(i * 4, b.Load(i * 4));
    o.Store4(64 + i * 16, asuint(t.Load(int3(i % 4, i / 4, 0))));
}
"#;

/// A buffer of 4096 bytes whose word k holds k * 7, at `BUFFER_AT`.
fn words_buffer(rig: &Rig) -> ID3D12Resource {
    let words: Vec<u8> = (0..1024u32).flat_map(|k| (k * 7).to_le_bytes()).collect();
    let data = buffer(&rig.device, 4096, D3D12_HEAP_TYPE_DEFAULT);
    let src = upload(&rig.device, &words);
    // SAFETY: an open list; live buffers.
    rig.run(|l| unsafe { l.CopyBufferRegion(&data, 0, &src, 0, 4096) });
    data
}

fn buffer_resource() -> Resource {
    Resource {
        address: BUFFER_AT,
        dim: ResDim::Buffer,
        width: 4096,
        height: 1,
        depth_or_array: 1,
        mips: 1,
        format: 0,
        samples: 1,
        tiling: 0,
        stencil_offset: None,
    }
}

/// A table past the direct region of the title's heap (a raw buffer view and a texture
/// view at slots 40 and 41, the direct region holding 8): made in the ring from the
/// words the title wrote, held for a list recorded before its submission, and read
/// through by a dispatch.
#[test]
fn a_table_outside_the_direct_region_is_read_through_the_ring() {
    let Some((device, _one)) = device() else {
        return;
    };
    let rig = Rig::new(&device);
    let (tex, texels) = texture(&rig);
    let data = words_buffer(&rig);
    let out = buffer(&device, 64 + 256, D3D12_HEAP_TYPE_DEFAULT);
    let resources = Resources(vec![
        (
            tex.clone(),
            HostResource { address: TEXTURE_AT, bytes: 0, texture: Some(dxgi::R8G8B8A8_UNORM) },
            1 << 16,
        ),
        (data.clone(), HostResource { address: BUFFER_AT, bytes: 4096, texture: None }, 4096),
    ]);
    let mut host = D3d12Host::new(&device, PORTABLE_VIEWS, 64, ViewMaker { resolve: resources }).expect("heaps");
    let layout = Layout::new(PORTABLE_VIEWS, 8).expect("layout");
    let mut heap = DescHeap::new(layout, &mut host);
    let mut title = FakeTitle::new();
    title.map(VIEW_HEAP_AT..VIEW_HEAP_AT + 64 * 32);
    let b = buffer_resource();
    let raw = ViewDesc {
        format: dxgi::R32_TYPELESS,
        shape: Shape::Buffer(BufferRange { first: 64, count: 16, stride: 0, flags: BUFFER_RAW }),
        ..ViewDesc::whole(&b)
    };
    let r = texture_resource();
    title.write_words(VIEW_HEAP_AT + 40 * 32, &encode::view_words(&b, &raw).expect("words"));
    title.write_words(VIEW_HEAP_AT + 41 * 32, &encode::view_words(&r, &ViewDesc::whole(&r)).expect("words"));
    let id = heap.register(TitleHeap { base: VIEW_HEAP_AT, slots: 64 });
    heap.set_direct(Some(id));
    heap.check_at_submission(&mut title, &mut host);
    // The words as the encoder reads them from title memory when it records the work.
    let mut bytes = [0u8; 64];
    assert!(crate::interp::Interpreted::read(&mut title, VIEW_HEAP_AT + 40 * 32, &mut bytes));
    let words: Vec<[u32; 8]> = bytes.as_chunks::<32>().0.iter().map(crate::decode::view_words).collect();
    let (run, slot, _) = heap.table_held(&words, &[], &mut host).expect("table");
    assert!(layout.ring().contains(&slot), "in the ring: {slot}");
    assert_eq!(heap.counters().no_view, 0, "{:?}", heap.counters());
    let (root, pipeline) = rig.pipeline(TABLE);
    rig.run(|l| {
        // SAFETY: an open list; live objects.
        unsafe {
            l.SetDescriptorHeaps(&[Some(host.heap().clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pipeline);
            l.SetComputeRootDescriptorTable(0, host.gpu(slot));
            l.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            l.Dispatch(1, 1, 1);
        }
    });
    heap.submitted(&[run], Fence(1));
    heap.retire(Fence(1));
    assert_eq!(heap.ring_used(), 0, "freed once its submission passed");
    let got = rig.read(&out, 64 + 256);
    for i in 0..16u32 {
        let at = 4 * i as usize;
        let v = u32::from_le_bytes([got[at], got[at + 1], got[at + 2], got[at + 3]]);
        assert_eq!(v, (64 + i) * 7, "word {i} through the buffer entry");
    }
    let colours = floats(&got[64..]);
    for (i, t) in texels.iter().enumerate() {
        let c = &colours[4 * i..4 * i + 4];
        assert_eq!([unorm(c[0]), unorm(c[1]), unorm(c[2]), unorm(c[3])], *t, "texel {i} through the texture entry");
    }
}

const ONE_VIEW: &str = r#"
RWByteAddressBuffer o : register(u0);
[RootSignature("DescriptorTable(UAV(u0))")]
[numthreads(32, 1, 1)]
void main(uint i : SV_DispatchThreadID) { o.Store(i * 4, i * 5 + 1); }
"#;

/// A one-view table of 64 bytes of a buffer from byte 256, read-write: a dispatch of 32
/// threads writes its 16 words, and the writes past its end are dropped.
#[test]
fn a_one_view_table_bounds_what_a_shader_writes() {
    let Some((device, _one)) = device() else {
        return;
    };
    let rig = Rig::new(&device);
    let data = words_buffer(&rig);
    let resources = Resources(vec![(data.clone(), HostResource { address: BUFFER_AT, bytes: 4096, texture: None }, 4096)]);
    let mut host = D3d12Host::new(&device, PORTABLE_VIEWS, 64, ViewMaker { resolve: resources }).expect("heaps");
    let layout = Layout::new(PORTABLE_VIEWS, 8).expect("layout");
    let mut heap = DescHeap::new(layout, &mut host);
    let view = View::Buffer(crate::decode::BufferView {
        address: BUFFER_AT + 256,
        stride: 0,
        records: 64,
        swizzle: crate::decode::Sel::XYZW,
        format: 0,
        index_stride: 0,
        add_tid: false,
        swizzle_enable: 0,
        oob_select: 3,
    });
    let (run, slot, _) = heap.one_view(view, Usage::UavRaw, &mut host).expect("one view");
    assert!(layout.ring().contains(&slot));
    let (root, pipeline) = rig.pipeline(ONE_VIEW);
    rig.run(|l| {
        // SAFETY: an open list; live objects.
        unsafe {
            l.SetDescriptorHeaps(&[Some(host.heap().clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(&pipeline);
            l.SetComputeRootDescriptorTable(0, host.gpu(slot));
            l.Dispatch(1, 1, 1);
        }
    });
    heap.submitted(&[run], Fence(1));
    let got = rig.read(&data, 4096);
    let word = |k: usize| u32::from_le_bytes([got[4 * k], got[4 * k + 1], got[4 * k + 2], got[4 * k + 3]]);
    for i in 0..16 {
        assert_eq!(word(64 + i), i as u32 * 5 + 1, "word {i} of the view");
    }
    for k in (63..64).chain(80..96) {
        assert_eq!(word(k), k as u32 * 7, "word {k} outside the view is untouched");
    }
}

/// The format-support bits [`crate::check`] asks for are D3D12's (no device needed).
#[test]
fn the_checked_format_support_bits_are_d3d12s() {
    use crate::check::support;
    assert_eq!(support::BUFFER, D3D12_FORMAT_SUPPORT1_BUFFER.0 as u32);
    assert_eq!(support::SHADER_LOAD, D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0 as u32);
    assert_eq!(support::RENDER_TARGET, D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0 as u32);
    assert_eq!(support::DEPTH_STENCIL, D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL.0 as u32);
    assert_eq!(support::TYPED_UNORDERED_ACCESS_VIEW, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 as u32);
}

/// An unordered-access view made in an sRGB format is made in its linear twin.
#[test]
fn an_srgb_unordered_access_view_is_made_linear() {
    let h = crate::views::HostView {
        usage: crate::Usage::Uav,
        format: dxgi::R8G8B8A8_UNORM_SRGB,
        dim: crate::views::HostDim::Tex2d,
        mapping: 0x1688,
        first_mip: 0,
        mips: 1,
        first_layer: 0,
        layers: 1,
        plane: 0,
        min_lod: 0.0,
        first_element: 0,
        elements: 0,
        stride: 0,
    };
    assert_eq!(as_made(&h).format, dxgi::R8G8B8A8_UNORM);
    assert_eq!(uav_desc(&h).Format, DXGI_FORMAT_R8G8B8A8_UNORM);
    let srv = crate::views::HostView { usage: crate::Usage::Srv, ..h };
    assert_eq!(as_made(&srv).format, dxgi::R8G8B8A8_UNORM_SRGB, "reads keep sRGB");
}

const SAMPLE_FOUR: &str = r#"
Texture2D<float4> t : register(t0);
SamplerState s[4] : register(s0);
RWByteAddressBuffer o : register(u0);
[RootSignature("DescriptorTable(SRV(t0)), DescriptorTable(Sampler(s0, numDescriptors = 4)), UAV(u0)")]
[numthreads(1, 1, 1)]
void main() {
    // Texel x = 1.25 (between texels 0 and 1) and x = 4.25 (past the right edge), row 0.
    [unroll] for (uint k = 0; k < 4; k++) {
        o.Store4(32 * k, asuint(t.SampleLevel(s[k], float2(0.3125, 0.125), 0)));
        o.Store4(32 * k + 16, asuint(t.SampleLevel(s[k], float2(1.0625, 0.125), 0)));
    }
}
"#;

/// Samplers the title's path encodes from the console's description (point and linear,
/// clamped and wrapped) sample a 4x4 texture as the console would, both from slots of the
/// title's sampler heap in place and from a table past the direct region (held in the
/// cache): a point sampler picks one texel where a linear one blends two, and past the
/// edge a clamped sampler reads the last texel where a wrapped one reads the first.
#[test]
fn title_samplers_filter_and_address_as_their_words_say() {
    let Some((device, _one)) = device() else {
        return;
    };
    let rig = Rig::new(&device);
    let (tex, texels) = texture(&rig);
    let out = buffer(&device, 128, D3D12_HEAP_TYPE_DEFAULT);
    let resources = Resources(vec![(
        tex.clone(),
        HostResource { address: TEXTURE_AT, bytes: 0, texture: Some(dxgi::R8G8B8A8_UNORM) },
        1 << 16,
    )]);
    let mut host = D3d12Host::new(&device, PORTABLE_VIEWS, 64, ViewMaker { resolve: resources }).expect("heaps");
    let layout = Layout::new(PORTABLE_VIEWS, Layout::DIRECT_DEFAULT).expect("layout");
    let mut heap = DescHeap::new(layout, &mut host);
    let mut samplers = SamplerHeap::new(SamplerLayout::default(), &mut host);
    let mut title = FakeTitle::new();
    title.map(VIEW_HEAP_AT..VIEW_HEAP_AT + 64 * 32);
    title.map(SAMPLER_HEAP_AT..SAMPLER_HEAP_AT + 2048 * 16);
    let r = texture_resource();
    title.write_words(VIEW_HEAP_AT, &encode::view_words(&r, &ViewDesc::whole(&r)).expect("words"));
    // Point clamp, linear clamp, point wrap, linear wrap (D3D12's address modes: 3 clamp,
    // 1 wrap), as the console's description gives them.
    let made = |linear: bool, address: u32| {
        encode::sampler_x(&encode::SamplerDescX {
            flags: 0,
            mag: u32::from(linear),
            min: u32::from(linear),
            mip: 1 + u32::from(linear),
            z: 0,
            mode: 0,
            address: [address; 3],
            min_lod: 0.0,
            max_lod: 1000.0,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 1,
            border: [0.0; 4],
        })
        .encode()
    };
    let four = [made(false, 3), made(true, 3), made(false, 1), made(true, 1)];
    for (k, w) in four.iter().enumerate() {
        title.write_words(SAMPLER_HEAP_AT + 16 * k as u64, w);
        title.write_words(SAMPLER_HEAP_AT + 16 * (1500 + k as u64), w);
    }
    let id = heap.register(TitleHeap { base: VIEW_HEAP_AT, slots: 64 });
    let sid = samplers.register(TitleSamplerHeap { base: SAMPLER_HEAP_AT, slots: 2048 });
    samplers.set_direct(Some(sid));
    heap.check_at_submission(&mut title, &mut host);
    samplers.check_at_submission(&mut title, &mut host);
    let views = heap.table(id, VIEW_HEAP_AT, &[Usage::Srv], Fence(1), &mut host).expect("table");
    let in_place = samplers.table(sid, SAMPLER_HEAP_AT, 4, Fence(1), &mut host).expect("in place");
    assert_eq!(in_place, crate::heap::Bound::Direct(0));
    let (_, cached) = samplers.table_held(&four, &mut host).expect("held");
    assert!(cached > SamplerLayout::DIRECT_DEFAULT);
    let (root, pipeline) = rig.pipeline(SAMPLE_FOUR);
    let texel = |i: usize| texels[i].map(|c| f32::from(c) / 255.0);
    let blend = |a: usize, b: usize, wb: f32| -> [f32; 4] {
        std::array::from_fn(|c| texel(a)[c] * (1.0 - wb) + texel(b)[c] * wb)
    };
    // (inside, past the right edge) for each sampler.
    let want = [
        (texel(1), texel(3)),
        (blend(0, 1, 0.75), texel(3)),
        (texel(1), texel(0)),
        (blend(0, 1, 0.75), blend(3, 0, 0.75)),
    ];
    for first in [in_place.first(), cached] {
        rig.run(|l| {
            // SAFETY: an open list; live objects.
            unsafe {
                l.SetDescriptorHeaps(&[Some(host.heap().clone()), Some(host.sampler_heap().clone())]);
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(&pipeline);
                l.SetComputeRootDescriptorTable(0, host.gpu(views.first()));
                l.SetComputeRootDescriptorTable(1, host.sampler_gpu(first));
                l.SetComputeRootUnorderedAccessView(2, out.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
            }
        });
        let got = floats(&rig.read(&out, 128));
        for (k, (inside, edge)) in want.iter().enumerate() {
            let (gi, ge) = (&got[8 * k..8 * k + 4], &got[8 * k + 4..8 * k + 8]);
            // Within a step of 8-bit precision (the card's filter weights are fixed point).
            let near = |g: &[f32], w: &[f32; 4]| g.iter().zip(w).all(|(g, w)| (g - w).abs() <= 1.5 / 255.0);
            assert!(near(gi, inside), "sampler {k} from slot {first}, inside: {gi:?} vs {inside:?}");
            assert!(near(ge, edge), "sampler {k} from slot {first}, past the edge: {ge:?} vs {edge:?}");
        }
    }
}
