//! Device tests of #187 (a depth plane written by compute through its companion, seen by
//! a later depth test) and #189 (a draw into a target in a format the card may refuse,
//! sampled back). Only with `VCSTORE_TEST_DEVICE` set (agents never run these).

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM};
use windows::Win32::Foundation::RECT;
use windows::core::PCSTR;

use vcs_desc::Usage;
use vcs_desc::views::{HostDim, HostView};
use vcs_graph::{State, Target};

use super::*;
use crate::resources::{TitleResourceDesc, TitleResources};

fn device() -> Option<ID3D12Device> {
    let v = std::env::var("VCSTORE_TEST_DEVICE").ok()?;
    Some(create_device(v.eq_ignore_ascii_case("warp"), true).expect("a device"))
}

fn compile(source: &str, entry: &std::ffi::CStr, target: &std::ffi::CStr) -> Vec<u8> {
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
            PCSTR(entry.as_ptr().cast()),
            PCSTR(target.as_ptr().cast()),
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
        (Ok(()), Some(c)) => bytes(&c),
        _ => panic!("compile: {}", errors.map_or_else(String::new, |e| String::from_utf8_lossy(&bytes(&e)).into_owned())),
    }
}

fn bytecode(code: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() }
}

fn compute(device: &ID3D12Device, source: &str) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let code = compile(source, c"main", c"cs_5_1");
    // SAFETY: plain object creation from the shader's own root signature.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: bytecode(&code),
            ..Default::default()
        };
        let p = device.CreateComputePipelineState(&raw const desc).expect("pipeline");
        (root, p)
    }
}

/// A pipeline drawing one triangle over the whole target at depth 0.25, the colour
/// `colour`, into `target`, with a depth test of `depth` (`None`: no depth buffer).
fn draw(device: &ID3D12Device, colour: &str, target: DXGI_FORMAT, depth: Option<D3D12_COMPARISON_FUNC>) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let source = format!(
        "[RootSignature(\"RootFlags(0)\")]\n\
         float4 vs(uint i : SV_VertexID) : SV_Position {{ float2 p = float2((i << 1) & 2, i & 2); return float4(p * 2 - 1, 0.25, 1); }}\n\
         float4 ps() : SV_Target {{ return float4({colour}); }}\n"
    );
    let vs = compile(&source, c"vs", c"vs_5_1");
    let ps = compile(&source, c"ps", c"ps_5_1");
    // SAFETY: plain object creation from the shader's own root signature.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs).expect("root");
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: bytecode(&vs),
            PS: bytecode(&ps),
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
        desc.RTVFormats[0] = target;
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xF;
        if let Some(func) = depth {
            desc.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            desc.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: func,
                ..Default::default()
            };
        }
        let p = device.CreateGraphicsPipelineState(&raw const desc).expect("pipeline");
        (root, p)
    }
}

fn heap(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, n: u32, visible: bool) -> ID3D12DescriptorHeap {
    // SAFETY: plain heap creation.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: n,
            Flags: if visible { D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE } else { D3D12_DESCRIPTOR_HEAP_FLAG_NONE },
            NodeMask: 0,
        })
    }
    .expect("heap")
}

fn view(usage: Usage, format: u32) -> HostView {
    HostView {
        usage,
        format,
        dim: HostDim::Tex2d,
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
    }
}

/// The host's barrier for title resource `res` moving from `before` to `after`, as the
/// recorder makes it.
fn bar(host: &D3d12Host, res: ResourceId, kind: ResKind, before: State, after: State) -> HostBarrier {
    let b = vcs_graph::Barrier { target: Target::Whole(res), before, after };
    crate::barrier::translate(host.model(), &b, kind, HostKind::Direct)
}

/// Runs `rec` on `q` and waits for it.
fn run(host: &D3d12Host, q: HostQueueId, rec: D3d12Rec) {
    let list = host.close(rec).expect("closed");
    let v = host.execute(q, vec![list]).expect("executed");
    assert!(host.wait_cpu(&[(host.queue_fence(q), v)], Duration::from_secs(10)).expect("waited"), "the list ran");
}

/// Copies 2-D texture `t` (64x64, 4 bytes a texel, in the copy-source state) to the CPU.
fn read_texture(host: &D3d12Host, q: HostQueueId, t: &ID3D12Resource, format: DXGI_FORMAT, before: impl FnOnce(&mut D3d12Rec)) -> Vec<u8> {
    let back = buffer(host.device(), 256 * 64, D3D12_HEAP_TYPE_READBACK).expect("readback");
    let mut rec = host.open(HostKind::Direct).expect("open");
    before(&mut rec);
    // SAFETY: borrowed pointers to live resources; an open list.
    unsafe {
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&back),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: 64, Height: 64, Depth: 1, RowPitch: 256 },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(t),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        rec.list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None);
    }
    run(host, q, rec);
    map(&back, 256 * 64)
}

fn map(back: &ID3D12Resource, n: usize) -> Vec<u8> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a readback buffer of at least `n` bytes, mapped for the read only.
    unsafe {
        back.Map(0, None, Some(&raw mut p)).expect("map");
        let out = std::slice::from_raw_parts(p.cast::<u8>(), n).to_vec();
        back.Unmap(0, None);
        out
    }
}

fn viewport(list: &ID3D12GraphicsCommandList) {
    // SAFETY: an open list.
    unsafe {
        list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 64.0, Height: 64.0, MinDepth: 0.0, MaxDepth: 1.0 }]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: 64, bottom: 64 }]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    }
}

/// #187: a depth buffer the title made for unordered access too. The depth is cleared to
/// 1; the buffer goes to unordered access (the depth is copied into its companion), a
/// compute program writes 0.25 into its left half through an unordered-access view, which
/// names the companion; the buffer goes back to depth (the companion is copied back) and a
/// draw at depth 0.25 with the test "equal" passes on the left half only: the compute
/// write reached the depth test, and the right half kept the cleared depth through both
/// copies. Before the companion the view was refused and nothing passed.
fn depth_plane_written_by_compute(force_legacy: bool) {
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, force_legacy).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    let (depth_id, rt_id) = (ResourceId(1), ResourceId(2));
    let desc = TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 40, sample_count: 1, flags: 0x6, layout: 0, address: 0 };
    host.created(depth_id, &desc).expect("made");
    let depth = host.resource(depth_id).expect("depth");
    let companion = vcs_desc::d3d12::companion(&depth, 0).expect("a companion for the depth plane");
    assert!(vcs_desc::d3d12::companion(&depth, 1).is_none(), "no stencil plane");
    host.register(rt_id, &texture(&device, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COMMON).expect("target"), ResKind::Texture);
    let rt = host.resource(rt_id).expect("target");

    let views = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true);
    let dsvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, false);
    let rtvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false);
    // SAFETY: heaps of ours.
    let (uav_at, uav_gpu, dsv, rtv) = unsafe {
        (views.GetCPUDescriptorHandleForHeapStart(), views.GetGPUDescriptorHandleForHeapStart(), dsvs.GetCPUDescriptorHandleForHeapStart(), rtvs.GetCPUDescriptorHandleForHeapStart())
    };
    // The view the title's descriptor makes of the depth plane (32-bit float), made on
    // the companion as the view maker makes it.
    let h = vcs_desc::views::companion_view(&view(Usage::Uav, vcs_desc::formats::dxgi::R32_FLOAT));
    vcs_desc::d3d12::checked_view(&device, &companion, &h, uav_at).expect("a view of the companion");
    // SAFETY: views of live resources into heaps of ours.
    unsafe {
        device.CreateDepthStencilView(&depth, None, dsv);
        device.CreateRenderTargetView(&rt, None, rtv);
    }
    let (croot, cpso) = compute(
        &device,
        "RWTexture2D<float> d : register(u0);\n\
         [RootSignature(\"DescriptorTable(UAV(u0))\")]\n\
         [numthreads(8, 8, 1)] void main(uint2 id : SV_DispatchThreadID) { d[id] = 0.25; }\n",
    );
    let (groot, gpso) = draw(&device, "1, 1, 1, 1", DXGI_FORMAT_R8G8B8A8_UNORM, Some(D3D12_COMPARISON_FUNC_EQUAL));

    let mut rec = host.open(HostKind::Direct).expect("open");
    host.barriers(&mut rec, &[bar(&host, depth_id, ResKind::Texture, State::COMMON, State::DEPTH_WRITE), bar(&host, rt_id, ResKind::Texture, State::COMMON, State::RENDER_TARGET)]);
    // SAFETY: an open list; views of live resources.
    unsafe {
        rec.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
        rec.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
    }
    host.barriers(&mut rec, &[bar(&host, depth_id, ResKind::Texture, State::DEPTH_WRITE, State::UNORDERED_ACCESS)]);
    // SAFETY: as above.
    unsafe {
        rec.list.SetDescriptorHeaps(&[Some(views.clone())]);
        rec.list.SetComputeRootSignature(&croot);
        rec.list.SetPipelineState(&cpso);
        rec.list.SetComputeRootDescriptorTable(0, uav_gpu);
        // The left half: 32 of 64 columns.
        rec.list.Dispatch(4, 8, 1);
    }
    host.barriers(&mut rec, &[bar(&host, depth_id, ResKind::Texture, State::UNORDERED_ACCESS, State::DEPTH_WRITE)]);
    // SAFETY: as above.
    unsafe {
        rec.list.SetGraphicsRootSignature(&groot);
        rec.list.SetPipelineState(&gpso);
        rec.list.OMSetRenderTargets(1, Some(&raw const rtv), false, Some(&raw const dsv));
        viewport(&rec.list);
        rec.list.DrawInstanced(3, 1, 0, 0);
    }
    run(&host, q, rec);
    let pixels = read_texture(&host, q, &rt, DXGI_FORMAT_R8G8B8A8_UNORM, |rec| {
        host.barriers(rec, &[bar(&host, rt_id, ResKind::Texture, State::RENDER_TARGET, State::COPY_SOURCE)]);
    });
    let at = |x: usize, y: usize| &pixels[y * 256 + x * 4..y * 256 + x * 4 + 4];
    assert_eq!(at(10, 20), [255; 4], "the compute write is seen by the depth test");
    assert_eq!(at(31, 63), [255; 4]);
    assert_eq!(at(32, 20), [0; 4], "the cleared depth kept through the copies");
    assert_eq!(at(60, 5), [0; 4]);
    let c = host.companion_counters();
    assert_eq!((c.buffers, c.enters[0], c.leaves[0], c.copies), (1, 1, 1, 2), "{c:?}");
    assert_eq!((c.inside, c.released_inside), (0, 0), "left unordered access: {c:?}");
    assert!(host.debug_errors().is_empty(), "debug layer: {:#?}", host.debug_errors());
}

#[test]
fn device_a_depth_test_sees_a_depth_plane_compute_wrote() {
    depth_plane_written_by_compute(false);
}

#[test]
fn device_a_depth_test_sees_a_depth_plane_compute_wrote_with_legacy_barriers() {
    depth_plane_written_by_compute(true);
}

/// #189: a render target in B5G5R5A1, which a card may not draw to or write through
/// unordered access: its copy is made in the stand-in exactly where the card refuses the
/// format, a draw of (1, 0.5, 0, 1) into it through the target view the front end makes,
/// then a compute program samples it through the view the view maker makes and reads
/// the colour back (within a 5-bit step).
#[test]
fn device_draws_into_a_target_in_a_format_the_card_may_refuse_and_samples_it() {
    let Some(device) = device() else { return };
    let host = D3d12Host::new(&device, false).expect("host");
    let q = host.create_queue(HostKind::Direct, crate::HostPriority::Normal).expect("queue");
    let (rt_id, out_id) = (ResourceId(1), ResourceId(2));
    let desc = TitleResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format: 86, sample_count: 1, flags: 0x1, layout: 0, address: 0 };
    host.created(rt_id, &desc).expect("made");
    let rt = host.resource(rt_id).expect("target");
    // SAFETY: a resource of ours.
    let made = unsafe { rt.GetDesc() };
    let stood = vcs_desc::d3d12::target_stand_in(&device, 86) != 86;
    assert_eq!(made.Format.0 as u32, if stood { 28 } else { 86 }, "a stand-in exactly where the card refuses the format");
    assert_ne!(made.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0, 0, "drawn to");
    let target = DXGI_FORMAT(crate::resources::view_format(86, made.Format.0 as u32) as i32);
    target_view_ok(&rt, target, 0, 0, false).expect("a target view the card takes");
    host.register(out_id, &buffer(&device, 256, D3D12_HEAP_TYPE_DEFAULT).expect("buffer"), ResKind::Buffer);
    let out = host.resource(out_id).expect("buffer");

    let views = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, true);
    let rtvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false);
    // SAFETY: heaps of ours.
    let (srv_at, views_gpu, rtv, step) = unsafe {
        (
            views.GetCPUDescriptorHandleForHeapStart(),
            views.GetGPUDescriptorHandleForHeapStart(),
            rtvs.GetCPUDescriptorHandleForHeapStart(),
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
        )
    };
    // The view the title's descriptor of a B5G5R5A1 texture makes (its swizzle puts the
    // card's channels back in red-first order: identity on either copy).
    let read_as = vcs_desc::formats::host_format(vcs_desc::formats::gpu::B5G5R5A1_UNORM, Some(made.Format.0 as u32)).expect("a host format");
    vcs_desc::d3d12::checked_view(&device, &rt, &view(Usage::Srv, read_as.format), srv_at).expect("a view the card takes");
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 1, StructureByteStride: 16, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_NONE },
        },
    };
    // SAFETY: views of live resources into heaps of ours.
    unsafe {
        device.CreateUnorderedAccessView(&out, None, Some(&raw const uav), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: srv_at.ptr + step });
        device.CreateRenderTargetView(&rt, Some(&D3D12_RENDER_TARGET_VIEW_DESC { Format: target, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() }), rtv);
    }
    let (groot, gpso) = draw(&device, "1, 0.5, 0, 1", target, None);
    let (croot, cpso) = compute(
        &device,
        "Texture2D<float4> t : register(t0);\n\
         RWStructuredBuffer<float4> o : register(u0);\n\
         [RootSignature(\"DescriptorTable(SRV(t0), UAV(u0))\")]\n\
         [numthreads(1, 1, 1)] void main() { o[0] = t.Load(int3(5, 5, 0)); }\n",
    );
    let mut rec = host.open(HostKind::Direct).expect("open");
    host.barriers(&mut rec, &[bar(&host, rt_id, ResKind::Texture, State::COMMON, State::RENDER_TARGET), bar(&host, out_id, ResKind::Buffer, State::COMMON, State::UNORDERED_ACCESS)]);
    // SAFETY: an open list; views of live resources.
    unsafe {
        rec.list.SetGraphicsRootSignature(&groot);
        rec.list.SetPipelineState(&gpso);
        rec.list.OMSetRenderTargets(1, Some(&raw const rtv), false, None);
        viewport(&rec.list);
        rec.list.DrawInstanced(3, 1, 0, 0);
    }
    host.barriers(&mut rec, &[bar(&host, rt_id, ResKind::Texture, State::RENDER_TARGET, State::SHADER_RESOURCE)]);
    // SAFETY: as above.
    unsafe {
        rec.list.SetDescriptorHeaps(&[Some(views.clone())]);
        rec.list.SetComputeRootSignature(&croot);
        rec.list.SetPipelineState(&cpso);
        rec.list.SetComputeRootDescriptorTable(0, views_gpu);
        rec.list.Dispatch(1, 1, 1);
    }
    host.barriers(&mut rec, &[bar(&host, out_id, ResKind::Buffer, State::UNORDERED_ACCESS, State::COPY_SOURCE)]);
    let back = buffer(&device, 256, D3D12_HEAP_TYPE_READBACK).expect("readback");
    // SAFETY: as above.
    unsafe { rec.list.CopyBufferRegion(&back, 0, &out, 0, 16) };
    run(&host, q, rec);
    let bytes = map(&back, 16);
    let c: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let want = [1.0, 0.5, 0.0, 1.0];
    for (got, want) in c.iter().zip(want) {
        assert!((got - want).abs() <= 1.0 / 31.0 + 1e-3, "read {c:?}, drew {want:?}");
    }
    assert!(host.debug_errors().is_empty(), "debug layer: {:#?}", host.debug_errors());
}
