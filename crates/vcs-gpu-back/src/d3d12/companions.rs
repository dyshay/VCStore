//! The companions of depth buffers the title writes through unordered access, on the
//! device ([`crate::companion`] has the why and the steps).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_TEXTURE_COPY_LOCATION,
    D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, D3D12_TEXTURE_LAYOUT_UNKNOWN,
    ID3D12Device, ID3D12Device10, ID3D12GraphicsCommandList, ID3D12ProtectedResourceSession, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

use crate::barrier::BarrierModel;
use crate::companion::{CompanionCounters, Shape};
use crate::resources::{TitleResourceDesc, companion_formats, host_format};

/// A depth buffer's companions: plane 0's and plane 1's, where it has one.
pub struct Companions {
    pub shape: Shape,
    pub planes: [Option<ID3D12Resource>; 2],
    /// Whether the last sync recorded moved the buffer into unordered access (the
    /// companions hold its planes), for the census ([`CompanionCounters::inside`]).
    pub inside: bool,
}

/// The companions of title texture `desc`, whose host copy is `depth`, if the title asked
/// for it to be written through unordered access ([`companion_formats`]): made in the
/// unordered-access state (layout, with enhanced barriers), where they rest, and set on
/// `depth` as its private data, where views find them (`vcs_desc::d3d12::companion`).
pub fn make(
    device: &ID3D12Device,
    model: BarrierModel,
    depth: &ID3D12Resource,
    desc: &TitleResourceDesc,
    counters: &mut CompanionCounters,
) -> Option<Companions> {
    // Asked: depth-stencil and unordered access.
    if desc.flags & 0x6 != 0x6 {
        return None;
    }
    let formats = companion_formats(desc);
    let planes_of: u32 = if matches!(vcs_desc::formats::family(host_format(desc.format)), 19 | 44) { 2 } else { 1 };
    // SAFETY: a query of a live resource of ours.
    let d = unsafe { depth.GetDesc() };
    let mut planes: [Option<ID3D12Resource>; 2] = [None, None];
    for (p, format) in [formats.0, formats.1].into_iter().enumerate().take(planes_of as usize) {
        let Some(format) = format else {
            counters.planes_without += 1;
            continue;
        };
        match texture(device, model, &d, format) {
            Ok(c) => {
                let guid = if p == 0 { vcs_desc::d3d12::COMPANION_DEPTH } else { vcs_desc::d3d12::COMPANION_STENCIL };
                // SAFETY: an interface on a resource of ours; the runtime holds a reference.
                let _ = unsafe { depth.SetPrivateDataInterface(&raw const guid, &c) };
                planes[p] = Some(c);
            }
            Err(e) => {
                counters.planes_without += 1;
                tracing::warn!(%e, format, plane = p, "no companion for a depth plane the title writes through unordered access");
            }
        }
    }
    if planes.iter().all(Option::is_none) {
        return None;
    }
    counters.buffers += 1;
    Some(Companions {
        shape: Shape {
            mips: u32::from(d.MipLevels.max(1)),
            layers: u32::from(d.DepthOrArraySize.max(1)),
            planes: planes_of,
            has: [planes[0].is_some(), planes[1].is_some()],
        },
        planes,
        inside: false,
    })
}

/// A colour texture of `depth`'s size, mips and layers in `format`, for unordered access,
/// made in that state.
fn texture(device: &ID3D12Device, model: BarrierModel, depth: &D3D12_RESOURCE_DESC, format: u32) -> windows::core::Result<ID3D12Resource> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: depth.Width,
        Height: depth.Height,
        DepthOrArraySize: depth.DepthOrArraySize,
        MipLevels: depth.MipLevels,
        Format: DXGI_FORMAT(format as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // An enhanced host names its layouts: the companion is made in the one it rests in.
    if model == BarrierModel::Enhanced
        && let Ok(d10) = device.cast::<ID3D12Device10>()
    {
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: desc.Dimension,
            Width: desc.Width,
            Height: desc.Height,
            DepthOrArraySize: desc.DepthOrArraySize,
            MipLevels: desc.MipLevels,
            Format: desc.Format,
            SampleDesc: desc.SampleDesc,
            Layout: desc.Layout,
            Flags: desc.Flags,
            ..Default::default()
        };
        // SAFETY: plain resource creation.
        unsafe {
            d10.CreateCommittedResource3(
                &raw const props,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc1,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                None,
                None::<&ID3D12ProtectedResourceSession>,
                None,
                &raw mut out,
            )?;
        }
    } else {
        // SAFETY: plain resource creation.
        unsafe {
            device.CreateCommittedResource(
                &raw const props,
                D3D12_HEAP_FLAG_NONE,
                &raw const desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &raw mut out,
            )?;
        }
    }
    out.ok_or_else(|| windows::core::Error::from(windows::core::HRESULT(-2_147_467_259)))
}

/// Records the whole-subresource copy between `depth`'s sub-resource `dsub` and
/// `companion`'s `csub`, into the companion or out of it. Both are in the copy states the
/// steps before put them in.
pub fn copy(list: &ID3D12GraphicsCommandList, depth: &ID3D12Resource, dsub: u32, companion: &ID3D12Resource, csub: u32, into_companion: bool) {
    let at = |r: &ID3D12Resource, sub: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer; both resources outlive the call.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
    };
    let (dst, src) = if into_companion { (at(companion, csub), at(depth, dsub)) } else { (at(depth, dsub), at(companion, csub)) };
    // SAFETY: an open list; whole subresources of live textures of one copy family.
    unsafe { list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None) };
}
