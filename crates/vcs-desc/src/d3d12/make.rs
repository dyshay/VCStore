//! Host views and samplers from the card's words, on D3D12.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BUFFER_SRV, D3D12_BUFFER_SRV_FLAG_NONE, D3D12_BUFFER_SRV_FLAG_RAW, D3D12_BUFFER_UAV,
    D3D12_BUFFER_UAV_FLAG_NONE, D3D12_BUFFER_UAV_FLAG_RAW, D3D12_COMPARISON_FUNC,
    D3D12_CONSTANT_BUFFER_VIEW_DESC, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_FILTER, D3D12_SAMPLER_DESC,
    D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_BUFFER,
    D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
    D3D12_SRV_DIMENSION_TEXTURE2DMS, D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
    D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SRV_DIMENSION_TEXTURECUBE,
    D3D12_SRV_DIMENSION_TEXTURECUBEARRAY, D3D12_TEX1D_ARRAY_SRV, D3D12_TEX1D_ARRAY_UAV,
    D3D12_TEX1D_SRV, D3D12_TEX1D_UAV, D3D12_TEX2D_ARRAY_SRV, D3D12_TEX2D_ARRAY_UAV,
    D3D12_TEX2D_SRV, D3D12_TEX2D_UAV, D3D12_TEX2DMS_ARRAY_SRV, D3D12_TEX2DMS_SRV, D3D12_TEX3D_SRV,
    D3D12_TEX3D_UAV, D3D12_TEXCUBE_ARRAY_SRV, D3D12_TEXCUBE_SRV, D3D12_TEXTURE_ADDRESS_MODE,
    D3D12_UAV_DIMENSION_BUFFER, D3D12_UAV_DIMENSION_TEXTURE1D, D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
    D3D12_UAV_DIMENSION_TEXTURE3D, D3D12_UNORDERED_ACCESS_VIEW_DESC,
    D3D12_UNORDERED_ACCESS_VIEW_DESC_0, ID3D12Device, ID3D12Resource,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS17, D3D12_FEATURE_D3D12_OPTIONS19, D3D12_FEATURE_DATA_D3D12_OPTIONS17,
    D3D12_FEATURE_DATA_D3D12_OPTIONS19, D3D12_SAMPLER_DESC2,
    D3D12_SAMPLER_DESC2_0, D3D12_SAMPLER_FLAGS, ID3D12Device11,
};
use windows::core::Interface;
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

use windows::Win32::Graphics::Direct3D12::{D3D12_FEATURE_DATA_FORMAT_SUPPORT, D3D12_FEATURE_FORMAT_SUPPORT};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::check::{ResourceFacts, check};

use super::D3d12Maker;
use crate::decode::{Sampler, View};
use crate::formats::{dxgi, uav_format};
use crate::host::{MakeError, Usage};
use crate::views::{HostDim, HostResource, HostSampler, HostView, SamplerCaps, approximations, companion_view, host_sampler, host_view};

/// What the resource side answers for a view's address: the host resource that holds
/// it. The address may lie inside the resource (buffers, stencil planes).
pub trait Resolve {
    /// The host resource holding `address`.
    fn resolve(&self, address: u64) -> Option<(ID3D12Resource, HostResource)>;
    /// A buffer holding `address`, for a buffer view of memory a texture also holds: on
    /// the console memory is memory, and a title reads or writes a texture's bytes through
    /// a buffer view (a decompressor filling it, a copy shader); D3D12 makes no buffer view
    /// of a texture. Default: [`Resolve::resolve`] when that is no texture.
    fn buffer(&self, address: u64) -> Option<(ID3D12Resource, HostResource)> {
        self.resolve(address).filter(|(_, info)| info.texture.is_none())
    }
    /// See [`crate::Host::generation`].
    fn generation(&self, _view: &View) -> u32 {
        0
    }
    /// A host texture for an image view whose address no texture resource holds (the
    /// title made the view from memory and a layout of its own, with no resource): one
    /// made from the view's own description. Default: none.
    fn image(&self, _view: &crate::decode::ImageView) -> Option<(ID3D12Resource, HostResource)> {
        None
    }
}

/// [`D3d12Maker`] from the card's words: host views and samplers that read what the
/// title's descriptors name ([`crate::views`]), in the resources [`Resolve`] names.
pub struct ViewMaker<R> {
    /// The resource side.
    pub resolve: R,
}

impl<R: Resolve> D3d12Maker for ViewMaker<R> {
    fn generation(&self, view: &View) -> u32 {
        self.resolve.generation(view)
    }

    fn make(
        &mut self,
        device: &ID3D12Device,
        view: &View,
        usage: Usage,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<(), MakeError> {
        let address = match view {
            View::Null => return Err(MakeError("a null view has no host view")),
            View::Buffer(b) => b.address,
            View::Image(i) => i.address,
        };
        let mut found = self.resolve.resolve(address);
        // A buffer view of a texture's memory: the buffer that holds the same bytes.
        if let View::Buffer(_) = view
            && found.as_ref().is_some_and(|(_, info)| info.texture.is_some())
            && let Some(b) = self.resolve.buffer(address)
        {
            found = Some(b);
        }
        // An image whose address lies in title memory but in no texture: a texture of the
        // view's own description.
        if let View::Image(i) = view
            && found.as_ref().is_none_or(|(_, info)| info.texture.is_none())
            && let Some(t) = self.resolve.image(i)
        {
            found = Some(t);
        }
        let made = found
            .ok_or(MakeError("no host resource holds the address"))
            .and_then(|(resource, info)| Ok((resource, host_view(view, usage, &info)?)));
        let (resource, h) = made.inspect_err(|e| note_unmade(e.0, address))?;
        // Unordered access to a depth buffer's plane: its companion's
        // ([`crate::views::companion_view`]).
        if h.usage == Usage::Uav
            && let Some(c) = companion(&resource, h.plane)
        {
            COMPANION_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return checked_view(device, &c, &companion_view(&h), at);
        }
        checked_view(device, &resource, &h, at)
    }

    fn make_sampler(
        &mut self,
        device: &ID3D12Device,
        sampler: &Sampler,
        at: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<(), MakeError> {
        create_sampler(device, sampler, at);
        Ok(())
    }
}

/// Makes the host sampler of the card's words `sampler` at `at`, a slot of a sampler
/// heap: with `CreateSampler2` when it needs texel coordinates and the device has them,
/// else `CreateSampler`. What the host could only approximate is noted
/// ([`new_sampler_approximations`]).
pub fn create_sampler(device: &ID3D12Device, sampler: &Sampler, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let h = host_sampler(sampler, sampler_caps(device));
    note_approx(h.approx);
    if h.flags != 0
        && let Ok(device11) = device.cast::<ID3D12Device11>()
    {
        let desc = sampler_desc2(&h);
        // SAFETY: a sampler into a slot of the caller's sampler heap.
        unsafe { device11.CreateSampler2(&raw const desc, at) };
        return;
    }
    let desc = sampler_desc(&h);
    // SAFETY: a sampler into a slot of the caller's sampler heap.
    unsafe { device.CreateSampler(&raw const desc, at) };
}

/// What `device`'s samplers can do (`D3D12_OPTIONS17` and `D3D12_OPTIONS19`; a runtime
/// that does not know a query has neither), asked once per device.
#[must_use]
pub fn sampler_caps(device: &ID3D12Device) -> SamplerCaps {
    /// Devices asked, by their pointer, each held so its pointer is not reused.
    static ASKED: Mutex<Vec<(usize, HeldDevice, SamplerCaps)>> = Mutex::new(Vec::new());
    let raw = device.as_raw() as usize;
    let mut asked = ASKED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(e) = asked.iter().find(|e| e.0 == raw) {
        return e.2;
    }
    let mut o17 = D3D12_FEATURE_DATA_D3D12_OPTIONS17::default();
    let mut o19 = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    // SAFETY: each writes its structure, of the size given; an older runtime returns an
    // error.
    let (has17, has19) = unsafe {
        (
            device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS17, (&raw mut o17).cast(), size_of_val(&o17) as u32)
                .is_ok(),
            device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS19, (&raw mut o19).cast(), size_of_val(&o19) as u32)
                .is_ok(),
        )
    };
    let caps = SamplerCaps {
        aniso_point_mip: has19 && o19.AnisoFilterWithPointMipSupported.as_bool(),
        non_normalized: has17 && o17.NonNormalizedCoordinateSamplersSupported.as_bool(),
    };
    asked.push((raw, HeldDevice(device.clone()), caps));
    caps
}

struct HeldDevice(#[allow(dead_code)] ID3D12Device);

// SAFETY: D3D12 devices are free-threaded; held only to keep the pointer in use.
unsafe impl Send for HeldDevice {}

/// The approximations noted so far, and those already told.
static APPROX: Mutex<(u16, u16)> = Mutex::new((0, 0));

fn note_approx(bits: u16) {
    if bits != 0 {
        APPROX.lock().unwrap_or_else(PoisonError::into_inner).0 |= bits;
    }
}

/// The approximations samplers were first made with since the last call, once each (for
/// the run's log; this crate logs nothing itself).
pub fn new_sampler_approximations() -> Vec<&'static str> {
    let mut a = APPROX.lock().unwrap_or_else(PoisonError::into_inner);
    let new = a.0 & !a.1;
    a.1 |= new;
    approximations(new).collect()
}

/// `D3D12_SAMPLER_DESC` of a host sampler (its flags left out).
#[must_use]
pub fn sampler_desc(h: &HostSampler) -> D3D12_SAMPLER_DESC {
    let mode = |m: u32| D3D12_TEXTURE_ADDRESS_MODE(m as i32);
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER(h.filter as i32),
        AddressU: mode(h.address[0]),
        AddressV: mode(h.address[1]),
        AddressW: mode(h.address[2]),
        MipLODBias: h.mip_lod_bias,
        MaxAnisotropy: h.max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(h.comparison as i32),
        BorderColor: h.border,
        MinLOD: h.min_lod,
        MaxLOD: h.max_lod,
    }
}

/// `D3D12_SAMPLER_DESC2` of a host sampler, with its flags.
#[must_use]
pub fn sampler_desc2(h: &HostSampler) -> D3D12_SAMPLER_DESC2 {
    let d = sampler_desc(h);
    D3D12_SAMPLER_DESC2 {
        Filter: d.Filter,
        AddressU: d.AddressU,
        AddressV: d.AddressV,
        AddressW: d.AddressW,
        MipLODBias: d.MipLODBias,
        MaxAnisotropy: d.MaxAnisotropy,
        ComparisonFunc: d.ComparisonFunc,
        Anonymous: D3D12_SAMPLER_DESC2_0 { FloatBorderColor: d.BorderColor },
        MinLOD: d.MinLOD,
        MaxLOD: d.MaxLOD,
        Flags: D3D12_SAMPLER_FLAGS(h.flags as i32),
    }
}

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` of a host view used as a shader resource.
#[must_use]
pub fn srv_desc(h: &HostView) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let (first, mips, layers, clamp) = (h.first_mip, h.mips, h.layers, h.min_lod);
    let (dimension, anonymous) = match h.dim {
        HostDim::Buffer => (
            D3D12_SRV_DIMENSION_BUFFER,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: h.first_element,
                    NumElements: h.elements,
                    StructureByteStride: h.stride,
                    Flags: if h.format == dxgi::R32_TYPELESS {
                        D3D12_BUFFER_SRV_FLAG_RAW
                    } else {
                        D3D12_BUFFER_SRV_FLAG_NONE
                    },
                },
            },
        ),
        HostDim::Tex1d => (
            D3D12_SRV_DIMENSION_TEXTURE1D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV {
                    MostDetailedMip: first,
                    MipLevels: mips,
                    ResourceMinLODClamp: clamp,
                },
            },
        ),
        HostDim::Tex1dArray => (
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                    MostDetailedMip: first,
                    MipLevels: mips,
                    FirstArraySlice: h.first_layer,
                    ArraySize: layers,
                    ResourceMinLODClamp: clamp,
                },
            },
        ),
        HostDim::Tex2d => (
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: first,
                    MipLevels: mips,
                    PlaneSlice: h.plane,
                    ResourceMinLODClamp: clamp,
                },
            },
        ),
        HostDim::Tex2dArray => (
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: first,
                    MipLevels: mips,
                    FirstArraySlice: h.first_layer,
                    ArraySize: layers,
                    PlaneSlice: h.plane,
                    ResourceMinLODClamp: clamp,
                },
            },
        ),
        HostDim::Tex2dMs => (
            D3D12_SRV_DIMENSION_TEXTURE2DMS,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMS: D3D12_TEX2DMS_SRV::default(),
            },
        ),
        HostDim::Tex2dMsArray => (
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV {
                    FirstArraySlice: h.first_layer,
                    ArraySize: layers,
                },
            },
        ),
        HostDim::Tex3d => (
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MostDetailedMip: first,
                    MipLevels: mips,
                    ResourceMinLODClamp: clamp,
                },
            },
        ),
        HostDim::Cube => (
            D3D12_SRV_DIMENSION_TEXTURECUBE,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV {
                    MostDetailedMip: first,
                    MipLevels: mips,
                    ResourceMinLODClamp: clamp,
                },
            },
        ),
        HostDim::CubeArray => (
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                    MostDetailedMip: first,
                    MipLevels: mips,
                    First2DArrayFace: h.first_layer,
                    NumCubes: layers / 6,
                    ResourceMinLODClamp: clamp,
                },
            },
        ),
    };
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(h.format as i32),
        ViewDimension: dimension,
        Shader4ComponentMapping: h.mapping,
        Anonymous: anonymous,
    }
}

/// `D3D12_UNORDERED_ACCESS_VIEW_DESC` of a host view used for unordered access.
#[must_use]
pub fn uav_desc(h: &HostView) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mip = h.first_mip;
    let (dimension, anonymous) = match h.dim {
        HostDim::Buffer => (
            D3D12_UAV_DIMENSION_BUFFER,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: h.first_element,
                    NumElements: h.elements,
                    StructureByteStride: h.stride,
                    CounterOffsetInBytes: 0,
                    Flags: if h.format == dxgi::R32_TYPELESS {
                        D3D12_BUFFER_UAV_FLAG_RAW
                    } else {
                        D3D12_BUFFER_UAV_FLAG_NONE
                    },
                },
            },
        ),
        HostDim::Tex1d => (
            D3D12_UAV_DIMENSION_TEXTURE1D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_UAV { MipSlice: mip },
            },
        ),
        HostDim::Tex1dArray => (
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_UAV {
                    MipSlice: mip,
                    FirstArraySlice: h.first_layer,
                    ArraySize: h.layers,
                },
            },
        ),
        HostDim::Tex2d => (
            D3D12_UAV_DIMENSION_TEXTURE2D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV {
                    MipSlice: mip,
                    PlaneSlice: h.plane,
                },
            },
        ),
        HostDim::Tex3d => (
            D3D12_UAV_DIMENSION_TEXTURE3D,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_UAV {
                    MipSlice: mip,
                    FirstWSlice: 0,
                    WSize: u32::MAX,
                },
            },
        ),
        // `views` gives unordered access no cube or multisampled dimension.
        _ => (
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
            D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                    MipSlice: mip,
                    FirstArraySlice: h.first_layer,
                    ArraySize: h.layers,
                    PlaneSlice: h.plane,
                },
            },
        ),
    };
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        // No sRGB format takes unordered access: its linear twin ([`uav_format`]).
        Format: DXGI_FORMAT(uav_format(h.format) as i32),
        ViewDimension: dimension,
        Anonymous: anonymous,
    }
}

/// The private data a host resource made castable to every format of its size carries
/// (`vcs-gpu-back`'s copies of the title's textures): [`check`] then allows those formats.
pub const CASTABLE: windows::core::GUID = windows::core::GUID::from_u128(0x7c5a_1e2b_93d4_4f0e_a6b1_0d3c_5e7f_9a21);

/// The private data a host depth buffer written through unordered access carries: the
/// colour textures standing for its depth plane and its stencil plane in such writes
/// (`vcs-gpu-back`'s companions; [`companion`]).
pub const COMPANION_DEPTH: windows::core::GUID = windows::core::GUID::from_u128(0x3e1f_6a42_0c9b_4d7e_9a55_21b8_c4d0_7f13);
/// See [`COMPANION_DEPTH`].
pub const COMPANION_STENCIL: windows::core::GUID = windows::core::GUID::from_u128(0x3e1f_6a42_0c9b_4d7e_9a55_21b8_c4d0_7f14);

/// The companion of plane `plane` of `resource` (a depth buffer the title also writes
/// through unordered access), if it has one.
#[must_use]
pub fn companion(resource: &ID3D12Resource, plane: u32) -> Option<ID3D12Resource> {
    let guid = if plane == 0 { COMPANION_DEPTH } else { COMPANION_STENCIL };
    let mut size = size_of::<usize>() as u32;
    let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: a query of the caller's resource into a pointer-sized local; the data, when
    // set, is an interface pointer the runtime added a reference to for us.
    let got = unsafe { resource.GetPrivateData(&raw const guid, &raw mut size, Some((&raw mut raw).cast())) };
    if got.is_err() || raw.is_null() || size != size_of::<usize>() as u32 {
        return None;
    }
    // SAFETY: an interface pointer set with `SetPrivateDataInterface`, whose reference the
    // query gave us: owned from here.
    let unknown = unsafe { windows::core::IUnknown::from_raw(raw) };
    unknown.cast().ok()
}

/// Unordered-access views made on a depth buffer's companion so far.
static COMPANION_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Unordered-access views made on depth buffers' companions so far ([`companion`]).
pub fn companion_views() -> u64 {
    COMPANION_VIEWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// What [`crate::check`] needs of `resource`.
#[must_use]
pub fn facts(resource: &ID3D12Resource) -> ResourceFacts {
    // SAFETY: queries of the caller's resource; the private data is one byte if any.
    let (d, castable) = unsafe {
        let d = resource.GetDesc();
        let mut size = 1u32;
        let mut flag = 0u8;
        let guid = CASTABLE;
        let castable = resource.GetPrivateData(&raw const guid, &raw mut size, Some((&raw mut flag).cast())).is_ok() && flag == 1;
        (d, castable)
    };
    ResourceFacts {
        dimension: d.Dimension.0 as u32,
        format: d.Format.0 as u32,
        width: d.Width,
        depth_or_array: u32::from(d.DepthOrArraySize),
        mips: u32::from(d.MipLevels),
        samples: d.SampleDesc.Count,
        flags: d.Flags.0 as u32,
        castable,
    }
}

/// The card's `D3D12_FORMAT_SUPPORT1` bits for `format`, asked once per format (0 for a
/// format the card does not know). Shared by every check made before a void D3D12 call.
#[must_use]
pub fn format_support(device: &ID3D12Device, format: u32) -> u32 {
    supports(device, format)
}

/// The format a host texture the card writes is made in for `format` on `device`: its
/// stand-in where the card refuses the format to draw or to write through typed
/// unordered-access views ([`crate::formats::stand_in`]), else `format`. Pipelines, views
/// and the textures themselves all ask this, so they agree.
#[must_use]
pub fn target_stand_in(device: &ID3D12Device, format: u32) -> u32 {
    if !crate::formats::STAND_INS.iter().any(|&(f, _)| f == format) {
        return format;
    }
    crate::formats::stand_in(format, supports(device, format))
}

fn supports(device: &ID3D12Device, format: u32) -> u32 {
    static KNOWN: Mutex<BTreeMap<u32, u32>> = Mutex::new(BTreeMap::new());
    let mut known = KNOWN.lock().unwrap_or_else(PoisonError::into_inner);
    *known.entry(format).or_insert_with(|| {
        let mut f = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT(format as i32), ..Default::default() };
        // SAFETY: a feature structure of its size.
        let ok = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut f).cast(), size_of_val(&f) as u32) }.is_ok();
        if ok { f.Support1.0 as u32 } else { 0 }
    })
}

/// Views not made before D3D12 is asked (no host resource holds the address; the view
/// does not fit the host resource, as an image view of the window buffer), by reason.
static UNMADE: Mutex<Vec<(&'static str, u64, u64)>> = Mutex::new(Vec::new());

fn note_unmade(why: &'static str, address: u64) {
    let mut unmade = UNMADE.lock().unwrap_or_else(PoisonError::into_inner);
    match unmade.iter_mut().find(|e| e.0 == why) {
        Some(e) => e.1 += 1,
        None => unmade.push((why, 1, address)),
    }
}

/// Views not made so far because they do not fit a host resource, by reason (an image
/// view of a texture the host keeps no copy of reads its address in the window buffer:
/// "an image view of a buffer"), with the address of the first.
pub fn unmade() -> Vec<(&'static str, u64, String)> {
    UNMADE.lock().unwrap_or_else(PoisonError::into_inner).iter().map(|e| (e.0, e.1, format!("{:#x}", e.2))).collect()
}

/// The views refused, by reason, view format and kind of resource: how many, and the
/// first, as asked; whether it was told ([`new_refusals`]).
static REFUSED: Mutex<Vec<Refused>> = Mutex::new(Vec::new());

/// Reason, view format, kind of resource ([`resource_kind`]), how many, the first, whether
/// it was told.
type Refused = (&'static str, u32, &'static str, u64, String, bool);

/// What a host resource was made for, for the census of views refused (#187 tells depth
/// buffers apart from textures made with neither render target nor unordered access).
#[must_use]
pub const fn resource_kind(r: &ResourceFacts) -> &'static str {
    const RENDER_TARGET: u32 = 0x1;
    const DEPTH_STENCIL: u32 = 0x2;
    const UNORDERED_ACCESS: u32 = 0x4;
    if r.dimension == 1 {
        "buffer"
    } else if r.flags & DEPTH_STENCIL != 0 {
        "depth"
    } else if r.flags & RENDER_TARGET != 0 {
        "render target"
    } else if r.flags & UNORDERED_ACCESS != 0 {
        "unordered access"
    } else {
        "neither render target nor unordered access"
    }
}

fn note_refused(why: &'static str, r: &ResourceFacts, h: &HostView) {
    let kind = resource_kind(r);
    let mut refused = REFUSED.lock().unwrap_or_else(PoisonError::into_inner);
    match refused.iter_mut().find(|e| e.0 == why && e.1 == h.format && e.2 == kind) {
        Some(e) => e.3 += 1,
        None => refused.push((why, h.format, kind, 1, format!("resource {r:?}, view {h:?}"), false)),
    }
}

/// The reasons views were first refused for since the last call, once per view format
/// and kind of resource, each with the first view refused for it (for the run's log; this
/// crate logs nothing itself).
pub fn new_refusals() -> Vec<String> {
    let mut refused = REFUSED.lock().unwrap_or_else(PoisonError::into_inner);
    refused
        .iter_mut()
        .filter(|e| !e.5)
        .map(|e| {
            e.5 = true;
            format!("{} (format {}, {}): {}", e.0, e.1, e.2, e.4)
        })
        .collect()
}

/// Views refused so far, by reason and kind of resource.
pub fn refusals() -> Vec<(&'static str, &'static str, u64)> {
    let refused = REFUSED.lock().unwrap_or_else(PoisonError::into_inner);
    let mut out: Vec<(&'static str, &'static str, u64)> = Vec::new();
    for e in refused.iter() {
        match out.iter_mut().find(|o| o.0 == e.0 && o.1 == e.2) {
            Some(o) => o.2 += e.3,
            None => out.push((e.0, e.2, e.3)),
        }
    }
    out
}

/// Views refused so far by view format and kind of resource, the most first (at most
/// `n`): which formats the card refuses for which use (#189).
pub fn refusals_by_format(n: usize) -> Vec<(u32, &'static str, u64)> {
    let refused = REFUSED.lock().unwrap_or_else(PoisonError::into_inner);
    let mut out: Vec<(u32, &'static str, u64)> = Vec::new();
    for e in refused.iter() {
        match out.iter_mut().find(|o| o.0 == e.1 && o.1 == e.2) {
            Some(o) => o.2 += e.3,
            None => out.push((e.1, e.2, e.3)),
        }
    }
    out.sort_by_key(|o| std::cmp::Reverse(o.2));
    out.truncate(n);
    out
}

/// Unordered-access views made in the linear twin of the sRGB format they name, by that
/// format: how many; whether it was told ([`new_linearised`]).
static LINEARISED: Mutex<Vec<(u32, u64, bool)>> = Mutex::new(Vec::new());

fn note_linearised(format: u32) {
    let mut seen = LINEARISED.lock().unwrap_or_else(PoisonError::into_inner);
    match seen.iter_mut().find(|e| e.0 == format) {
        Some(e) => e.1 += 1,
        None => seen.push((format, 1, false)),
    }
}

/// The sRGB formats unordered-access views were first made linear for since the last
/// call (for the run's log): a shader storing through such a view writes its values
/// unconverted, with no sRGB encoding.
pub fn new_linearised() -> Vec<String> {
    let mut seen = LINEARISED.lock().unwrap_or_else(PoisonError::into_inner);
    seen.iter_mut()
        .filter(|e| !e.2)
        .map(|e| {
            e.2 = true;
            format!("format {} made as {}", e.0, uav_format(e.0))
        })
        .collect()
}

/// `h` as it is made: an unordered-access view in the linear twin of an sRGB format
/// ([`uav_format`]), which D3D12 takes; any other view as it is.
#[must_use]
pub fn as_made(h: &HostView) -> HostView {
    match h.usage {
        Usage::Uav | Usage::UavRaw => HostView { format: uav_format(h.format), ..*h },
        _ => *h,
    }
}

/// [`create_view`] once [`crate::check`] says D3D12 takes the view.
///
/// # Errors
/// The reason it does not (the view is not made).
pub fn checked_view(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    h: &HostView,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Result<(), MakeError> {
    let r = facts(resource);
    let made = as_made(h);
    if let Err(e) = check(&r, &made, |f| supports(device, f)) {
        note_refused(e.0, &r, &made);
        return Err(e);
    }
    if made.format != h.format {
        note_linearised(h.format);
    }
    create_view(device, resource, &made, at);
    Ok(())
}

/// Makes host view `h` of `resource` at `at`, a slot of a view heap, unchecked
/// ([`checked_view`] checks it first).
pub fn create_view(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    h: &HostView,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    match h.usage {
        Usage::Cbv => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                // SAFETY: a query of the caller's buffer.
                BufferLocation: unsafe { resource.GetGPUVirtualAddress() } + h.first_element,
                SizeInBytes: h.elements,
            };
            // SAFETY: a view of a live buffer into a slot of the caller's heap.
            unsafe { device.CreateConstantBufferView(Some(&raw const desc), at) };
        }
        Usage::Uav | Usage::UavRaw => {
            let desc = uav_desc(h);
            // SAFETY: as above.
            unsafe {
                device.CreateUnorderedAccessView(
                    resource,
                    None::<&ID3D12Resource>,
                    Some(&raw const desc),
                    at,
                );
            }
        }
        Usage::Srv | Usage::SrvRaw => {
            let desc = srv_desc(h);
            // SAFETY: as above.
            unsafe { device.CreateShaderResourceView(resource, Some(&raw const desc), at) };
        }
    }
}
