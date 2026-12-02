//! Decoded descriptors to the host views that read the same bytes, in host-neutral terms
//! ([`d3d12`](crate::d3d12) turns them into D3D12 descriptions).
//!
//! New code. A console descriptor names memory by address; the resource side says which
//! host resource holds that address ([`HostResource`]), and this module says how to view
//! it: the host format that reads what the card's format stores (with the swizzle as a
//! component mapping), the dimension, the mip and layer ranges (the console's are
//! absolute in the resource, as the host's are), the buffer's first element and count.
//!
//! How a shader uses a view ([`Usage`]) decides its kind: raw usages get raw views,
//! unordered access gets a UAV (one mip, no cubes, no swizzle), constant buffers a CBV.

use crate::decode::{BufferView, Dim, Filter, ImageView, MipFilter, Sampler, Sel, View};
use crate::encode::border_color;
use crate::formats::{self, dxgi, element_bytes, host_format};
use crate::host::{MakeError, Usage};

/// The host resource that holds a view's address, as the resource side reports it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostResource {
    /// The title address it starts at.
    pub address: u64,
    /// Its bytes (buffers; 0 if unknown).
    pub bytes: u64,
    /// A texture's DXGI format; `None` for a buffer.
    pub texture: Option<u32>,
}

/// A host view's dimension (`D3D12_SRV_DIMENSION` order).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum HostDim {
    /// A buffer.
    Buffer,
    /// 1D.
    Tex1d,
    /// 1D array.
    Tex1dArray,
    /// 2D.
    Tex2d,
    /// 2D array.
    Tex2dArray,
    /// 2D multisampled.
    Tex2dMs,
    /// 2D multisampled array.
    Tex2dMsArray,
    /// 3D.
    Tex3d,
    /// Cube.
    Cube,
    /// Cube array.
    CubeArray,
}

/// A host view, in the terms of D3D12's view descriptions.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct HostView {
    /// What kind of view.
    pub usage: Usage,
    /// DXGI format (`R32_TYPELESS` for raw buffers, 0 for structured ones and CBVs).
    pub format: u32,
    /// Dimension.
    pub dim: HostDim,
    /// `Shader4ComponentMapping` (shader-resource views).
    pub mapping: u32,
    /// First mip (UAVs: the mip slice).
    pub first_mip: u32,
    /// Mips (1 for UAVs).
    pub mips: u32,
    /// First layer (cube arrays: the first face).
    pub first_layer: u32,
    /// Layers (cube arrays: faces).
    pub layers: u32,
    /// Plane (1: stencil).
    pub plane: u32,
    /// LOD clamp.
    pub min_lod: f32,
    /// Buffers: first element, from the host resource's start (constant buffers: the
    /// offset in bytes).
    pub first_element: u64,
    /// Buffers: elements (constant buffers: bytes, a multiple of 256).
    pub elements: u32,
    /// Structured buffers: bytes per element.
    pub stride: u32,
}

const IDENTITY: u32 = 0x1688;

/// The component mapping that gives channel i the card's `swizzle[i]`, the host format
/// holding the card's channel k in host component `channel[k]`.
fn mapping(swizzle: [Sel; 4], channel: [u8; 4]) -> u32 {
    let mut m = 1 << 12;
    for (i, s) in swizzle.iter().enumerate() {
        let c = match s {
            Sel::X => u32::from(channel[0]),
            Sel::Y => u32::from(channel[1]),
            Sel::Z => u32::from(channel[2]),
            Sel::W => u32::from(channel[3]),
            Sel::Zero => 4,
            Sel::One => 5,
        };
        m |= c << (3 * i);
    }
    m
}

/// The host view that reads what `view` names, used as `usage`, in `resource`.
pub fn host_view(
    view: &View,
    usage: Usage,
    resource: &HostResource,
) -> Result<HostView, MakeError> {
    match view {
        View::Null => Err(MakeError("a null view has no host view")),
        View::Buffer(b) => buffer(b, usage, resource),
        View::Image(i) => image(i, usage, resource),
    }
}

fn empty(usage: Usage) -> HostView {
    HostView {
        usage,
        format: 0,
        dim: HostDim::Buffer,
        mapping: IDENTITY,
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

/// The dimension of the null view a slot takes when `view`, used as `usage`, cannot be
/// made (no host resource holds it, or the host refused it): the dimension its host view
/// would have had. A shader reads a null view as zeros only through a view of its own
/// kind; a null of another dimension (a 2D null read as an array, a texture null read as
/// a buffer) is undefined, and an NVIDIA card hung on one. A null of no kind (null or
/// invalid words) is taken as 2D.
#[must_use]
pub fn null_dim(view: &View, usage: Usage) -> HostDim {
    let uav = matches!(usage, Usage::Uav | Usage::UavRaw);
    match view {
        View::Null => HostDim::Tex2d,
        View::Buffer(_) => HostDim::Buffer,
        View::Image(i) => match (i.dim, uav) {
            (Dim::D1, _) => HostDim::Tex1d,
            (Dim::D1Array, _) => HostDim::Tex1dArray,
            (Dim::D2, _) => HostDim::Tex2d,
            (Dim::D2Array, _) | (Dim::Cube | Dim::D2Msaa | Dim::D2MsaaArray, true) => HostDim::Tex2dArray,
            (Dim::D3, _) => HostDim::Tex3d,
            (Dim::D2Msaa, false) => HostDim::Tex2dMs,
            (Dim::D2MsaaArray, false) => HostDim::Tex2dMsArray,
            (Dim::Cube, false) if i.base_array == 0 && i.layers() == 6 => HostDim::Cube,
            (Dim::Cube, false) => HostDim::CubeArray,
        },
    }
}

fn buffer(b: &BufferView, usage: Usage, r: &HostResource) -> Result<HostView, MakeError> {
    if r.texture.is_some() {
        return Err(MakeError("a buffer view of a texture"));
    }
    let offset = b
        .address
        .checked_sub(r.address)
        .ok_or(MakeError("buffer before its resource"))?;
    let bytes = b.bytes();
    if r.bytes != 0 && offset + bytes > r.bytes {
        return Err(MakeError("buffer past its resource"));
    }
    let mut v = empty(usage);
    match usage {
        Usage::Cbv => {
            v.first_element = offset;
            v.elements = u32::try_from(bytes.next_multiple_of(256))
                .map_err(|_| MakeError("constant buffer too large"))?;
            if !offset.is_multiple_of(256) {
                return Err(MakeError("constant buffer not 256-byte aligned"));
            }
        }
        Usage::SrvRaw | Usage::UavRaw => {
            if !offset.is_multiple_of(4) {
                return Err(MakeError("raw buffer not 4-byte aligned"));
            }
            v.format = dxgi::R32_TYPELESS;
            v.first_element = offset / 4;
            v.elements = (bytes / 4) as u32;
        }
        Usage::Srv | Usage::Uav => {
            let typed = host_format(u16::from(b.format), None).filter(|_| {
                !b.raw_range() && u32::from(b.stride) == element_bytes(u16::from(b.format))
            });
            if let Some(h) = typed {
                v.format = h.format;
                v.mapping = mapping(b.swizzle, h.channel);
                v.stride = 0;
            } else if b.stride != 0 && !b.raw_range() && offset.is_multiple_of(u64::from(b.stride)) {
                v.stride = u32::from(b.stride);
            } else if offset.is_multiple_of(4) {
                // Raw words a typed usage reads: the host sees bytes.
                v.format = dxgi::R32_TYPELESS;
                v.usage = if usage == Usage::Uav {
                    Usage::UavRaw
                } else {
                    Usage::SrvRaw
                };
                // A structured buffer whose start is not a whole number of its records into
                // the host resource (the host counts a structured view's start in
                // records) is viewed raw too: translated shaders read structured buffers
                // as bytes.
                v.first_element = offset / 4;
                v.elements = (bytes / 4) as u32;
                return Ok(v);
            } else {
                return Err(MakeError("raw buffer not 4-byte aligned"));
            }
            let element = u64::from(if v.stride != 0 {
                v.stride
            } else {
                element_bytes(u16::from(b.format))
            });
            if !offset.is_multiple_of(element) {
                return Err(MakeError("buffer view not aligned to its elements"));
            }
            v.first_element = offset / element;
            v.elements = b.records;
        }
    }
    Ok(v)
}

fn image(i: &ImageView, usage: Usage, r: &HostResource) -> Result<HostView, MakeError> {
    let Some(resource_format) = r.texture else {
        return Err(MakeError("an image view of a buffer"));
    };
    let stencil = i.format == formats::gpu::R8_UINT
        && matches!(resource_format, 19 | 20 | 44 | dxgi::D24_UNORM_S8_UINT);
    if i.address != r.address && !stencil {
        return Err(MakeError("image inside a resource"));
    }
    let (format, channel, plane) = if stencil {
        // The card's stencil plane: the host reads it in green, plane 1.
        let f = if matches!(resource_format, 19 | 20) {
            dxgi::X32_TYPELESS_G8X24_UINT
        } else {
            dxgi::X24_TYPELESS_G8_UINT
        };
        (f, [1, 0, 2, 3], 1)
    } else if i.format == formats::gpu::R32_FLOAT && matches!(resource_format, 19 | 20) {
        (dxgi::R32_FLOAT_X8X24_TYPELESS, [0, 1, 2, 3], 0)
    } else {
        let h = host_format(i.format, Some(resource_format))
            .ok_or(MakeError("an image format the host has no format for"))?;
        (h.format, h.channel, 0)
    };
    let mut v = empty(usage);
    v.format = format;
    v.plane = plane;
    v.first_layer = i.base_array;
    v.layers = i.layers();
    v.first_mip = u32::from(i.base_level);
    v.mips = if i.dim.multisampled() {
        1
    } else {
        u32::from(i.last_level - i.base_level) + 1
    };
    v.min_lod = f32::from(i.min_lod) / 256.0;
    match usage {
        Usage::Srv | Usage::SrvRaw => {
            v.usage = Usage::Srv;
            v.mapping = mapping(i.swizzle, channel);
            v.dim = match i.dim {
                Dim::D1 => HostDim::Tex1d,
                Dim::D1Array => HostDim::Tex1dArray,
                Dim::D2 => HostDim::Tex2d,
                Dim::D2Array => HostDim::Tex2dArray,
                Dim::D2Msaa => HostDim::Tex2dMs,
                Dim::D2MsaaArray => HostDim::Tex2dMsArray,
                Dim::D3 => HostDim::Tex3d,
                Dim::Cube if v.first_layer == 0 && v.layers == 6 => HostDim::Cube,
                Dim::Cube => HostDim::CubeArray,
            };
            if v.dim == HostDim::CubeArray && !v.layers.is_multiple_of(6) {
                return Err(MakeError("cube array of a partial cube"));
            }
        }
        Usage::Uav | Usage::UavRaw => {
            v.usage = Usage::Uav;
            v.mips = 1;
            v.dim = match i.dim {
                Dim::D1 => HostDim::Tex1d,
                Dim::D1Array => HostDim::Tex1dArray,
                Dim::D2 => HostDim::Tex2d,
                Dim::D2Array | Dim::Cube => HostDim::Tex2dArray,
                Dim::D3 => HostDim::Tex3d,
                Dim::D2Msaa | Dim::D2MsaaArray => {
                    return Err(MakeError("unordered access to a multisampled image"));
                }
            };
        }
        Usage::Cbv => return Err(MakeError("a constant buffer view of an image")),
    }
    Ok(v)
}

/// A host sampler, in the terms of `D3D12_SAMPLER_DESC`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct HostSampler {
    /// `D3D12_FILTER`.
    pub filter: u32,
    /// `D3D12_TEXTURE_ADDRESS_MODE` in u, v, w.
    pub address: [u32; 3],
    /// LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy.
    pub max_anisotropy: u32,
    /// `D3D12_COMPARISON_FUNC`.
    pub comparison: u32,
    /// Border colour.
    pub border: [f32; 4],
    /// LOD range.
    pub min_lod: f32,
    /// LOD range.
    pub max_lod: f32,
}

/// The host's address mode for the card's: the host has no half-border modes and only
/// one mirror-once, so those take the nearest.
const fn host_address(mode: u8) -> u32 {
    match mode {
        1 => 2,         // mirror
        2 => 3,         // clamp
        3 | 5 | 7 => 5, // mirror once
        4 | 6 => 4,     // border
        _ => 1,         // wrap
    }
}

/// The host sampler for the card's words.
#[must_use]
pub fn host_sampler(s: &Sampler) -> HostSampler {
    let linear = |f: Filter| u32::from(matches!(f, Filter::Linear | Filter::AnisoLinear));
    let aniso = matches!(s.mag, Filter::AnisoPoint | Filter::AnisoLinear)
        || matches!(s.min, Filter::AnisoPoint | Filter::AnisoLinear);
    // The card compares when the instruction says so; the host needs a comparison
    // sampler for that. A real test (less to greater-or-equal) makes one.
    let compares = (1..=6).contains(&s.compare);
    let reduction = match s.reduction {
        1 => 2,
        2 => 3,
        _ => u32::from(compares),
    };
    let filter = if aniso {
        0x55
    } else {
        linear(s.min) << 4 | linear(s.mag) << 2 | u32::from(s.mip == MipFilter::Linear)
    };
    let min_lod = f32::from(s.lod[0]) / 256.0;
    let max_lod = if s.mip == MipFilter::None {
        min_lod
    } else {
        (f32::from(s.lod[1]) / 256.0).max(min_lod)
    };
    let border = match s.border {
        0 => [0.0; 4],
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0; 4],
        _ => border_color(s.border_index).unwrap_or([0.0; 4]),
    };
    HostSampler {
        filter: reduction << 7 | filter,
        address: s.address.map(host_address),
        mip_lod_bias: s.lod_bias_levels().clamp(-16.0, 15.99),
        max_anisotropy: if aniso {
            1 << s.max_aniso_log2.min(4)
        } else {
            1
        },
        comparison: if reduction == 1 {
            u32::from(s.compare) + 1
        } else {
            1
        },
        border,
        min_lod,
        max_lod,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode_view;
    use crate::encode::{
        self, BUFFER_RAW, BufferRange, ResDim, Resource, SamplerDesc, Shape, ViewDesc,
    };

    fn texture(format: u32) -> Resource {
        Resource {
            address: 0x10_0000,
            dim: ResDim::Tex2d,
            width: 256,
            height: 128,
            depth_or_array: 1,
            mips: 0,
            format,
            samples: 1,
            tiling: 0,
            stencil_offset: Some(0x8_0000),
        }
    }

    fn through(r: &Resource, v: &ViewDesc, usage: Usage) -> Result<HostView, MakeError> {
        let words = encode::view_words(r, v).expect("encoded");
        let view = decode_view(words).expect("decoded");
        let host = HostResource {
            address: r.address,
            bytes: r.width,
            texture: (r.dim != ResDim::Buffer).then_some(r.format),
        };
        host_view(&view, usage, &host)
    }

    /// What the encoder writes, decoded and made into a host view, is the view asked for.
    #[test]
    fn encoded_views_come_back_as_the_host_view_asked_for() {
        let r = texture(dxgi::B8G8R8A8_UNORM);
        let v = ViewDesc {
            first_mip: 1,
            mips: 3,
            ..ViewDesc::whole(&r)
        };
        let h = through(&r, &v, Usage::Srv).unwrap();
        assert_eq!(
            (h.format, h.dim, h.first_mip, h.mips),
            (dxgi::B8G8R8A8_UNORM, HostDim::Tex2d, 1, 3)
        );
        assert_eq!(h.mapping, IDENTITY, "blue-first stays blue-first");

        let r = texture(dxgi::R8G8B8A8_UNORM);
        let v = ViewDesc {
            mapping: 2 | 1 << 3 | 5 << 9 | 1 << 12,
            ..ViewDesc::whole(&r)
        };
        let h = through(&r, &v, Usage::Srv).unwrap();
        assert_eq!(h.mapping, v.mapping, "a swizzled view keeps its mapping");

        let h = through(
            &r,
            &ViewDesc {
                first_mip: 2,
                mips: 1,
                ..ViewDesc::whole(&r)
            },
            Usage::Uav,
        )
        .unwrap();
        assert_eq!(
            (h.usage, h.dim, h.first_mip, h.mips),
            (Usage::Uav, HostDim::Tex2d, 2, 1)
        );
    }

    #[test]
    fn depth_stencil_planes_take_the_hosts_plane_formats() {
        let r = texture(dxgi::D24_UNORM_S8_UINT);
        let depth = ViewDesc {
            format: dxgi::R24_UNORM_X8_TYPELESS,
            ..ViewDesc::whole(&r)
        };
        let h = through(&r, &depth, Usage::Srv).unwrap();
        assert_eq!((h.format, h.plane), (dxgi::R24_UNORM_X8_TYPELESS, 0));
        let stencil = ViewDesc {
            format: dxgi::X24_TYPELESS_G8_UINT,
            plane: 1,
            ..depth
        };
        let h = through(&r, &stencil, Usage::Srv).unwrap();
        assert_eq!((h.format, h.plane), (dxgi::X24_TYPELESS_G8_UINT, 1));
        // Green reads the stencil, as the view asked: green from host green.
        assert_eq!(h.mapping >> 3 & 7, 1);
    }

    #[test]
    fn cubes_and_cube_arrays() {
        let r = Resource {
            depth_or_array: 12,
            mips: 1,
            ..texture(dxgi::R16G16B16A16_FLOAT)
        };
        let v = ViewDesc {
            shape: Shape::Cube,
            ..ViewDesc::whole(&r)
        };
        assert_eq!(through(&r, &v, Usage::Srv).unwrap().dim, HostDim::Cube);
        let v = ViewDesc {
            shape: Shape::CubeArray,
            first_layer: 0,
            layers: 12,
            ..v
        };
        let h = through(&r, &v, Usage::Srv).unwrap();
        assert_eq!(
            (h.dim, h.first_layer, h.layers),
            (HostDim::CubeArray, 0, 12)
        );
        assert_eq!(
            through(&r, &v, Usage::Uav).unwrap().dim,
            HostDim::Tex2dArray
        );
    }

    #[test]
    fn buffers_raw_structured_typed_and_constant() {
        let r = Resource {
            dim: ResDim::Buffer,
            width: 1 << 16,
            height: 1,
            mips: 1,
            format: 0,
            stencil_offset: None,
            ..texture(0)
        };
        let raw = ViewDesc {
            shape: Shape::Buffer(BufferRange {
                first: 64,
                count: 128,
                stride: 0,
                flags: BUFFER_RAW,
            }),
            ..ViewDesc::whole(&r)
        };
        let h = through(&r, &raw, Usage::SrvRaw).unwrap();
        assert_eq!(
            (h.format, h.first_element, h.elements),
            (dxgi::R32_TYPELESS, 64, 128)
        );
        // A raw descriptor a typed usage reads is still raw on the host.
        assert_eq!(through(&r, &raw, Usage::Uav).unwrap().usage, Usage::UavRaw);

        let structured = ViewDesc {
            shape: Shape::Buffer(BufferRange {
                first: 3,
                count: 10,
                stride: 24,
                flags: 0,
            }),
            ..raw
        };
        let h = through(&r, &structured, Usage::Srv).unwrap();
        assert_eq!(
            (h.format, h.stride, h.first_element, h.elements),
            (0, 24, 3, 10)
        );
        // In a host resource that starts 4 bytes before the title's, its records do not
        // start a whole number of records in: it is viewed raw, from its first byte.
        let view = decode_view(encode::view_words(&r, &structured).unwrap()).unwrap();
        let shifted = HostResource { address: r.address - 4, bytes: 0, texture: None };
        let h = host_view(&view, Usage::Srv, &shifted).unwrap();
        assert_eq!(
            (h.usage, h.format, h.stride, h.first_element, h.elements),
            (Usage::SrvRaw, dxgi::R32_TYPELESS, 0, (3 * 24 + 4) / 4, 10 * 24 / 4)
        );

        let typed = ViewDesc {
            format: dxgi::R8G8B8A8_UNORM,
            shape: Shape::Buffer(BufferRange {
                first: 5,
                count: 7,
                stride: 0,
                flags: 0,
            }),
            ..raw
        };
        let h = through(&r, &typed, Usage::Uav).unwrap();
        assert_eq!(
            (h.format, h.stride, h.first_element, h.elements),
            (dxgi::R8G8B8A8_UNORM, 0, 5, 7)
        );

        let cb = ViewDesc {
            shape: Shape::Buffer(BufferRange {
                first: 64,
                count: 25,
                stride: 0,
                flags: BUFFER_RAW,
            }),
            ..raw
        };
        let h = through(&r, &cb, Usage::Cbv).unwrap();
        assert_eq!((h.first_element, h.elements), (256, 256));
    }

    #[test]
    fn views_outside_their_resource_are_refused() {
        let r = texture(dxgi::R8G8B8A8_UNORM);
        let words = encode::view_words(&r, &ViewDesc::whole(&r)).unwrap();
        let view = decode_view(words).unwrap();
        let other = HostResource {
            address: r.address - 0x1000,
            bytes: 0,
            texture: Some(r.format),
        };
        assert!(host_view(&view, Usage::Srv, &other).is_err());
        let buffer = HostResource {
            address: r.address,
            bytes: 0,
            texture: None,
        };
        assert!(host_view(&view, Usage::Srv, &buffer).is_err());
        assert!(host_view(&View::Null, Usage::Srv, &buffer).is_err());
    }

    #[test]
    fn samplers_come_back_as_the_host_sampler_asked_for() {
        let d = SamplerDesc {
            filter: 0x91, // comparison, linear min, point mag, linear mip
            address: [1, 3, 4],
            mip_lod_bias: 0.5,
            max_anisotropy: 1,
            comparison: 4,
            border: [0.0, 0.0, 0.0, 1.0],
            min_lod: 0.0,
            max_lod: 8.0,
        };
        let words = encode::sampler(&d).encode();
        let h = host_sampler(&Sampler::decode(words).unwrap());
        assert_eq!(h.filter, d.filter);
        assert_eq!(h.address, d.address);
        assert_eq!((h.comparison, h.border, h.max_lod), (4, d.border, 8.0));
        assert!((h.mip_lod_bias - 0.5).abs() < f32::EPSILON);

        let aniso = SamplerDesc {
            filter: 0x55,
            max_anisotropy: 16,
            comparison: 1,
            border: [0.5; 4],
            ..d
        };
        let h = host_sampler(&Sampler::decode(encode::sampler(&aniso).encode()).unwrap());
        assert_eq!((h.filter, h.max_anisotropy, h.border), (0x55, 16, [0.5; 4]));
    }
}
