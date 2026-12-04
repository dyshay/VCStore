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

/// An unordered-access view of a depth buffer's plane made as a view of the plane's
/// companion: the host makes no depth buffer that is also written through unordered
/// access, which the console does, so such a buffer has a colour texture per plane
/// beside it (`vcs-gpu-back`'s companions). The companion has one plane: the depth plane
/// is viewed in its colour twin (32-bit float or 16-bit unsigned normalised), the stencil
/// in 8-bit unsigned integers.
#[must_use]
pub fn companion_view(h: &HostView) -> HostView {
    let format = if h.plane > 0 {
        dxgi::R8_UINT
    } else {
        match h.format {
            dxgi::D32_FLOAT | dxgi::R32_FLOAT_X8X24_TYPELESS | dxgi::D32_FLOAT_S8X24_UINT => dxgi::R32_FLOAT,
            dxgi::D16_UNORM => dxgi::R16_UNORM,
            f => f,
        }
    };
    HostView { format, plane: 0, ..*h }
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
    // A range past its resource's end is cut at the end: the console reads zeroes and
    // drops writes past a buffer's range, as a host view does past its own. A title names
    // more than the window holds (a range of "the rest of memory"); refused, the view read
    // null and its in-range bytes were lost too.
    if r.bytes != 0 && offset >= r.bytes {
        return Err(MakeError("buffer past its resource"));
    }
    let room = if r.bytes == 0 { u64::MAX } else { r.bytes - offset };
    let bytes = b.bytes().min(room);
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
        Usage::SrvRaw | Usage::UavRaw => raw(&mut v, b.address, offset, bytes, r)?,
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
            } else {
                // Raw words a typed usage reads: the host sees bytes.
                v.usage = if usage == Usage::Uav {
                    Usage::UavRaw
                } else {
                    Usage::SrvRaw
                };
                // A structured buffer whose start is not a whole number of its records into
                // the host resource (the host counts a structured view's start in
                // records) is viewed raw too: translated shaders read structured buffers
                // as bytes.
                raw(&mut v, b.address, offset, bytes, r)?;
                return Ok(v);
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
            v.elements = b.records.min(u32::try_from(room / element).unwrap_or(u32::MAX));
        }
    }
    Ok(v)
}

/// Makes `v` the raw view of the `bytes` at `offset` in `r` that the title names at
/// `address`.
///
/// A raw view starts on 16 bytes of its buffer; the console's buffers start on any byte.
/// The view starts at the 16-byte line holding `address`, and the shader adds the
/// difference, [`crate::strides::bias`] of the address, to every byte offset through
/// the view (the table of strides gives it per slot): title memory stays where it is in
/// the host buffer and no view is refused for where it starts. The host's buffers start
/// on 16 bytes of title memory (the window's view buffers, on its 64 KiB steps), so the
/// view's start is on 16 bytes of its buffer too; in one that does not, the host's check
/// refuses the view, as before.
fn raw(v: &mut HostView, address: u64, offset: u64, bytes: u64, r: &HostResource) -> Result<(), MakeError> {
    let bias = u64::from(crate::strides::bias(address));
    let start = offset
        .checked_sub(bias)
        .ok_or(MakeError("a raw buffer view's 16-byte line before its resource"))?;
    if !start.is_multiple_of(4) {
        return Err(MakeError("raw buffer not 4-byte aligned"));
    }
    let room = if r.bytes == 0 { u64::MAX } else { r.bytes - start };
    let words = if bytes == 0 { 0 } else { (bias + bytes).div_ceil(4).min(room / 4) };
    v.format = dxgi::R32_TYPELESS;
    v.first_element = start / 4;
    v.elements = u32::try_from(words).unwrap_or(u32::MAX);
    Ok(())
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

/// A host sampler, in the terms of `D3D12_SAMPLER_DESC2`.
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
    /// `D3D12_SAMPLER_FLAGS` ([`NON_NORMALIZED`]); 0 for a plain `D3D12_SAMPLER_DESC`.
    pub flags: u32,
    /// What the host could only approximate ([`APPROXIMATIONS`]), as bits.
    pub approx: u16,
}

/// `D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES`.
pub const NON_NORMALIZED: u32 = 2;

/// What the host's samplers can do beyond `D3D12_SAMPLER_DESC` (`D3D12_OPTIONS19`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SamplerCaps {
    /// Anisotropic filtering with point mips (`D3D12_FILTER_MIN_MAG_ANISOTROPIC_MIP_POINT`).
    pub aniso_point_mip: bool,
    /// Samplers with texel coordinates (`D3D12_SAMPLER_DESC2`, `CreateSampler2`).
    pub non_normalized: bool,
}

/// A half-border address mode (clamp or mirror once): the border or mirror-once one.
pub const APPROX_HALF_BORDER: u16 = 1 << 0;
/// Mirror once to the border: the host's mirror once, which clamps to the last texel.
pub const APPROX_MIRROR_ONCE_BORDER: u16 = 1 << 1;
/// Anisotropic filtering with point (or no) mips on a host without it: linear mips.
pub const APPROX_ANISO_POINT_MIP: u16 = 1 << 2;
/// Anisotropy in one direction only, or anisotropic point filtering: the host filters
/// anisotropically (bilinear) in both.
pub const APPROX_ANISO_MIXED: u16 = 1 << 3;
/// A depth filter other than the minification filter's: the host filters depth as it
/// minifies.
pub const APPROX_Z_FILTER: u16 = 1 << 4;
/// Texel coordinates on a host without them: normalised.
pub const APPROX_UNNORMALIZED: u16 = 1 << 5;
/// Texel coordinates with a filter, address mode or LOD the host refuses for them: the
/// nearest it takes (point mips at level 0, clamped, no anisotropy or comparison).
pub const APPROX_UNNORMALIZED_STATE: u16 = 1 << 6;
/// A border colour from the table that the table does not hold: transparent black.
pub const APPROX_BORDER_TABLE: u16 = 1 << 7;
/// An LOD bias past the host's range: clamped to it.
pub const APPROX_LOD_BIAS: u16 = 1 << 8;
/// Fields the host has no equivalent for (anisotropy threshold and bias, coordinate
/// truncation, degamma, cube wrap, secondary bias, performance fields): ignored.
pub const APPROX_OTHER_FIELDS: u16 = 1 << 9;

/// Each approximation bit and what it means, for the run's log.
pub const APPROXIMATIONS: [(u16, &str); 10] = [
    (APPROX_HALF_BORDER, "a half-border address mode made as border or mirror once"),
    (APPROX_MIRROR_ONCE_BORDER, "mirror once to the border made as mirror once to the last texel"),
    (APPROX_ANISO_POINT_MIP, "anisotropic filtering with point mips made with linear mips (the host lacks it)"),
    (APPROX_ANISO_MIXED, "anisotropy in one direction, or anisotropic point, made as anisotropic bilinear"),
    (APPROX_Z_FILTER, "a depth filter unlike the minification filter made as the minification filter"),
    (APPROX_UNNORMALIZED, "texel coordinates made normalised (the host lacks them)"),
    (APPROX_UNNORMALIZED_STATE, "texel coordinates with state the host refuses for them made point-mip, clamped, plain"),
    (APPROX_BORDER_TABLE, "a border colour table entry the table does not hold made transparent black"),
    (APPROX_LOD_BIAS, "an LOD bias past the host's range clamped"),
    (
        APPROX_OTHER_FIELDS,
        "fields with no host equivalent (anisotropy threshold or bias, truncation, degamma, cube wrap, secondary bias, performance) ignored",
    ),
];

/// The approximations in `bits`, by what they mean.
pub fn approximations(bits: u16) -> impl Iterator<Item = &'static str> {
    APPROXIMATIONS.iter().filter(move |(b, _)| bits & b != 0).map(|(_, what)| *what)
}

/// The host's address mode for the card's (wrap 0, mirror 1, clamp to the last texel 2,
/// mirror once to it 3, clamp to half the border 4, mirror once to it 5, clamp to the
/// border 6, mirror once to it 7), and the approximation made if any. The host has no
/// half-border modes, and its mirror once clamps to the last texel.
const fn host_address(mode: u8) -> (u32, u16) {
    match mode {
        1 => (2, 0),                         // mirror
        2 => (3, 0),                         // clamp
        3 => (5, 0),                         // mirror once
        4 => (4, APPROX_HALF_BORDER),        // border
        5 => (5, APPROX_HALF_BORDER),        // mirror once
        6 => (4, 0),                         // border
        7 => (5, APPROX_MIRROR_ONCE_BORDER), // mirror once
        _ => (1, 0),                         // wrap
    }
}

/// The LOD bias range the host takes.
const LOD_BIAS_RANGE: (f32, f32) = (-16.0, 15.99);

const fn is_aniso(f: Filter) -> bool {
    matches!(f, Filter::AnisoPoint | Filter::AnisoLinear)
}

const fn linear(f: Filter) -> u32 {
    matches!(f, Filter::Linear | Filter::AnisoLinear) as u32
}

/// The host sampler for the card's words, on a host that can do what `caps` says.
#[must_use]
pub fn host_sampler(s: &Sampler, caps: SamplerCaps) -> HostSampler {
    let mut approx = 0;
    let aniso = is_aniso(s.mag) || is_aniso(s.min);
    if aniso && (is_aniso(s.mag) != is_aniso(s.min) || s.mag == Filter::AnisoPoint || s.min == Filter::AnisoPoint) {
        approx |= APPROX_ANISO_MIXED;
    }
    // The card compares when the instruction says so; the host needs a comparison
    // sampler for that. A real test (less to greater-or-equal) makes one.
    let compares = (1..=6).contains(&s.compare);
    let reduction = match s.reduction {
        1 => 2,
        2 => 3,
        _ => u32::from(compares),
    };
    let mip_linear = s.mip == MipFilter::Linear;
    let filter = if !aniso {
        linear(s.min) << 4 | linear(s.mag) << 2 | u32::from(mip_linear)
    } else if mip_linear {
        0x55
    } else if caps.aniso_point_mip {
        0x54
    } else {
        approx |= APPROX_ANISO_POINT_MIP;
        0x55
    };
    if s.z != MipFilter::None && (s.z == MipFilter::Linear) != (linear(s.min) == 1) {
        approx |= APPROX_Z_FILTER;
    }
    let min_lod = f32::from(s.lod[0]) / 256.0;
    // Without a mip filter the card samples the level the LOD clamps to its least.
    let max_lod = if s.mip == MipFilter::None {
        min_lod
    } else {
        (f32::from(s.lod[1]) / 256.0).max(min_lod)
    };
    let border = match s.border {
        0 => [0.0; 4],
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0; 4],
        _ => border_color(s.border_index).unwrap_or_else(|| {
            approx |= APPROX_BORDER_TABLE;
            [0.0; 4]
        }),
    };
    let bias = s.lod_bias_levels();
    if !(LOD_BIAS_RANGE.0..=LOD_BIAS_RANGE.1).contains(&bias) {
        approx |= APPROX_LOD_BIAS;
    }
    let mip_lod_bias = bias.clamp(LOD_BIAS_RANGE.0, LOD_BIAS_RANGE.1);
    if s.rest != [0; 4] {
        approx |= APPROX_OTHER_FIELDS;
    }
    let mut address = [0; 3];
    for (a, &m) in address.iter_mut().zip(&s.address) {
        let (mode, why) = host_address(m);
        *a = mode;
        approx |= why;
    }
    let mut h = HostSampler {
        filter: reduction << 7 | filter,
        address,
        mip_lod_bias,
        max_anisotropy: if aniso { 1 << s.max_aniso_log2.min(4) } else { 1 },
        comparison: if reduction == 1 { u32::from(s.compare) + 1 } else { 1 },
        border,
        min_lod,
        max_lod,
        flags: 0,
        approx,
    };
    if s.unnormalized {
        if caps.non_normalized {
            unnormalized(&mut h, s);
        } else {
            h.approx |= APPROX_UNNORMALIZED;
        }
    }
    h
}

/// `h` with texel coordinates: the host takes them with the minification filter in both
/// directions, point mips at level 0, no anisotropy, comparison or bias, and clamp or
/// border addressing (the card's hardware has much the same rules, so a title's such
/// sampler mostly follows them already).
fn unnormalized(h: &mut HostSampler, s: &Sampler) {
    h.flags |= NON_NORMALIZED;
    let lin = linear(s.min);
    let filter = lin << 4 | lin << 2;
    let reduction = h.filter >> 7;
    if h.filter & 0x7F != filter || reduction == 1 || h.min_lod != 0.0 || h.max_lod != 0.0 || h.mip_lod_bias != 0.0 {
        h.approx |= APPROX_UNNORMALIZED_STATE;
    }
    // A comparison becomes plain filtering; minimum and maximum stay.
    h.filter = if reduction == 1 { 0 } else { reduction } << 7 | filter;
    h.comparison = 1;
    h.max_anisotropy = 1;
    h.min_lod = 0.0;
    h.max_lod = 0.0;
    h.mip_lod_bias = 0.0;
    for a in &mut h.address {
        if !matches!(*a, 3 | 4) {
            h.approx |= APPROX_UNNORMALIZED_STATE;
            *a = 3;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode_view;

    /// #187: a depth plane is written through its companion's one plane, in the colour
    /// twin of the depth format; the stencil plane in 8-bit integers.
    #[test]
    fn unordered_access_to_a_depth_plane_names_its_companion() {
        let mut h = empty(Usage::Uav);
        h.dim = HostDim::Tex2d;
        h.format = dxgi::R32_FLOAT_X8X24_TYPELESS;
        assert_eq!(companion_view(&h).format, dxgi::R32_FLOAT);
        h.format = dxgi::D16_UNORM;
        assert_eq!(companion_view(&h).format, dxgi::R16_UNORM);
        h.format = dxgi::R32_UINT;
        assert_eq!(companion_view(&h).format, dxgi::R32_UINT, "a colour view keeps its format");
        h.format = dxgi::X32_TYPELESS_G8X24_UINT;
        h.plane = 1;
        let c = companion_view(&h);
        assert_eq!((c.format, c.plane), (dxgi::R8_UINT, 0));
    }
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

    /// A buffer view whose range runs past the host resource's end is cut at the end
    /// (raw and typed), not refused; one starting past the end still is.
    #[test]
    fn a_buffer_view_past_its_resource_is_cut_at_the_end() {
        let r = Resource {
            address: 0x10_0000,
            dim: ResDim::Buffer,
            width: 8192,
            height: 1,
            depth_or_array: 1,
            mips: 1,
            format: 0,
            samples: 1,
            tiling: 0,
            stencil_offset: None,
        };
        let raw = ViewDesc {
            format: dxgi::R32_TYPELESS,
            shape: Shape::Buffer(BufferRange { first: 16, count: 2000, stride: 0, flags: BUFFER_RAW }),
            ..ViewDesc::whole(&r)
        };
        let typed = ViewDesc {
            format: dxgi::R32_UINT,
            shape: Shape::Buffer(BufferRange { first: 16, count: 2000, stride: 0, flags: 0 }),
            ..ViewDesc::whole(&r)
        };
        // The host holds 4 KiB of it: from byte 64 on, 4,032 bytes, 1,008 words.
        let host = HostResource { address: r.address, bytes: 4096, texture: None };
        let made = |v: &ViewDesc, usage| {
            let view = decode_view(encode::view_words(&r, v).expect("encoded")).expect("decoded");
            host_view(&view, usage, &host)
        };
        let h = made(&raw, Usage::UavRaw).expect("a raw view cut at the end");
        assert_eq!((h.first_element, h.elements), (16, 1008));
        let h = made(&typed, Usage::Srv).expect("a typed view cut at the end");
        assert_eq!((h.first_element, h.elements), (16, 1008));
        let past = HostResource { bytes: 32, ..host };
        let view = decode_view(encode::view_words(&r, &raw).expect("encoded")).expect("decoded");
        assert!(host_view(&view, Usage::UavRaw, &past).is_err(), "a view starting past the end");
    }

    /// A raw view of a buffer that does not start on 16 bytes (#188) starts at the 16-byte
    /// line holding it, its words covering the bias and the range, cut at the resource's
    /// end; the bias is what the table of strides gives the shader.
    #[test]
    fn a_raw_view_starts_at_the_16_byte_line_of_its_buffer() {
        use crate::decode::{BufferView, Sel};
        let host = HostResource { address: 0x10_0000, bytes: 4096, texture: None };
        let buffer = |at: u64, stride: u16, records: u32| {
            View::Buffer(BufferView {
                address: host.address + at,
                stride,
                records,
                swizzle: Sel::XYZW,
                format: 0,
                index_stride: 0,
                add_tid: false,
                swizzle_enable: 0,
                oob_select: if stride == 0 { 3 } else { 0 },
            })
        };
        let made = |view: &View, usage| {
            let h = host_view(view, usage, &host).expect("made");
            (h.usage, h.format, h.first_element, h.elements)
        };
        let raw = dxgi::R32_TYPELESS;
        // 4 bytes past a line (a 12-byte structure there, read as raw bytes).
        assert_eq!(made(&buffer(0x104, 12, 2), Usage::SrvRaw), (Usage::SrvRaw, raw, 0x40, 7));
        assert_eq!(crate::strides::bias(host.address + 0x104), 4);
        // 12 bytes past, read-write.
        assert_eq!(made(&buffer(0x10c, 0, 16), Usage::UavRaw), (Usage::UavRaw, raw, 0x40, 7));
        // An odd byte (bytes read one by one): the words around it.
        assert_eq!(made(&buffer(0x10d, 0, 3), Usage::SrvRaw), (Usage::SrvRaw, raw, 0x40, 4));
        assert_eq!(crate::strides::bias(host.address + 0x10d), 13);
        // A typed usage of a structure it cannot view structured is raw the same way.
        assert_eq!(made(&buffer(0x106, 6, 4), Usage::Srv), (Usage::SrvRaw, raw, 0x40, 8));
        // Cut at the resource's end: 3 bytes before it, 8 asked.
        assert_eq!(made(&buffer(4093, 0, 8), Usage::SrvRaw), (Usage::SrvRaw, raw, 4080 / 4, 4));
        // On a line: as before.
        assert_eq!(made(&buffer(0x100, 0, 16), Usage::SrvRaw), (Usage::SrvRaw, raw, 0x40, 4));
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
        // start a whole number of records in: it is viewed raw, from the 16-byte line
        // holding its first byte (8 bytes before it: 3 * 24 is 72).
        let view = decode_view(encode::view_words(&r, &structured).unwrap()).unwrap();
        let shifted = HostResource { address: r.address - 4, bytes: 0, texture: None };
        let h = host_view(&view, Usage::Srv, &shifted).unwrap();
        assert_eq!(
            (h.usage, h.format, h.stride, h.first_element, h.elements),
            (Usage::SrvRaw, dxgi::R32_TYPELESS, 0, (3 * 24 + 4 - 8) / 4, (8 + 10 * 24) / 4)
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
        let h = host_sampler(&Sampler::decode(words).unwrap(), SamplerCaps::default());
        assert_eq!(h.filter, d.filter);
        assert_eq!(h.address, d.address);
        assert_eq!((h.comparison, h.border, h.max_lod), (4, d.border, 8.0));
        assert!((h.mip_lod_bias - 0.5).abs() < f32::EPSILON);
        assert_eq!((h.flags, h.approx), (0, 0));

        let aniso = SamplerDesc {
            filter: 0x55,
            max_anisotropy: 16,
            comparison: 1,
            border: [0.5; 4],
            ..d
        };
        let h = host_sampler(&Sampler::decode(encode::sampler(&aniso).encode()).unwrap(), SamplerCaps::default());
        assert_eq!((h.filter, h.max_anisotropy, h.border), (0x55, 16, [0.5; 4]));
        assert_eq!(h.approx, 0);
    }

    /// Every D3D12 filter a title can ask for (plain, comparison, minimum, maximum; point
    /// and linear in each direction; anisotropic) comes back as itself through the card's
    /// words.
    #[test]
    fn every_d3d12_filter_round_trips_through_the_words() {
        for reduction in 0..4u32 {
            let plain = (0..8u32).map(|k| (k & 4) << 2 | (k & 2) << 1 | (k & 1));
            for f in plain.chain([0x55]) {
                let filter = reduction << 7 | f;
                let d = SamplerDesc {
                    filter,
                    address: [1; 3],
                    mip_lod_bias: 0.0,
                    max_anisotropy: 8,
                    comparison: 3,
                    border: [0.0; 4],
                    min_lod: 0.0,
                    max_lod: 16.0,
                };
                let h = host_sampler(&Sampler::decode(encode::sampler(&d).encode()).unwrap(), SamplerCaps::default());
                assert_eq!(h.filter, filter, "{filter:#x}");
                assert_eq!(h.max_anisotropy, if f == 0x55 { 8 } else { 1 }, "{filter:#x}");
                assert_eq!(h.comparison, if reduction == 1 { 3 } else { 1 }, "{filter:#x}");
            }
        }
    }

    fn words(f: impl FnOnce(&mut Sampler)) -> Sampler {
        let mut s = crate::samplers::DEFAULT_SAMPLER;
        s.mip = MipFilter::Linear;
        s.lod = [0, 0xFFF];
        f(&mut s);
        // Through the words, as the title's heap holds it.
        Sampler::decode(s.encode()).unwrap()
    }

    fn host(f: impl FnOnce(&mut Sampler)) -> HostSampler {
        host_sampler(&words(f), SamplerCaps::default())
    }

    #[test]
    fn filters_map_per_direction() {
        let cases = [
            (Filter::Point, Filter::Point, MipFilter::Point, 0x00),
            (Filter::Point, Filter::Point, MipFilter::Linear, 0x01),
            (Filter::Linear, Filter::Point, MipFilter::Point, 0x04),
            (Filter::Point, Filter::Linear, MipFilter::Point, 0x10),
            (Filter::Linear, Filter::Linear, MipFilter::Linear, 0x15),
            (Filter::Linear, Filter::Linear, MipFilter::None, 0x14),
        ];
        for (mag, min, mip, want) in cases {
            let h = host(|s| (s.mag, s.min, s.mip) = (mag, min, mip));
            assert_eq!(h.filter, want, "{mag:?} {min:?} {mip:?}");
            assert_eq!(h.approx, 0);
        }
    }

    #[test]
    fn anisotropy_maps_its_ratio_and_its_mips() {
        for log2 in 0..=4u8 {
            let h = host(|s| (s.mag, s.min, s.max_aniso_log2) = (Filter::AnisoLinear, Filter::AnisoLinear, log2));
            assert_eq!((h.filter, h.max_anisotropy, h.approx), (0x55, 1 << log2, 0));
        }
        // Point mips: the host's own filter where it has one, else linear mips, noted.
        let point = |s: &mut Sampler| (s.mag, s.min, s.mip, s.max_aniso_log2) = (Filter::AnisoLinear, Filter::AnisoLinear, MipFilter::Point, 2);
        let caps = SamplerCaps { aniso_point_mip: true, ..SamplerCaps::default() };
        let h = host_sampler(&words(point), caps);
        assert_eq!((h.filter, h.max_anisotropy, h.approx), (0x54, 4, 0));
        let h = host(point);
        assert_eq!((h.filter, h.approx), (0x55, APPROX_ANISO_POINT_MIP));
        // Anisotropic in one direction only, or anisotropic point: both bilinear, noted.
        let h = host(|s| (s.mag, s.min) = (Filter::Linear, Filter::AnisoLinear));
        assert_eq!((h.filter, h.approx), (0x55, APPROX_ANISO_MIXED));
        let h = host(|s| (s.mag, s.min) = (Filter::AnisoPoint, Filter::AnisoPoint));
        assert_eq!((h.filter, h.approx), (0x55, APPROX_ANISO_MIXED));
        // With a reduction: the reduction's anisotropic filter.
        let h = host(|s| (s.mag, s.min, s.reduction) = (Filter::AnisoLinear, Filter::AnisoLinear, 2));
        assert_eq!(h.filter, 0x1D5);
    }

    #[test]
    fn address_modes_map_per_axis() {
        // The card's mode, the host's, the approximation.
        let cases = [
            (0, 1, 0),
            (1, 2, 0),
            (2, 3, 0),
            (3, 5, 0),
            (4, 4, APPROX_HALF_BORDER),
            (5, 5, APPROX_HALF_BORDER),
            (6, 4, 0),
            (7, 5, APPROX_MIRROR_ONCE_BORDER),
        ];
        for (card, want, approx) in cases {
            for axis in 0..3 {
                let h = host(|s| s.address[axis] = card);
                let mut all = [3; 3];
                all[axis] = want;
                assert_eq!((h.address, h.approx), (all, approx), "mode {card} on axis {axis}");
            }
        }
    }

    #[test]
    fn comparison_functions_map_and_only_real_tests_compare() {
        for func in 0..8u8 {
            let h = host(|s| s.compare = func);
            if (1..=6).contains(&func) {
                assert_eq!((h.filter >> 7, h.comparison), (1, u32::from(func) + 1), "func {func}");
            } else {
                assert_eq!((h.filter >> 7, h.comparison), (0, 1), "func {func}");
            }
        }
        // A minimum or maximum reduction wins over the function.
        let h = host(|s| (s.compare, s.reduction) = (3, 1));
        assert_eq!((h.filter >> 7, h.comparison), (2, 1));
    }

    #[test]
    fn lod_range_and_bias_map() {
        let h = host(|s| (s.lod, s.lod_bias) = ([0x180, 0x500], -0x80));
        assert_eq!((h.min_lod, h.max_lod, h.mip_lod_bias, h.approx), (1.5, 5.0, -0.5, 0));
        // No mip filter: the least LOD's level only.
        let h = host(|s| (s.lod, s.mip) = ([0x200, 0x500], MipFilter::None));
        assert_eq!((h.min_lod, h.max_lod), (2.0, 2.0));
        // A maximum below the minimum is the minimum.
        let h = host(|s| s.lod = [0x300, 0x100]);
        assert_eq!((h.min_lod, h.max_lod), (3.0, 3.0));
        // The bias field reaches past the host's range: clamped, noted.
        let h = host(|s| s.lod_bias = 0x1FFF);
        assert_eq!((h.mip_lod_bias, h.approx), (15.99, APPROX_LOD_BIAS));
        let h = host(|s| s.lod_bias = -0x2000);
        assert_eq!((h.mip_lod_bias, h.approx), (-16.0, APPROX_LOD_BIAS));
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn border_colours_map() {
        assert_eq!(host(|s| s.border = 0).border, [0.0; 4]);
        assert_eq!(host(|s| s.border = 1).border, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(host(|s| s.border = 2).border, [1.0; 4]);
        // From the table: the colour the encoder put there.
        let colour = [0.25, 0.5, 0.75, 0.125];
        let index = encode::border_index(colour).unwrap();
        let h = host(|s| (s.border, s.border_index) = (3, index));
        assert_eq!((h.border, h.approx), (colour, 0));
        // An entry the table does not hold (the title's own table): transparent black.
        let h = host(|s| (s.border, s.border_index) = (3, 4095));
        if encode::border_color(4095).is_none() {
            assert_eq!((h.border, h.approx), ([0.0; 4], APPROX_BORDER_TABLE));
        }
    }

    #[test]
    fn depth_filter_and_other_fields_are_noted() {
        assert_eq!(host(|s| (s.min, s.z) = (Filter::Linear, MipFilter::Linear)).approx, 0);
        assert_eq!(host(|s| (s.min, s.z) = (Filter::Point, MipFilter::Point)).approx, 0);
        assert_eq!(host(|s| (s.min, s.z) = (Filter::Point, MipFilter::Linear)).approx, APPROX_Z_FILTER);
        assert_eq!(host(|s| (s.min, s.z) = (Filter::Linear, MipFilter::Point)).approx, APPROX_Z_FILTER);
        // Anisotropy threshold (dword 0 bits 16-18): no host field.
        let h = host(|s| s.rest[0] = 3 << 16);
        assert_eq!((h.filter, h.approx), (0x01, APPROX_OTHER_FIELDS));
        assert_eq!(approximations(APPROX_OTHER_FIELDS | APPROX_LOD_BIAS).count(), 2);
    }

    #[test]
    fn texel_coordinates_take_the_flag_where_the_host_has_it() {
        let texels = |s: &mut Sampler| {
            (s.unnormalized, s.mag, s.min, s.mip, s.lod) = (true, Filter::Linear, Filter::Linear, MipFilter::None, [0, 0]);
            s.address = [2, 6, 2];
        };
        let caps = SamplerCaps { non_normalized: true, ..SamplerCaps::default() };
        let h = host_sampler(&words(texels), caps);
        assert_eq!((h.flags, h.filter, h.address, h.approx), (NON_NORMALIZED, 0x14, [3, 4, 3], 0));
        // State the host refuses with texel coordinates: the nearest it takes, noted.
        let h = host_sampler(&words(|s| {
            texels(s);
            (s.address[0], s.mip, s.lod) = (0, MipFilter::Linear, [0, 0x400]);
        }), caps);
        assert_eq!((h.flags, h.filter, h.address, h.max_lod), (NON_NORMALIZED, 0x14, [3, 4, 3], 0.0));
        assert_eq!(h.approx, APPROX_UNNORMALIZED_STATE);
        // No host support: normalised, noted.
        let h = host(texels);
        assert_eq!((h.flags, h.approx), (0, APPROX_UNNORMALIZED));
    }

    #[test]
    fn the_default_sampler_is_point_clamped_exactly() {
        let h = host_sampler(&crate::samplers::DEFAULT_SAMPLER, SamplerCaps::default());
        assert_eq!((h.filter, h.address, h.min_lod, h.max_lod, h.approx), (0, [3; 3], 0.0, 0.0, 0));
    }
}
