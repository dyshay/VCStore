//! View descriptions to the card's descriptor words: the inverse of [`crate::decode`].
//!
//! New code. The title's device calls (`CreateShaderResourceView` and its kin) and the
//! texture layout library describe views the D3D12 way: a resource (its address, size,
//! format, mips, tiling) and a view of it (format, dimension, mip and layer ranges,
//! component mapping, buffer range and flags). On the console these become the GPU's own
//! words in heap memory, which the title then copies with plain memory copies, so the
//! device must write the same kind of words: the ones [`crate::decode`] reads back at
//! submission. Layouts and format numbers follow the RDNA2 descriptor layout (AMD's
//! RDNA2 ISA reference, "Image Instructions" and "Vector Memory Buffer Instructions";
//! numbers in [`crate::formats`]).
//!
//! What the words hold here:
//! - **image**: the resource's address (256-byte aligned) and its mip-0 size, the view's
//!   format, dimension, first and last mip (absolute in the resource), first layer and
//!   one past the last, the swizzle (the format's channel order composed with the
//!   view's component mapping), the tiling mode, the LOD clamp. Dwords 5 to 7 (array
//!   pitch, the maximum mip, performance and compression fields) are left zero: the
//!   host renders without the console's compression, and nothing here reads them.
//! - **buffer**: the view's first byte, stride and record count, format and swizzle, and
//!   the out-of-range rule: raw views count bytes; structured and typed views count
//!   records.
//! - **sampler**: from the D3D12 description and from the console's own
//!   ([`SamplerDescX`]); a border colour other than the three constants goes into a
//!   border colour table ([`border_index`]) the host side reads back ([`border_color`]).

use std::fmt;
use std::sync::{Mutex, PoisonError};

use crate::decode::{ADDRESS_LIMIT, BufferView, Dim, Filter, ImageView, MipFilter, Sampler, Sel};
use crate::formats::{self, element_bytes, gpu, gpu_format};

/// A resource's dimension.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ResDim {
    /// A buffer.
    Buffer,
    /// A 1D texture.
    Tex1d,
    /// A 2D texture.
    Tex2d,
    /// A 3D texture.
    Tex3d,
}

impl ResDim {
    /// From `D3D12_RESOURCE_DIMENSION` (the texture layout library's numbers are the
    /// same).
    #[must_use]
    pub const fn from_d3d12(dimension: u32) -> Option<Self> {
        Some(match dimension {
            1 => Self::Buffer,
            2 => Self::Tex1d,
            3 => Self::Tex2d,
            4 => Self::Tex3d,
            _ => return None,
        })
    }
}

/// A resource as its views name it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Resource {
    /// GPU address of its first byte (0 for a view whose address the title fills in).
    pub address: u64,
    /// Dimension.
    pub dim: ResDim,
    /// Width in texels (bytes for a buffer).
    pub width: u64,
    /// Height in texels.
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// Mip levels (0: the full chain).
    pub mips: u32,
    /// Its DXGI format.
    pub format: u32,
    /// Samples per pixel.
    pub samples: u32,
    /// The tiling (swizzle) mode its texels are laid out in.
    pub tiling: u8,
    /// Bytes from `address` to the stencil plane, when known.
    pub stencil_offset: Option<u64>,
}

impl Resource {
    /// Mip levels, the full chain resolved.
    #[must_use]
    pub fn mip_count(&self) -> u32 {
        if self.mips != 0 {
            return self.mips;
        }
        let deep = if self.dim == ResDim::Tex3d {
            self.depth_or_array
        } else {
            1
        };
        let largest = u32::try_from(self.width)
            .unwrap_or(u32::MAX)
            .max(self.height)
            .max(deep)
            .max(1);
        32 - largest.leading_zeros()
    }

    /// Array layers (1 for a 3D texture).
    #[must_use]
    pub fn layer_count(&self) -> u32 {
        if self.dim == ResDim::Tex3d {
            1
        } else {
            self.depth_or_array.max(1)
        }
    }
}

/// `D3D12_BUFFER_SRV_FLAG_RAW` (and the UAV's).
pub const BUFFER_RAW: u32 = 1;
/// The console's strided typed buffer flag: a typed view with a stride of its own, its
/// first element counted in bytes.
pub const BUFFER_STRIDED_TYPED: u32 = 2;

/// A buffer view's range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BufferRange {
    /// First element.
    pub first: u64,
    /// Elements.
    pub count: u32,
    /// Bytes per element of a structured (or strided typed) view; 0 for typed and raw.
    pub stride: u32,
    /// [`BUFFER_RAW`], [`BUFFER_STRIDED_TYPED`].
    pub flags: u32,
}

/// A view's shape (`D3D12_SRV_DIMENSION`, `D3D12_UAV_DIMENSION`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    /// A buffer.
    Buffer(BufferRange),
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
    /// Cube array (its layers counted in faces).
    CubeArray,
}

impl Shape {
    /// The shape a view without a description takes of `resource`.
    #[must_use]
    pub fn of(resource: &Resource) -> Self {
        let arrayed = resource.depth_or_array > 1;
        match resource.dim {
            ResDim::Buffer => Self::Buffer(BufferRange {
                first: 0,
                count: u32::try_from(resource.width / 4).unwrap_or(u32::MAX),
                stride: 0,
                flags: BUFFER_RAW,
            }),
            ResDim::Tex1d if arrayed => Self::Tex1dArray,
            ResDim::Tex1d => Self::Tex1d,
            ResDim::Tex2d if resource.samples > 1 && arrayed => Self::Tex2dMsArray,
            ResDim::Tex2d if resource.samples > 1 => Self::Tex2dMs,
            ResDim::Tex2d if arrayed => Self::Tex2dArray,
            ResDim::Tex2d => Self::Tex2d,
            ResDim::Tex3d => Self::Tex3d,
        }
    }
}

/// All the rest of a range.
pub const ALL: u32 = u32::MAX;

/// The identity component mapping (`D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING`).
pub const DEFAULT_MAPPING: u32 = 0x1688;

/// A view of a resource.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ViewDesc {
    /// DXGI format (0: the resource's own).
    pub format: u32,
    /// Shape.
    pub shape: Shape,
    /// First mip level.
    pub first_mip: u32,
    /// Mip levels ([`ALL`]: to the last).
    pub mips: u32,
    /// First array layer (cubes: face).
    pub first_layer: u32,
    /// Layers ([`ALL`]: to the last).
    pub layers: u32,
    /// Plane (1: the stencil of a depth-stencil resource).
    pub plane: u32,
    /// LOD clamp.
    pub min_lod: f32,
    /// `Shader4ComponentMapping` (0: identity).
    pub mapping: u32,
}

impl ViewDesc {
    /// The whole of `resource`, as a view made without a description.
    #[must_use]
    pub fn whole(resource: &Resource) -> Self {
        Self {
            format: 0,
            shape: Shape::of(resource),
            first_mip: 0,
            mips: ALL,
            first_layer: 0,
            layers: ALL,
            plane: 0,
            min_lod: 0.0,
            mapping: DEFAULT_MAPPING,
        }
    }
}

/// Why a view has no words (the device then writes a null view and says so).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EncodeError {
    /// A format the GPU has no image or buffer format for (its DXGI number).
    Format(u32),
    /// A mip, layer or element range outside the resource.
    Range,
    /// A size the descriptor cannot hold.
    Size,
    /// An address not 256-byte aligned (images) or past 48 bits.
    Address,
    /// A shape that does not fit the resource.
    Shape,
    /// A component mapping with a reserved code.
    Mapping,
    /// The stencil plane of a resource whose plane offset is not known.
    Plane,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(x) => write!(f, "format {x} has no card format"),
            Self::Range => f.write_str("range outside the resource"),
            Self::Size => f.write_str("size the descriptor cannot hold"),
            Self::Address => f.write_str("address not aligned or too high"),
            Self::Shape => f.write_str("shape does not fit the resource"),
            Self::Mapping => f.write_str("reserved component mapping"),
            Self::Plane => f.write_str("stencil plane offset not known"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// The swizzle a view reads with: its format's channel order through its component
/// mapping.
pub fn compose(format: [Sel; 4], mapping: u32) -> Result<[Sel; 4], EncodeError> {
    let mapping = if mapping == 0 {
        DEFAULT_MAPPING
    } else {
        mapping
    };
    let mut out = [Sel::Zero; 4];
    for (i, o) in out.iter_mut().enumerate() {
        *o = match mapping >> (3 * i) & 7 {
            m @ 0..=3 => format[m as usize],
            4 => Sel::Zero,
            5 => Sel::One,
            _ => return Err(EncodeError::Mapping),
        };
    }
    Ok(out)
}

fn range(first: u32, count: u32, total: u32) -> Result<(u32, u32), EncodeError> {
    if first >= total {
        return Err(EncodeError::Range);
    }
    let count = if count == ALL { total - first } else { count };
    if count == 0 || count > total - first {
        return Err(EncodeError::Range);
    }
    Ok((first, count))
}

/// The image words of `view` of `resource`.
pub fn image(resource: &Resource, view: &ViewDesc) -> Result<ImageView, EncodeError> {
    // A view that names no format reads a typeless resource as its family's usual member.
    let format = if view.format == 0 {
        formats::typed(resource.format)
    } else {
        view.format
    };
    let mut g = gpu_format(format).ok_or(EncodeError::Format(format))?;
    if view.plane == 1 && g.plane == 0 {
        // A depth format asked for its stencil plane.
        g = gpu_format(formats::dxgi::X24_TYPELESS_G8_UINT).ok_or(EncodeError::Format(format))?;
    }
    let mut address = resource.address;
    if g.plane == 1 && address != 0 {
        address += resource.stencil_offset.ok_or(EncodeError::Plane)?;
    }
    if !address.is_multiple_of(256) || address >= ADDRESS_LIMIT {
        return Err(EncodeError::Address);
    }
    let width = u32::try_from(resource.width).map_err(|_| EncodeError::Size)?;
    let height = if resource.dim == ResDim::Tex1d {
        1
    } else {
        resource.height.max(1)
    };
    if !(1..=16384).contains(&width) || height > 16384 {
        return Err(EncodeError::Size);
    }
    let dim = match (view.shape, resource.dim) {
        (Shape::Tex1d, ResDim::Tex1d) => Dim::D1,
        (Shape::Tex1dArray, ResDim::Tex1d) => Dim::D1Array,
        (Shape::Tex2d, ResDim::Tex2d) => Dim::D2,
        (Shape::Tex2dArray, ResDim::Tex2d) => Dim::D2Array,
        (Shape::Tex2dMs, ResDim::Tex2d) => Dim::D2Msaa,
        (Shape::Tex2dMsArray, ResDim::Tex2d) => Dim::D2MsaaArray,
        (Shape::Tex3d, ResDim::Tex3d) => Dim::D3,
        // The GPU has no cube array type: a cube's layers say how many.
        (Shape::Cube | Shape::CubeArray, ResDim::Tex2d) => Dim::Cube,
        _ => return Err(EncodeError::Shape),
    };
    let (depth, base_array) = match dim {
        Dim::D3 => (resource.depth_or_array.max(1), 0),
        Dim::D1Array | Dim::D2Array | Dim::D2MsaaArray | Dim::Cube => {
            let layers = match view.shape {
                Shape::Cube if view.layers == ALL => 6,
                _ => view.layers,
            };
            let (first, count) = range(view.first_layer, layers, resource.layer_count())?;
            (first + count, first)
        }
        _ => (1, 0),
    };
    if depth > 8192 {
        return Err(EncodeError::Size);
    }
    let (base_level, last_level) = if dim.multisampled() {
        let samples = resource.samples.max(1);
        (0, samples.trailing_zeros().min(3) as u8)
    } else {
        let (first, count) = range(view.first_mip, view.mips, resource.mip_count())?;
        if first + count > 16 {
            return Err(EncodeError::Range);
        }
        (first as u8, (first + count - 1) as u8)
    };
    let min_lod = if view.min_lod > 0.0 {
        (view.min_lod * 256.0).min(4095.0) as u16
    } else {
        0
    };
    Ok(ImageView {
        address,
        dim,
        width,
        height,
        depth,
        base_array,
        format: g.format,
        swizzle: compose(g.swizzle, view.mapping)?,
        base_level,
        last_level,
        tiling: resource.tiling & 0x1F,
        min_lod,
        bc_swizzle: 0,
        rest: [0; 3],
    })
}

/// The buffer words of `range` of the buffer at `address`, read as `format` (a DXGI
/// format; ignored by raw and structured views).
pub fn buffer(
    address: u64,
    format: u32,
    range: BufferRange,
    mapping: u32,
) -> Result<BufferView, EncodeError> {
    let raw = range.flags & BUFFER_RAW != 0;
    let strided = range.flags & BUFFER_STRIDED_TYPED != 0;
    let (first_byte, stride, records, format, swizzle, oob_select) = if raw {
        // Elements of 4 bytes, the record count in bytes.
        let bytes = u64::from(range.count) * 4;
        (range.first * 4, 0, bytes, gpu::R32_FLOAT, Sel::XYZW, 3)
    } else if range.stride != 0 && !strided {
        let s = u64::from(range.stride);
        (
            range.first * s,
            range.stride,
            u64::from(range.count),
            gpu::R32_FLOAT,
            Sel::XYZW,
            1,
        )
    } else {
        let g = gpu_format(format)
            .filter(|g| g.format < 128 && g.plane == 0)
            .ok_or(EncodeError::Format(format))?;
        let size = element_bytes(g.format);
        let (first_byte, stride) = if strided {
            (range.first, range.stride)
        } else {
            (range.first * u64::from(size), size)
        };
        (
            first_byte,
            stride,
            u64::from(range.count),
            g.format,
            compose(g.swizzle, mapping)?,
            1,
        )
    };
    if stride > 0x3FFF {
        return Err(EncodeError::Size);
    }
    let records = u32::try_from(records).map_err(|_| EncodeError::Size)?;
    let address = address
        .checked_add(first_byte)
        .ok_or(EncodeError::Address)?;
    let view = BufferView {
        address,
        stride: stride as u16,
        records,
        swizzle,
        format: format as u8,
        index_stride: 0,
        add_tid: false,
        swizzle_enable: 0,
        oob_select,
    };
    if address.saturating_add(view.bytes()) > ADDRESS_LIMIT {
        return Err(EncodeError::Address);
    }
    Ok(view)
}

/// A view slot's eight dwords for `view` of `resource` (a buffer's four, then zero).
pub fn view_words(resource: &Resource, view: &ViewDesc) -> Result<[u32; 8], EncodeError> {
    match view.shape {
        Shape::Buffer(range) => {
            if resource.dim != ResDim::Buffer {
                return Err(EncodeError::Shape);
            }
            let format = if view.format == 0 {
                resource.format
            } else {
                view.format
            };
            let w = buffer(resource.address, format, range, view.mapping)?.encode();
            let end = (range.first + u64::from(range.count)) * u64::from(element(format, range));
            if end > resource.width.max(1) {
                return Err(EncodeError::Range);
            }
            Ok([w[0], w[1], w[2], w[3], 0, 0, 0, 0])
        }
        _ => Ok(image(resource, view)?.encode()),
    }
}

/// Bytes per element of a buffer view.
fn element(format: u32, range: BufferRange) -> u32 {
    if range.flags & BUFFER_RAW != 0 {
        4
    } else if range.flags & BUFFER_STRIDED_TYPED != 0 {
        // The first element is counted in bytes; records of `stride`.
        0
    } else if range.stride != 0 {
        range.stride
    } else {
        gpu_format(format).map_or(0, |g| element_bytes(g.format))
    }
}

// --- samplers -------------------------------------------------------------------------

/// Border colours other than the three the sampler words name, by index.
static BORDERS: Mutex<Vec<[u32; 4]>> = Mutex::new(Vec::new());

/// Entries the border colour table holds (the index field has 12 bits).
pub const BORDER_ENTRIES: usize = 4096;

/// The border colour table's index of `color`, added if new; `None` once the table is
/// full.
#[must_use]
pub fn border_index(color: [f32; 4]) -> Option<u16> {
    let bits = color.map(f32::to_bits);
    let mut t = BORDERS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(i) = t.iter().position(|c| *c == bits) {
        return Some(i as u16);
    }
    if t.len() >= BORDER_ENTRIES {
        return None;
    }
    t.push(bits);
    Some((t.len() - 1) as u16)
}

/// The colour at `index` of the border colour table.
#[must_use]
pub fn border_color(index: u16) -> Option<[f32; 4]> {
    let t = BORDERS.lock().unwrap_or_else(PoisonError::into_inner);
    t.get(usize::from(index)).map(|c| c.map(f32::from_bits))
}

/// The sampler words' border fields for `color`: a constant, or the table.
fn border(color: [f32; 4]) -> (u8, u16) {
    match color {
        [0.0, 0.0, 0.0, 0.0] => (0, 0),
        [0.0, 0.0, 0.0, 1.0] => (1, 0),
        [1.0, 1.0, 1.0, 1.0] => (2, 0),
        c => border_index(c).map_or((0, 0), |i| (3, i)),
    }
}

/// `D3D12_SAMPLER_DESC`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SamplerDesc {
    /// `D3D12_FILTER`.
    pub filter: u32,
    /// `D3D12_TEXTURE_ADDRESS_MODE` in u, v, w (the console adds 6 to 8).
    pub address: [u32; 3],
    /// LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy (1 to 16).
    pub max_anisotropy: u32,
    /// `D3D12_COMPARISON_FUNC` (1 never to 8 always).
    pub comparison: u32,
    /// Border colour.
    pub border: [f32; 4],
    /// LOD range.
    pub min_lod: f32,
    /// LOD range.
    pub max_lod: f32,
}

/// The console's sampler description (`CreateSamplerX`): the hardware's fields by name.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SamplerDescX {
    /// Flags (bit 0: unnormalised coordinates).
    pub flags: u32,
    /// Magnification filter: point, bilinear, anisotropic point, anisotropic bilinear.
    pub mag: u32,
    /// Minification filter, as `mag`.
    pub min: u32,
    /// Mip filter: none, point, linear.
    pub mip: u32,
    /// Depth filter: none, point, linear.
    pub z: u32,
    /// Reduction: lerp, minimum, maximum.
    pub mode: u32,
    /// Address modes, as [`SamplerDesc::address`].
    pub address: [u32; 3],
    /// LOD range.
    pub min_lod: f32,
    /// LOD range.
    pub max_lod: f32,
    /// LOD bias.
    pub mip_lod_bias: f32,
    /// Maximum anisotropy.
    pub max_anisotropy: u32,
    /// `D3D12_COMPARISON_FUNC`.
    pub comparison: u32,
    /// Border colour.
    pub border: [f32; 4],
}

/// The GPU's address mode for a D3D12 (or console) one.
const fn address_mode(mode: u32) -> u8 {
    match mode {
        2 => 1, // mirror
        3 => 2, // clamp to the last texel
        4 => 6, // border
        5 => 3, // mirror once
        6 => 4, // half border
        7 => 7, // mirror once, border
        8 => 5, // mirror once, half border
        _ => 0, // wrap
    }
}

fn lod(v: f32) -> u16 {
    if v > 0.0 {
        (v * 256.0).min(4095.0) as u16
    } else {
        0
    }
}

fn bias(v: f32) -> i16 {
    if v.is_nan() {
        0
    } else {
        (v * 256.0).round().clamp(-8192.0, 8191.0) as i16
    }
}

fn aniso_log2(max: u32) -> u8 {
    max.clamp(1, 16).ilog2() as u8
}

fn compare(func: u32) -> u8 {
    if (1..=8).contains(&func) {
        (func - 1) as u8
    } else {
        0
    }
}

/// The sampler words of a D3D12 description.
#[must_use]
pub fn sampler(d: &SamplerDesc) -> Sampler {
    let reduction = d.filter >> 7 & 3;
    let aniso = d.filter & 0x40 != 0;
    let linear = |shift: u32| d.filter >> shift & 1 != 0;
    let xy = |l: bool| match (aniso, l) {
        (true, _) => Filter::AnisoLinear,
        (false, true) => Filter::Linear,
        (false, false) => Filter::Point,
    };
    let (border, border_index) = border(d.border);
    Sampler {
        address: d.address.map(address_mode),
        max_aniso_log2: if aniso {
            aniso_log2(d.max_anisotropy)
        } else {
            0
        },
        compare: if reduction == 1 {
            compare(d.comparison)
        } else {
            0
        },
        unnormalized: false,
        reduction: match reduction {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        lod: [lod(d.min_lod), lod(d.max_lod)],
        lod_bias: bias(d.mip_lod_bias),
        mag: xy(linear(2)),
        min: xy(linear(4)),
        z: MipFilter::None,
        mip: if aniso || linear(0) {
            MipFilter::Linear
        } else {
            MipFilter::Point
        },
        border,
        border_index,
        rest: [0; 4],
    }
}

/// The sampler words of the console's description.
#[must_use]
pub fn sampler_x(d: &SamplerDescX) -> Sampler {
    let xy = |f: u32| match f & 3 {
        0 => Filter::Point,
        1 => Filter::Linear,
        2 => Filter::AnisoPoint,
        _ => Filter::AnisoLinear,
    };
    let mip = |f: u32| match f {
        1 => MipFilter::Point,
        2 => MipFilter::Linear,
        _ => MipFilter::None,
    };
    let aniso = d.mag >= 2 || d.min >= 2;
    let (border, border_index) = border(d.border);
    Sampler {
        address: d.address.map(address_mode),
        max_aniso_log2: if aniso {
            aniso_log2(d.max_anisotropy)
        } else {
            0
        },
        compare: compare(d.comparison),
        unnormalized: d.flags & 1 != 0,
        reduction: if d.mode <= 2 { d.mode as u8 } else { 0 },
        lod: [lod(d.min_lod), lod(d.max_lod)],
        lod_bias: bias(d.mip_lod_bias),
        mag: xy(d.mag),
        min: xy(d.min),
        z: mip(d.z),
        mip: mip(d.mip),
        border,
        border_index,
        rest: [0; 4],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{View, decode_view};
    use crate::formats::dxgi;

    fn tex2d() -> Resource {
        Resource {
            address: 0x12_3456_7800,
            dim: ResDim::Tex2d,
            width: 1920,
            height: 1080,
            depth_or_array: 6,
            mips: 0,
            format: dxgi::B8G8R8A8_UNORM,
            samples: 1,
            tiling: 27,
            stencil_offset: None,
        }
    }

    fn decoded(words: [u32; 8]) -> View {
        decode_view(words).expect("valid words")
    }

    #[test]
    fn a_whole_texture_round_trips_through_decode() {
        let r = tex2d();
        let v = ViewDesc::whole(&r);
        assert_eq!(v.shape, Shape::Tex2dArray);
        let View::Image(i) = decoded(view_words(&r, &v).unwrap()) else {
            panic!("not an image")
        };
        assert_eq!(i.address, r.address);
        assert_eq!((i.width, i.height), (1920, 1080));
        assert_eq!(i.dim, Dim::D2Array);
        assert_eq!((i.base_array, i.layers()), (0, 6));
        assert_eq!((i.base_level, i.last_level), (0, 10), "11 levels to 1x1");
        assert_eq!(i.format, gpu::RGBA8_UNORM);
        assert_eq!(i.swizzle, [Sel::Z, Sel::Y, Sel::X, Sel::W], "blue first");
        assert_eq!(i.tiling, 27);
        assert_eq!(image(&r, &v).unwrap().encode(), view_words(&r, &v).unwrap());
    }

    #[test]
    fn view_ranges_mapping_and_lod_clamp_reach_the_words() {
        let r = tex2d();
        let v = ViewDesc {
            format: dxgi::B8G8R8A8_UNORM_SRGB,
            shape: Shape::Tex2dArray,
            first_mip: 2,
            mips: 3,
            first_layer: 1,
            layers: 4,
            plane: 0,
            min_lod: 2.5,
            // r <- b, g <- 1, b <- 0, a <- a
            mapping: 2 | 5 << 3 | 4 << 6 | 3 << 9 | 1 << 12,
        };
        let View::Image(i) = decoded(view_words(&r, &v).unwrap()) else {
            panic!()
        };
        assert_eq!((i.base_level, i.last_level), (2, 4));
        assert_eq!((i.base_array, i.depth, i.layers()), (1, 5, 4));
        assert_eq!(i.format, gpu::RGBA8_SRGB);
        assert_eq!(i.swizzle, [Sel::X, Sel::One, Sel::Zero, Sel::W]);
        assert_eq!(i.min_lod, 640);
    }

    #[test]
    fn cubes_volumes_and_msaa() {
        let cube = Resource {
            depth_or_array: 12,
            mips: 1,
            ..tex2d()
        };
        let v = ViewDesc {
            shape: Shape::Cube,
            ..ViewDesc::whole(&cube)
        };
        let View::Image(i) = decoded(view_words(&cube, &v).unwrap()) else {
            panic!()
        };
        assert_eq!((i.dim, i.layers()), (Dim::Cube, 6));
        let v = ViewDesc {
            shape: Shape::CubeArray,
            first_layer: 6,
            layers: 6,
            ..v
        };
        let View::Image(i) = decoded(view_words(&cube, &v).unwrap()) else {
            panic!()
        };
        assert_eq!((i.base_array, i.depth), (6, 12));

        let vol = Resource {
            dim: ResDim::Tex3d,
            width: 64,
            height: 32,
            depth_or_array: 16,
            ..tex2d()
        };
        let View::Image(i) = decoded(view_words(&vol, &ViewDesc::whole(&vol)).unwrap()) else {
            panic!()
        };
        assert_eq!((i.dim, i.depth, i.layers()), (Dim::D3, 16, 1));
        assert_eq!(i.last_level, 6, "64x32x16: 7 levels");

        let ms = Resource {
            samples: 4,
            depth_or_array: 1,
            mips: 1,
            ..tex2d()
        };
        let View::Image(i) = decoded(view_words(&ms, &ViewDesc::whole(&ms)).unwrap()) else {
            panic!()
        };
        assert_eq!((i.dim, i.last_level), (Dim::D2Msaa, 2));
    }

    #[test]
    fn bad_views_are_refused() {
        let r = tex2d();
        let whole = ViewDesc::whole(&r);
        assert_eq!(
            image(
                &r,
                &ViewDesc {
                    first_mip: 11,
                    ..whole
                }
            ),
            Err(EncodeError::Range)
        );
        assert_eq!(
            image(
                &r,
                &ViewDesc {
                    first_layer: 2,
                    layers: 5,
                    ..whole
                }
            ),
            Err(EncodeError::Range)
        );
        assert_eq!(
            image(
                &r,
                &ViewDesc {
                    format: 27,
                    ..whole
                }
            ),
            Err(EncodeError::Format(27))
        );
        assert_eq!(
            image(
                &r,
                &ViewDesc {
                    shape: Shape::Tex3d,
                    ..whole
                }
            ),
            Err(EncodeError::Shape)
        );
        assert_eq!(
            image(
                &Resource {
                    address: 0x1010,
                    ..r
                },
                &whole
            ),
            Err(EncodeError::Address)
        );
        assert_eq!(
            image(
                &r,
                &ViewDesc {
                    mapping: 7 | 1 << 12,
                    ..whole
                }
            ),
            Err(EncodeError::Mapping)
        );
        let ds = Resource {
            format: dxgi::D24_UNORM_S8_UINT,
            ..r
        };
        assert_eq!(
            image(&ds, &ViewDesc { plane: 1, ..whole }),
            Err(EncodeError::Plane)
        );
    }

    #[test]
    fn depth_and_stencil_planes() {
        let ds = Resource {
            format: dxgi::D24_UNORM_S8_UINT,
            stencil_offset: Some(0x10_0000),
            depth_or_array: 1,
            ..tex2d()
        };
        let depth = ViewDesc {
            format: dxgi::R24_UNORM_X8_TYPELESS,
            ..ViewDesc::whole(&ds)
        };
        let View::Image(i) = decoded(view_words(&ds, &depth).unwrap()) else {
            panic!()
        };
        assert_eq!((i.address, i.format), (ds.address, gpu::D24_UNORM));
        let stencil = ViewDesc {
            format: dxgi::X24_TYPELESS_G8_UINT,
            plane: 1,
            ..depth
        };
        let View::Image(i) = decoded(view_words(&ds, &stencil).unwrap()) else {
            panic!()
        };
        assert_eq!(
            (i.address, i.format),
            (ds.address + 0x10_0000, gpu::R8_UINT)
        );
        assert_eq!(i.swizzle[1], Sel::X, "stencil reads in green");
    }

    fn buf() -> Resource {
        Resource {
            address: 0x40_0000,
            dim: ResDim::Buffer,
            width: 1 << 20,
            height: 1,
            depth_or_array: 1,
            mips: 1,
            format: 0,
            samples: 1,
            tiling: 0,
            stencil_offset: None,
        }
    }

    #[test]
    fn buffer_views_round_trip_raw_structured_and_typed() {
        let r = buf();
        let raw = ViewDesc {
            shape: Shape::Buffer(BufferRange {
                first: 16,
                count: 256,
                stride: 0,
                flags: BUFFER_RAW,
            }),
            format: dxgi::R32_TYPELESS,
            ..ViewDesc::whole(&r)
        };
        let View::Buffer(b) = decoded(view_words(&r, &raw).unwrap()) else {
            panic!()
        };
        assert_eq!((b.address, b.bytes(), b.oob_select), (0x40_0040, 1024, 3));
        assert!(b.raw_range());

        let structured = ViewDesc {
            shape: Shape::Buffer(BufferRange {
                first: 10,
                count: 100,
                stride: 48,
                flags: 0,
            }),
            format: 0,
            ..raw
        };
        let View::Buffer(b) = decoded(view_words(&r, &structured).unwrap()) else {
            panic!()
        };
        assert_eq!(
            (b.address, b.stride, b.records, b.bytes()),
            (0x40_0000 + 480, 48, 100, 4800)
        );

        let typed = ViewDesc {
            shape: Shape::Buffer(BufferRange {
                first: 4,
                count: 64,
                stride: 0,
                flags: 0,
            }),
            format: dxgi::R16G16B16A16_FLOAT,
            ..raw
        };
        let View::Buffer(b) = decoded(view_words(&r, &typed).unwrap()) else {
            panic!()
        };
        assert_eq!(
            (b.address, b.stride, b.records, b.format),
            (0x40_0020, 8, 64, gpu::RGBA16_FLOAT as u8)
        );
        assert_eq!(b.swizzle, Sel::XYZW);

        let past = ViewDesc {
            shape: Shape::Buffer(BufferRange {
                first: 0,
                count: 1 << 19,
                stride: 0,
                flags: BUFFER_RAW,
            }),
            ..raw
        };
        assert_eq!(view_words(&r, &past), Err(EncodeError::Range));
        let empty = ViewDesc {
            shape: Shape::Buffer(BufferRange {
                first: 0,
                count: 0,
                stride: 0,
                flags: BUFFER_RAW,
            }),
            ..raw
        };
        assert_eq!(decoded(view_words(&r, &empty).unwrap()), View::Null);
    }

    #[test]
    fn d3d12_samplers_round_trip_through_decode() {
        // Anisotropic x8, comparison less-or-equal, clamp/wrap/border, LOD 1 to 12,
        // bias -1.5, opaque white border.
        let d = SamplerDesc {
            filter: 0xd5,
            address: [3, 1, 4],
            mip_lod_bias: -1.5,
            max_anisotropy: 8,
            comparison: 4,
            border: [1.0; 4],
            min_lod: 1.0,
            max_lod: 12.0,
        };
        let s = sampler(&d);
        let back = Sampler::decode(s.encode()).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.address, [2, 0, 6]);
        assert_eq!((back.max_aniso_log2, back.compare), (3, 3));
        assert_eq!(
            (back.mag, back.min, back.mip),
            (Filter::AnisoLinear, Filter::AnisoLinear, MipFilter::Linear)
        );
        assert_eq!(back.lod, [256, 3072]);
        assert!((back.lod_bias_levels() + 1.5).abs() < f32::EPSILON);
        assert_eq!(back.border, 2);

        // Point min, linear mag, point mip, maximum reduction.
        let p = sampler(&SamplerDesc {
            filter: 0x184,
            comparison: 0,
            max_anisotropy: 1,
            border: [0.0, 0.0, 0.0, 1.0],
            ..d
        });
        assert_eq!(
            (p.min, p.mag, p.mip, p.reduction, p.compare),
            (Filter::Point, Filter::Linear, MipFilter::Point, 2, 0)
        );
        assert_eq!(p.border, 1);
    }

    #[test]
    fn other_border_colours_go_through_the_table() {
        let c = [0.25, 0.5, 0.75, 1.0];
        let s = sampler(&SamplerDesc {
            filter: 0,
            address: [4; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 0,
            border: c,
            min_lod: 0.0,
            max_lod: 1000.0,
        });
        assert_eq!(s.border, 3);
        assert_eq!(border_color(s.border_index), Some(c));
        assert_eq!(
            border_index(c),
            Some(s.border_index),
            "one entry per colour"
        );
        assert_eq!(s.lod[1], 4095, "clamped to the field");
    }

    #[test]
    fn console_samplers_name_the_fields() {
        let d = SamplerDescX {
            flags: 1,
            mag: 3,
            min: 2,
            mip: 0,
            z: 2,
            mode: 1,
            address: [6, 7, 8],
            min_lod: 0.0,
            max_lod: 4.0,
            mip_lod_bias: 0.25,
            max_anisotropy: 16,
            comparison: 8,
            border: [0.0; 4],
        };
        let s = Sampler::decode(sampler_x(&d).encode()).unwrap();
        assert!(s.unnormalized);
        assert_eq!(
            (s.mag, s.min, s.mip, s.z),
            (
                Filter::AnisoLinear,
                Filter::AnisoPoint,
                MipFilter::None,
                MipFilter::Linear
            )
        );
        assert_eq!((s.reduction, s.max_aniso_log2, s.compare), (1, 4, 7));
        assert_eq!(s.address, [4, 7, 5]);
        assert_eq!(s.lod_bias, 64);
    }
}
