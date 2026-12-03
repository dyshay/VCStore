//! Console descriptors, from their bytes to a host-neutral description.
//!
//! The console's GPU reads three kinds of descriptor from memory, laid out as the GPU's
//! public resource words (AMD's RDNA2 ISA reference, "Vector Memory Buffer Instructions"
//! and "Image Instructions", and the open drivers' register headers):
//!
//! - a **buffer** descriptor, 4 dwords: base address (48 bits), stride, record count,
//!   destination swizzle, format, out-of-range rule;
//! - an **image** descriptor, 8 dwords: base address (256-byte units, 48 bits), size,
//!   format, swizzle, mip range, tiling mode, dimension, array range, compression words;
//! - a **sampler**, 4 dwords: address modes, anisotropy, comparison, LOD range and bias,
//!   filters, border colour.
//!
//! A slot of the console's view heap is 32 bytes and holds either an image's 8 dwords or
//! a buffer's 4 (the rest unused); a slot of its sampler heap is 16 bytes. A title fills
//! slots through the API or by writing the words itself, and copies them with plain
//! memory copies, so `desc` reads the words, never an API record.
//!
//! What a slot is comes from its fourth dword alone: its top four bits give an image's
//! dimension (8 to 15), and a buffer's type field (the top two bits) is 0. Anything else
//! is [`Invalid`]: the check at submission counts it and the host reads a null view.
//!
//! The description keeps the console's own codes (format numbers, tiling mode, filter
//! numbers): turning them into host formats and views is the resource side's work
//! ([`crate::host::ViewMaker`]). Every `encode` here is the exact inverse of its decode,
//! so tests build descriptors from the documented layout instead of taking them from a
//! title.

use std::fmt;

/// Bytes of a buffer descriptor.
pub const BUFFER_BYTES: usize = 16;
/// Bytes of an image descriptor.
pub const IMAGE_BYTES: usize = 32;
/// Bytes of a sampler.
pub const SAMPLER_BYTES: usize = 16;

/// The highest address a descriptor can hold: the GPU's addresses have 48 bits.
pub const ADDRESS_LIMIT: u64 = 1 << 48;

/// Where a destination channel takes its value from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Sel {
    /// Constant 0.
    Zero,
    /// Constant 1.
    One,
    /// The first channel of the data.
    X,
    /// The second.
    Y,
    /// The third.
    Z,
    /// The fourth.
    W,
}

impl Sel {
    /// The GPU's 3-bit code: 0, 1, then 4 to 7 for X to W; 2 and 3 are reserved.
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Zero,
            1 => Self::One,
            4 => Self::X,
            5 => Self::Y,
            6 => Self::Z,
            7 => Self::W,
            _ => return None,
        })
    }

    /// The 3-bit code.
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
            Self::X => 4,
            Self::Y => 5,
            Self::Z => 6,
            Self::W => 7,
        }
    }

    /// The identity swizzle.
    pub const XYZW: [Self; 4] = [Self::X, Self::Y, Self::Z, Self::W];
}

fn swizzle(word: u32) -> Option<[Sel; 4]> {
    Some([
        Sel::from_code(word & 7)?,
        Sel::from_code(word >> 3 & 7)?,
        Sel::from_code(word >> 6 & 7)?,
        Sel::from_code(word >> 9 & 7)?,
    ])
}

const fn swizzle_code(sel: [Sel; 4]) -> u32 {
    sel[0].code() | sel[1].code() << 3 | sel[2].code() << 6 | sel[3].code() << 9
}

/// A buffer descriptor.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BufferView {
    /// First byte (48 bits).
    pub address: u64,
    /// Bytes per record (14 bits); 0 for a raw buffer.
    pub stride: u16,
    /// Records, or bytes when [`raw_range`](Self::raw_range) holds.
    pub records: u32,
    /// Destination swizzle.
    pub swizzle: [Sel; 4],
    /// The GPU's buffer format number (7 bits; 0 is "invalid", used by raw and structured
    /// reads, which ignore it).
    pub format: u8,
    /// Index stride for swizzled buffers (2 bits: 8, 16, 32, 64 lanes).
    pub index_stride: u8,
    /// The lane id is added to the index.
    pub add_tid: bool,
    /// Swizzled addressing (2 bits).
    pub swizzle_enable: u8,
    /// Out-of-range rule (2 bits): 0 to 2 check the index (and offset) against the
    /// record count, 3 checks the byte offset alone (raw).
    pub oob_select: u8,
}

impl BufferView {
    /// Whether the record count counts bytes: no stride, or the raw out-of-range rule.
    #[must_use]
    pub const fn raw_range(&self) -> bool {
        self.stride == 0 || self.oob_select == 3
    }

    /// Bytes the buffer covers.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        if self.raw_range() {
            self.records as u64
        } else {
            self.records as u64 * self.stride as u64
        }
    }

    /// Its 4 dwords.
    #[must_use]
    pub const fn encode(&self) -> [u32; 4] {
        [
            self.address as u32,
            (self.address >> 32) as u32 & 0xFFFF
                | (self.stride as u32 & 0x3FFF) << 16
                | (self.swizzle_enable as u32 & 3) << 30,
            self.records,
            swizzle_code(self.swizzle)
                | (self.format as u32 & 0x7F) << 12
                | (self.index_stride as u32 & 3) << 21
                | (self.add_tid as u32) << 23
                | (self.oob_select as u32 & 3) << 28,
        ]
    }

    fn decode(w: [u32; 4]) -> Result<View, Invalid> {
        let view = Self {
            address: u64::from(w[0]) | u64::from(w[1] & 0xFFFF) << 32,
            stride: (w[1] >> 16 & 0x3FFF) as u16,
            swizzle_enable: (w[1] >> 30) as u8,
            records: w[2],
            swizzle: swizzle(w[3]).ok_or(Invalid::Swizzle)?,
            format: (w[3] >> 12 & 0x7F) as u8,
            index_stride: (w[3] >> 21 & 3) as u8,
            add_tid: w[3] >> 23 & 1 != 0,
            oob_select: (w[3] >> 28 & 3) as u8,
        };
        if view.records == 0 {
            // Every read returns zero, every write is dropped: what a null view does.
            return Ok(View::Null);
        }
        if view.address + view.bytes() > ADDRESS_LIMIT {
            return Err(Invalid::PastAddressSpace);
        }
        Ok(View::Buffer(view))
    }
}

/// An image's dimension, from the descriptor's type field (8 to 15).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Dim {
    /// 1D.
    D1,
    /// 2D.
    D2,
    /// 3D.
    D3,
    /// Cube (six faces per layer).
    Cube,
    /// 1D array.
    D1Array,
    /// 2D array.
    D2Array,
    /// 2D multisampled.
    D2Msaa,
    /// 2D multisampled array.
    D2MsaaArray,
}

impl Dim {
    const fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            8 => Self::D1,
            9 => Self::D2,
            10 => Self::D3,
            11 => Self::Cube,
            12 => Self::D1Array,
            13 => Self::D2Array,
            14 => Self::D2Msaa,
            15 => Self::D2MsaaArray,
            _ => return None,
        })
    }

    const fn code(self) -> u32 {
        match self {
            Self::D1 => 8,
            Self::D2 => 9,
            Self::D3 => 10,
            Self::Cube => 11,
            Self::D1Array => 12,
            Self::D2Array => 13,
            Self::D2Msaa => 14,
            Self::D2MsaaArray => 15,
        }
    }

    /// Whether the samples field holds a sample count instead of a mip range.
    #[must_use]
    pub const fn multisampled(self) -> bool {
        matches!(self, Self::D2Msaa | Self::D2MsaaArray)
    }

    /// Whether the depth field holds the last array layer (else a 3D depth or nothing).
    #[must_use]
    pub const fn arrayed(self) -> bool {
        matches!(
            self,
            Self::D1Array | Self::D2Array | Self::D2MsaaArray | Self::Cube
        )
    }
}

/// An image descriptor.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ImageView {
    /// First byte (48 bits, 256-byte aligned).
    pub address: u64,
    /// Dimension.
    pub dim: Dim,
    /// Width in texels (1 to 16384).
    pub width: u32,
    /// Height in texels (1 to 16384).
    pub height: u32,
    /// The depth field plus one (13 bits): a 3D image's depth, or one past an array's
    /// last layer.
    pub depth: u32,
    /// First array layer (13 bits).
    pub base_array: u32,
    /// The GPU's image format number (9 bits; 0 is invalid).
    pub format: u16,
    /// Destination swizzle.
    pub swizzle: [Sel; 4],
    /// First mip level (4 bits).
    pub base_level: u8,
    /// Last mip level (4 bits); log2 of the sample count for multisampled images.
    pub last_level: u8,
    /// Tiling (swizzle) mode (5 bits), as the texture layouts of `vcs-formats` number
    /// them.
    pub tiling: u8,
    /// Minimum LOD clamp (12 bits, unsigned 4.8).
    pub min_lod: u16,
    /// Channel order for compressed blocks (3 bits).
    pub bc_swizzle: u8,
    /// Dwords 5 to 7 (array pitch, compression and metadata), kept as they are: they
    /// change which host view the image needs only through the resource it names.
    pub rest: [u32; 3],
}

impl ImageView {
    /// Array layers the view covers (1 for a 3D or plain image).
    #[must_use]
    pub const fn layers(&self) -> u32 {
        if self.dim.arrayed() {
            self.depth.saturating_sub(self.base_array)
        } else {
            1
        }
    }

    /// Its 8 dwords.
    #[must_use]
    pub const fn encode(&self) -> [u32; 8] {
        let w = self.width.wrapping_sub(1);
        let h = self.height.wrapping_sub(1);
        [
            (self.address >> 8) as u32,
            (self.address >> 40) as u32 & 0xFF
                | (self.min_lod as u32 & 0xFFF) << 8
                | (self.format as u32 & 0x1FF) << 20
                | (w & 3) << 30,
            (w >> 2) & 0x3FFF | (h & 0x3FFF) << 14,
            swizzle_code(self.swizzle)
                | (self.base_level as u32 & 0xF) << 12
                | (self.last_level as u32 & 0xF) << 16
                | (self.tiling as u32 & 0x1F) << 20
                | (self.bc_swizzle as u32 & 7) << 25
                | self.dim.code() << 28,
            self.depth.wrapping_sub(1) & 0x1FFF | (self.base_array & 0x1FFF) << 16,
            self.rest[0],
            self.rest[1],
            self.rest[2],
        ]
    }

    fn decode(w: [u32; 8]) -> Result<View, Invalid> {
        let Some(dim) = Dim::from_code(w[3] >> 28) else {
            return Err(Invalid::Type((w[3] >> 28) as u8));
        };
        let view = Self {
            address: u64::from(w[0]) << 8 | u64::from(w[1] & 0xFF) << 40,
            min_lod: (w[1] >> 8 & 0xFFF) as u16,
            format: (w[1] >> 20 & 0x1FF) as u16,
            width: ((w[1] >> 30) | (w[2] & 0x3FFF) << 2) + 1,
            height: (w[2] >> 14 & 0x3FFF) + 1,
            swizzle: swizzle(w[3]).ok_or(Invalid::Swizzle)?,
            base_level: (w[3] >> 12 & 0xF) as u8,
            last_level: (w[3] >> 16 & 0xF) as u8,
            tiling: (w[3] >> 20 & 0x1F) as u8,
            bc_swizzle: (w[3] >> 25 & 7) as u8,
            dim,
            depth: (w[4] & 0x1FFF) + 1,
            base_array: w[4] >> 16 & 0x1FFF,
            rest: [w[5], w[6], w[7]],
        };
        if view.address == 0 {
            return Ok(View::Null);
        }
        if view.format == 0 {
            return Err(Invalid::Format);
        }
        if !dim.multisampled() && view.base_level > view.last_level {
            return Err(Invalid::Levels);
        }
        if dim.arrayed() && view.base_array >= view.depth {
            return Err(Invalid::Layers);
        }
        Ok(View::Image(view))
    }
}

/// What a view slot holds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum View {
    /// Nothing: reads return zero (all-zero words, a buffer of no records, an image at
    /// address 0).
    Null,
    /// A buffer.
    Buffer(BufferView),
    /// An image.
    Image(ImageView),
}

/// Why a slot's words are not a descriptor the GPU could use.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Invalid {
    /// The type field is neither a buffer's nor an image's (the value of its top four
    /// bits).
    Type(u8),
    /// A swizzle names a reserved code.
    Swizzle,
    /// The buffer passes the end of the address space.
    PastAddressSpace,
    /// The image's format is 0.
    Format,
    /// The first mip level is past the last.
    Levels,
    /// The first array layer is past the last.
    Layers,
    /// A sampler field holds a reserved value.
    Sampler,
}

impl fmt::Display for Invalid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Type(t) => write!(f, "type {t} is neither a buffer nor an image"),
            Self::Swizzle => f.write_str("reserved swizzle code"),
            Self::PastAddressSpace => f.write_str("buffer passes the end of the address space"),
            Self::Format => f.write_str("image format 0"),
            Self::Levels => f.write_str("first mip level past the last"),
            Self::Layers => f.write_str("first array layer past the last"),
            Self::Sampler => f.write_str("reserved sampler field"),
        }
    }
}

impl std::error::Error for Invalid {}

/// Decodes a view slot's 8 dwords (a buffer uses the first 4).
pub fn decode_view(words: [u32; 8]) -> Result<View, Invalid> {
    let kind = words[3] >> 28;
    if kind >= 8 {
        ImageView::decode(words)
    } else if kind >> 2 == 0 {
        BufferView::decode([words[0], words[1], words[2], words[3]])
    } else {
        Err(Invalid::Type(kind as u8))
    }
}

/// A view slot's words from its 32 bytes (little-endian).
#[must_use]
pub fn view_words(bytes: &[u8; IMAGE_BYTES]) -> [u32; 8] {
    let mut w = [0u32; 8];
    for (k, word) in w.iter_mut().enumerate() {
        *word = u32::from_le_bytes([
            bytes[4 * k],
            bytes[4 * k + 1],
            bytes[4 * k + 2],
            bytes[4 * k + 3],
        ]);
    }
    w
}

/// The first byte of the buffer view in a view slot's 8 dwords, for a program that
/// takes a descriptor's address as a pointer: a buffer descriptor's first 48 bits,
/// dword 0 and the low 16 bits of dword 1 (the stride and flags above them are not
/// the address). `None` for a null view (no records), an image or invalid words: the
/// slot names no buffer to point into.
#[must_use]
pub fn buffer_address(words: [u32; 8]) -> Option<u64> {
    match decode_view(words) {
        Ok(View::Buffer(b)) => Some(b.address),
        _ => None,
    }
}

/// How a sampler filters in one direction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Filter {
    /// Point.
    Point,
    /// Linear.
    Linear,
    /// Anisotropic, point.
    AnisoPoint,
    /// Anisotropic, linear.
    AnisoLinear,
}

/// How a sampler filters between mip levels (and in depth).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MipFilter {
    /// No filtering: the base level.
    None,
    /// Point.
    Point,
    /// Linear.
    Linear,
}

/// A sampler.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Sampler {
    /// Address modes in x, y, z (3 bits each): 0 wrap, 1 mirror, 2 clamp to the last
    /// texel, 3 mirror once to the last texel, 4 clamp to half the border, 5 mirror once
    /// to half the border, 6 clamp to the border, 7 mirror once to the border.
    pub address: [u8; 3],
    /// Log2 of the maximum anisotropy (0 to 4).
    pub max_aniso_log2: u8,
    /// Comparison function (3 bits): never, less, equal, less or equal, greater, not
    /// equal, greater or equal, always.
    pub compare: u8,
    /// Coordinates are texels, not normalised.
    pub unnormalized: bool,
    /// Reduction: 0 filtering, 1 minimum, 2 maximum.
    pub reduction: u8,
    /// Minimum and maximum LOD (12 bits each, unsigned 4.8).
    pub lod: [u16; 2],
    /// LOD bias (14 bits, signed 6.8 as stored).
    pub lod_bias: i16,
    /// Magnification filter.
    pub mag: Filter,
    /// Minification filter.
    pub min: Filter,
    /// Filter in depth (3D images).
    pub z: MipFilter,
    /// Filter between mips.
    pub mip: MipFilter,
    /// Border colour: 0 transparent black, 1 opaque black, 2 opaque white, 3 from the
    /// border colour table at [`border_index`](Self::border_index).
    pub border: u8,
    /// Entry of the border colour table (12 bits).
    pub border_index: u16,
    /// Dword 0 bits 16-28 and 31, dword 1 bits 24-31, dword 2 bits 14-19 and 28-31,
    /// dword 3 bits 12-29: anisotropy threshold and bias, precision and performance
    /// fields. Kept so that encode gives back the words decoded.
    pub rest: [u32; 4],
}

const SAMPLER_REST: [u32; 4] = [0x9FFF_0000, 0xFF00_0000, 0xF00F_C000, 0x3FFF_F000];

const fn filter(code: u32) -> Filter {
    match code & 3 {
        0 => Filter::Point,
        1 => Filter::Linear,
        2 => Filter::AnisoPoint,
        _ => Filter::AnisoLinear,
    }
}

const fn filter_code(f: Filter) -> u32 {
    match f {
        Filter::Point => 0,
        Filter::Linear => 1,
        Filter::AnisoPoint => 2,
        Filter::AnisoLinear => 3,
    }
}

const fn mip_filter(code: u32) -> Option<MipFilter> {
    match code & 3 {
        0 => Some(MipFilter::None),
        1 => Some(MipFilter::Point),
        2 => Some(MipFilter::Linear),
        _ => None,
    }
}

const fn mip_code(f: MipFilter) -> u32 {
    match f {
        MipFilter::None => 0,
        MipFilter::Point => 1,
        MipFilter::Linear => 2,
    }
}

impl Sampler {
    /// Decodes a sampler's 4 dwords.
    pub fn decode(w: [u32; 4]) -> Result<Self, Invalid> {
        let reduction = (w[0] >> 29 & 3) as u8;
        let max_aniso_log2 = (w[0] >> 9 & 7) as u8;
        if reduction == 3 || max_aniso_log2 > 4 {
            return Err(Invalid::Sampler);
        }
        Ok(Self {
            address: [
                (w[0] & 7) as u8,
                (w[0] >> 3 & 7) as u8,
                (w[0] >> 6 & 7) as u8,
            ],
            max_aniso_log2,
            compare: (w[0] >> 12 & 7) as u8,
            unnormalized: w[0] >> 15 & 1 != 0,
            reduction,
            lod: [(w[1] & 0xFFF) as u16, (w[1] >> 12 & 0xFFF) as u16],
            // Sign-extend the 14-bit field.
            lod_bias: (((w[2] & 0x3FFF) << 18) as i32 >> 18) as i16,
            mag: filter(w[2] >> 20),
            min: filter(w[2] >> 22),
            z: mip_filter(w[2] >> 24).ok_or(Invalid::Sampler)?,
            mip: mip_filter(w[2] >> 26).ok_or(Invalid::Sampler)?,
            border: (w[3] >> 30) as u8,
            border_index: (w[3] & 0xFFF) as u16,
            rest: [
                w[0] & SAMPLER_REST[0],
                w[1] & SAMPLER_REST[1],
                w[2] & SAMPLER_REST[2],
                w[3] & SAMPLER_REST[3],
            ],
        })
    }

    /// Its 4 dwords.
    #[must_use]
    pub const fn encode(&self) -> [u32; 4] {
        [
            (self.address[0] as u32 & 7)
                | (self.address[1] as u32 & 7) << 3
                | (self.address[2] as u32 & 7) << 6
                | (self.max_aniso_log2 as u32 & 7) << 9
                | (self.compare as u32 & 7) << 12
                | (self.unnormalized as u32) << 15
                | (self.reduction as u32 & 3) << 29
                | self.rest[0] & SAMPLER_REST[0],
            (self.lod[0] as u32 & 0xFFF)
                | (self.lod[1] as u32 & 0xFFF) << 12
                | self.rest[1] & SAMPLER_REST[1],
            (self.lod_bias as u32 & 0x3FFF)
                | filter_code(self.mag) << 20
                | filter_code(self.min) << 22
                | mip_code(self.z) << 24
                | mip_code(self.mip) << 26
                | self.rest[2] & SAMPLER_REST[2],
            (self.border_index as u32 & 0xFFF)
                | (self.border as u32 & 3) << 30
                | self.rest[3] & SAMPLER_REST[3],
        ]
    }

    /// The LOD bias in mip levels.
    #[must_use]
    pub fn lod_bias_levels(&self) -> f32 {
        f32::from(self.lod_bias) / 256.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer() -> BufferView {
        BufferView {
            address: 0x0000_1234_5678_9A00,
            stride: 48,
            records: 1000,
            swizzle: Sel::XYZW,
            format: 77,
            index_stride: 0,
            add_tid: false,
            swizzle_enable: 0,
            oob_select: 0,
        }
    }

    fn image() -> ImageView {
        ImageView {
            address: 0x0000_00AB_CDEF_0100,
            dim: Dim::D2Array,
            width: 1920,
            height: 1080,
            depth: 6,
            base_array: 2,
            format: 56,
            swizzle: [Sel::Z, Sel::Y, Sel::X, Sel::One],
            base_level: 1,
            last_level: 10,
            tiling: 25,
            min_lod: 0x100,
            bc_swizzle: 0,
            rest: [0x0000_0001, 0x0012_0000, 0],
        }
    }

    fn sampler() -> Sampler {
        Sampler {
            address: [0, 2, 6],
            max_aniso_log2: 3,
            compare: 3,
            unnormalized: false,
            reduction: 0,
            lod: [0x080, 0xFFF],
            lod_bias: -512,
            mag: Filter::AnisoLinear,
            min: Filter::AnisoLinear,
            z: MipFilter::None,
            mip: MipFilter::Linear,
            border: 2,
            border_index: 0,
            rest: [0, 0, 0, 0],
        }
    }

    fn padded(w: [u32; 4]) -> [u32; 8] {
        [w[0], w[1], w[2], w[3], 0, 0, 0, 0]
    }

    #[test]
    fn buffer_fields_sit_where_the_layout_puts_them() {
        // Written field by field from the layout, not with `encode`.
        let words = [
            0x5678_9A00,                // address 31:0
            0x1234 | 48 << 16,          // address 47:32, stride 29:16
            1000,                       // records
            0xFAC | 77 << 12 | 1 << 23, // swizzle x y z w, format 18:12, add_tid 23
        ];
        // 0xFAC: x = 4, y = 5, z = 6, w = 7.
        let View::Buffer(b) = decode_view(padded(words)).unwrap() else {
            panic!("not a buffer")
        };
        assert_eq!(b.address, 0x1234_5678_9A00);
        assert_eq!(b.stride, 48);
        assert_eq!(b.records, 1000);
        assert_eq!(b.swizzle, Sel::XYZW);
        assert_eq!(b.format, 77);
        assert!(b.add_tid);
        assert_eq!(b.bytes(), 48_000);
    }

    #[test]
    fn buffer_round_trips() {
        let b = buffer();
        assert_eq!(decode_view(padded(b.encode())), Ok(View::Buffer(b)));
        let raw = BufferView {
            stride: 0,
            records: 4096,
            oob_select: 3,
            format: 0,
            ..b
        };
        assert_eq!(raw.bytes(), 4096);
        assert_eq!(decode_view(padded(raw.encode())), Ok(View::Buffer(raw)));
    }

    #[test]
    fn raw_rule_counts_bytes_even_with_a_stride() {
        let b = BufferView {
            stride: 16,
            records: 64,
            oob_select: 3,
            ..buffer()
        };
        assert_eq!(b.bytes(), 64);
        let b = BufferView { oob_select: 1, ..b };
        assert_eq!(b.bytes(), 1024);
    }

    #[test]
    fn zero_words_and_empty_buffers_are_null() {
        assert_eq!(decode_view([0; 8]), Ok(View::Null));
        let empty = BufferView {
            records: 0,
            ..buffer()
        };
        assert_eq!(decode_view(padded(empty.encode())), Ok(View::Null));
    }

    #[test]
    fn buffers_past_the_address_space_are_invalid() {
        let b = BufferView {
            address: ADDRESS_LIMIT - 16,
            stride: 0,
            records: 32,
            ..buffer()
        };
        assert_eq!(
            decode_view(padded(b.encode())),
            Err(Invalid::PastAddressSpace)
        );
    }

    #[test]
    fn reserved_types_and_swizzles_are_invalid() {
        // Type field 1 (top two bits 01): neither a buffer nor an image.
        let mut w = padded(buffer().encode());
        w[3] = w[3] & 0x0FFF_FFFF | 0x5 << 28;
        assert_eq!(decode_view(w), Err(Invalid::Type(5)));
        // Swizzle code 2 is reserved.
        let mut w = padded(buffer().encode());
        w[3] = w[3] & !7 | 2;
        assert_eq!(decode_view(w), Err(Invalid::Swizzle));
    }

    #[test]
    fn image_fields_sit_where_the_layout_puts_them() {
        // A 2D image, 1920 x 1080, format 56, address 0x12_3456_7800, levels 0-11,
        // tiling 27, written field by field.
        let (w, h) = (1919u32, 1079u32);
        let words = [
            0x3456_7800 >> 8 | 0x12 << 24, // address 39:8
            (w & 3) << 30 | 56 << 20,      // address 47:40 = 0, format 28:20, width 1:0
            w >> 2 | h << 14,              // width 15:2, height
            0xFAC | 11 << 16 | 27 << 20 | 9 << 28,
            0,
            0,
            0,
            0,
        ];
        let View::Image(i) = decode_view(words).unwrap() else {
            panic!("not an image")
        };
        assert_eq!(i.address, 0x12_3456_7800);
        assert_eq!((i.width, i.height), (1920, 1080));
        assert_eq!(i.format, 56);
        assert_eq!(i.dim, Dim::D2);
        assert_eq!((i.base_level, i.last_level), (0, 11));
        assert_eq!(i.tiling, 27);
        assert_eq!(i.layers(), 1);
    }

    #[test]
    fn image_round_trips() {
        let i = image();
        assert_eq!(decode_view(i.encode()), Ok(View::Image(i)));
        assert_eq!(i.layers(), 4);
        let big = ImageView {
            width: 16384,
            height: 16384,
            dim: Dim::D3,
            depth: 8192,
            base_array: 0,
            ..i
        };
        assert_eq!(decode_view(big.encode()), Ok(View::Image(big)));
        let msaa = ImageView {
            dim: Dim::D2Msaa,
            base_level: 0,
            last_level: 2,
            depth: 1,
            base_array: 0,
            ..i
        };
        assert_eq!(decode_view(msaa.encode()), Ok(View::Image(msaa)));
    }

    #[test]
    fn broken_images_are_invalid() {
        let i = image();
        assert_eq!(
            decode_view(ImageView { format: 0, ..i }.encode()),
            Err(Invalid::Format)
        );
        assert_eq!(
            decode_view(
                ImageView {
                    base_level: 11,
                    ..i
                }
                .encode()
            ),
            Err(Invalid::Levels)
        );
        assert_eq!(
            decode_view(ImageView { base_array: 6, ..i }.encode()),
            Err(Invalid::Layers)
        );
        assert_eq!(
            decode_view(ImageView { address: 0, ..i }.encode()),
            Ok(View::Null)
        );
    }

    #[test]
    fn sampler_fields_sit_where_the_layout_puts_them() {
        // Clamp x, wrap y, border z; anisotropy 8; less-or-equal; minimum reduction;
        // LOD 1.0 to 5.25; bias -2.0; linear/linear filters, linear mips; white border.
        let words = [
            2 | 6 << 6 | 3 << 9 | 3 << 12 | 1 << 29, // y = 0: wrap
            0x100 | 0x540 << 12,
            (-512i32 as u32 & 0x3FFF) | 1 << 20 | 1 << 22 | 2 << 26,
            2 << 30,
        ];
        let s = Sampler::decode(words).unwrap();
        assert_eq!(s.address, [2, 0, 6]);
        assert_eq!(s.max_aniso_log2, 3);
        assert_eq!(s.compare, 3);
        assert_eq!(s.reduction, 1);
        assert_eq!(s.lod, [0x100, 0x540]);
        assert!((s.lod_bias_levels() + 2.0).abs() < f32::EPSILON);
        assert_eq!(
            (s.mag, s.min, s.mip),
            (Filter::Linear, Filter::Linear, MipFilter::Linear)
        );
        assert_eq!(s.border, 2);
        assert_eq!(s.encode(), words);
    }

    #[test]
    fn sampler_round_trips_with_the_fields_it_does_not_name() {
        let s = Sampler {
            rest: SAMPLER_REST,
            ..sampler()
        };
        assert_eq!(Sampler::decode(s.encode()), Ok(s));
        let all = [
            !(3 << 29) & !(7 << 9) | 4 << 9,
            u32::MAX,
            !(0xF << 24),
            u32::MAX,
        ];
        // Reduction 0, anisotropy 16, z and mip filters 0: every other bit set.
        let s = Sampler::decode(all).unwrap();
        assert_eq!(s.encode(), all);
    }

    #[test]
    fn reserved_sampler_fields_are_invalid() {
        let mut w = sampler().encode();
        w[0] |= 3 << 29;
        assert_eq!(Sampler::decode(w), Err(Invalid::Sampler));
        let mut w = sampler().encode();
        w[2] |= 3 << 26;
        assert_eq!(Sampler::decode(w), Err(Invalid::Sampler));
        let mut w = sampler().encode();
        w[0] = w[0] & !(7 << 9) | 5 << 9;
        assert_eq!(Sampler::decode(w), Err(Invalid::Sampler));
    }

    #[test]
    fn slot_bytes_are_little_endian_words() {
        let mut bytes = [0u8; IMAGE_BYTES];
        bytes[0] = 0x78;
        bytes[1] = 0x56;
        bytes[31] = 0xAB;
        let w = view_words(&bytes);
        assert_eq!(w[0], 0x5678);
        assert_eq!(w[7], 0xAB00_0000);
    }

    /// A buffer view's address comes out of its first 48 bits, whatever stride and
    /// flags share dword 1; a null view, an image or invalid words name no buffer.
    #[test]
    fn a_buffer_slot_gives_its_address() {
        let slot = |w: [u32; 4]| [w[0], w[1], w[2], w[3], 0, 0, 0, 0];
        let mut b = buffer();
        b.swizzle_enable = 3;
        let words = slot(b.encode());
        assert_eq!(words[1] >> 16, 0x30 | 3 << 14, "stride and flags above the address");
        assert_eq!(buffer_address(words), Some(0x0000_1234_5678_9A00));
        // Raw words as a title writes them: address, stride 16, 64 records of a raw view.
        assert_eq!(buffer_address([0x0040_0010, 0x0010_0002, 64, 3 << 28, 0, 0, 0, 0]), Some(0x2_0040_0010));
        assert_eq!(buffer_address([0; 8]), None, "all zero: null");
        assert_eq!(buffer_address(slot(BufferView { records: 0, ..buffer() }.encode())), None, "no records: null");
        assert_eq!(buffer_address(image().encode()), None, "an image");
        assert_eq!(buffer_address([0x1000, 0, 16, 5 << 28, 0, 0, 0, 0]), None, "type 5: invalid");
        let past = BufferView { address: ADDRESS_LIMIT - 16, records: 2, stride: 16, ..buffer() };
        assert_eq!(buffer_address(slot(past.encode())), None, "past the address space");
    }
}
