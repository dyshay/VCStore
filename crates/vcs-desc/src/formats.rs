//! Formats both ways: the host's (DXGI numbers, which the console's API takes too) and the
//! GPU's (the unified format numbers of image and buffer descriptors).
//!
//! New code. The GPU's numbers and channel orders are the RDNA2 ones (AMD's RDNA2 ISA
//! reference and the open drivers' format tables): formats are numbered in families
//! (`8`, `16`, `8_8`, `32`, `16_16`, `10_11_11`, `11_11_10`, `10_10_10_2`, `2_10_10_10`,
//! `8_8_8_8`, `32_32`, `16_16_16_16`, `32_32_32`, `32_32_32_32`), each with its numeric
//! kinds; image-only formats (sRGB, packed, depth, block-compressed) start at 128. AMD
//! names list channels from the highest bits; the channel a descriptor calls X is the
//! lowest. Buffers use the same numbers below 128.

use crate::decode::Sel;

/// A host format as the GPU stores it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GpuFormat {
    /// The GPU's format number.
    pub format: u16,
    /// Where each of the view's channels (r, g, b, a) comes from in the GPU's X..W.
    pub swizzle: [Sel; 4],
    /// The plane it reads: 0, or 1 for the stencil of a depth-stencil format (the GPU
    /// keeps stencil in a plane of its own).
    pub plane: u8,
}

const fn f(format: u16, swizzle: [Sel; 4]) -> GpuFormat {
    GpuFormat {
        format,
        swizzle,
        plane: 0,
    }
}

const XYZW: [Sel; 4] = Sel::XYZW;
const ZYXW: [Sel; 4] = [Sel::Z, Sel::Y, Sel::X, Sel::W];
const ZYX1: [Sel; 4] = [Sel::Z, Sel::Y, Sel::X, Sel::One];
const X001: [Sel; 4] = [Sel::X, Sel::Zero, Sel::Zero, Sel::One];
const XY01: [Sel; 4] = [Sel::X, Sel::Y, Sel::Zero, Sel::One];
const XYZ1: [Sel; 4] = [Sel::X, Sel::Y, Sel::Z, Sel::One];
const ZERO_X01: [Sel; 4] = [Sel::Zero, Sel::X, Sel::Zero, Sel::One];

/// GPU format numbers the encoder and the host side name.
pub mod gpu {
    pub const R8_UNORM: u16 = 1;
    pub const R8_SNORM: u16 = 2;
    pub const R8_UINT: u16 = 5;
    pub const R8_SINT: u16 = 6;
    pub const R16_UNORM: u16 = 7;
    pub const R16_SNORM: u16 = 8;
    pub const R16_UINT: u16 = 11;
    pub const R16_SINT: u16 = 12;
    pub const R16_FLOAT: u16 = 13;
    pub const RG8_UNORM: u16 = 14;
    pub const RG8_SNORM: u16 = 15;
    pub const RG8_UINT: u16 = 18;
    pub const RG8_SINT: u16 = 19;
    pub const R32_UINT: u16 = 20;
    pub const R32_SINT: u16 = 21;
    pub const R32_FLOAT: u16 = 22;
    pub const RG16_UNORM: u16 = 23;
    pub const RG16_SNORM: u16 = 24;
    pub const RG16_UINT: u16 = 27;
    pub const RG16_SINT: u16 = 28;
    pub const RG16_FLOAT: u16 = 29;
    /// `10_11_11_FLOAT`: red in the low 11 bits.
    pub const R11G11B10_FLOAT: u16 = 36;
    /// `2_10_10_10`: red in the low 10 bits, alpha in the top 2.
    pub const RGB10A2_UNORM: u16 = 50;
    pub const RGB10A2_UINT: u16 = 54;
    pub const RGBA8_UNORM: u16 = 56;
    pub const RGBA8_SNORM: u16 = 57;
    pub const RGBA8_UINT: u16 = 60;
    pub const RGBA8_SINT: u16 = 61;
    pub const RG32_UINT: u16 = 62;
    pub const RG32_SINT: u16 = 63;
    pub const RG32_FLOAT: u16 = 64;
    pub const RGBA16_UNORM: u16 = 65;
    pub const RGBA16_SNORM: u16 = 66;
    pub const RGBA16_UINT: u16 = 69;
    pub const RGBA16_SINT: u16 = 70;
    pub const RGBA16_FLOAT: u16 = 71;
    pub const RGB32_UINT: u16 = 72;
    pub const RGB32_SINT: u16 = 73;
    pub const RGB32_FLOAT: u16 = 74;
    pub const RGBA32_UINT: u16 = 75;
    pub const RGBA32_SINT: u16 = 76;
    pub const RGBA32_FLOAT: u16 = 77;
    pub const RGBA8_SRGB: u16 = 130;
    pub const RGB9E5_FLOAT: u16 = 132;
    /// `5_6_5`: X (blue in DXGI's order) in the low bits.
    pub const B5G6R5_UNORM: u16 = 133;
    /// `1_5_5_5`.
    pub const B5G5R5A1_UNORM: u16 = 134;
    /// `4_4_4_4`.
    pub const B4G4R4A4_UNORM: u16 = 136;
    pub const R32_FLOAT_CLAMP: u16 = 140;
    /// `8_24`: depth in the low 24 bits.
    pub const D24_UNORM: u16 = 141;
    pub const BC1_UNORM: u16 = 169;
    pub const BC1_SRGB: u16 = 170;
    pub const BC2_UNORM: u16 = 171;
    pub const BC2_SRGB: u16 = 172;
    pub const BC3_UNORM: u16 = 173;
    pub const BC3_SRGB: u16 = 174;
    pub const BC4_UNORM: u16 = 175;
    pub const BC4_SNORM: u16 = 176;
    pub const BC5_UNORM: u16 = 177;
    pub const BC5_SNORM: u16 = 178;
    pub const BC6_UFLOAT: u16 = 179;
    pub const BC6_SFLOAT: u16 = 180;
    pub const BC7_UNORM: u16 = 181;
    pub const BC7_SRGB: u16 = 182;
}

/// DXGI format numbers the tables name.
pub mod dxgi {
    pub const R32G32B32A32_FLOAT: u32 = 2;
    pub const R32G32B32A32_UINT: u32 = 3;
    pub const R32G32B32A32_SINT: u32 = 4;
    pub const R32G32B32_FLOAT: u32 = 6;
    pub const R32G32B32_UINT: u32 = 7;
    pub const R32G32B32_SINT: u32 = 8;
    pub const R16G16B16A16_FLOAT: u32 = 10;
    pub const R16G16B16A16_UNORM: u32 = 11;
    pub const R16G16B16A16_UINT: u32 = 12;
    pub const R16G16B16A16_SNORM: u32 = 13;
    pub const R16G16B16A16_SINT: u32 = 14;
    pub const R32G32_FLOAT: u32 = 16;
    pub const R32G32_UINT: u32 = 17;
    pub const R32G32_SINT: u32 = 18;
    pub const D32_FLOAT_S8X24_UINT: u32 = 20;
    pub const R32_FLOAT_X8X24_TYPELESS: u32 = 21;
    pub const X32_TYPELESS_G8X24_UINT: u32 = 22;
    pub const R10G10B10A2_UNORM: u32 = 24;
    pub const R10G10B10A2_UINT: u32 = 25;
    pub const R11G11B10_FLOAT: u32 = 26;
    pub const R8G8B8A8_UNORM: u32 = 28;
    pub const R8G8B8A8_UNORM_SRGB: u32 = 29;
    pub const R8G8B8A8_UINT: u32 = 30;
    pub const R8G8B8A8_SNORM: u32 = 31;
    pub const R8G8B8A8_SINT: u32 = 32;
    pub const R16G16_FLOAT: u32 = 34;
    pub const R16G16_UNORM: u32 = 35;
    pub const R16G16_UINT: u32 = 36;
    pub const R16G16_SNORM: u32 = 37;
    pub const R16G16_SINT: u32 = 38;
    pub const R32_TYPELESS: u32 = 39;
    pub const D32_FLOAT: u32 = 40;
    pub const R32_FLOAT: u32 = 41;
    pub const R32_UINT: u32 = 42;
    pub const R32_SINT: u32 = 43;
    pub const D24_UNORM_S8_UINT: u32 = 45;
    pub const R24_UNORM_X8_TYPELESS: u32 = 46;
    pub const X24_TYPELESS_G8_UINT: u32 = 47;
    pub const R8G8_UNORM: u32 = 49;
    pub const R8G8_UINT: u32 = 50;
    pub const R8G8_SNORM: u32 = 51;
    pub const R8G8_SINT: u32 = 52;
    pub const R16_FLOAT: u32 = 54;
    pub const D16_UNORM: u32 = 55;
    pub const R16_UNORM: u32 = 56;
    pub const R16_UINT: u32 = 57;
    pub const R16_SNORM: u32 = 58;
    pub const R16_SINT: u32 = 59;
    pub const R8_UNORM: u32 = 61;
    pub const R8_UINT: u32 = 62;
    pub const R8_SNORM: u32 = 63;
    pub const R8_SINT: u32 = 64;
    pub const A8_UNORM: u32 = 65;
    pub const R9G9B9E5_SHAREDEXP: u32 = 67;
    pub const BC1_UNORM: u32 = 71;
    pub const BC1_UNORM_SRGB: u32 = 72;
    pub const BC2_UNORM: u32 = 74;
    pub const BC2_UNORM_SRGB: u32 = 75;
    pub const BC3_UNORM: u32 = 77;
    pub const BC3_UNORM_SRGB: u32 = 78;
    pub const BC4_UNORM: u32 = 80;
    pub const BC4_SNORM: u32 = 81;
    pub const BC5_UNORM: u32 = 83;
    pub const BC5_SNORM: u32 = 84;
    pub const B5G6R5_UNORM: u32 = 85;
    pub const B5G5R5A1_UNORM: u32 = 86;
    pub const B8G8R8A8_UNORM: u32 = 87;
    pub const B8G8R8X8_UNORM: u32 = 88;
    pub const B8G8R8A8_TYPELESS: u32 = 90;
    pub const B8G8R8A8_UNORM_SRGB: u32 = 91;
    pub const B8G8R8X8_TYPELESS: u32 = 92;
    pub const B8G8R8X8_UNORM_SRGB: u32 = 93;
    pub const BC6H_UF16: u32 = 95;
    pub const BC6H_SF16: u32 = 96;
    pub const BC7_UNORM: u32 = 98;
    pub const BC7_UNORM_SRGB: u32 = 99;
    pub const B4G4R4A4_UNORM: u32 = 115;
    /// The console's 16-bit depth with 8-bit stencil, and its depth and stencil views.
    pub const D16_UNORM_S8_UINT: u32 = 118;
    pub const R16_UNORM_X8_TYPELESS: u32 = 119;
    pub const X16_TYPELESS_G8_UINT: u32 = 120;
}

/// How the GPU stores the typed host format `format`; `None` for typeless formats and
/// those the GPU has no image format for. Depth formats read as their data (a depth
/// format names the depth plane, the stencil formats the stencil plane).
#[must_use]
pub fn gpu_format(format: u32) -> Option<GpuFormat> {
    use dxgi as d;
    use gpu as g;
    Some(match format {
        d::R32G32B32A32_FLOAT => f(g::RGBA32_FLOAT, XYZW),
        d::R32G32B32A32_UINT => f(g::RGBA32_UINT, XYZW),
        d::R32G32B32A32_SINT => f(g::RGBA32_SINT, XYZW),
        d::R32G32B32_FLOAT => f(g::RGB32_FLOAT, XYZ1),
        d::R32G32B32_UINT => f(g::RGB32_UINT, XYZ1),
        d::R32G32B32_SINT => f(g::RGB32_SINT, XYZ1),
        d::R16G16B16A16_FLOAT => f(g::RGBA16_FLOAT, XYZW),
        d::R16G16B16A16_UNORM => f(g::RGBA16_UNORM, XYZW),
        d::R16G16B16A16_UINT => f(g::RGBA16_UINT, XYZW),
        d::R16G16B16A16_SNORM => f(g::RGBA16_SNORM, XYZW),
        d::R16G16B16A16_SINT => f(g::RGBA16_SINT, XYZW),
        d::R32G32_FLOAT => f(g::RG32_FLOAT, XY01),
        d::R32G32_UINT => f(g::RG32_UINT, XY01),
        d::R32G32_SINT => f(g::RG32_SINT, XY01),
        d::D32_FLOAT_S8X24_UINT | d::R32_FLOAT_X8X24_TYPELESS | d::D32_FLOAT | d::R32_FLOAT => {
            f(g::R32_FLOAT, X001)
        }
        d::X32_TYPELESS_G8X24_UINT | d::X24_TYPELESS_G8_UINT | d::X16_TYPELESS_G8_UINT => GpuFormat {
            format: g::R8_UINT,
            swizzle: ZERO_X01,
            plane: 1,
        },
        d::R10G10B10A2_UNORM => f(g::RGB10A2_UNORM, XYZW),
        d::R10G10B10A2_UINT => f(g::RGB10A2_UINT, XYZW),
        d::R11G11B10_FLOAT => f(g::R11G11B10_FLOAT, XYZ1),
        d::R8G8B8A8_UNORM => f(g::RGBA8_UNORM, XYZW),
        d::R8G8B8A8_UNORM_SRGB => f(g::RGBA8_SRGB, XYZW),
        d::R8G8B8A8_UINT => f(g::RGBA8_UINT, XYZW),
        d::R8G8B8A8_SNORM => f(g::RGBA8_SNORM, XYZW),
        d::R8G8B8A8_SINT => f(g::RGBA8_SINT, XYZW),
        d::R16G16_FLOAT => f(g::RG16_FLOAT, XY01),
        d::R16G16_UNORM => f(g::RG16_UNORM, XY01),
        d::R16G16_UINT => f(g::RG16_UINT, XY01),
        d::R16G16_SNORM => f(g::RG16_SNORM, XY01),
        d::R16G16_SINT => f(g::RG16_SINT, XY01),
        d::R32_UINT => f(g::R32_UINT, X001),
        d::R32_SINT => f(g::R32_SINT, X001),
        d::D24_UNORM_S8_UINT | d::R24_UNORM_X8_TYPELESS => f(g::D24_UNORM, X001),
        d::R8G8_UNORM => f(g::RG8_UNORM, XY01),
        d::R8G8_UINT => f(g::RG8_UINT, XY01),
        d::R8G8_SNORM => f(g::RG8_SNORM, XY01),
        d::R8G8_SINT => f(g::RG8_SINT, XY01),
        d::R16_FLOAT => f(g::R16_FLOAT, X001),
        d::D16_UNORM | d::R16_UNORM | d::D16_UNORM_S8_UINT | d::R16_UNORM_X8_TYPELESS => {
            f(g::R16_UNORM, X001)
        }
        d::R16_UINT => f(g::R16_UINT, X001),
        d::R16_SNORM => f(g::R16_SNORM, X001),
        d::R16_SINT => f(g::R16_SINT, X001),
        d::R8_UNORM => f(g::R8_UNORM, X001),
        d::R8_UINT => f(g::R8_UINT, X001),
        d::R8_SNORM => f(g::R8_SNORM, X001),
        d::R8_SINT => f(g::R8_SINT, X001),
        d::A8_UNORM => f(g::R8_UNORM, [Sel::Zero, Sel::Zero, Sel::Zero, Sel::X]),
        d::R9G9B9E5_SHAREDEXP => f(g::RGB9E5_FLOAT, XYZ1),
        d::BC1_UNORM => f(g::BC1_UNORM, XYZW),
        d::BC1_UNORM_SRGB => f(g::BC1_SRGB, XYZW),
        d::BC2_UNORM => f(g::BC2_UNORM, XYZW),
        d::BC2_UNORM_SRGB => f(g::BC2_SRGB, XYZW),
        d::BC3_UNORM => f(g::BC3_UNORM, XYZW),
        d::BC3_UNORM_SRGB => f(g::BC3_SRGB, XYZW),
        d::BC4_UNORM => f(g::BC4_UNORM, X001),
        d::BC4_SNORM => f(g::BC4_SNORM, X001),
        d::BC5_UNORM => f(g::BC5_UNORM, XY01),
        d::BC5_SNORM => f(g::BC5_SNORM, XY01),
        d::BC6H_UF16 => f(g::BC6_UFLOAT, XYZ1),
        d::BC6H_SF16 => f(g::BC6_SFLOAT, XYZ1),
        d::BC7_UNORM => f(g::BC7_UNORM, XYZW),
        d::BC7_UNORM_SRGB => f(g::BC7_SRGB, XYZW),
        // DXGI's B-first packed formats keep blue in the low bits: the GPU's X.
        d::B5G6R5_UNORM => f(g::B5G6R5_UNORM, ZYX1),
        d::B5G5R5A1_UNORM => f(g::B5G5R5A1_UNORM, ZYXW),
        d::B4G4R4A4_UNORM => f(g::B4G4R4A4_UNORM, ZYXW),
        d::B8G8R8A8_UNORM => f(g::RGBA8_UNORM, ZYXW),
        d::B8G8R8X8_UNORM => f(g::RGBA8_UNORM, ZYX1),
        d::B8G8R8A8_UNORM_SRGB => f(g::RGBA8_SRGB, ZYXW),
        d::B8G8R8X8_UNORM_SRGB => f(g::RGBA8_SRGB, ZYX1),
        _ => return None,
    })
}

/// The family of DXGI format `format`: its typeless member (formats with none are their
/// own family). D3D12 makes a view of a resource in any fully typed format of the
/// resource's family; other formats only from a resource made with them as castable
/// formats.
#[must_use]
pub const fn family(format: u32) -> u32 {
    match format {
        1..=4 => 1,
        5..=8 => 5,
        9..=14 => 9,
        15..=18 => 15,
        19..=22 => 19,
        23..=25 => 23,
        27..=32 => 27,
        33..=38 => 33,
        39..=43 => 39,
        44..=47 => 44,
        48..=52 => 48,
        53..=59 => 53,
        60..=64 => 60,
        70..=72 => 70,
        73..=75 => 73,
        76..=78 => 76,
        79..=81 => 79,
        82..=84 => 82,
        87 | 90 | 91 => 90,
        88 | 92 | 93 => 92,
        94..=96 => 94,
        97..=99 => 97,
        f => f,
    }
}

/// Whether DXGI format `format` is a family's typeless member (no view takes it, except
/// raw buffers' `R32_TYPELESS`).
#[must_use]
pub const fn typeless(format: u32) -> bool {
    matches!(
        format,
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97
    )
}

/// Bits per element of the uncompressed colour formats a host copy of a title texture may
/// be viewed as when the card allows casts across families (the console casts views to
/// any format of the same size; the shared-exponent colour among the 32-bit ones, which
/// the RTX 4090 takes); 0 for the others (typeless, depth, block-compressed, video and
/// packed formats keep their family).
#[must_use]
pub const fn castable_bits(format: u32) -> u32 {
    match format {
        2..=4 => 128,
        10..=14 | 16..=18 => 64,
        24 | 25 | 26 | 28..=32 | 34..=38 | 41..=43 | 67 | 87 | 88 | 91 | 93 => 32,
        49..=52 | 54 | 56..=59 | 85 | 86 | 115 => 16,
        61..=65 => 8,
        _ => 0,
    }
}

/// The formats a host copy of a texture of `format` is made castable to: every format of
/// [`castable_bits`]' size but its own (empty when it has none).
#[must_use]
pub fn castable_formats(format: u32) -> Vec<u32> {
    let bits = castable_bits(format);
    if bits == 0 {
        return Vec::new();
    }
    (1..=115).filter(|&f| f != format && castable_bits(f) == bits).collect()
}

/// The format a typed unordered-access view of DXGI format `format` is made in: the
/// linear twin of an 8-bit sRGB colour format, the format itself otherwise. D3D12 takes no
/// sRGB format for unordered access; the twin is in the same family (and so in the
/// resource's castable formats), and stores the shader's values unconverted.
/// Block-compressed sRGB formats are left as they are: no block format takes unordered
/// access, and the check refuses them by name.
#[must_use]
pub const fn uav_format(format: u32) -> u32 {
    match format {
        dxgi::R8G8B8A8_UNORM_SRGB => dxgi::R8G8B8A8_UNORM,
        dxgi::B8G8R8A8_UNORM_SRGB => dxgi::B8G8R8A8_UNORM,
        dxgi::B8G8R8X8_UNORM_SRGB => dxgi::B8G8R8X8_UNORM,
        f => f,
    }
}

/// The colour formats the console draws to and writes through unordered access that a
/// card may refuse for one of those uses, each with the wider host format that stands in
/// for it: the 16-bit B5G5R5A1 and B4G4R4A4 (8-bit RGBA keeps every 4-bit level exact and
/// every 5-bit one within 1/510) and the shared-exponent R9G9B9E5 (16-bit float RGBA keeps
/// its range and precision).
pub const STAND_INS: [(u32, u32); 3] = [
    (dxgi::B5G5R5A1_UNORM, dxgi::R8G8B8A8_UNORM),
    (dxgi::B4G4R4A4_UNORM, dxgi::R8G8B8A8_UNORM),
    (dxgi::R9G9B9E5_SHAREDEXP, dxgi::R16G16B16A16_FLOAT),
];

/// The format a host texture the card writes (a render target, an unordered-access
/// texture) is made in for host format `format`, given the card's `D3D12_FORMAT_SUPPORT1`
/// bits for it: its stand-in ([`STAND_INS`]) when the card does not both draw to it and
/// write it through typed unordered-access views; the format itself otherwise (and for
/// every format without a stand-in). A card that takes the format keeps it.
#[must_use]
pub const fn stand_in(format: u32, support: u32) -> u32 {
    let both = crate::check::support::RENDER_TARGET | crate::check::support::TYPED_UNORDERED_ACCESS_VIEW;
    let mut i = 0;
    while i < STAND_INS.len() {
        if STAND_INS[i].0 == format {
            return if support & both == both { format } else { STAND_INS[i].1 };
        }
        i += 1;
    }
    format
}

/// Whether a host texture of format `host` stands in for format `format`
/// ([`stand_in`]).
#[must_use]
pub const fn stands_in(host: u32, format: u32) -> bool {
    let mut i = 0;
    while i < STAND_INS.len() {
        if STAND_INS[i].0 == format && STAND_INS[i].1 == host {
            return true;
        }
        i += 1;
    }
    false
}

/// The typed format a view of a typeless format reads with when it names none (the
/// texture layout library describes textures by their resource format, often typeless):
/// the family's float or unsigned-normalised member; the format itself if typed.
#[must_use]
pub const fn typed(format: u32) -> u32 {
    match format {
        1 | 5 | 9 | 15 | 23 | 27 | 33 | 48 | 60 | 70 | 73 | 76 | 79 | 82 | 94 | 97 => format + 1,
        19 => 21,
        39 => 41,
        44 => 46,
        53 => 56,
        90 => 87,
        92 => 88,
        _ => format,
    }
}

/// The typed format a depth view of a typeless format is made in: the family's depth
/// member (a depth-stencil view of a typeless format is refused by D3D12); the format
/// itself if it has none.
#[must_use]
pub const fn depth_typed(format: u32) -> u32 {
    match format {
        19 => 20,
        39 => 40,
        44 => 45,
        53 => 55,
        _ => format,
    }
}

/// A host format that reads what a GPU format stores, and which host channel holds each
/// of the GPU's X..W (`channel[k]` for the GPU's channel k; 4 and 5: the constant zero
/// and one, for channels the host format lacks).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostFormat {
    /// The DXGI format.
    pub format: u32,
    /// Host channel (0 to 3) of the GPU's X, Y, Z, W.
    pub channel: [u8; 4],
}

const IN_ORDER: [u8; 4] = [0, 1, 2, 3];
const SWAP_RB: [u8; 4] = [2, 1, 0, 3];
/// The card's single channel read from the host's alpha; its absent channels as the card
/// reads them, zero and (the fourth) one (component-mapping codes 4 and 5).
const A8_AS_R8: [u8; 4] = [3, 4, 4, 5];

/// The host format that reads the bytes of GPU format `format`. `resource` is the host
/// resource's own format when known: a host texture made blue-first takes a blue-first
/// view (D3D12 casts views only within a family).
#[must_use]
pub fn host_format(format: u16, resource: Option<u32>) -> Option<HostFormat> {
    use dxgi as d;
    use gpu as g;
    let blue_first = matches!(
        resource,
        Some(
            d::B8G8R8A8_UNORM
                | d::B8G8R8X8_UNORM
                | d::B8G8R8A8_TYPELESS
                | d::B8G8R8A8_UNORM_SRGB
                | d::B8G8R8X8_TYPELESS
                | d::B8G8R8X8_UNORM_SRGB
        )
    );
    let in_order = |format| HostFormat {
        format,
        channel: IN_ORDER,
    };
    let swapped = |format| HostFormat {
        format,
        channel: SWAP_RB,
    };
    Some(match format {
        // A host texture made as A8 holds the card's one 8-bit channel in alpha: a view
        // of it as A8 reads it there, red to blue read zero and the fourth channel one,
        // as the card's single-channel format reads (always a legal view, castable or
        // not).
        g::R8_UNORM if resource == Some(d::A8_UNORM) => HostFormat {
            format: d::A8_UNORM,
            channel: A8_AS_R8,
        },
        g::RGBA8_UNORM if blue_first => swapped(d::B8G8R8A8_UNORM),
        g::RGBA8_SRGB if blue_first => swapped(d::B8G8R8A8_UNORM_SRGB),
        g::R8_UNORM => in_order(d::R8_UNORM),
        g::R8_SNORM => in_order(d::R8_SNORM),
        g::R8_UINT => in_order(d::R8_UINT),
        g::R8_SINT => in_order(d::R8_SINT),
        // The console's 16-bit depth with stencil has a 24-bit host copy: its 16-bit
        // depth view reads the 24-bit plane, the same depth normalised.
        g::R16_UNORM if matches!(resource, Some(44 | d::D24_UNORM_S8_UINT)) => in_order(d::R24_UNORM_X8_TYPELESS),
        g::R16_UNORM => in_order(d::R16_UNORM),
        g::R16_SNORM => in_order(d::R16_SNORM),
        g::R16_UINT => in_order(d::R16_UINT),
        g::R16_SINT => in_order(d::R16_SINT),
        g::R16_FLOAT => in_order(d::R16_FLOAT),
        g::RG8_UNORM => in_order(d::R8G8_UNORM),
        g::RG8_SNORM => in_order(d::R8G8_SNORM),
        g::RG8_UINT => in_order(d::R8G8_UINT),
        g::RG8_SINT => in_order(d::R8G8_SINT),
        g::R32_UINT => in_order(d::R32_UINT),
        g::R32_SINT => in_order(d::R32_SINT),
        g::R32_FLOAT | g::R32_FLOAT_CLAMP => in_order(d::R32_FLOAT),
        g::RG16_UNORM => in_order(d::R16G16_UNORM),
        g::RG16_SNORM => in_order(d::R16G16_SNORM),
        g::RG16_UINT => in_order(d::R16G16_UINT),
        g::RG16_SINT => in_order(d::R16G16_SINT),
        g::RG16_FLOAT => in_order(d::R16G16_FLOAT),
        g::R11G11B10_FLOAT => in_order(d::R11G11B10_FLOAT),
        g::RGB10A2_UNORM => in_order(d::R10G10B10A2_UNORM),
        g::RGB10A2_UINT => in_order(d::R10G10B10A2_UINT),
        g::RGBA8_UNORM => in_order(d::R8G8B8A8_UNORM),
        g::RGBA8_SNORM => in_order(d::R8G8B8A8_SNORM),
        g::RGBA8_UINT => in_order(d::R8G8B8A8_UINT),
        g::RGBA8_SINT => in_order(d::R8G8B8A8_SINT),
        g::RG32_UINT => in_order(d::R32G32_UINT),
        g::RG32_SINT => in_order(d::R32G32_SINT),
        g::RG32_FLOAT => in_order(d::R32G32_FLOAT),
        g::RGBA16_UNORM => in_order(d::R16G16B16A16_UNORM),
        g::RGBA16_SNORM => in_order(d::R16G16B16A16_SNORM),
        g::RGBA16_UINT => in_order(d::R16G16B16A16_UINT),
        g::RGBA16_SINT => in_order(d::R16G16B16A16_SINT),
        g::RGBA16_FLOAT => in_order(d::R16G16B16A16_FLOAT),
        g::RGB32_UINT => in_order(d::R32G32B32_UINT),
        g::RGB32_SINT => in_order(d::R32G32B32_SINT),
        g::RGB32_FLOAT => in_order(d::R32G32B32_FLOAT),
        g::RGBA32_UINT => in_order(d::R32G32B32A32_UINT),
        g::RGBA32_SINT => in_order(d::R32G32B32A32_SINT),
        g::RGBA32_FLOAT => in_order(d::R32G32B32A32_FLOAT),
        g::RGBA8_SRGB => in_order(d::R8G8B8A8_UNORM_SRGB),
        // A texture the card writes in a format it refuses is made in its stand-in
        // ([`stand_in`]): views of it read the stand-in, the card's channels where the
        // format's own view puts them.
        g::B5G5R5A1_UNORM | g::B4G4R4A4_UNORM if resource == Some(d::R8G8B8A8_UNORM) => swapped(d::R8G8B8A8_UNORM),
        g::RGB9E5_FLOAT if resource == Some(d::R16G16B16A16_FLOAT) => in_order(d::R16G16B16A16_FLOAT),
        g::RGB9E5_FLOAT => in_order(d::R9G9B9E5_SHAREDEXP),
        g::B5G6R5_UNORM => swapped(d::B5G6R5_UNORM),
        g::B5G5R5A1_UNORM => swapped(d::B5G5R5A1_UNORM),
        g::B4G4R4A4_UNORM => swapped(d::B4G4R4A4_UNORM),
        g::D24_UNORM => in_order(d::R24_UNORM_X8_TYPELESS),
        g::BC1_UNORM => in_order(d::BC1_UNORM),
        g::BC1_SRGB => in_order(d::BC1_UNORM_SRGB),
        g::BC2_UNORM => in_order(d::BC2_UNORM),
        g::BC2_SRGB => in_order(d::BC2_UNORM_SRGB),
        g::BC3_UNORM => in_order(d::BC3_UNORM),
        g::BC3_SRGB => in_order(d::BC3_UNORM_SRGB),
        g::BC4_UNORM => in_order(d::BC4_UNORM),
        g::BC4_SNORM => in_order(d::BC4_SNORM),
        g::BC5_UNORM => in_order(d::BC5_UNORM),
        g::BC5_SNORM => in_order(d::BC5_SNORM),
        g::BC6_UFLOAT => in_order(d::BC6H_UF16),
        g::BC6_SFLOAT => in_order(d::BC6H_SF16),
        g::BC7_UNORM => in_order(d::BC7_UNORM),
        g::BC7_SRGB => in_order(d::BC7_UNORM_SRGB),
        _ => return None,
    })
}

/// Bytes per element of a GPU format (a 4x4 block for the block-compressed ones); 0 for
/// formats [`host_format`] does not know.
#[must_use]
pub const fn element_bytes(format: u16) -> u32 {
    use gpu as g;
    match format {
        g::R8_UNORM | g::R8_SNORM | g::R8_UINT | g::R8_SINT => 1,
        g::R16_UNORM..=g::RG8_SINT | g::B5G6R5_UNORM..=g::B4G4R4A4_UNORM => 2,
        g::R32_UINT..=g::RGBA8_SINT
        | g::RGBA8_SRGB
        | g::RGB9E5_FLOAT
        | g::R32_FLOAT_CLAMP
        | g::D24_UNORM => 4,
        g::RG32_UINT..=g::RGBA16_FLOAT
        | g::BC1_UNORM
        | g::BC1_SRGB
        | g::BC4_UNORM
        | g::BC4_SNORM => 8,
        g::RGB32_UINT..=g::RGB32_FLOAT => 12,
        g::RGBA32_UINT..=g::RGBA32_FLOAT
        | g::BC2_UNORM..=g::BC3_SRGB
        | g::BC5_UNORM..=g::BC7_SRGB => 16,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every typed host format the GPU stores comes back as a host format of the same
    /// family whose channels, through the swizzle, are the view's own.
    /// #189: a stand-in only where the card refuses to draw to the format or to write
    /// it through typed unordered-access views; views of a stood-in texture read the
    /// stand-in with the format's own channel order.
    #[test]
    fn a_stand_in_only_where_the_card_refuses_the_format() {
        use crate::check::support::{RENDER_TARGET, SHADER_LOAD, TYPED_UNORDERED_ACCESS_VIEW};
        let both = RENDER_TARGET | TYPED_UNORDERED_ACCESS_VIEW | SHADER_LOAD;
        assert_eq!(stand_in(dxgi::B5G5R5A1_UNORM, both), dxgi::B5G5R5A1_UNORM, "taken: kept");
        assert_eq!(stand_in(dxgi::B5G5R5A1_UNORM, SHADER_LOAD | RENDER_TARGET), dxgi::R8G8B8A8_UNORM);
        assert_eq!(stand_in(dxgi::B4G4R4A4_UNORM, SHADER_LOAD | TYPED_UNORDERED_ACCESS_VIEW), dxgi::R8G8B8A8_UNORM);
        assert_eq!(stand_in(dxgi::R9G9B9E5_SHAREDEXP, SHADER_LOAD), dxgi::R16G16B16A16_FLOAT);
        assert_eq!(stand_in(dxgi::B5G6R5_UNORM, 0), dxgi::B5G6R5_UNORM, "no stand-in for it");
        assert_eq!(stand_in(dxgi::R8G8B8A8_UNORM, 0), dxgi::R8G8B8A8_UNORM);
        assert!(stands_in(dxgi::R8G8B8A8_UNORM, dxgi::B4G4R4A4_UNORM));
        assert!(stands_in(dxgi::R16G16B16A16_FLOAT, dxgi::R9G9B9E5_SHAREDEXP));
        assert!(!stands_in(dxgi::R16G16B16A16_FLOAT, dxgi::B5G5R5A1_UNORM));

        let read = |g: u16, r: u32| host_format(g, Some(r)).expect("a host format");
        assert_eq!(read(gpu::B5G5R5A1_UNORM, dxgi::R8G8B8A8_UNORM), HostFormat { format: dxgi::R8G8B8A8_UNORM, channel: SWAP_RB });
        assert_eq!(read(gpu::B4G4R4A4_UNORM, dxgi::R8G8B8A8_UNORM).format, dxgi::R8G8B8A8_UNORM);
        assert_eq!(read(gpu::RGB9E5_FLOAT, dxgi::R16G16B16A16_FLOAT), HostFormat { format: dxgi::R16G16B16A16_FLOAT, channel: IN_ORDER });
        assert_eq!(read(gpu::B5G5R5A1_UNORM, dxgi::B5G5R5A1_UNORM).format, dxgi::B5G5R5A1_UNORM, "a texture in its own format");
        assert_eq!(read(gpu::R16_UNORM, dxgi::D24_UNORM_S8_UINT).format, dxgi::R24_UNORM_X8_TYPELESS, "16-bit depth over its 24-bit copy");
        assert_eq!(read(gpu::R16_UNORM, dxgi::R16_UNORM).format, dxgi::R16_UNORM);
    }

    #[test]
    fn host_formats_read_back_what_the_gpu_stores() {
        for format in 1..=191u32 {
            let Some(g) = gpu_format(format) else {
                continue;
            };
            let h = host_format(g.format, Some(format))
                .unwrap_or_else(|| panic!("no host format for {format}"));
            assert_ne!(
                element_bytes(g.format),
                0,
                "size of gpu format {}",
                g.format
            );
            // Channel i of the view reads the GPU channel its swizzle names; the host
            // format holds that GPU channel in host component i (A8 reads as R8).
            // Stencil planes are their own 8-bit image on the GPU.
            if format == dxgi::A8_UNORM || g.plane != 0 {
                continue;
            }
            for (i, sel) in g.swizzle.iter().enumerate() {
                if let Some(k) = [Sel::X, Sel::Y, Sel::Z, Sel::W]
                    .iter()
                    .position(|s| s == sel)
                {
                    assert_eq!(
                        usize::from(h.channel[k]),
                        i,
                        "channel {i} of {format} via host {}",
                        h.format
                    );
                }
            }
        }
    }

    /// A host texture made as A8 is read as A8 for the card's single-channel view: the
    /// byte from alpha, the others the card's zero and one; never a view outside A8's
    /// family.
    #[test]
    fn a_single_channel_view_of_an_a8_texture_reads_its_alpha() {
        let h = host_format(gpu::R8_UNORM, Some(dxgi::A8_UNORM)).expect("a host format");
        assert_eq!((h.format, h.channel), (dxgi::A8_UNORM, A8_AS_R8));
        assert_eq!(host_format(gpu::R8_UNORM, Some(dxgi::R8_UNORM)).map(|h| h.format), Some(dxgi::R8_UNORM));
        assert_eq!(family(dxgi::A8_UNORM), dxgi::A8_UNORM);
        assert!(castable_formats(dxgi::A8_UNORM).contains(&dxgi::R8_UNORM));
        assert!(castable_formats(45).is_empty(), "depth keeps its family");
    }

    #[test]
    fn numbers_follow_the_families() {
        // 8 (6 kinds), 16 (7), 8_8 (6), 32 (3), 16_16 (7), 10_11_11 (7), 11_11_10 (7),
        // 10_10_10_2 (6), 2_10_10_10 (6), 8_8_8_8 (6), 32_32 (3), 16_16_16_16 (7),
        // 32_32_32 (3), 32_32_32_32 (3).
        assert_eq!(gpu::RG8_UNORM, 1 + 6 + 7);
        assert_eq!(gpu::R32_UINT, 14 + 6);
        assert_eq!(gpu::R11G11B10_FLOAT, 30 + 6);
        assert_eq!(gpu::RGB10A2_UNORM, 44 + 6);
        assert_eq!(gpu::RGBA8_UNORM, 50 + 6);
        assert_eq!(gpu::RGBA32_FLOAT, 75 + 2);
        assert_eq!(
            gpu_format(dxgi::B8G8R8A8_UNORM).map(|g| g.swizzle),
            Some(ZYXW)
        );
        assert_eq!(
            gpu_format(dxgi::X24_TYPELESS_G8_UINT).map(|g| g.plane),
            Some(1)
        );
        assert_eq!(gpu_format(27), None, "typeless");
    }

    /// The console's 16-bit depth with 8-bit stencil reads as the 24/8 one does: the
    /// depth plane as its 16-bit data, the stencil plane as 8-bit integers.
    #[test]
    fn sixteen_bit_depth_with_stencil_has_both_planes() {
        let depth = GpuFormat {
            format: gpu::R16_UNORM,
            swizzle: X001,
            plane: 0,
        };
        assert_eq!(gpu_format(dxgi::D16_UNORM_S8_UINT), Some(depth));
        assert_eq!(gpu_format(dxgi::R16_UNORM_X8_TYPELESS), Some(depth));
        assert_eq!(
            gpu_format(dxgi::X16_TYPELESS_G8_UINT),
            gpu_format(dxgi::X24_TYPELESS_G8_UINT)
        );
        assert_eq!(gpu_format(dxgi::X16_TYPELESS_G8_UINT).map(|g| g.plane), Some(1));
    }

    /// A target view of a typeless format is made in a typed member of its family: the
    /// colour member for a render target, the depth member for a depth view.
    #[test]
    fn target_views_of_typeless_formats_are_typed() {
        for f in [27u32, 39, 44, 19, 53, 9, 23] {
            assert!(typeless(f));
            assert!(!typeless(typed(f)) && family(typed(f)) == family(f), "{f}");
        }
        for (f, d) in [(39u32, dxgi::D32_FLOAT), (44, dxgi::D24_UNORM_S8_UINT), (19, 20), (53, 55)] {
            assert_eq!(depth_typed(f), d);
            assert_eq!(family(d), family(f));
        }
        assert_eq!(depth_typed(dxgi::D32_FLOAT), dxgi::D32_FLOAT);
    }

    /// An unordered-access view of an sRGB colour format is made in its linear twin, of
    /// the same family and castable set; every other format is kept.
    #[test]
    fn unordered_access_takes_the_linear_twin_of_srgb() {
        for (srgb, linear) in [
            (dxgi::R8G8B8A8_UNORM_SRGB, dxgi::R8G8B8A8_UNORM),
            (dxgi::B8G8R8A8_UNORM_SRGB, dxgi::B8G8R8A8_UNORM),
            (dxgi::B8G8R8X8_UNORM_SRGB, dxgi::B8G8R8X8_UNORM),
        ] {
            assert_eq!(uav_format(srgb), linear);
            assert_eq!(family(srgb), family(linear));
            assert_eq!(castable_bits(srgb), castable_bits(linear));
        }
        for f in [dxgi::R8G8B8A8_UNORM, dxgi::BC1_UNORM_SRGB, dxgi::BC7_UNORM_SRGB, dxgi::R32_TYPELESS, 0] {
            assert_eq!(uav_format(f), f);
        }
    }
}
