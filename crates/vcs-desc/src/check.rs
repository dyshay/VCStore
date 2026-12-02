//! Whether a host view is one D3D12 takes, before it is made.
//!
//! D3D12 does not refuse a bad view with a return code: the debug layer removes the
//! device (`DXGI_ERROR_INVALID_CALL`), and without it what the card reads is undefined.
//! So every view `desc` makes is checked against its resource first ([`check`]); one that
//! fails is not made, its slot reads null and is counted (`Counters::no_view`), and the
//! first of each reason is logged with the formats and sizes involved.
//!
//! Checked: the view's kind against the resource's (buffer or texture, its dimension,
//! multisampled or not, the uses its flags allow); its format against the resource's (the
//! same, a fully typed member of the same family, or one of the formats the resource was
//! made castable to); its mips, layers and plane against the resource's; a buffer view's
//! elements within the buffer and within 4 GiB of its start; and that the card supports
//! the format for the use.

use crate::formats::{castable_bits, dxgi, family, typeless};
use crate::host::{MakeError, Usage};
use crate::views::{HostDim, HostView};

/// What [`check`] needs of a resource (`D3D12_RESOURCE_DESC`'s terms).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ResourceFacts {
    /// `D3D12_RESOURCE_DIMENSION`: 1 buffer, 2 1D, 3 2D, 4 3D.
    pub dimension: u32,
    /// DXGI format (0 for buffers).
    pub format: u32,
    /// Bytes of a buffer; texels of a texture's width.
    pub width: u64,
    /// Layers of a 1D or 2D texture; depth of a 3D one.
    pub depth_or_array: u32,
    /// Mips.
    pub mips: u32,
    /// Samples per texel.
    pub samples: u32,
    /// `D3D12_RESOURCE_FLAGS`.
    pub flags: u32,
    /// Made castable to every format of its size ([`castable_formats`]).
    pub castable: bool,
}

const BUFFER: u32 = 1;
const TEX1D: u32 = 2;
const TEX2D: u32 = 3;
const TEX3D: u32 = 4;
const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const DENY_SHADER_RESOURCE: u32 = 0x8;
/// Bytes from a buffer's start a view must end within (the runtime checks in 32 bits).
const VIEW_REACH: u64 = 1 << 32;
/// Elements of a typed buffer view, at most.
const TYPED_ELEMENTS: u64 = 1 << 27;

/// What the card supports of a format (`D3D12_FORMAT_SUPPORT1` bits).
pub mod support {
    pub const BUFFER: u32 = 0x1;
    pub const SHADER_LOAD: u32 = 0x100;
    pub const RENDER_TARGET: u32 = 0x4000;
    pub const DEPTH_STENCIL: u32 = 0x1_0000;
    /// Not `0x40_0000`, which is multisample load: with that value an sRGB unordered-
    /// access view passed the check (sRGB formats are multisample-loadable) and removed
    /// the device.
    pub const TYPED_UNORDERED_ACCESS_VIEW: u32 = 0x200_0000;
}

/// Whether `h` is a view D3D12 makes of a resource like `r`. `supports(format)` gives the
/// card's `D3D12_FORMAT_SUPPORT1` bits for a format.
///
/// # Errors
/// The reason it is not.
pub fn check(r: &ResourceFacts, h: &HostView, supports: impl Fn(u32) -> u32) -> Result<(), MakeError> {
    match h.usage {
        Usage::Cbv => {
            if r.dimension != BUFFER {
                return Err(MakeError("a constant buffer view of a texture"));
            }
            if h.first_element + u64::from(h.elements) > r.width {
                return Err(MakeError("a constant buffer past its buffer"));
            }
            return Ok(());
        }
        Usage::Uav | Usage::UavRaw if r.flags & ALLOW_UNORDERED_ACCESS == 0 => {
            return Err(MakeError("unordered access to a resource made without it"));
        }
        Usage::Srv | Usage::SrvRaw if r.flags & DENY_SHADER_RESOURCE != 0 => {
            return Err(MakeError("a shader resource view of a resource that denies it"));
        }
        _ => {}
    }
    let uav = matches!(h.usage, Usage::Uav | Usage::UavRaw);
    if h.dim == HostDim::Buffer {
        return buffer(r, h, uav, &supports);
    }
    let want = match h.dim {
        HostDim::Tex1d | HostDim::Tex1dArray => TEX1D,
        HostDim::Tex3d => TEX3D,
        _ => TEX2D,
    };
    if r.dimension != want {
        return Err(if r.dimension == BUFFER {
            MakeError("a texture view of a buffer")
        } else {
            MakeError("a view of another dimension than its texture's")
        });
    }
    let ms = matches!(h.dim, HostDim::Tex2dMs | HostDim::Tex2dMsArray);
    if ms != (r.samples > 1) {
        return Err(MakeError("a view multisampled or not unlike its texture"));
    }
    format(r, h.format)?;
    if !ms && (h.mips == 0 || h.first_mip + if uav { 1 } else { h.mips } > r.mips) {
        return Err(MakeError("a view's mips past its texture's"));
    }
    let layers = match h.dim {
        HostDim::Tex1dArray | HostDim::Tex2dArray | HostDim::Tex2dMsArray | HostDim::Cube | HostDim::CubeArray => {
            Some((h.first_layer, h.layers))
        }
        _ => None,
    };
    if let Some((first, n)) = layers
        && (n == 0 || u64::from(first) + u64::from(n) > u64::from(r.depth_or_array))
    {
        return Err(MakeError("a view's layers past its texture's"));
    }
    if h.plane > 0 && !matches!(family(r.format), 19 | 44) {
        return Err(MakeError("a stencil plane of a texture without one"));
    }
    let need = if uav { support::TYPED_UNORDERED_ACCESS_VIEW } else { support::SHADER_LOAD };
    if supports(h.format) & need == 0 {
        return Err(if uav {
            MakeError("unordered access in a format the card does not take for it")
        } else {
            MakeError("a texture view in a format the card does not read")
        });
    }
    Ok(())
}

/// Whether D3D12 takes a view in format `view` of a texture of `r`'s format (also for
/// render-target and depth views).
///
/// # Errors
/// The reason it does not.
pub fn format(r: &ResourceFacts, view: u32) -> Result<(), MakeError> {
    if view == r.format {
        return Ok(());
    }
    if typeless(view) {
        return Err(MakeError("a view in a typeless format"));
    }
    if family(view) == family(r.format) || r.castable && castable_bits(view) != 0 && castable_bits(view) == castable_bits(r.format) {
        return Ok(());
    }
    Err(MakeError("a view format outside its texture's family and castable formats"))
}

fn buffer(r: &ResourceFacts, h: &HostView, uav: bool, supports: &impl Fn(u32) -> u32) -> Result<(), MakeError> {
    if r.dimension != BUFFER {
        return Err(MakeError("a buffer view of a texture"));
    }
    if h.elements == 0 {
        return Err(MakeError("a buffer view of no elements"));
    }
    let raw = h.format == dxgi::R32_TYPELESS;
    let element = if raw {
        4
    } else if h.stride != 0 {
        u64::from(h.stride)
    } else {
        let bytes = format_bytes(h.format);
        if bytes == 0 {
            return Err(MakeError("a typed buffer view in a format of no known size"));
        }
        if u64::from(h.elements) > TYPED_ELEMENTS {
            return Err(MakeError("a typed buffer view of more than 2^27 elements"));
        }
        let need = if uav { support::TYPED_UNORDERED_ACCESS_VIEW } else { support::BUFFER };
        if supports(h.format) & need == 0 {
            return Err(MakeError("a typed buffer view in a format the card does not take for it"));
        }
        bytes
    };
    if raw && !(h.first_element * 4).is_multiple_of(16) {
        return Err(MakeError("a raw buffer view not starting on 16 bytes"));
    }
    let end = (h.first_element + u64::from(h.elements)) * element;
    if end > r.width {
        return Err(MakeError("a buffer view past its buffer"));
    }
    if end >= VIEW_REACH {
        return Err(MakeError("a buffer view ending 4 GiB or more from its buffer's start"));
    }
    Ok(())
}

/// Bytes per element of the uncompressed DXGI formats a typed buffer view takes; 0 for
/// others.
const fn format_bytes(format: u32) -> u64 {
    match format {
        1..=4 => 16,
        5..=8 => 12,
        9..=22 => 8,
        23..=47 | 67 | 87..=93 => 4,
        48..=59 | 85 | 86 | 115 => 2,
        60..=65 => 1,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::castable_formats;

    const A8: u32 = 65;
    const R8: u32 = 61;

    fn tex(format: u32) -> ResourceFacts {
        ResourceFacts { dimension: TEX2D, format, width: 64, depth_or_array: 1, mips: 1, samples: 1, flags: 0, castable: false }
    }

    fn view(format: u32) -> HostView {
        HostView {
            usage: Usage::Srv,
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

    const ALL: fn(u32) -> u32 = |_| u32::MAX;

    #[test]
    fn a_view_takes_its_family_or_the_castable_formats_only() {
        // The ninth boot's pair: an R8 view of an A8 texture is refused unless castable.
        assert!(check(&tex(A8), &view(R8), ALL).is_err());
        assert!(check(&ResourceFacts { castable: true, ..tex(A8) }, &view(R8), ALL).is_ok());
        assert!(check(&tex(A8), &view(A8), ALL).is_ok());
        assert!(castable_formats(A8).contains(&R8));
        assert!(check(&ResourceFacts { castable: true, ..tex(28) }, &view(41), ALL).is_ok(), "RGBA8 as R32");
        assert!(check(&ResourceFacts { castable: true, ..tex(28) }, &view(R8), ALL).is_err(), "not the same size");
        // Within a family, typed to typed.
        assert!(check(&tex(28), &view(29), ALL).is_ok());
        assert!(check(&tex(62), &view(61), ALL).is_ok());
        // Depth planes.
        assert!(check(&tex(45), &view(46), ALL).is_ok());
        assert!(check(&tex(45), &view(41), ALL).is_err());
        // Typeless views never.
        assert!(check(&tex(28), &view(27), ALL).is_err());
    }

    #[test]
    fn dimensions_mips_layers_and_uses_are_the_resources() {
        let t = ResourceFacts { mips: 3, depth_or_array: 4, ..tex(28) };
        assert!(check(&t, &HostView { first_mip: 1, mips: 2, ..view(28) }, ALL).is_ok());
        assert!(check(&t, &HostView { first_mip: 2, mips: 2, ..view(28) }, ALL).is_err());
        let arr = HostView { dim: HostDim::Tex2dArray, first_layer: 2, layers: 2, ..view(28) };
        assert!(check(&t, &arr, ALL).is_ok());
        assert!(check(&t, &HostView { layers: 3, ..arr }, ALL).is_err());
        assert!(check(&t, &HostView { dim: HostDim::Tex3d, ..view(28) }, ALL).is_err());
        assert!(check(&t, &HostView { dim: HostDim::Tex2dMs, ..view(28) }, ALL).is_err());
        assert!(check(&t, &HostView { usage: Usage::Uav, ..view(28) }, ALL).is_err(), "no unordered access flag");
        let u = ResourceFacts { flags: ALLOW_UNORDERED_ACCESS, ..t };
        assert!(check(&u, &HostView { usage: Usage::Uav, ..view(28) }, ALL).is_ok());
        assert!(check(&u, &HostView { usage: Usage::Uav, ..view(28) }, |_| support::SHADER_LOAD).is_err(), "format unsupported for it");
        assert!(check(&t, &HostView { plane: 1, ..view(28) }, ALL).is_err());
    }

    /// The card's answer for an sRGB colour format: read, multisample-loaded, never
    /// unordered access. With the multisample-load bit taken for unordered access, such a
    /// view passed and removed the device.
    #[test]
    fn unordered_access_needs_the_typed_unordered_access_bit() {
        const MULTISAMPLE_LOAD: u32 = 0x40_0000;
        let card = |f: u32| if f == 29 { support::SHADER_LOAD | MULTISAMPLE_LOAD } else { u32::MAX };
        let u = ResourceFacts { flags: ALLOW_UNORDERED_ACCESS, ..tex(29) };
        let uav = HostView { usage: Usage::Uav, ..view(29) };
        assert!(check(&u, &uav, card).is_err());
        assert!(check(&u, &HostView { format: 28, ..uav }, card).is_ok(), "its linear twin");
        assert!(check(&u, &view(29), card).is_ok(), "read");
    }

    #[test]
    fn buffer_views_lie_in_their_buffer_and_its_first_4_gib() {
        let b = ResourceFacts { dimension: BUFFER, format: 0, width: 8 << 30, depth_or_array: 1, mips: 1, samples: 1, flags: 0, castable: false };
        let raw = HostView { format: dxgi::R32_TYPELESS, dim: HostDim::Buffer, first_element: 4, elements: 256, ..view(0) };
        assert!(check(&b, &raw, ALL).is_ok());
        assert!(check(&b, &HostView { first_element: 1, ..raw }, ALL).is_err(), "16-byte start");
        assert!(check(&b, &HostView { first_element: (1 << 30) - 4, elements: 4, ..raw }, ALL).is_err(), "ends at 4 GiB");
        assert!(check(&b, &HostView { first_element: (1 << 30) - 8, elements: 4, ..raw }, ALL).is_ok());
        assert!(check(&ResourceFacts { width: 1024, ..b }, &raw, ALL).is_err(), "past the buffer");
        assert!(check(&b, &HostView { dim: HostDim::Buffer, elements: 1 << 28, format: 28, ..view(28) }, ALL).is_err());
        assert!(check(&tex(28), &raw, ALL).is_err());
    }
}
