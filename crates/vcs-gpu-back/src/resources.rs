//! Title resources the host makes its own copy of, so work can name them: the
//! render targets, depth buffers and unordered-access textures the card writes.
//!
//! The device layer tells the host of each resource the title creates (committed or
//! placed, the back buffers among them) when it creates it, before any work can name it
//! ([`TitleResources`]); the host makes a resource of the same shape and registers it
//! under the title's number, so encoders find it (a clear, a target) and barriers have
//! something to transition. Buffers live in `mem`'s card copy of title memory and are
//! not made here; textures the card only reads get their contents from the detiling
//! work, not from here.

use vcs_graph::ResourceId;

use crate::host::HostError;

/// A title resource's shape, as the console describes it (its resource description).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleResourceDesc {
    /// 1 buffer, 2 one-, 3 two-, 4 three-dimensional texture.
    pub dimension: u32,
    pub width: u64,
    pub height: u32,
    pub depth_or_array_size: u16,
    /// 0: the whole chain.
    pub mip_levels: u16,
    /// The console's format number.
    pub format: u32,
    pub sample_count: u32,
    /// The console's resource flags.
    pub flags: u32,
}

/// The resource flags the host takes from the console's: render target, depth-stencil,
/// unordered access, no shader resource. The console's own flags (compression, tiling
/// hints, indirect buffers) mean nothing to a host resource.
pub const HOST_FLAGS: u32 = 0xF;
const RENDER_TARGET: u32 = 0x1;
const DEPTH_STENCIL: u32 = 0x2;
const UNORDERED_ACCESS: u32 = 0x4;
const BUFFER: u32 = 1;

impl TitleResourceDesc {
    /// Whether the host makes its own copy: a texture the card writes (a render target,
    /// a depth buffer, an unordered-access texture).
    #[must_use]
    pub const fn host_made(&self) -> bool {
        self.dimension != BUFFER
            && self.dimension <= 4
            && self.flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) != 0
    }

    /// The host's flags.
    #[must_use]
    pub const fn host_flags(&self) -> u32 {
        self.flags & HOST_FLAGS
    }
}

/// The host format standing for a console format: the same number where the host has
/// it, else the nearest host format of the same use. The console's extra formats are:
/// two 10-bit-float colours with 2-bit alpha, a 16-bit depth with 8-bit stencil and its
/// two views, a signed 10-bit colour with 2-bit alpha, two 4-bit channels, and 24/8
/// colour.
#[must_use]
pub const fn host_format(console: u32) -> u32 {
    match console {
        // 10-bit floats: 16-bit floats keep their range and more.
        116 | 117 => 10,
        // 16-bit depth, 8-bit stencil: the host's 24/8 depth, and its views.
        118 => 45,
        119 => 46,
        120 => 47,
        // Signed 10-bit colour: signed 16-bit channels.
        189 => 13,
        // Two 4-bit channels: two 8-bit ones.
        190 => 49,
        // 24/8 colour: 8-bit channels.
        191 => 28,
        other => other,
    }
}

/// The host's side of the title's resource creation (the device layer calls it).
pub trait TitleResources: Send + Sync {
    /// The title created resource `id` of this shape. A host that makes its own copy of
    /// it ([`TitleResourceDesc::host_made`]) registers it before returning.
    fn created(&self, id: ResourceId, desc: &TitleResourceDesc) -> Result<(), HostError>;
    /// The title released resource `id`.
    fn released(&self, id: ResourceId);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(flags: u32) -> TitleResourceDesc {
        TitleResourceDesc {
            dimension: 3,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            flags,
        }
    }

    #[test]
    fn the_host_makes_the_textures_the_card_writes() {
        assert!(tex(RENDER_TARGET).host_made());
        assert!(tex(DEPTH_STENCIL).host_made());
        assert!(tex(UNORDERED_ACCESS).host_made());
        assert!(!tex(0).host_made(), "read only: contents come from detiling");
        let buffer = TitleResourceDesc {
            dimension: BUFFER,
            ..tex(UNORDERED_ACCESS)
        };
        assert!(!buffer.host_made(), "buffers live in mem's card copy");
        assert_eq!(tex(0x2_0001).host_flags(), RENDER_TARGET, "console-only flags dropped");
    }

    #[test]
    fn console_formats_map_to_host_ones() {
        assert_eq!(host_format(28), 28);
        assert_eq!(host_format(116), 10);
        assert_eq!(host_format(118), 45);
        assert_eq!(host_format(190), 49);
    }
}
