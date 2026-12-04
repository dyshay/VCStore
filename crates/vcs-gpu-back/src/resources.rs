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
    /// The console's texture layout (its tiling mode, as `vcs_formats::texture::
    /// layout_swizzle` reads it).
    pub layout: u32,
    /// The title address of its first byte (0: not known).
    pub address: u64,
}

/// The resource flags the host takes from the console's: render target, depth-stencil,
/// unordered access, no shader resource. The console's own flags (compression, tiling
/// hints, indirect buffers) mean nothing to a host resource.
pub const HOST_FLAGS: u32 = 0xF;
const RENDER_TARGET: u32 = 0x1;
const DEPTH_STENCIL: u32 = 0x2;
const UNORDERED_ACCESS: u32 = 0x4;
const DENY_SHADER_RESOURCE: u32 = 0x8;
const BUFFER: u32 = 1;

/// The host's largest mip chain (D3D12: 15 levels, a 16384-texel side).
pub const HOST_MAX_MIPS: u32 = 15;

impl TitleResourceDesc {
    /// Whether the host can make a texture of this description, checked as D3D12 checks
    /// it, before any creation call: a side within its dimension's limit (16384 for one-
    /// and two-dimensional textures, 2048 for three-dimensional ones; 2048 layers), no
    /// more mips than the largest side has (`floor(log2(side)) + 1`, at most
    /// [`HOST_MAX_MIPS`]; 0 is the whole chain), one mip when multisampled. The reason
    /// when it cannot.
    ///
    /// Descriptions made from an image view's own words (no texture resource behind it)
    /// can be anything the words say. D3D12 refuses most such descriptions, but an NVIDIA
    /// driver given a 1x1 texture of 16 mips through `CreateCommittedResource3` (castable
    /// formats) overran its stack and ended the process (fail-fast, no report): the host
    /// never asks for a texture these limits refuse.
    pub fn host_limits(&self) -> Result<(), &'static str> {
        let (w, h, d) = (self.width, u64::from(self.height.max(1)), u64::from(self.depth_or_array_size.max(1)));
        let (side, deep, layers) = match self.dimension {
            2 | 3 => (16384, 1, 2048),
            4 => (2048, 2048, 1),
            _ => return Err("not a texture"),
        };
        if w == 0 || w > side || (self.dimension != 2 && h > side) || (self.dimension == 2 && h > 1) {
            return Err("a side past the host's limit");
        }
        if self.dimension == 4 && d > deep || self.dimension != 4 && d > layers {
            return Err("more layers or depth than the host's limit");
        }
        let largest = if self.dimension == 4 { w.max(h).max(d) } else { w.max(h) };
        let chain = 64 - largest.leading_zeros();
        let mips = u32::from(self.mip_levels);
        if mips > chain.min(HOST_MAX_MIPS) {
            return Err("more mips than the texture's size has");
        }
        if self.sample_count > 1 && mips > 1 {
            return Err("mips on a multisampled texture");
        }
        Ok(())
    }

    /// Whether the host makes its own copy: a texture the card writes (a render target,
    /// a depth buffer, an unordered-access texture).
    #[must_use]
    pub const fn host_made(&self) -> bool {
        self.dimension != BUFFER
            && self.dimension <= 4
            && self.flags & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) != 0
    }

    /// The host's flags. The console makes depth buffers that are also written as
    /// unordered access (or drawn to as colour); the host takes a depth-stencil texture
    /// only alone (and "no shader resource" only with it), so a depth buffer's copy is a
    /// depth buffer: work that names it otherwise finds no such use and is skipped.
    ///
    /// A render target is also made for unordered access, asked or not: on the console
    /// a compute program writes any texture through a view the title makes for it, and
    /// titles do so to render targets made without the flag (#79). Where the host
    /// refuses the format that use, the copy is made without it ([`Self::host_flag_tries`]).
    #[must_use]
    pub const fn host_flags(&self) -> u32 {
        let f = self.flags & HOST_FLAGS;
        if f & DEPTH_STENCIL != 0 {
            f & !(RENDER_TARGET | UNORDERED_ACCESS)
        } else if f & RENDER_TARGET != 0 {
            (f | UNORDERED_ACCESS) & !DENY_SHADER_RESOURCE
        } else {
            f & !DENY_SHADER_RESOURCE
        }
    }

    /// Whether the title asked for unordered access itself (not only given it by
    /// [`Self::host_flags`]).
    #[must_use]
    pub const fn asks_unordered_access(&self) -> bool {
        self.flags & UNORDERED_ACCESS != 0
    }

    /// The flags to try, in order, when the host refuses the full set for the format
    /// (a format the host cannot write as unordered access, or draw to): the full set,
    /// then without unordered access, then without render target.
    #[must_use]
    pub fn host_flag_tries(&self) -> Vec<u32> {
        let full = self.host_flags();
        let mut tries = vec![full];
        for drop in [UNORDERED_ACCESS, RENDER_TARGET | UNORDERED_ACCESS] {
            let f = full & !drop;
            if f != *tries.last().expect("one") && f & (RENDER_TARGET | DEPTH_STENCIL | UNORDERED_ACCESS) != 0 {
                tries.push(f);
            }
        }
        tries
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

/// The host format a target view in console format `console` is made in, of a host
/// texture made in `resource`: the texture's own format where it stands in for the
/// view's (a format the card does not draw to: `vcs_desc::formats::stand_in`), else the
/// view's [`host_format`].
#[must_use]
pub const fn view_format(console: u32, resource: u32) -> u32 {
    let host = host_format(console);
    if vcs_desc::formats::stands_in(resource, host) { resource } else { host }
}

/// Whether a title texture of this description has a companion for its planes written
/// through unordered access, and in which formats: a depth buffer the title asked to be
/// written so (the host takes no depth buffer with that use). The depth plane's companion
/// is in the depth format's colour family (32-bit, or 16-bit), the stencil plane's in
/// 8 bits; a 24-bit depth plane has none (no colour format of its size takes unordered
/// access): `(depth plane, stencil plane)`, `None` for a plane without one.
#[must_use]
pub const fn companion_formats(d: &TitleResourceDesc) -> (Option<u32>, Option<u32>) {
    if d.flags & DEPTH_STENCIL == 0 || d.flags & UNORDERED_ACCESS == 0 || d.sample_count > 1 || d.dimension != 3 {
        return (None, None);
    }
    match vcs_desc::formats::family(host_format(d.format)) {
        // 32-bit float depth with 8-bit stencil.
        19 => (Some(39), Some(60)),
        // 24-bit depth with 8-bit stencil (and the console's 16/8, which it stands for).
        44 => (None, Some(60)),
        39 => (Some(39), None),
        53 => (Some(53), None),
        _ => (None, None),
    }
}

/// The host's side of the title's resource creation (the device layer calls it).
pub trait TitleResources: Send + Sync {
    /// The title created resource `id` of this shape. A host that makes its own copy of
    /// it ([`TitleResourceDesc::host_made`]) registers it before returning.
    fn created(&self, id: ResourceId, desc: &TitleResourceDesc) -> Result<(), HostError>;
    /// Which planes of depth buffer `id` (depth, stencil) the host made a companion for
    /// when it was created (`crate::companion`): their unordered-access views name the
    /// companion, so the device layer reports those uses to the work graph. None by
    /// default.
    fn companion_planes(&self, id: ResourceId) -> [bool; 2] {
        let _ = id;
        [false; 2]
    }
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
            layout: 0,
            address: 0,
        }
    }

    #[test]
    fn the_host_makes_the_textures_the_card_writes() {
        assert!(tex(RENDER_TARGET).host_made());
        assert!(tex(DEPTH_STENCIL).host_made());
        assert!(tex(UNORDERED_ACCESS).host_made());
        assert!(!tex(0).host_made(), "read only: made when a view names it, filled by detiling");
        let buffer = TitleResourceDesc {
            dimension: BUFFER,
            ..tex(UNORDERED_ACCESS)
        };
        assert!(!buffer.host_made(), "buffers live in mem's card copy");
        assert_eq!(tex(0x2_0001).host_flags(), RENDER_TARGET | UNORDERED_ACCESS, "console-only flags dropped");
    }

    /// The host refuses a depth-stencil texture that is also a render target or written
    /// as unordered access (invalid argument), which the console makes.
    #[test]
    fn a_depth_buffer_is_a_depth_buffer_alone_on_the_host() {
        let depth_uav = tex(0x8030_0000 | DEPTH_STENCIL | UNORDERED_ACCESS);
        assert!(depth_uav.host_made());
        assert_eq!(depth_uav.host_flags(), DEPTH_STENCIL);
        assert_eq!(tex(DEPTH_STENCIL | DENY_SHADER_RESOURCE).host_flags(), DEPTH_STENCIL | DENY_SHADER_RESOURCE);
        assert_eq!(tex(RENDER_TARGET | DENY_SHADER_RESOURCE).host_flags(), RENDER_TARGET | UNORDERED_ACCESS, "only with depth");
        assert_eq!(depth_uav.host_flag_tries(), [DEPTH_STENCIL]);
        assert_eq!(
            tex(0x30_0000 | RENDER_TARGET | UNORDERED_ACCESS).host_flag_tries(),
            [RENDER_TARGET | UNORDERED_ACCESS, RENDER_TARGET],
        );
        assert_eq!(tex(UNORDERED_ACCESS).host_flag_tries(), [UNORDERED_ACCESS]);
    }

    /// #79: the console's compute programs write render targets the title made without
    /// unordered access; the host's copy takes that use too (without it where the host
    /// refuses the format it), so those writes are not dropped. A depth buffer stays
    /// alone and a read-only texture is not made here.
    #[test]
    fn a_render_target_is_also_made_for_unordered_access() {
        assert_eq!(tex(RENDER_TARGET).host_flags(), RENDER_TARGET | UNORDERED_ACCESS);
        assert_eq!(tex(RENDER_TARGET).host_flag_tries(), [RENDER_TARGET | UNORDERED_ACCESS, RENDER_TARGET]);
        assert!(!tex(RENDER_TARGET).asks_unordered_access(), "given by the host, not asked");
        assert!(tex(RENDER_TARGET | UNORDERED_ACCESS).asks_unordered_access());
        assert_eq!(tex(DEPTH_STENCIL).host_flags(), DEPTH_STENCIL);
        assert_eq!(tex(0).host_flags(), 0);
    }

    /// #189: a target view names the stand-in its texture was made in, and only then.
    #[test]
    fn target_views_name_their_textures_stand_in() {
        assert_eq!(view_format(86, 28), 28, "B5G5R5A1 drawn in the RGBA8 that stands for it");
        assert_eq!(view_format(115, 28), 28);
        assert_eq!(view_format(67, 10), 10);
        assert_eq!(view_format(86, 86), 86, "a card that takes it keeps it");
        assert_eq!(view_format(29, 28), 29, "no stand-in: the view's own format");
        assert_eq!(view_format(116, 10), 10, "the console's own formats as before");
    }

    /// #187: a depth buffer the title writes through unordered access has a colour
    /// companion per plane that has a colour twin.
    #[test]
    fn depth_buffers_written_as_unordered_access_have_companions() {
        let depth = |format, flags| TitleResourceDesc { format, ..tex(flags) };
        assert_eq!(companion_formats(&depth(40, DEPTH_STENCIL | UNORDERED_ACCESS)), (Some(39), None));
        assert_eq!(companion_formats(&depth(39, DEPTH_STENCIL | UNORDERED_ACCESS)), (Some(39), None));
        assert_eq!(companion_formats(&depth(20, DEPTH_STENCIL | UNORDERED_ACCESS)), (Some(39), Some(60)));
        assert_eq!(companion_formats(&depth(55, DEPTH_STENCIL | UNORDERED_ACCESS)), (Some(53), None));
        assert_eq!(companion_formats(&depth(45, DEPTH_STENCIL | UNORDERED_ACCESS)), (None, Some(60)), "no 24-bit colour twin");
        assert_eq!(companion_formats(&depth(118, DEPTH_STENCIL | UNORDERED_ACCESS)), (None, Some(60)));
        assert_eq!(companion_formats(&depth(40, DEPTH_STENCIL)), (None, None), "not asked");
        assert_eq!(companion_formats(&depth(28, RENDER_TARGET | UNORDERED_ACCESS)), (None, None));
        let ms = TitleResourceDesc { sample_count: 4, ..depth(40, DEPTH_STENCIL | UNORDERED_ACCESS) };
        assert_eq!(companion_formats(&ms), (None, None), "no unordered access to multisampled textures");
    }

    #[test]
    fn console_formats_map_to_host_ones() {
        assert_eq!(host_format(28), 28);
        assert_eq!(host_format(116), 10);
        assert_eq!(host_format(118), 45);
        assert_eq!(host_format(190), 49);
    }
}

#[cfg(test)]
mod limits_tests {
    use super::*;

    fn tex(dimension: u32, width: u64, height: u32, depth: u16, mips: u16) -> TitleResourceDesc {
        TitleResourceDesc {
            dimension,
            width,
            height,
            depth_or_array_size: depth,
            mip_levels: mips,
            format: 56,
            sample_count: 1,
            flags: 0,
            layout: 0,
            address: 0,
        }
    }

    /// The description that ended the process on an NVIDIA driver, and its neighbours.
    #[test]
    fn textures_past_the_hosts_limits_are_refused_before_any_call() {
        assert_eq!(tex(3, 1, 1, 1, 16).host_limits(), Err("more mips than the texture's size has"));
        assert_eq!(tex(3, 1, 1, 1, 5).host_limits(), Err("more mips than the texture's size has"));
        assert_eq!(tex(3, 1, 1, 1, 1).host_limits(), Ok(()));
        assert_eq!(tex(3, 1024, 1024, 1, 11).host_limits(), Ok(()));
        assert_eq!(tex(3, 1024, 1024, 1, 12).host_limits(), Err("more mips than the texture's size has"));
        assert_eq!(tex(3, 16384, 16384, 1, 15).host_limits(), Ok(()));
        assert_eq!(tex(3, 16384, 16384, 1, 16).host_limits(), Err("more mips than the texture's size has"));
        assert_eq!(tex(3, 1024, 1024, 1, 0).host_limits(), Ok(()), "0 is the whole chain");
        // A 3D texture's depth counts towards its chain; an array's layers do not.
        assert_eq!(tex(4, 4, 4, 256, 9).host_limits(), Ok(()));
        assert_eq!(tex(3, 4, 4, 256, 9).host_limits(), Err("more mips than the texture's size has"));
        // Sides, layers and depth.
        assert_eq!(tex(3, 1970, 9924, 1, 1).host_limits(), Ok(()));
        assert_eq!(tex(3, 16385, 1, 1, 1).host_limits(), Err("a side past the host's limit"));
        assert_eq!(tex(2, 64, 64, 1, 1).host_limits(), Err("a side past the host's limit"));
        assert_eq!(tex(4, 4096, 4, 4, 1).host_limits(), Err("a side past the host's limit"));
        assert_eq!(tex(4, 4, 4, 4096, 1).host_limits(), Err("more layers or depth than the host's limit"));
        assert_eq!(tex(3, 4, 4, 4096, 1).host_limits(), Err("more layers or depth than the host's limit"));
        assert_eq!(tex(3, 0, 4, 1, 1).host_limits(), Err("a side past the host's limit"));
        let msaa = TitleResourceDesc { sample_count: 4, ..tex(3, 256, 256, 1, 2) };
        assert_eq!(msaa.host_limits(), Err("mips on a multisampled texture"));
    }
}
