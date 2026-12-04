// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/resource.rs at 3126bff1, adapted for VCStore.
//! Format and interface answers of the resource side, taken from VIctory's
//! `resource.rs` (whose heaps, committed and placed resources are replaced by
//! `mem`): what every device child answers for, the bytes of a format's
//! element, and the formats the host renders in for the console's.

use crate::object::{Iid, guid};

/// The interfaces every device child also answers for.
pub const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}


/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The texture itself, its views, its clears and the pipelines that draw to it all name
/// the stand-in through one decision (`vcs_desc::formats::stand_in`, asked of the card by
/// `vcs_desc::d3d12::target_stand_in`), so they agree. Copies between such a target and a
/// texture or buffer in the console's format are counted and skipped by `gpu-back`'s copy
/// checks until a run shows one that matters.
pub(crate) fn target_format(format: u32) -> u32 {
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        let to = vcs_desc::d3d12::target_stand_in(&host.device, format);
        if to != format {
            static TOLD: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
            let mut told = TOLD.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if !told.contains(&format) {
                told.push(format);
                tracing::info!(format, stand_in = to, "the host does not render to this format: a stand-in is used");
            }
        }
        return to;
    }
    format
}
