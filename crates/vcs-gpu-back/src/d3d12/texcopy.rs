//! Texture-region copies the host cannot make as the title asked (#177).
//!
//! **Through a buffer.** D3D12 copies between two textures only when their formats are of
//! one family, castable, or a block-compressed one and a texel of its block's size. A
//! copy between other formats of one element size (bytes per texel, or per block of a
//! compressed format) moves the same bytes element for element; the host makes it in two
//! copies through a buffer of its own: the source region into rows laid out in the
//! source's format, then those rows into the destination as rows of its format, one
//! element for one ([`through`]). Pairs of other sizes stay refused, counted by pair in
//! the log ([`refused_pair`]).
//!
//! **Landing.** A texture the card only reads has a host copy filled from title memory
//! ([`super::fill`]); a copy into it changed only that host copy, and a fill after the
//! title wrote any of its bytes replaced the copy with title memory's older bytes. A copy
//! into such a texture now also writes its elements into title memory on the card, laid
//! out in the texture's console layout by a compute pass ([`SOURCE`]), and its bytes are
//! declared written ([`Landing::span`]), so they land in title memory as every card write
//! does. Its fills then read the copy's bytes there.

use std::collections::HashMap;
use std::sync::Mutex;

use vcs_formats::texture::{Dimension, Swizzle, Texture};
use vcs_mem::Span;
// The D3D12 namespace is used by many names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::CopySide;

/// The landing kernel: thread `first + i` moves element `i` of the region (`n` bytes,
/// read from linear rows at `src`) to its place in the texture's console layout at
/// `title`. The job holds the header ([`HEADER`] words, as [`landing`] writes them) and
/// the layout's tables: a pattern mode's x, y and z byte offsets, or an XOR mode's 16
/// equations as (x mask | y mask << 16, z mask). [`tiled_offset`] is the same arithmetic
/// on the CPU.
pub const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), UAV(u0), UAV(u1), SRV(t0)"
cbuffer C : register(b0) { uint first; };
RWByteAddressBuffer title : register(u0);
RWByteAddressBuffer src : register(u1);
ByteAddressBuffer job : register(t0);
uint W(uint i) { return job.Load(i * 4); }
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint t = first + id.x;
    if (t >= W(21)) return;
    uint w = W(2);
    uint h = W(3);
    uint n = W(1);
    uint x = t % w;
    uint y = (t / w) % h;
    uint z = t / (w * h);
    uint s = W(20) + z * W(19) + y * W(18) + x * n;
    uint X = W(5) + x;
    uint Y = W(6) + y;
    uint Z = W(8) + W(7) + z;
    uint a = (Z / W(9)) * W(10) + W(11);
    uint mode = W(0);
    if (mode == 0) {
        a += (Y * W(12) + X) * n;
    } else {
        X += W(16);
        Y += W(17);
        uint bw = W(13);
        uint bh = W(14);
        uint lg = W(15);
        a += ((Y / bh) * (W(12) / bw) + X / bw) << lg;
        if (mode == 1) {
            a += (W(24 + bw + Y % bh) | W(24 + bw + bh + Z % W(9))) + W(24 + X % bw);
        } else {
            uint off = 0;
            for (uint i = 0; i < lg; i++) {
                uint xy = W(24 + 2 * i);
                uint p = (X & (xy & 0xffff)) ^ (Y & (xy >> 16)) ^ (Z & W(25 + 2 * i));
                off |= (countbits(p) & 1) << i;
            }
            a += off;
        }
    }
    for (uint k = 0; k < n; k += 4) title.Store(a + k, src.Load(s + k));
}
"#;

/// Words of a landing job before its tables.
pub const HEADER: usize = 24;

/// A copy's elements to write into title memory, in the console layout of the texture the
/// card only reads: the job the kernel takes, and the title bytes it may write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Landing {
    /// Header and tables ([`SOURCE`]).
    pub words: Vec<u32>,
    /// The texture's first byte in title memory (the kernel's `title`).
    pub address: u64,
    /// The bytes it may write: the copied mip ([`mip_range`]; a 3D texture: all of it).
    pub span: Span,
    /// The bytes declared written (#212): the [`WRITTEN_PAGE`] pages its elements fall
    /// in, sorted, for a copy of up to [`WRITTEN_EXACT_MAX`] elements; past that,
    /// [`Landing::span`] whole. A copy of one page of an atlas declares that page's
    /// pages, not its mip.
    pub written: Vec<Span>,
    /// Elements the kernel moves (one thread each).
    pub elements: u32,
    /// The subresource's mip and array slice, and the mips of the layout.
    pub mip: u32,
    pub slice: u32,
    pub mips: u32,
    /// The copy covers its whole subresource.
    pub whole: bool,
}

/// A landing of more elements declares its whole [`Landing::span`] written instead of
/// the pages it fills (finding them is one offset per element on the CPU).
pub const WRITTEN_EXACT_MAX: u32 = 1 << 16;

/// Title memory is declared written in pages of this many bytes.
pub const WRITTEN_PAGE: u64 = 4096;

/// The pages of title memory, from `address`, that a landing of `region` elements
/// writes into ([`tiled_offset`] of each), cut to `span`, sorted and joined where they
/// touch. A page holds bytes the copy does not write: landing brings back only what
/// the card changed, so they land as they were.
fn written_pages(words: &[u32], address: u64, region: [u32; 3], span: Span) -> Vec<Span> {
    let mut pages: Vec<u64> = Vec::new();
    for z in 0..region[2] {
        for y in 0..region[1] {
            for x in 0..region[0] {
                pages.push((address + tiled_offset(words, x, y, z)) / WRITTEN_PAGE);
            }
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<Span> = Vec::new();
    for p in pages {
        let (start, end) = ((p * WRITTEN_PAGE).max(span.start), ((p + 1) * WRITTEN_PAGE).min(span.end));
        match runs.last_mut() {
            Some(last) if last.end >= start => last.end = last.end.max(end),
            _ => runs.push(Span::new(start, end)),
        }
    }
    runs
}

/// Where a copy's elements are, in linear rows (`src` of the kernel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    /// Byte of the region's first element.
    pub offset: u32,
    pub row_pitch: u32,
    pub depth_pitch: u32,
}

/// The landing of a copy into subresource `sub` of the texture laid out as `texture` at
/// title `address`, at texel `at`, of `elements` elements (width, height, depth; cut to
/// the subresource), read from `rows`.
///
/// # Errors
/// Why the copy cannot land: elements of 1 or 2 bytes (whole words only), a layout the
/// card's arithmetic does not take, offsets past 32 bits.
pub fn landing(address: u64, texture: &Texture, sub: u32, at: [u32; 3], elements: [u32; 3], rows: Rows) -> Result<Landing, &'static str> {
    let layout = &texture.planes.first().ok_or("no plane")?.layout;
    let d = &layout.desc;
    let n = d.element_bytes;
    if !matches!(n, 4 | 8 | 16) {
        return Err("elements smaller than a word");
    }
    if !layout.addressable() {
        return Err("a layout the detiling does not address");
    }
    if layout.size > u64::from(u32::MAX) {
        return Err("a texture past 4 GiB");
    }
    let mips = layout.mips.len() as u32;
    let (mip, slice) = (sub % mips.max(1), sub / mips.max(1));
    let m = layout.mips.get(mip as usize).ok_or("a mip past the layout")?;
    let three_d = d.dimension == Dimension::Tex3d;
    if three_d && slice != 0 || !three_d && slice >= layout.slices {
        return Err("a slice past the layout");
    }
    let block = d.block;
    if !at[0].is_multiple_of(block) || !at[1].is_multiple_of(block) {
        return Err("a copy off whole blocks");
    }
    let origin = [at[0] / block, at[1] / block, if three_d { at[2] } else { 0 }];
    let depth = if three_d { m.depth } else { 1 };
    let size = [m.width, m.height, depth];
    let mut region = [0u32; 3];
    for i in 0..3 {
        region[i] = elements[i].min(size[i].saturating_sub(origin[i]));
    }
    let count = u64::from(region[0]) * u64::from(region[1]) * u64::from(region[2]);
    let count = u32::try_from(count).map_err(|_| "too many elements")?;
    let xor = layout.xor_equations();
    let mode = if d.swizzle == Swizzle::LINEAR {
        0
    } else if xor.is_some() {
        2
    } else {
        1
    };
    let slab = if layout.thick { layout.block[2] } else { 1 };
    let first = if three_d { 0 } else { slice };
    let mut words = vec![0u32; HEADER];
    let head = [
        mode,
        n,
        region[0],
        region[1],
        region[2],
        origin[0],
        origin[1],
        origin[2],
        first,
        slab,
        u32::try_from(layout.slice_size).map_err(|_| "a texture past 4 GiB")?,
        u32::try_from(m.offset).map_err(|_| "a texture past 4 GiB")?,
        m.pitch,
        layout.block[0],
        layout.block[1],
        layout.alignment.trailing_zeros(),
        m.tail.map_or(0, |t| t.x),
        m.tail.map_or(0, |t| t.y),
        rows.row_pitch,
        rows.depth_pitch,
        rows.offset,
        count,
    ];
    words[..head.len()].copy_from_slice(&head);
    match (mode, xor) {
        (2, Some(eq)) => {
            for &[x, y, z] in eq {
                words.push(u32::from(x) | (u32::from(y) << 16));
                words.push(u32::from(z));
            }
        }
        (1, _) => {
            let tables = layout.pattern_tables();
            if tables[0].len() != layout.block[0] as usize || tables[1].len() != layout.block[1] as usize || tables[2].is_empty() {
                return Err("a layout with no pattern tables");
            }
            for t in tables {
                words.extend_from_slice(t);
            }
        }
        _ => {}
    }
    let (at_mip, len) = mip_range(layout, mip, slice).ok_or("a mip past the layout")?;
    let span = Span::at(address + at_mip, len).ok_or("a texture past the address space")?;
    let written = if count <= WRITTEN_EXACT_MAX { written_pages(&words, address, region, span) } else { vec![span] };
    Ok(Landing { words, address, span, written, elements: count, mip, slice, mips, whole: origin == [0; 3] && region == size })
}

/// The bytes of mip `mip` of array slice `slice` in a layout, from the texture's first
/// byte: where its first block (or row) starts, and its whole blocks (rows), or its tail
/// block. A 3D texture's mips are not cut out: all of it.
#[must_use]
pub fn mip_range(layout: &vcs_formats::texture::Layout, mip: u32, slice: u32) -> Option<(u64, u64)> {
    let m = layout.mips.get(mip as usize)?;
    if layout.desc.dimension == Dimension::Tex3d {
        return Some((0, layout.size));
    }
    let base = u64::from(slice) * layout.slice_size + m.offset;
    let len = if layout.desc.swizzle == Swizzle::LINEAR {
        u64::from(m.pitch) * u64::from(m.rows.max(m.height)) * u64::from(layout.desc.element_bytes)
    } else if m.tail.is_some() {
        layout.alignment
    } else {
        let (bw, bh) = (layout.block[0].max(1), layout.block[1].max(1));
        (u64::from(m.pitch.div_ceil(bw)) * u64::from(m.rows.max(m.height).div_ceil(bh))) * layout.alignment
    };
    Some((base, len))
}

/// The byte offset from the texture's first byte the kernel writes element (`col`,
/// `row`, `layer`) of the region to: [`SOURCE`]'s arithmetic on the CPU.
#[must_use]
pub fn tiled_offset(words: &[u32], col: u32, row: u32, layer: u32) -> u64 {
    let word = |at: usize| u64::from(words[at]);
    let bytes = word(1);
    let (mut gx, mut gy) = (word(5) + u64::from(col), word(6) + u64::from(row));
    let gz = word(8) + word(7) + u64::from(layer);
    let mut offset = (gz / word(9)) * word(10) + word(11);
    match words[0] {
        0 => offset += (gy * word(12) + gx) * bytes,
        mode => {
            gx += word(16);
            gy += word(17);
            let (bw, bh, lg) = (word(13), word(14), word(15));
            offset += ((gy / bh) * (word(12) / bw) + gx / bw) << lg;
            if mode == 1 {
                let table = |at: u64| word(HEADER + at as usize);
                offset += (table(bw + gy % bh) | table(bw + bh + gz % word(9))) + table(gx % bw);
            } else {
                for bit in 0..lg {
                    let xy = word(HEADER + 2 * bit as usize);
                    let bits = (gx & (xy & 0xffff)) ^ (gy & (xy >> 16)) ^ (gz & word(HEADER + 2 * bit as usize + 1));
                    offset += u64::from(bits.count_ones() & 1) << bit;
                }
            }
        }
    }
    offset
}

/// A copy between two textures made through a buffer ([`through`]): the source region,
/// the rows it is copied into (in the source's format), and the same rows read as the
/// destination's format.
#[derive(Clone, Copy, Debug)]
pub struct Through {
    pub src_box: D3D12_BOX,
    pub src_rows: D3D12_SUBRESOURCE_FOOTPRINT,
    pub dst_rows: D3D12_SUBRESOURCE_FOOTPRINT,
    /// Bytes the rows take.
    pub bytes: u64,
    /// Elements moved (width, height, depth).
    pub elements: [u32; 3],
}

/// Bytes and texels per side of an element of a DXGI format (`None` for formats with no
/// layout, depth and stencil formats).
#[must_use]
pub fn element(format: u32) -> Option<(u32, u32)> {
    // Depth formats copy one plane at a time, in formats of their own.
    if matches!(format, 19 | 20 | 39 | 40 | 44 | 45 | 55) {
        return None;
    }
    vcs_formats::texture::format(format).filter(|f| !f.stencil).map(|f| (f.bytes, f.block))
}

/// Bytes, texels per side and copy format of an element of `format` at subresource `sub`
/// of the texture `d` describes: as [`element`], and also a 32-bit depth plane (of a
/// depth-only texture, or plane 0 of a depth-stencil one), which D3D12 copies as 32-bit
/// typeless rows. Host depth textures are 32-bit typeless themselves.
fn copy_element(d: &D3D12_RESOURCE_DESC, format: u32, sub: u32) -> Option<(u32, u32, u32)> {
    let depth_stencil = (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).0 != 0;
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize.max(1)) };
    let depth_plane = sub < u32::from(d.MipLevels.max(1)) * slices;
    match format {
        39 if depth_plane => Some((4, 1, 39)),
        19 | 20 | 40 if depth_stencil && depth_plane => Some((4, 1, 39)),
        _ => element(format).map(|(n, b)| (n, b, format)),
    }
}

/// The two copies through a buffer that make `CopyTextureRegion(dst, at, src, area)`
/// between two textures whose formats have elements of one size, element for element:
/// the region in whole source elements (it may end at the edge of its mip), landing on
/// whole destination elements (it may pass the edge of a compressed destination's mip to
/// its last block's end, as D3D12 allows).
///
/// # Errors
/// Why it cannot be made so.
pub fn through(dst: CopySide<'_>, at: [u32; 3], src: CopySide<'_>, area: Option<&D3D12_BOX>) -> Result<Through, &'static str> {
    let (CopySide::Texture(dd, dsub), CopySide::Texture(sd, ssub)) = (dst, src) else {
        return Err("a texture-region copy through a buffer between a texture and a footprint");
    };
    if dd.SampleDesc.Count > 1 || sd.SampleDesc.Count > 1 {
        return Err("a multisampled texture-region copy between formats");
    }
    let (df, dsize) = dst.extent()?;
    let (sf, ssize) = src.extent()?;
    let no_layout = "a texture-region copy of a format with no layout";
    let ((dn, db, df), (sn, sb, sf)) = (copy_element(dd, df, dsub).ok_or(no_layout)?, copy_element(sd, sf, ssub).ok_or(no_layout)?);
    if dn != sn {
        return Err("a texture-region copy between formats of other element sizes");
    }
    let (lo, hi) = match area {
        Some(b) => ([b.left, b.top, b.front], [b.right, b.bottom, b.back]),
        None => ([0; 3], ssize),
    };
    let mut elements = [0u32; 3];
    for i in 0..3 {
        let (blk_s, blk_d) = if i < 2 { (sb, db) } else { (1, 1) };
        if lo[i] >= hi[i] {
            return Err("a texture-region copy of an empty region");
        }
        if hi[i] > ssize[i] {
            return Err("a texture-region copy from past its source");
        }
        if !lo[i].is_multiple_of(blk_s) || !(hi[i].is_multiple_of(blk_s) || hi[i] == ssize[i]) {
            return Err("a texture-region copy of part of a compressed block");
        }
        if !at[i].is_multiple_of(blk_d) {
            return Err("a texture-region copy to part of a compressed block");
        }
        elements[i] = (hi[i] - lo[i]).div_ceil(blk_s);
        let room = dsize[i].next_multiple_of(blk_d);
        let len = elements[i].checked_mul(blk_d).ok_or("a texture-region copy to past its destination")?;
        if at[i].checked_add(len).is_none_or(|end| end > room) {
            return Err("a texture-region copy to past its destination");
        }
    }
    // D3D12 copies a depth-stencil texture's subresource whole.
    let depth_stencil = |d: &D3D12_RESOURCE_DESC| (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).0 != 0;
    if (depth_stencil(dd) || depth_stencil(sd)) && (lo != [0; 3] || hi != ssize || at != [0; 3] || ssize != dsize) {
        return Err("a texture-region copy of part of a depth-stencil subresource");
    }
    let row_pitch = (elements[0] * dn).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let bytes = u64::from(row_pitch) * u64::from(elements[1]) * u64::from(elements[2]);
    let rows = |format: u32, block: u32| D3D12_SUBRESOURCE_FOOTPRINT {
        Format: DXGI_FORMAT(format as i32),
        Width: elements[0] * block,
        Height: elements[1] * block,
        Depth: elements[2],
        RowPitch: row_pitch,
    };
    let src_box = D3D12_BOX { left: lo[0], top: lo[1], front: lo[2], right: hi[0], bottom: hi[1], back: hi[2] };
    Ok(Through { src_box, src_rows: rows(sf, sb), dst_rows: rows(df, db), bytes, elements })
}

/// Copies refused for their formats, by (destination, source) host format.
static REFUSED: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);

/// A texture-region copy refused for its formats (`dst` and `src`, host DXGI numbers,
/// with each side's element bytes): counted by pair, and said in the log at a pair's
/// first copy and at each power of two.
pub fn refused_pair(dst: u32, src: u32) -> u64 {
    let mut g = REFUSED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let n = g.get_or_insert_with(HashMap::new).entry((dst, src)).or_insert(0);
    *n += 1;
    let n = *n;
    if n.is_power_of_two() {
        let bytes = |f: u32| element(f).map_or(0, |(b, _)| b);
        tracing::info!(dst, src, dst_bytes = bytes(dst), src_bytes = bytes(src), copies = n, "texture-region copies refused for their format pair");
    }
    n
}

/// The copies refused for their formats so far, by (destination, source) host format,
/// most first.
#[must_use]
pub fn refused_pairs() -> Vec<((u32, u32), u64)> {
    let g = REFUSED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut v: Vec<_> = g.iter().flat_map(|m| m.iter().map(|(&k, &n)| (k, n))).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

#[cfg(test)]
mod tests {
    use vcs_formats::texture::{PipeConfig, TextureDesc};

    use super::*;

    fn texture(dimension: Dimension, width: u32, height: u32, depth: u32, mips: u32, format: u32, swizzle: Swizzle) -> Texture {
        let mut t = Texture::new(&TextureDesc { dimension, width, height, depth_or_array: depth, mips, format, samples: 1, swizzle }).expect("a layout");
        t.planes[0].layout.configure_xor(PipeConfig::Pipes32Packers8);
        t
    }

    /// The kernel's arithmetic puts every element of every subresource where the layout
    /// says, for linear, pattern and XOR modes, arrays, 3D textures, compressed formats
    /// and the mips of the tail.
    #[test]
    fn landings_place_each_element_where_the_layout_does() {
        let cases = [
            (Dimension::Tex2d, 64, 32, 1, 3, 28, Swizzle::LINEAR),
            (Dimension::Tex2d, 256, 128, 2, 0, 28, Swizzle::SW_4KB_S),
            (Dimension::Tex2d, 512, 512, 1, 0, 71, Swizzle::SW_64KB_S),
            (Dimension::Tex2d, 256, 256, 3, 0, 77, Swizzle::SW_64KB_S_X),
            (Dimension::Tex2d, 128, 96, 1, 0, 2, Swizzle::SW_4KB_S_X),
            (Dimension::Tex2d, 200, 100, 1, 0, 16, Swizzle::SW_64KB_R_X),
            (Dimension::Tex3d, 64, 64, 16, 0, 28, Swizzle::SW_64KB_S),
            (Dimension::Tex3d, 32, 32, 8, 2, 10, Swizzle::SW_64KB_D_X),
        ];
        for (dim, w, h, d, mips, format, swizzle) in cases {
            let t = texture(dim, w, h, d, mips, format, swizzle);
            let l = &t.planes[0].layout;
            let three_d = dim == Dimension::Tex3d;
            let slices = if three_d { 1 } else { d };
            for slice in 0..slices {
                for mip in 0..l.mips.len() as u32 {
                    let m = l.mips[mip as usize];
                    let depth = if three_d { m.depth } else { 1 };
                    let sub = slice * l.mips.len() as u32 + mip;
                    let rows = Rows { offset: 0, row_pitch: m.width * 16, depth_pitch: m.width * m.height * 16 };
                    let got = landing(0x1_0000, &t, sub, [0; 3], [m.width, m.height, depth], rows).unwrap_or_else(|e| panic!("{swizzle:?} {format}: {e}"));
                    assert_eq!(got.elements, m.width * m.height * depth);
                    assert!(got.span.end <= 0x1_0000 + l.size, "{swizzle:?} mip {mip}: the declared write stays in the texture");
                    for z in 0..depth {
                        for y in 0..m.height {
                            for x in 0..m.width {
                                let want = l.offset(mip, x, y, if three_d { z } else { slice }).expect("inside");
                                assert_eq!(tiled_offset(&got.words, x, y, z), want, "{swizzle:?} format {format} mip {mip} slice {slice} ({x}, {y}, {z})");
                                assert!(got.span.contains(Span::new(0x1_0000 + want, 0x1_0000 + want + 1)), "{swizzle:?} mip {mip}: the declared write holds it");
                            }
                        }
                    }
                }
            }
        }
    }

    /// A copy of one page into part of a large tiled mip declares written the pages its
    /// elements fall in, not the mip (#212): every element lies in a declared page, every
    /// declared page holds an element, and they are far less than the mip. A copy past
    /// [`WRITTEN_EXACT_MAX`] elements declares the whole span.
    #[test]
    fn a_landing_of_part_of_a_mip_declares_only_the_bytes_it_writes() {
        for swizzle in [Swizzle::SW_4KB_S, Swizzle::SW_64KB_S_X, Swizzle::LINEAR] {
            let t = texture(Dimension::Tex2d, 1024, 1024, 1, 1, 71, swizzle);
            let rows = Rows { offset: 0, row_pitch: 30 * 8, depth_pitch: 30 * 8 * 30 };
            let (base, at, size) = (0x40_0000u64, [36 * 4, 52 * 4, 0], [30u32, 30, 1]);
            let got = landing(base, &t, 0, at, size, rows).expect("a landing");
            let bytes: u64 = got.written.iter().map(|w| w.end - w.start).sum();
            assert!(bytes * 8 < got.span.end - got.span.start, "{swizzle:?}: far less than the mip");
            assert!(got.written.windows(2).all(|w| w[0].end < w[1].start), "{swizzle:?}: sorted, apart");
            assert!(got.written.iter().all(|w| got.span.contains(*w)), "{swizzle:?}: inside the mip");
            let l = &t.planes[0].layout;
            let mut pages = std::collections::BTreeSet::new();
            for y in 0..30 {
                for x in 0..30 {
                    let o = base + l.offset(0, 36 + x, 52 + y, 0).expect("inside");
                    assert!(got.written.iter().any(|w| w.contains(Span::new(o, o + 8))), "{swizzle:?} ({x}, {y}) declared");
                    pages.insert(o / WRITTEN_PAGE);
                }
            }
            let declared: u64 = got.written.iter().map(|w| w.end.div_ceil(WRITTEN_PAGE) - w.start / WRITTEN_PAGE).sum();
            assert_eq!(declared, pages.len() as u64, "{swizzle:?}: no page without a copied block");
        }
        let t = texture(Dimension::Tex2d, 2048, 2048, 1, 1, 28, Swizzle::SW_64KB_S_X);
        let rows = Rows { offset: 0, row_pitch: 2048 * 4, depth_pitch: 2048 * 2048 * 4 };
        let whole = landing(0, &t, 0, [0; 3], [2048, 2048, 1], rows).expect("a landing");
        assert!(whole.elements > WRITTEN_EXACT_MAX);
        assert_eq!(whole.written, vec![whole.span], "past the most, the whole span");
        assert!(whole.whole);
        let part = landing(0, &t, 0, [4, 0, 0], [2044, 2048, 1], rows).expect("a landing");
        assert!(!part.whole, "off the origin");
    }

    /// A copy into part of a compressed mip starts at its block and covers no more than
    /// the mip; 1- and 2-byte elements are refused.
    #[test]
    fn a_landing_takes_whole_blocks_inside_its_mip_and_whole_words() {
        let t = texture(Dimension::Tex2d, 64, 64, 1, 1, 71, Swizzle::SW_4KB_S);
        let rows = Rows { offset: 0, row_pitch: 256, depth_pitch: 256 * 16 };
        let got = landing(0, &t, 0, [8, 4, 0], [100, 100, 1], rows).expect("a landing");
        assert_eq!((got.words[5], got.words[6]), (2, 1), "elements are blocks");
        assert_eq!((got.words[2], got.words[3]), (14, 15), "cut to the mip");
        assert_eq!(landing(0, &t, 0, [2, 0, 0], [1, 1, 1], rows), Err("a copy off whole blocks"));
        let small = texture(Dimension::Tex2d, 64, 64, 1, 1, 61, Swizzle::SW_4KB_S);
        assert_eq!(landing(0, &small, 0, [0; 3], [1, 1, 1], rows), Err("elements smaller than a word"));
    }

    fn desc(format: u32, w: u64, h: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(format as i32),
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    /// Formats D3D12 does not copy between but of one element size copy through a buffer,
    /// element for element (texels into blocks and back); other sizes stay refused.
    #[test]
    fn copies_between_formats_of_one_element_size_go_through_a_buffer() {
        let (r32, rgba8, rg32, bc1, bc4, rgba16f) = (42, 28, 16, 71, 80, 10);
        // 4-byte texels of two families.
        let (dst_desc, src_desc) = (desc(rgba8, 64, 64), desc(r32, 64, 64));
        let (dst, src) = (CopySide::Texture(&dst_desc, 0), CopySide::Texture(&src_desc, 0));
        if super::super::texture_copy_ok(dst, [0; 3], src, None).is_ok() {
            // Castable on this table: the pair needs no buffer, but the buffer takes it too.
        }
        let plan = through(dst, [0; 3], src, None).expect("through a buffer");
        assert_eq!(plan.elements, [64, 64, 1]);
        assert_eq!(plan.src_rows.RowPitch, 256);
        assert_eq!(plan.bytes, 256 * 64);
        // 4 x 4 blocks of a BC4 texture (8 bytes each) as 4 x 4 texels of 64 bits, into
        // the middle of a 16-bit float texture: D3D12 reinterprets only one family
        // of 64-bit texels with blocks.
        let (bc, plain) = (desc(bc4, 16, 16), desc(rgba16f, 8, 8));
        let area = D3D12_BOX { left: 0, top: 0, front: 0, right: 16, bottom: 16, back: 1 };
        let plan = through(CopySide::Texture(&plain, 0), [2, 2, 0], CopySide::Texture(&bc, 0), Some(&area)).expect("blocks into texels");
        assert_eq!(plan.elements, [4, 4, 1]);
        assert_eq!((plan.src_rows.Width, plan.dst_rows.Width), (16, 4));
        assert_eq!(
            through(CopySide::Texture(&plain, 0), [6, 6, 0], CopySide::Texture(&bc, 0), Some(&area)).err(),
            Some("a texture-region copy to past its destination")
        );
        // Texels into a BC1 mip whose edge cuts its last block.
        let (bcd, texels) = (desc(bc1, 6, 6), desc(rg32, 2, 2));
        let plan = through(CopySide::Texture(&bcd, 0), [0; 3], CopySide::Texture(&texels, 0), None).expect("into an edge block");
        assert_eq!((plan.dst_rows.Width, plan.dst_rows.Height), (8, 8));
        // Other sizes.
        let (words4, words8) = (desc(rgba8, 8, 8), desc(rg32, 8, 8));
        assert_eq!(through(CopySide::Texture(&words4, 0), [0; 3], CopySide::Texture(&words8, 0), None).err(), Some("a texture-region copy between formats of other element sizes"));
        // Depth is not taken.
        let (depth, plain) = (desc(40, 8, 8), desc(r32, 8, 8));
        assert_eq!(through(CopySide::Texture(&plain, 0), [0; 3], CopySide::Texture(&depth, 0), None).err(), Some("a texture-region copy of a format with no layout"));
    }

    /// The depth plane of a depth-stencil texture goes through 32-bit typeless rows into a
    /// 32-bit typeless texture (a host depth texture), whole; its stencil plane and part
    /// of it do not.
    #[test]
    fn a_depth_plane_goes_through_32_bit_rows_whole() {
        let mut ds = desc(19, 8, 8);
        ds.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let r32 = desc(39, 8, 8);
        let plan = through(CopySide::Texture(&r32, 0), [0; 3], CopySide::Texture(&ds, 0), None).expect("the depth plane");
        assert_eq!((plan.src_rows.Format.0, plan.dst_rows.Format.0), (39, 39));
        assert_eq!((plan.src_rows.Width, plan.src_rows.Height, plan.elements), (8, 8, [8, 8, 1]));
        assert!(through(CopySide::Texture(&r32, 0), [0; 3], CopySide::Texture(&ds, 1), None).is_err(), "the stencil plane");
        let part = D3D12_BOX { left: 0, top: 0, front: 0, right: 4, bottom: 8, back: 1 };
        assert_eq!(through(CopySide::Texture(&r32, 0), [0; 3], CopySide::Texture(&ds, 0), Some(&part)).err(), Some("a texture-region copy of part of a depth-stencil subresource"));
        let wide = desc(39, 16, 8);
        assert_eq!(through(CopySide::Texture(&wide, 0), [0; 3], CopySide::Texture(&ds, 0), None).err(), Some("a texture-region copy of part of a depth-stencil subresource"), "into part of another size");
    }

    #[test]
    fn refused_pairs_are_counted_by_pair() {
        let before = refused_pairs().iter().find(|(k, _)| *k == (9999, 9998)).map_or(0, |p| p.1);
        refused_pair(9999, 9998);
        refused_pair(9999, 9998);
        let after = refused_pairs().iter().find(|(k, _)| *k == (9999, 9998)).map_or(0, |p| p.1);
        assert_eq!(after, before + 2);
    }
}
