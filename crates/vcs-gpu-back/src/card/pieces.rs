//! Finding what a submission changed **by 64 KiB pieces, on the card**
//! (`VCSTORE_CARD_PIECES`, read in [`super::CardShared::new`]).
//!
//! Without it, every byte a submission may write is copied out twice (before and after it)
//! and compared on the CPU ([`super::differ`]); a declared write is often a whole buffer
//! of which the card changes a few pieces, so most of what crosses the bus did not change.
//!
//! With it, each 64 KiB tile of the window buffer that holds bytes of a declared write is
//! a **piece**, and a compute pass ([`SHADER`]) hashes it (128 bits) before the submission
//! (after its uploads) and after it:
//!
//! - **Before.** The CPU gives, for each piece, the hash of the bytes it last saw there
//!   (the piece's bytes after an earlier submission brought it back; [`Known`] in the card
//!   side's state). Where the card's hash equals it, the CPU holds the bytes as they are
//!   before the submission: nothing is copied. Elsewhere (a miss: never brought back, or
//!   changed since by an upload or another submission) the pass copies the piece to a
//!   buffer on the card (the **baseline**), which does not cross the bus.
//! - **After.** The pass hashes the piece again. A piece whose hash did not change is not
//!   read back at all. A piece that changed is written to CPU memory (the **results**),
//!   with its baseline next to it on a miss.
//!
//! The CPU then compares the changed pieces' bytes before and after as without it: the
//! same bytes land. What crosses the bus is 64 bytes a piece plus the pieces that changed
//! (twice on a miss), and the CPU compares only those. A piece brought back is remembered
//! for the next submission's "before" (bounded: [`super::KNOWN_MAX`]); the card's hash
//! checks it every time, so a stale memory costs a baseline copy on the card, never a
//! wrong landing.
//!
//! Unchanged pieces are not read back: `read_back` gives only the changed bytes
//! (`CardMemory::read_back_is_whole` is false), and `same_as` vouches for the bytes of
//! changed pieces and of unchanged pieces the CPU holds.
//!
//! This module is the layout, the decoding and the compare, which run on the CPU and are
//! tested there ([`emulate`] is the shader in Rust); the card side records the dispatches.

use std::sync::Arc;

use super::{TILE, differ};

/// Bytes of a piece's record at the head of the results: (CPU) its offset in its region,
/// whether a hash is known, the known hash; (card) missed, changed, hash before, hash
/// after.
pub const META: u64 = 64;
/// A dispatch's root view reaches its pieces from a region start, a multiple of this:
/// offsets fit 32 bits.
pub const REGION: u64 = 1 << 31;
/// Pieces of one pass at most: keeps the results' offsets in 32 bits. A submission with
/// more is hashed in several batches ([`Layout::batches`]), each with its own results and
/// baseline.
pub const MAX: usize = 4096;
/// Pieces a submission may have in all (1 GiB of declared writes), else it is copied out
/// if that fits, or not brought back.
pub const MOST: usize = 4 * MAX;
/// A write of at least this many bytes is hashed by pieces whatever the switch says: all
/// of it is declared (a whole buffer a program may write anywhere in), and copying it out
/// twice a submission costs more than the pass ([`large`]).
pub const LARGE: u64 = 16 << 20;

/// Whether a submission that may write targets of `lens` bytes is hashed by pieces
/// whatever the switch says: one of them is `from` bytes or more ([`LARGE`]), or together
/// they are more than can be copied out (`copied_most`).
#[must_use]
pub fn large(lens: impl IntoIterator<Item = u64>, from: u64, copied_most: u64) -> bool {
    let mut all = 0u64;
    let mut one = false;
    for n in lens {
        one |= n >= from;
        all = all.saturating_add(n);
    }
    one || all > copied_most
}

/// Bytes a buffer of at least `size` bytes is made with, so one buffer serves many
/// submissions: the next power of two up to 64 MiB, the next multiple of 64 MiB above (a
/// power of two would double the hundreds of MiB a large write's results take).
#[must_use]
pub const fn rounded(size: u64) -> u64 {
    const STEP: u64 = 64 << 20;
    if size <= STEP { if size < TILE { TILE } else { size.next_power_of_two() } } else { size.next_multiple_of(STEP) }
}
/// Threads of a group (one group a piece), each hashing 256 bytes.
pub const GROUP: u64 = 256;

/// The pass. Root parameters: 4 constants (`mode`: 0 before, 1 after; `first`: the
/// region's first piece; `data`: where the slots start in the results), the window buffer
/// from the region's start (root view), the results (CPU memory, root view), the baseline
/// (root view).
pub const SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer K : register(b0) { uint mode; uint first; uint data; uint unused; };
ByteAddressBuffer card : register(t0);
RWByteAddressBuffer res : register(u0);
RWByteAddressBuffer base : register(u1);
groupshared uint4 part[256];
groupshared uint verdict;
uint rotl(uint v, uint r) { return (v << r) | (v >> (32 - r)); }
uint4 mix(uint4 h, uint x) {
    uint d = (h.w + x) * 0x9E3779B1u;
    return uint4((h.x ^ x) * 0x01000193u,
                 rotl(h.y + x * 0xCC9E2D51u, 13) * 5u + 0xE6546B64u,
                 rotl(h.z ^ (x * 0x27D4EB2Fu), 17) * 0x165667B1u,
                 d ^ (d >> 15));
}
uint4 mix4(uint4 h, uint4 v) { return mix(mix(mix(mix(h, v.x), v.y), v.z), v.w); }
[RootSignature(RS)]
[numthreads(256, 1, 1)]
void main(uint3 g : SV_GroupID, uint3 t : SV_GroupThreadID) {
    uint p = first + g.x;
    uint m = p * 64;
    uint at = res.Load(m) + t.x * 256;
    uint4 v[16];
    uint4 h = uint4(0x9E3779B9u, 0x7F4A7C15u, 0x85EBCA6Bu, 0xC2B2AE35u);
    [unroll] for (uint q = 0; q < 16; q++) {
        v[q] = card.Load4(at + q * 16);
        h = mix4(h, v[q]);
    }
    part[t.x] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t.x == 0) {
        uint4 H = uint4(0x9E3779B9u, 0x7F4A7C15u, 0x85EBCA6Bu, 0xC2B2AE35u);
        for (uint i = 0; i < 256; i++) H = mix4(H, part[i]);
        if (mode == 0) {
            res.Store4(m + 32, H);
            uint miss = (res.Load(m + 4) == 0 || any(res.Load4(m + 8) != H)) ? 1u : 0u;
            res.Store(m + 24, miss);
            verdict = miss;
        } else {
            res.Store4(m + 48, H);
            uint changed = any(res.Load4(m + 32) != H) ? 1u : 0u;
            res.Store(m + 28, changed);
            verdict = changed | (res.Load(m + 24) << 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint w = verdict;
    uint mine = p * 65536 + t.x * 256;
    if (mode == 0) {
        if (w != 0) {
            [unroll] for (uint q = 0; q < 16; q++) base.Store4(mine + q * 16, v[q]);
        }
    } else if ((w & 1) != 0) {
        uint slot = data + p * 131072 + t.x * 256;
        [unroll] for (uint q = 0; q < 16; q++) res.Store4(slot + q * 16, v[q]);
        if ((w & 2) != 0) {
            [unroll] for (uint q = 0; q < 16; q++) res.Store4(slot + 65536 + q * 16, base.Load4(mine + q * 16));
        }
    }
}
"#;

const SEED: [u32; 4] = [0x9E37_79B9, 0x7F4A_7C15, 0x85EB_CA6B, 0xC2B2_AE35];

fn mix(h: [u32; 4], x: u32) -> [u32; 4] {
    let d = h[3].wrapping_add(x).wrapping_mul(0x9E37_79B1);
    [
        (h[0] ^ x).wrapping_mul(0x0100_0193),
        h[1].wrapping_add(x.wrapping_mul(0xCC9E_2D51)).rotate_left(13).wrapping_mul(5).wrapping_add(0xE654_6B64),
        (h[2] ^ x.wrapping_mul(0x27D4_EB2F)).rotate_left(17).wrapping_mul(0x1656_67B1),
        d ^ (d >> 15),
    ]
}

/// [`SHADER`]'s hash of a piece's 64 KiB.
#[must_use]
pub fn hash(piece: &[u8]) -> [u32; 4] {
    let mut out = SEED;
    for part in piece.chunks(GROUP as usize) {
        let mut h = SEED;
        for w in part.as_chunks::<4>().0 {
            h = mix(h, u32::from_le_bytes(*w));
        }
        for x in h {
            out = mix(out, x);
        }
    }
    out
}

/// Pieces of one root view: the region's start (window offset), its first piece, how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub base: u64,
    pub first: u32,
    pub count: u32,
}

/// A submission's pieces: their window offsets (multiples of [`TILE`], sorted), by region.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub tiles: Vec<u64>,
    pub regions: Vec<Region>,
}

impl Layout {
    /// The pieces holding window bytes `runs` (offset, length).
    #[must_use]
    pub fn new(runs: impl IntoIterator<Item = (u64, u64)>) -> Self {
        let mut tiles: Vec<u64> = Vec::new();
        for (off, n) in runs {
            if n == 0 {
                continue;
            }
            tiles.extend((off / TILE..=(off + n - 1) / TILE).map(|t| t * TILE));
        }
        tiles.sort_unstable();
        tiles.dedup();
        Self::of(tiles)
    }

    /// The layout of pieces `tiles` (window offsets, sorted, each once).
    fn of(tiles: Vec<u64>) -> Self {
        let mut regions: Vec<Region> = Vec::new();
        for (i, &t) in tiles.iter().enumerate() {
            let base = t / REGION * REGION;
            match regions.last_mut() {
                Some(r) if r.base == base => r.count += 1,
                _ => regions.push(Region { base, first: i as u32, count: 1 }),
            }
        }
        Self { tiles, regions }
    }

    /// The pieces holding window bytes `runs` in layouts of at most `most` pieces, in the
    /// window's order: batch `k`'s pieces all lie before batch `k + 1`'s.
    #[must_use]
    pub fn batches(runs: impl IntoIterator<Item = (u64, u64)>, most: usize) -> Vec<Self> {
        Self::new(runs).tiles.chunks(most.max(1)).map(|c| Self::of(c.to_vec())).collect()
    }

    /// Pieces.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.tiles.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Where the slots start in the results.
    #[must_use]
    pub const fn data_at(&self) -> u64 {
        (self.tiles.len() as u64 * META).next_multiple_of(256)
    }

    /// Bytes of the results: the records, then two slots a piece (after, before).
    #[must_use]
    pub const fn room(&self) -> u64 {
        self.data_at() + self.tiles.len() as u64 * 2 * TILE
    }

    /// Bytes of the baseline.
    #[must_use]
    pub const fn base_bytes(&self) -> u64 {
        self.tiles.len() as u64 * TILE
    }

    /// The piece holding window offset `off`.
    #[must_use]
    pub fn index(&self, off: u64) -> Option<usize> {
        self.tiles.binary_search(&(off / TILE * TILE)).ok()
    }
}

fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn put(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Writes the CPU's half of each piece's record into `meta` (at least `data_at` bytes):
/// its offset in its region and the hash of the bytes the CPU holds for it, if any.
pub fn write_meta(meta: &mut [u8], layout: &Layout, known: &[Option<[u32; 4]>]) {
    for r in &layout.regions {
        for i in r.first as usize..(r.first + r.count) as usize {
            let m = i * META as usize;
            put(meta, m, (layout.tiles[i] - r.base) as u32);
            let k = known.get(i).copied().flatten();
            put(meta, m + 4, u32::from(k.is_some()));
            for (j, x) in k.unwrap_or_default().into_iter().enumerate() {
                put(meta, m + 8 + 4 * j, x);
            }
        }
    }
}

/// What the pass found for a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    /// Its hash before differed from the one the CPU knew (or none was): its baseline was
    /// taken on the card, and comes back with it if it changed.
    pub missed: bool,
    /// Its hash after differs from before: its bytes after are in the results.
    pub changed: bool,
    pub after: [u32; 4],
}

/// The pass's findings, from the results' records.
#[must_use]
pub fn decode(results: &[u8], layout: &Layout) -> Vec<State> {
    (0..layout.len())
        .map(|i| {
            let m = i * META as usize;
            State {
                missed: word(results, m + 24) != 0,
                changed: word(results, m + 28) != 0,
                after: [0, 1, 2, 3].map(|j| word(results, m + 48 + 4 * j)),
            }
        })
        .collect()
}

/// Bytes the pieces brought back: the records, and the changed pieces' slots.
#[must_use]
pub fn read_bytes(states: &[State]) -> u64 {
    states.iter().map(|s| META + if s.changed { TILE * (1 + u64::from(s.missed)) } else { 0 }).sum()
}

/// Piece `i`'s slot `k` (0: after, 1: before) in the results.
#[must_use]
pub fn slot<'a>(results: &'a [u8], layout: &Layout, i: usize, k: u64) -> &'a [u8] {
    let at = (layout.data_at() + (2 * i as u64 + k) * TILE) as usize;
    &results[at..at + TILE as usize]
}

/// A submission's pieces once the pass ran: the bytes of each before and after it, where
/// known.
pub struct View<'a> {
    pub layout: &'a Layout,
    pub states: &'a [State],
    pub results: &'a [u8],
    /// The bytes the CPU held for each piece when the pass was recorded.
    pub known: &'a [Option<Arc<[u8]>>],
}

impl View<'_> {
    /// Piece `i`'s bytes before the submission, if known here.
    fn before(&self, i: usize) -> Option<&[u8]> {
        let s = self.states[i];
        if s.missed {
            s.changed.then(|| slot(self.results, self.layout, i, 1))
        } else {
            self.known[i].as_deref()
        }
    }

    /// Piece `i`'s bytes after the submission, if known here.
    fn after(&self, i: usize) -> Option<&[u8]> {
        let s = self.states[i];
        if s.changed { Some(slot(self.results, self.layout, i, 0)) } else { self.before(i) }
    }

    /// Window bytes `[off, off + len)` cut at pieces: (offset from `off`, piece, its
    /// first and end byte in the piece).
    fn parts(&self, off: u64, len: u64) -> impl Iterator<Item = (u64, Option<usize>, usize, usize)> + '_ {
        let end = off + len;
        let mut at = off;
        std::iter::from_fn(move || {
            if at >= end {
                return None;
            }
            let tile = at / TILE * TILE;
            let stop = (tile + TILE).min(end);
            let part = (at - off, self.layout.index(tile), (at - tile) as usize, (stop - tile) as usize);
            at = stop;
            Some(part)
        })
    }

    /// The bytes of window `[off, off + len)` the submission changed, as (start, end) from
    /// `off`, sorted and merged.
    #[must_use]
    pub fn changed(&self, off: u64, len: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for (rel, i, lo, hi) in self.parts(off, len) {
            let Some(i) = i.filter(|&i| self.states[i].changed) else { continue };
            match (self.before(i), self.after(i)) {
                (Some(b), Some(a)) => {
                    for (x, y) in differ(&b[lo..hi], &a[lo..hi]) {
                        push(&mut out, (rel + x as u64, rel + y as u64));
                    }
                }
                // A hit with no bytes held cannot be (the pass misses where none is
                // known): all of it, to land the card's bytes rather than lose them.
                _ => push(&mut out, (rel, rel + (hi - lo) as u64)),
            }
        }
        out
    }

    /// The changed pieces' bytes of window `[off, off + len)`, before and after the
    /// submission, to `each(offset from off, before, after)`: the bytes [`changed`]
    /// names are exactly those where the two differ (all of a part without `before`).
    ///
    /// [`changed`]: Self::changed
    pub fn changed_parts(&self, off: u64, len: u64, each: &mut dyn FnMut(u64, Option<&[u8]>, &[u8])) {
        for (rel, i, lo, hi) in self.parts(off, len) {
            let Some(i) = i.filter(|&i| self.states[i].changed) else { continue };
            let after = slot(self.results, self.layout, i, 0);
            each(rel, self.before(i).map(|b| &b[lo..hi]), &after[lo..hi]);
        }
    }

    /// Writes into `out` (window `[off, off + out.len())`) the bytes after the submission
    /// of the pieces it changed; the other bytes are left as they are.
    pub fn fill(&self, off: u64, out: &mut [u8]) {
        for (rel, i, lo, hi) in self.parts(off, out.len() as u64) {
            let Some(i) = i.filter(|&i| self.states[i].changed) else { continue };
            let a = slot(self.results, self.layout, i, 0);
            out[rel as usize..rel as usize + (hi - lo)].copy_from_slice(&a[lo..hi]);
        }
    }

    /// The parts of window `[off, off + title.len())` where the card's bytes after the
    /// submission are known here and equal `title`, as (start, end) from `off`, sorted
    /// and merged. Unchanged pieces the CPU did not hold are left out.
    #[must_use]
    pub fn same(&self, off: u64, title: &[u8]) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for (rel, i, lo, hi) in self.parts(off, title.len() as u64) {
            let Some(card) = i.and_then(|i| self.after(i)) else { continue };
            let t = &title[rel as usize..rel as usize + (hi - lo)];
            let mut from = 0;
            for (x, y) in differ(&card[lo..hi], t) {
                if x > from {
                    push(&mut out, (rel + from as u64, rel + x as u64));
                }
                from = y;
            }
            if hi - lo > from {
                push(&mut out, (rel + from as u64, rel + (hi - lo) as u64));
            }
        }
        out
    }
}

/// A submission's pieces in batches ([`Layout::batches`]), once their passes ran: a
/// window byte is looked up in the batch whose pieces span it.
pub struct Views<'a>(pub Vec<View<'a>>);

impl Views<'_> {
    /// Window bytes `[off, off + len)` cut where the next batch's pieces start: (offset
    /// from `off`, batch, bytes).
    fn cut(&self, off: u64, len: u64) -> Vec<(u64, usize, u64)> {
        let first = |b: usize| self.0.get(b).and_then(|v| v.layout.tiles.first().copied());
        let end = off + len;
        let mut out = Vec::new();
        let mut at = off;
        let mut b = 0;
        while at < end && b < self.0.len() {
            while first(b + 1).is_some_and(|f| f <= at) {
                b += 1;
            }
            let stop = first(b + 1).map_or(end, |f| f.min(end));
            out.push((at - off, b, stop - at));
            at = stop;
        }
        out
    }

    /// [`View::changed`] over the batches.
    #[must_use]
    pub fn changed(&self, off: u64, len: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for (rel, b, n) in self.cut(off, len) {
            for (x, y) in self.0[b].changed(off + rel, n) {
                push(&mut out, (rel + x, rel + y));
            }
        }
        out
    }

    /// [`View::changed_parts`] over the batches.
    pub fn changed_parts(&self, off: u64, len: u64, each: &mut dyn FnMut(u64, Option<&[u8]>, &[u8])) {
        for (rel, b, n) in self.cut(off, len) {
            self.0[b].changed_parts(off + rel, n, &mut |x, before, after| each(rel + x, before, after));
        }
    }

    /// [`View::fill`] over the batches.
    pub fn fill(&self, off: u64, out: &mut [u8]) {
        for (rel, b, n) in self.cut(off, out.len() as u64) {
            self.0[b].fill(off + rel, &mut out[rel as usize..(rel + n) as usize]);
        }
    }

    /// [`View::same`] over the batches.
    #[must_use]
    pub fn same(&self, off: u64, title: &[u8]) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        for (rel, b, n) in self.cut(off, title.len() as u64) {
            for (x, y) in self.0[b].same(off + rel, &title[rel as usize..(rel + n) as usize]) {
                push(&mut out, (rel + x, rel + y));
            }
        }
        out
    }
}

fn push(out: &mut Vec<(u64, u64)>, s: (u64, u64)) {
    match out.last_mut() {
        Some(last) if last.1 == s.0 => last.1 = s.1,
        _ => out.push(s),
    }
}

/// The pass in Rust, for tests: what `SHADER` in `mode` writes into `results` (the
/// layout's room) and `base` (its baseline) over `window` (the window buffer's bytes from
/// offset 0).
#[cfg(test)]
pub fn emulate(mode: u32, layout: &Layout, window: &[u8], results: &mut [u8], base: &mut [u8]) {
    let t = TILE as usize;
    for (i, &off) in layout.tiles.iter().enumerate() {
        let m = i * META as usize;
        let piece = &window[off as usize..off as usize + t];
        let h = hash(piece);
        let at = |r: &[u8], k: usize| [0, 1, 2, 3].map(|j| word(r, m + k + 4 * j));
        if mode == 0 {
            let miss = word(results, m + 4) == 0 || at(results, 8) != h;
            for (j, x) in h.into_iter().enumerate() {
                put(results, m + 32 + 4 * j, x);
            }
            put(results, m + 24, u32::from(miss));
            if miss {
                base[i * t..(i + 1) * t].copy_from_slice(piece);
            }
        } else {
            for (j, x) in h.into_iter().enumerate() {
                put(results, m + 48 + 4 * j, x);
            }
            let changed = at(results, 32) != h;
            put(results, m + 28, u32::from(changed));
            if changed {
                let s = (layout.data_at() as usize) + 2 * i * t;
                results[s..s + t].copy_from_slice(piece);
                if word(results, m + 24) != 0 {
                    results[s + t..s + 2 * t].copy_from_slice(&base[i * t..(i + 1) * t]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(seed: u32, n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| (i.wrapping_mul(2_654_435_761) ^ seed).to_le_bytes()[2]).collect()
    }

    /// One submission over `before` → `after` with the CPU holding `known` (by piece):
    /// the layout, the results and the findings.
    fn run(before: &[u8], after: &[u8], runs: &[(u64, u64)], known: &[Option<Arc<[u8]>>]) -> (Layout, Vec<u8>, Vec<State>) {
        let layout = Layout::new(runs.iter().copied());
        let mut results = vec![0u8; layout.room() as usize];
        let mut base = vec![0u8; layout.base_bytes() as usize];
        let hashes: Vec<Option<[u32; 4]>> = known.iter().map(|k| k.as_deref().map(hash)).collect();
        write_meta(&mut results, &layout, &hashes);
        emulate(0, &layout, before, &mut results, &mut base);
        emulate(1, &layout, after, &mut results, &mut base);
        let states = decode(&results, &layout);
        (layout, results, states)
    }

    fn cpu(before: &[u8], after: &[u8], off: u64, n: u64) -> Vec<(u64, u64)> {
        let r = off as usize..(off + n) as usize;
        differ(&before[r.clone()], &after[r]).into_iter().map(|(a, b)| (a as u64, b as u64)).collect()
    }

    const T: usize = TILE as usize;

    /// A batch once its passes ran: its results, its findings, the bytes the CPU held.
    type Held = (Vec<u8>, Vec<State>, Vec<Option<Arc<[u8]>>>);

    #[test]
    fn only_changed_pieces_come_back_and_the_compare_matches_the_cpu() {
        let before = bytes(1, 6 * T);
        let mut after = before.clone();
        // Tiles 1, 4 and 5 change, 5 also past the declared run's end.
        for at in [T + 7, T + 8, 2 * T - 1, 5 * T - 1, 5 * T, 5 * T + 5] {
            after[at] ^= 0x5a;
        }
        let (off, n) = (T as u64 + 3, 4 * TILE);
        for known in [false, true] {
            let k: Vec<Option<Arc<[u8]>>> = (0..5)
                .map(|i| known.then(|| Arc::from(&before[(i + 1) * T..(i + 2) * T])))
                .collect();
            let (layout, results, states) = run(&before, &after, &[(off, n)], &k);
            assert_eq!(layout.tiles, (1..=5).map(|i| i * TILE).collect::<Vec<_>>());
            let changed: Vec<bool> = states.iter().map(|s| s.changed).collect();
            assert_eq!(changed, [true, false, false, true, true]);
            assert!(states.iter().all(|s| s.missed != known), "missed only where nothing was held");
            assert_eq!(read_bytes(&states), 5 * META + 3 * TILE * if known { 1 } else { 2 });
            let view = View { layout: &layout, states: &states, results: &results, known: &k };
            assert_eq!(view.changed(off, n), cpu(&before, &after, off, n), "held: {known}");
            let mut got = vec![0u8; n as usize];
            view.fill(off, &mut got);
            for (a, b) in view.changed(off, n) {
                assert_eq!(got[a as usize..b as usize], after[(off + a) as usize..(off + b) as usize]);
            }
            for (i, s) in states.iter().enumerate() {
                assert_eq!(s.after, hash(&after[layout.tiles[i] as usize..layout.tiles[i] as usize + T]));
            }
        }
    }

    #[test]
    fn a_stale_held_piece_is_a_miss_and_still_compares_right() {
        let before = bytes(2, 2 * T);
        let mut after = before.clone();
        after[100] ^= 1;
        // The CPU holds bytes the card no longer has (an upload changed them since).
        let mut stale = before[..T].to_vec();
        stale[5] ^= 0xff;
        let k = vec![Some(Arc::from(stale)), None];
        let (layout, results, states) = run(&before, &after, &[(0, 2 * TILE)], &k);
        assert!(states[0].missed && states[0].changed);
        assert!(states[1].missed && !states[1].changed);
        let view = View { layout: &layout, states: &states, results: &results, known: &k };
        assert_eq!(view.changed(0, 2 * TILE), vec![(100, 101)]);
    }

    #[test]
    fn same_vouches_for_held_and_changed_pieces_only() {
        let before = bytes(3, 3 * T);
        let mut after = before.clone();
        after[10] ^= 1;
        // Piece 0 changes; piece 1 held, unchanged; piece 2 neither.
        let k = vec![None, Some(Arc::from(&before[T..2 * T])), None];
        let (layout, results, states) = run(&before, &after, &[(0, 3 * TILE)], &k);
        let view = View { layout: &layout, states: &states, results: &results, known: &k };
        let mut title = after.clone();
        title[T + 9] ^= 0x10;
        let same = view.same(0, &title);
        assert_eq!(same, vec![(0, T as u64 + 9), (T as u64 + 10, 2 * TILE)]);
    }

    /// A write of more pieces than one pass takes is hashed in batches: together they
    /// find the bytes the CPU's compare finds, across the batches' edges, and bring back
    /// the same bytes.
    #[test]
    fn batches_find_together_what_one_compare_finds() {
        let before = bytes(5, 7 * T);
        let mut after = before.clone();
        // Changes inside pieces, and a run across the edge between two batches (pieces 2
        // and 3 with batches of two).
        for at in [T + 9, 3 * T - 2, 3 * T - 1, 3 * T, 3 * T + 1, 6 * T + 100] {
            after[at] ^= 0x33;
        }
        let (off, n) = (T as u64 + 5, 6 * TILE - 10);
        let layouts = Layout::batches([(off, n)], 2);
        assert_eq!(layouts.iter().map(Layout::len).collect::<Vec<_>>(), [2, 2, 2]);
        assert_eq!(layouts.iter().flat_map(|l| l.tiles.clone()).collect::<Vec<_>>(), Layout::new([(off, n)]).tiles);
        let held: Vec<Held> = layouts
            .iter()
            .map(|layout| {
                let mut results = vec![0u8; layout.room() as usize];
                let mut base = vec![0u8; layout.base_bytes() as usize];
                let known = vec![None; layout.len()];
                write_meta(&mut results, layout, &[]);
                emulate(0, layout, &before, &mut results, &mut base);
                emulate(1, layout, &after, &mut results, &mut base);
                let states = decode(&results, layout);
                (results, states, known)
            })
            .collect();
        let views = Views(
            layouts
                .iter()
                .zip(&held)
                .map(|(layout, (results, states, known))| View { layout, states, results, known })
                .collect(),
        );
        let want = cpu(&before, &after, off, n);
        assert_eq!(views.changed(off, n), want);
        assert!(want.contains(&(3 * TILE - 2 - off, 3 * TILE + 2 - off)), "one run across two batches: {want:?}");
        let mut got = vec![0u8; n as usize];
        views.fill(off, &mut got);
        for &(a, b) in &want {
            assert_eq!(got[a as usize..b as usize], after[(off + a) as usize..(off + b) as usize]);
        }
        // A part of it, starting in the second batch.
        let (o2, n2) = (3 * TILE - 1, TILE);
        assert_eq!(views.changed(o2, n2), cpu(&before, &after, o2, n2));
        // The title's bytes equal the card's but for one byte in the last batch.
        let mut title = after[off as usize..(off + n) as usize].to_vec();
        let odd = (6 * TILE + 100 - off) as usize;
        title[odd] ^= 1;
        let same = views.same(off, &title);
        assert!(same.iter().all(|&(a, b)| !(a as usize..b as usize).contains(&odd)));
        // Vouched for: the changed pieces (1, 2, 3 and 6), but for the odd byte.
        let vouched: u64 = same.iter().map(|(a, b)| b - a).sum();
        assert_eq!(vouched, 4 * TILE - 10 - 1);
    }

    /// Which submissions are hashed by pieces whatever the switch says, and how their
    /// buffers are sized.
    #[test]
    fn large_writes_go_by_pieces() {
        let most = 256 << 20;
        assert!(!large([4 << 20, 8 << 20], LARGE, most));
        assert!(large([4 << 20, LARGE], LARGE, most), "one large target");
        assert!(large(std::iter::repeat_n(15 << 20, 18), LARGE, most), "more than is copied out");
        assert!(!large([], LARGE, most));
        assert_eq!(rounded(1), TILE);
        assert_eq!(rounded(TILE + 1), 2 * TILE);
        assert_eq!(rounded(64 << 20), 64 << 20);
        assert_eq!(rounded((64 << 20) + 1), 128 << 20);
        assert_eq!(rounded(348 << 20), 384 << 20, "not 512 MiB");
        // A batch's results fit 32 bits of offsets.
        let full = Layout::new([(0, MAX as u64 * TILE)]);
        assert!(u32::try_from(full.room()).is_ok());
        assert_eq!(Layout::batches([(0, (MAX as u64 + 1) * TILE)], MAX).len(), 2);
    }

    #[test]
    fn regions_keep_offsets_in_32_bits() {
        let l = Layout::new([(REGION - TILE, 2 * TILE), (5 * REGION + 3, 1)]);
        assert_eq!(l.tiles, vec![REGION - TILE, REGION, 5 * REGION]);
        assert_eq!(
            l.regions,
            vec![
                Region { base: 0, first: 0, count: 1 },
                Region { base: REGION, first: 1, count: 1 },
                Region { base: 5 * REGION, first: 2, count: 1 },
            ]
        );
        let mut meta = vec![0u8; l.data_at() as usize];
        write_meta(&mut meta, &l, &[]);
        assert_eq!(word(&meta, 0), (REGION - TILE) as u32);
        assert_eq!(word(&meta, 64), 0);
        assert!(u32::try_from(l.room()).is_ok());
    }

    #[test]
    fn the_hash_sees_every_byte() {
        let a = bytes(4, T);
        for at in [0, 3, 255, 256, T / 2, T - 1] {
            let mut b = a.clone();
            b[at] ^= 0x80;
            assert_ne!(hash(&a), hash(&b), "byte {at}");
        }
    }
}
