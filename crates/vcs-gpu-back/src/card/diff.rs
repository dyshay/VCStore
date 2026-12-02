//! Finding what a submission changed **on the card** (`VCSTORE_CARD_DIFF`, read in
//! [`super::CardShared::new`]).
//!
//! Without it, every byte a submission may write is copied out twice (before and after
//! it) and compared on the CPU ([`super::differ`]). A write the graph cannot name declares
//! a whole buffer, often megabytes, of which a submission changes a few bytes: the copies
//! out cost the bus and the compare costs the CPU, many times a frame.
//!
//! With it, the copy before goes to a buffer on the card (the **baseline**); after the
//! submission a compute pass ([`SHADER`]) compares each 64-byte chunk of every write with
//! its baseline and appends only the chunks that differ, with a byte mask and their 64
//! bytes after it, to a buffer in CPU memory the card writes (the **records**). For each
//! chunk it did not change it writes a 64-bit hash of its bytes instead (an eighth of
//! them). What crosses the bus is what changed, and the hashes.
//!
//! The answer is the one the CPU compare gives: the bytes whose value after the
//! submission differs from their value after its uploads, byte by byte. The records hold
//! the bytes after the submission, so `read_back` of the bytes `changed` names is exact;
//! other bytes of a write are not read back (`CardMemory::read_back_is_whole` is false).
//!
//! `mem` also asks which bytes of a landed range equal the title's now
//! (`CardMemory::same_as`), to hold them fresh in a few inserts rather than one per
//! changed run (a submission can change a million runs of a byte or two in one buffer;
//! marked one by one, they cut the fresh map into a million pieces that the next
//! submission's copies walk). A changed chunk is compared byte by byte with its bytes in
//! the record; an unchanged chunk whole, by its hash ([`hash`]) against the title's bytes'
//! (a title store made while the card ran changes them); chunks cut by a piece's ends are
//! not compared (held not fresh: copied again when next used).
//!
//! This module is the layout and the decoding, which run on the CPU and are tested
//! there ([`emulate`] is the shader in Rust); the card side records the copies and the
//! dispatches.

use vcs_mem::Span;

/// Bytes a thread of the pass compares.
pub const CHUNK: u64 = 64;
/// Bytes of a record: piece, chunk, mask (low, high), then the chunk's 64 bytes.
pub const RECORD: u64 = 80;
/// Bytes of a chunk's hash.
pub const HASH: u64 = 8;
/// Bytes before the hashes: the record count, then padding.
pub const HEADER: u64 = 16;
/// Pieces are compared from their start rounded down to this (the root views' and
/// `Load4`'s alignment), and their baseline slots are aligned to it.
pub const ALIGN: u64 = 16;
/// Thread groups of one dispatch at most (the runtime's limit per dimension).
pub const MAX_GROUPS: u64 = 65_535;
/// Threads of a group ([`SHADER`]'s `numthreads`).
pub const GROUP: u64 = 64;

/// The pass. Root parameters: 6 constants (`lead`: bytes before the piece's first byte
/// from where it is read; `total`: `lead` plus its length; `piece`: its index; `chunk0`:
/// the dispatch's first chunk; `hslot`: the piece's first chunk among the hashes; `rec0`:
/// where the records start), the card's bytes from the piece's aligned start (root view),
/// the baseline at its slot (root view), the records (root view).
pub const SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer K : register(b0) { uint lead; uint total; uint piece; uint chunk0; uint hslot; uint rec0; };
ByteAddressBuffer card : register(t0);
ByteAddressBuffer base : register(t1);
RWByteAddressBuffer records : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 t : SV_DispatchThreadID) {
    uint c = chunk0 + t.x;
    uint start = c * 64;
    if (start >= total) return;
    uint4 v[4];
    uint lo = 0;
    uint hi = 0;
    uint ha = 0x9E3779B9u;
    uint hb = 0x7F4A7C15u;
    [unroll] for (uint q = 0; q < 4; q++) {
        uint at = start + q * 16;
        uint4 a = uint4(0, 0, 0, 0);
        uint4 b = uint4(0, 0, 0, 0);
        if (at < total) {
            a = card.Load4(at);
            b = base.Load4(at);
        }
        v[q] = a;
        uint4 d = a ^ b;
        [unroll] for (uint w = 0; w < 4; w++) {
            uint m = 0;
            [unroll] for (uint k = 0; k < 4; k++) {
                uint byteAt = at + w * 4 + k;
                if (((d[w] >> (k * 8)) & 0xff) != 0 && byteAt >= lead && byteAt < total) m |= 1u << k;
            }
            uint bit = (q * 4 + w) * 4;
            if (bit < 32) lo |= m << bit; else hi |= m << (bit - 32);
            uint x = a[w];
            ha = (ha ^ x) * 0x01000193u;
            uint s = hb + x * 0xCC9E2D51u;
            hb = ((s << 13) | (s >> 19)) * 5u + 0xE6546B64u;
        }
    }
    if ((lo | hi) == 0) {
        ha ^= hb >> 16;
        hb ^= ha * 0x85EBCA6Bu;
        records.Store2(16 + (hslot + c) * 8, uint2(ha, hb));
        return;
    }
    uint slot;
    records.InterlockedAdd(0, 1, slot);
    uint r = rec0 + slot * 80;
    records.Store4(r, uint4(piece, c, lo, hi));
    [unroll] for (uint s4 = 0; s4 < 4; s4++) records.Store4(r + 16 + s4 * 16, v[s4]);
}
"#;

/// [`SHADER`]'s hash of a chunk's 64 bytes.
#[must_use]
pub fn hash(bytes: &[u8]) -> u64 {
    let (mut a, mut b) = (0x9E37_79B9u32, 0x7F4A_7C15u32);
    for w in bytes.as_chunks::<4>().0 {
        let x = u32::from_le_bytes(*w);
        a = (a ^ x).wrapping_mul(0x0100_0193);
        b = b.wrapping_add(x.wrapping_mul(0xCC9E_2D51)).rotate_left(13).wrapping_mul(5).wrapping_add(0xE654_6B64);
    }
    a ^= b >> 16;
    b ^= a.wrapping_mul(0x85EB_CA6B);
    u64::from(a) | (u64::from(b) << 32)
}

/// A run of a write the card holds in a row: compared by the dispatches of one piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// The write (target) it belongs to, by index.
    pub target: usize,
    /// Its offset in the write.
    pub within: u64,
    /// Its bytes.
    pub n: u64,
    /// Its offset in the window buffer.
    pub off: u64,
    /// Where its baseline lies in the baseline buffer (a multiple of [`ALIGN`]).
    pub slot: u64,
    /// Its first chunk among the hashes.
    pub hslot: u64,
}

impl Piece {
    /// Bytes from the aligned start to the piece's first byte.
    #[must_use]
    pub const fn lead(&self) -> u64 {
        self.off % ALIGN
    }

    /// The window offset it is read from (aligned down).
    #[must_use]
    pub const fn first(&self) -> u64 {
        self.off - self.lead()
    }

    /// Bytes from [`first`](Self::first) to its end.
    #[must_use]
    pub const fn total(&self) -> u64 {
        self.lead() + self.n
    }

    /// Bytes copied to its baseline (the aligned range: the bytes before and after it
    /// lie in its first and last 64 KiB tiles, so on the card, and are masked out).
    #[must_use]
    pub const fn copied(&self) -> u64 {
        self.total().next_multiple_of(ALIGN)
    }

    /// Chunks compared.
    #[must_use]
    pub const fn chunks(&self) -> u64 {
        self.total().div_ceil(CHUNK)
    }
}

/// Where a submission's pieces go: their baselines, their hashes and records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub pieces: Vec<Piece>,
    /// Bytes of the baseline.
    pub base: u64,
    /// Chunks of all pieces (one hash each).
    pub chunks: u64,
}

impl Layout {
    /// Where the records start.
    #[must_use]
    pub const fn records_at(&self) -> u64 {
        HEADER + self.chunks * HASH
    }

    /// Bytes of the records buffer: room for every chunk, so it never overflows.
    #[must_use]
    pub const fn room(&self) -> u64 {
        self.records_at() + self.chunks * RECORD
    }
}

/// The layout of a submission's writes' pieces (target index, offset in the target,
/// length, window offset).
#[must_use]
pub fn layout(runs: impl IntoIterator<Item = (usize, u64, u64, u64)>) -> Layout {
    let mut pieces = Vec::new();
    let (mut slot, mut chunks) = (0, 0);
    for (target, within, n, off) in runs {
        if n == 0 {
            continue;
        }
        let p = Piece { target, within, n, off, slot, hslot: chunks };
        slot += p.copied();
        chunks += p.chunks();
        pieces.push(p);
    }
    Layout { pieces, base: slot, chunks }
}

/// A changed chunk, as a write's bytes `[start, start + len)`: those of `mask`'s bits
/// changed, and the card's bytes after the submission for all of them are at `data`
/// onwards in the records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub start: u64,
    pub len: u64,
    pub mask: u64,
    pub data: usize,
}

/// Why records cannot be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bad {
    /// More records than room for them.
    Count,
    /// A record names a piece or a chunk that is not there.
    Record,
}

/// The records' count.
#[must_use]
pub fn count(records: &[u8]) -> u64 {
    records.get(..4).map_or(0, |b| u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
}

/// The changed chunks of each of `targets` writes, sorted by start, from `records`.
pub fn decode(records: &[u8], layout: &Layout, targets: usize) -> Result<Vec<Vec<Chunk>>, Bad> {
    let n = count(records);
    let at = layout.records_at();
    if at + n * RECORD > records.len() as u64 || n > layout.chunks {
        return Err(Bad::Count);
    }
    let word = |at: usize| u32::from_le_bytes([records[at], records[at + 1], records[at + 2], records[at + 3]]);
    let mut out: Vec<Vec<Chunk>> = vec![Vec::new(); targets];
    for i in 0..n as usize {
        let r = (at + i as u64 * RECORD) as usize;
        let (p, c) = (word(r) as usize, u64::from(word(r + 4)));
        let piece = layout.pieces.get(p).ok_or(Bad::Record)?;
        if c >= piece.chunks() || piece.target >= targets {
            return Err(Bad::Record);
        }
        let mut mask = u64::from(word(r + 8)) | (u64::from(word(r + 12)) << 32);
        let mut data = r + 16;
        let lead = piece.lead();
        let (start, mut len) = if c == 0 {
            // The bytes before the piece are never marked; dropped from the chunk.
            mask >>= lead;
            data += lead as usize;
            (piece.within, CHUNK - lead)
        } else {
            (piece.within + c * CHUNK - lead, CHUNK)
        };
        // Nor are those past it (kept off here too).
        len = len.min(piece.within + piece.n - start);
        if len < 64 {
            mask &= (1u64 << len) - 1;
        }
        out[piece.target].push(Chunk { start, len, mask, data });
    }
    for t in &mut out {
        t.sort_unstable_by_key(|c| c.start);
    }
    Ok(out)
}

/// The runs of set bits of `mask` as (first bit, end bit).
fn bit_runs(mut mask: u64) -> impl Iterator<Item = (u64, u64)> {
    let mut base = 0;
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let skip = u64::from(mask.trailing_zeros());
        mask >>= skip;
        let ones = u64::from(mask.trailing_ones());
        let run = (base + skip, base + skip + ones);
        mask = if ones >= 64 { 0 } else { mask >> ones };
        base += skip + ones;
        Some(run)
    })
}

/// The chunks of `chunks` (sorted) that may hold bytes of `from`.
fn overlapping(chunks: &[Chunk], from: Span) -> &[Chunk] {
    let lo = chunks.partition_point(|c| c.start + CHUNK <= from.start);
    let hi = lo + chunks[lo..].partition_point(|c| c.start < from.end);
    &chunks[lo..hi]
}

/// The changed bytes of `from` (offsets in the write), as sorted, merged runs.
#[must_use]
pub fn runs(chunks: &[Chunk], from: Span) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::new();
    for c in overlapping(chunks, from) {
        for (a, b) in bit_runs(c.mask) {
            let Some(s) = Span::new(c.start + a, c.start + b).intersect(from) else { continue };
            push(&mut out, s);
        }
    }
    out
}

fn push(out: &mut Vec<Span>, s: Span) {
    match out.last_mut() {
        Some(last) if last.end == s.start => last.end = s.end,
        _ => out.push(s),
    }
}

/// Writes into `out` (the bytes of `from`, offsets in the write) the changed bytes'
/// values from `records`; the other bytes are left as they are.
pub fn fill(chunks: &[Chunk], records: &[u8], from: Span, out: &mut [u8]) {
    for c in overlapping(chunks, from) {
        for (a, b) in bit_runs(c.mask) {
            let Some(s) = Span::new(c.start + a, c.start + b).intersect(from) else { continue };
            let src = c.data + (s.start - c.start) as usize;
            let dst = (s.start - from.start) as usize;
            let n = s.len() as usize;
            out[dst..dst + n].copy_from_slice(&records[src..src + n]);
        }
    }
}

/// The parts of `from` (offsets in write `target`) where the card's bytes after the
/// submission are known to equal `title` (the title's bytes of `from` now), sorted and
/// merged: in changed chunks byte by byte, in whole unchanged chunks by their hash.
/// Bytes of chunks cut by a piece's ends, of chunks not wholly in `from`, and bytes the
/// card does not hold are left out.
#[must_use]
pub fn same(layout: &Layout, target: usize, chunks: &[Chunk], records: &[u8], from: Span, title: &[u8]) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::new();
    let t = |x: u64| title[(x - from.start) as usize];
    for p in layout.pieces.iter().filter(|p| p.target == target) {
        let Some(part) = Span::new(p.within, p.within + p.n).intersect(from) else { continue };
        let lead = p.lead();
        // Chunk `c` holds the write's bytes from `p.within + 64 c - lead`.
        let first = (part.start - p.within + lead) / CHUNK;
        let last = (part.end - 1 - p.within + lead) / CHUNK;
        for c in first..=last {
            let lo = (p.within + c * CHUNK).saturating_sub(lead).max(p.within);
            let hi = (p.within + (c + 1) * CHUNK - lead).min(p.within + p.n);
            let Some(mine) = Span::new(lo, hi).intersect(from) else { continue };
            let i = chunks.partition_point(|k| k.start < lo);
            if let Some(k) = chunks.get(i).filter(|k| k.start == lo) {
                // Changed: the card's bytes are in the record.
                let mut x = mine.start;
                while x < mine.end {
                    if records[k.data + (x - k.start) as usize] == t(x) {
                        let s = x;
                        while x < mine.end && records[k.data + (x - k.start) as usize] == t(x) {
                            x += 1;
                        }
                        push(&mut out, Span::new(s, x));
                    } else {
                        x += 1;
                    }
                }
            } else if (c > 0 || lead == 0) && hi - lo == CHUNK && mine == Span::new(lo, hi) {
                let at = (HEADER + (p.hslot + c) * HASH) as usize;
                let card = u64::from_le_bytes(records[at..at + 8].try_into().expect("8 bytes"));
                let mine_t = &title[(lo - from.start) as usize..(hi - from.start) as usize];
                if hash(mine_t) == card {
                    push(&mut out, mine);
                }
            }
        }
    }
    out
}

/// The pass in Rust, for tests: what `SHADER` writes into `records` (the layout's room)
/// for piece `index`, whose card bytes from its aligned start are `card` and baseline
/// `base` (both [`Piece::copied`] long), records appended in chunk order.
#[cfg(test)]
pub fn emulate(index: u32, p: &Piece, card: &[u8], base: &[u8], records: &mut [u8], records_at: u64) {
    let total = p.total() as usize;
    for c in 0..p.chunks() as usize {
        let mut mask = 0u64;
        let mut v = [0u8; 64];
        for (j, byte) in v.iter_mut().enumerate() {
            let at = c * 64 + j;
            // Whole 16-byte groups are loaded where they start before `total`.
            if (c * 64 + j / 16 * 16) < total {
                *byte = card[at];
                if card[at] != base[at] && at >= p.lead() as usize && at < total {
                    mask |= 1 << j;
                }
            }
        }
        if mask == 0 {
            let h = (HEADER + (p.hslot + c as u64) * HASH) as usize;
            records[h..h + 8].copy_from_slice(&hash(&v).to_le_bytes());
            continue;
        }
        let n = count(records);
        records[..4].copy_from_slice(&(n as u32 + 1).to_le_bytes());
        let r = (records_at + n * RECORD) as usize;
        records[r..r + 4].copy_from_slice(&index.to_le_bytes());
        records[r + 4..r + 8].copy_from_slice(&(c as u32).to_le_bytes());
        records[r + 8..r + 16].copy_from_slice(&mask.to_le_bytes());
        records[r + 16..r + 80].copy_from_slice(&v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(seed: u32, n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| (i.wrapping_mul(2_654_435_761) ^ seed).to_le_bytes()[1]).collect()
    }

    /// The card's bytes before and after over a whole window, the pieces of one write,
    /// and the records the pass would write.
    fn run(window_before: &[u8], window_after: &[u8], runs: &[(usize, u64, u64, u64)], targets: usize) -> (Layout, Vec<u8>, Vec<Vec<Chunk>>) {
        let layout = layout(runs.iter().copied());
        assert!(layout.base >= layout.pieces.iter().map(Piece::copied).sum::<u64>());
        let mut records = vec![0u8; layout.room() as usize];
        for (i, p) in layout.pieces.iter().enumerate() {
            let r = p.first() as usize..(p.first() + p.copied()) as usize;
            emulate(i as u32, p, &window_after[r.clone()], &window_before[r], &mut records, layout.records_at());
        }
        let chunks = decode(&records, &layout, targets).expect("records");
        (layout, records, chunks)
    }

    /// What `differ` finds over the same bytes, as spans of the write.
    fn cpu(before: &[u8], after: &[u8], within: u64, off: u64, n: u64) -> Vec<Span> {
        let r = off as usize..(off + n) as usize;
        super::super::differ(&before[r.clone()], &after[r])
            .into_iter()
            .map(|(a, b)| Span::new(within + a as u64, within + b as u64))
            .collect()
    }

    #[test]
    fn the_pass_finds_what_the_cpu_compare_finds_at_any_alignment() {
        let before = bytes(1, 4096);
        for (off, n) in [(0u64, 64u64), (3, 1), (5, 200), (17, 63), (64, 128), (1000, 1500), (4095, 1), (1, 4094)] {
            let mut after = before.clone();
            // Changes inside, on the edges and just outside the piece.
            for at in [off.saturating_sub(1), off, off + n / 2, off + n - 1, off + n] {
                if (at as usize) < after.len() {
                    after[at as usize] ^= 0x5a;
                }
            }
            let (_, records, chunks) = run(&before, &after, &[(0, 7, n, off)], 1);
            let whole = Span::new(7, 7 + n);
            assert_eq!(runs(&chunks[0], whole), cpu(&before, &after, 7, off, n), "piece at {off}, {n} bytes");
            // The values read back are the bytes after.
            let mut got = vec![0u8; n as usize];
            fill(&chunks[0], &records, whole, &mut got);
            for s in runs(&chunks[0], whole) {
                for b in s.start..s.end {
                    assert_eq!(got[(b - 7) as usize], after[(off + b - 7) as usize]);
                }
            }
        }
    }

    #[test]
    fn nothing_changed_is_no_record() {
        let before = bytes(2, 1024);
        let (_, records, chunks) = run(&before, &before, &[(0, 0, 1000, 12)], 1);
        assert_eq!(count(&records), 0);
        assert!(chunks[0].is_empty());
    }

    #[test]
    fn pieces_of_several_writes_and_parts_asked_for() {
        let before = bytes(3, 8192);
        let mut after = before.clone();
        for at in [100usize, 101, 102, 300, 2050, 2051, 6000, 6100] {
            after[at] = after[at].wrapping_add(1);
        }
        // Write 0 in two pieces (window 64..1064 then 2000..2100), write 1 at 5990..6200.
        let pieces = [(0, 0, 1000, 64), (0, 1000, 100, 2000), (1, 0, 210, 5990)];
        let (_, records, chunks) = run(&before, &after, &pieces, 2);
        assert_eq!(
            runs(&chunks[0], Span::new(0, 1100)),
            vec![Span::new(36, 39), Span::new(236, 237), Span::new(1050, 1052)]
        );
        assert_eq!(runs(&chunks[1], Span::new(0, 210)), vec![Span::new(10, 11), Span::new(110, 111)]);
        // Part of a run, and a part with nothing changed.
        assert_eq!(runs(&chunks[0], Span::new(37, 1051)), vec![Span::new(37, 39), Span::new(236, 237), Span::new(1050, 1051)]);
        assert!(runs(&chunks[0], Span::new(500, 900)).is_empty());
        let mut got = vec![0xeeu8; 3];
        fill(&chunks[0], &records, Span::new(36, 39), &mut got);
        assert_eq!(got, after[100..103]);
    }

    /// The title's bytes now, against the card's after the submission: equal where the
    /// card changed bytes the title did not store to since, and in whole unchanged chunks
    /// the title left alone; not where the title stored (changed chunk or not), nor in
    /// chunks cut by the piece's ends.
    #[test]
    fn same_tells_the_bytes_the_title_and_the_card_agree_on() {
        let before = bytes(4, 4096);
        let mut after = before.clone();
        // The card changes window bytes 200 and 1000..1004.
        after[200] ^= 1;
        for b in &mut after[1000..1004] {
            *b ^= 0xff;
        }
        // One write: window 3..3003 (lead 3), as write bytes 0..3000.
        let (lay, records, chunks) = run(&before, &after, &[(0, 0, 3000, 3)], 1);
        let w = |x: usize| x - 3;
        // The title after landing what changed, then a store while the card ran: at write
        // byte 600 (an unchanged chunk) and next to the card's change at window 1002 (a
        // changed chunk, its byte the card changed too: the card's lands over it... here
        // the title's value is compared as it is).
        let mut title: Vec<u8> = after[3..3003].to_vec();
        title[600] ^= 0x10;
        title[w(1003)] ^= 0x01;
        let from = Span::new(0, 3000);
        let got = same(&lay, 0, &chunks[0], &records, from, &title);
        let fresh = |x: u64| got.iter().any(|s| s.start <= x && x < s.end);
        // The first chunk is cut by the lead: not compared.
        assert!(!fresh(0) && !fresh(60));
        // Its changed chunk (window 192..256): compared byte by byte.
        assert!(fresh(w(200) as u64) && fresh(w(201) as u64));
        // The unchanged chunk holding the title's store: out, whole.
        let c600 = (600 + 3) / 64 * 64 - 3;
        assert!(!fresh(c600 as u64) && !fresh(600) && !fresh(c600 as u64 + 63));
        assert!(fresh(c600 as u64 + 64), "the next chunk, unchanged and untouched");
        // The changed chunk with the store: every byte but the stored one.
        assert!(fresh(w(1000) as u64) && fresh(w(1002) as u64) && !fresh(w(1003) as u64) && fresh(w(1004) as u64));
        // The last chunk is cut by the piece's end: not compared.
        assert!(!fresh(2999));
        // Every byte said equal is.
        for s in &got {
            for x in s.start..s.end {
                assert_eq!(title[x as usize], after[x as usize + 3], "byte {x}");
            }
        }
    }

    #[test]
    fn records_out_of_their_room_are_refused() {
        let lay = layout([(0, 0, 64, 0)]);
        let mut records = vec![0u8; lay.room() as usize];
        records[0] = 2;
        assert_eq!(decode(&records, &lay, 1), Err(Bad::Count));
        records[0] = 1;
        records[lay.records_at() as usize] = 1;
        assert_eq!(decode(&records, &lay, 1), Err(Bad::Record));
    }

    #[test]
    fn bit_runs_cover_the_mask() {
        assert_eq!(bit_runs(0b1011_0001).collect::<Vec<_>>(), vec![(0, 1), (4, 6), (7, 8)]);
        assert_eq!(bit_runs(u64::MAX).collect::<Vec<_>>(), vec![(0, 64)]);
        assert_eq!(bit_runs(1 << 63).collect::<Vec<_>>(), vec![(63, 64)]);
    }

    #[test]
    fn a_large_piece_takes_several_dispatches() {
        let lay = layout([(0, 0, 300 << 20, 0x1_0000)]);
        let groups = lay.pieces[0].chunks().div_ceil(GROUP);
        assert!(groups > MAX_GROUPS);
        assert_eq!(lay.base, 300 << 20);
        assert_eq!(lay.room(), HEADER + lay.chunks * (HASH + RECORD));
    }
}
