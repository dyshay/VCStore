//! The heap's table of strides: one dword per slot of the host's view heap, which
//! translated shaders read when they pick a buffer view from the heap (or from a table)
//! by an index they compute (`vcs_shader`'s `emit::SLOT_STRIDES`, and
//! `emit::SLOT_TABLE_STRIDES` for tables: the same table).
//!
//! **Why.** The console's buffer descriptor holds its stride and the hardware multiplies
//! the element index by it; the program's code does not say it. On the host every buffer
//! view is raw (bytes), so the shader multiplies the index by the stride it reads here.
//! It also tells a buffer view from anything else (a nonzero word) and, for 16-bit typed
//! stores, whether the view's format is an integer one ([`VIEW_INTEGER`],
//! [`VIEW_SIGNED`]).
//!
//! **A dword** ([`word`]): the descriptor's stride in the low 24 bits, the view's
//! [`bias`] in the next 4 ([`VIEW_BIAS_SHIFT`]), with the integer bits of its format; 0
//! for a slot that holds no buffer view (an image, a null, a view that could not be
//! made).
//!
//! **The bias** (#188): a raw view starts on 16 bytes of its buffer, the console's
//! buffers on any byte. The host makes a buffer slot's raw view from the 16-byte line
//! holding the descriptor's address (`views`), and translated shaders add the bias, the
//! address's bytes past that line, to every byte offset they read or write through the
//! slot. 0 for a buffer on 16 bytes: those shaders read the same bytes as before. A buffer view of stride 0 (raw: its records count bytes)
//! takes [`RAW_STRIDE`] = 1, so it still reads as a buffer view: an access without an
//! index (every access to a raw buffer the console's compilers make: they address it by
//! byte offset) is exact; an access with an index through a stride-0 view would add the
//! index as bytes where the console adds nothing.
//!
//! **Kept current** ([`Strides`]): the heap writes the word of each slot as it places a
//! view or a null there; only the 4 KiB blocks that changed are given to the host's upload
//! ([`Strides::take`]), with a version that moves only when something changed.

use std::collections::BTreeSet;

use crate::decode::View;

/// Dwords of the table: heap indices are clamped to it (`emit::SLOT_STRIDES_COUNT`).
pub const STRIDE_SLOTS: u32 = 1 << 21;
/// The bits of a dword that hold the stride (`emit::VIEW_STRIDE_BITS`): the console's
/// strides take 14.
pub const VIEW_STRIDE_BITS: u32 = (1 << 24) - 1;
/// Where in a dword the view's [`bias`] is, 4 bits (`emit::VIEW_BIAS_SHIFT`).
pub const VIEW_BIAS_SHIFT: u32 = 24;
/// A typed buffer view of an integer format (`emit::VIEW_INTEGER`).
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed one (`emit::VIEW_SIGNED`).
pub const VIEW_SIGNED: u32 = 1 << 30;
/// The stride a raw buffer view (stride 0) is given (module documentation).
pub const RAW_STRIDE: u32 = 1;
/// Slots per block given to the upload (4 KiB of the table).
pub const BLOCK: u32 = 1024;

/// The table's dword for a slot holding `view` (module documentation).
#[must_use]
pub fn word(view: &View) -> u32 {
    let View::Buffer(b) = view else { return 0 };
    let stride = if b.stride == 0 { RAW_STRIDE } else { u32::from(b.stride) };
    stride | bias(b.address) << VIEW_BIAS_SHIFT | integer_bits(b.format)
}

/// The bytes a buffer at title address `address` starts past the 16-byte line holding
/// it: where its raw view starts before it (module documentation).
#[must_use]
pub const fn bias(address: u64) -> u32 {
    (address & 15) as u32
}

/// [`VIEW_INTEGER`] and [`VIEW_SIGNED`] for the GPU's buffer format number `format`:
/// each family's `UINT` and `SINT` (`formats::gpu`; `2_10_10_10_SINT` is the one after
/// its `UINT`).
#[must_use]
pub const fn integer_bits(format: u8) -> u32 {
    match format {
        5 | 11 | 18 | 20 | 27 | 54 | 60 | 62 | 69 | 72 | 75 => VIEW_INTEGER,
        6 | 12 | 19 | 21 | 28 | 55 | 61 | 63 | 70 | 73 | 76 => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// The table on the CPU, with the blocks changed since the last [`Strides::take`].
#[derive(Clone, Debug)]
pub struct Strides {
    words: Vec<u32>,
    dirty: BTreeSet<u32>,
    version: u64,
}

impl Default for Strides {
    fn default() -> Self {
        Self::new()
    }
}

impl Strides {
    /// Every slot 0, nothing to give.
    #[must_use]
    pub fn new() -> Self {
        Self { words: vec![0; STRIDE_SLOTS as usize], dirty: BTreeSet::new(), version: 0 }
    }

    /// Slot `slot` holds `word` (slots past the table are not read: ignored).
    pub fn set(&mut self, slot: u32, word: u32) {
        let Some(w) = self.words.get_mut(slot as usize) else { return };
        if *w != word {
            *w = word;
            self.dirty.insert(slot / BLOCK);
        }
    }

    /// The word of `slot`.
    #[must_use]
    pub fn get(&self, slot: u32) -> u32 {
        self.words.get(slot as usize).copied().unwrap_or(0)
    }

    /// Whether blocks changed since the last take.
    #[must_use]
    pub fn changed(&self) -> bool {
        !self.dirty.is_empty()
    }

    /// The runs of blocks changed since the last take, as (first slot, words), next
    /// blocks joined; the version moves if there were any.
    pub fn take(&mut self) -> Vec<(u32, Vec<u32>)> {
        let mut out: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut last: Option<u32> = None;
        for b in std::mem::take(&mut self.dirty) {
            let (lo, hi) = ((b * BLOCK) as usize, ((b + 1) * BLOCK) as usize);
            match out.last_mut() {
                Some(run) if last == Some(b - 1) => run.1.extend_from_slice(&self.words[lo..hi]),
                _ => out.push((b * BLOCK, self.words[lo..hi].to_vec())),
            }
            last = Some(b);
        }
        if !out.is_empty() {
            self.version += 1;
        }
        out
    }

    /// How many takes gave something.
    #[must_use]
    pub const fn version(&self) -> u64 {
        self.version
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{BufferView, Sel};

    fn buffer(stride: u16, format: u8) -> View {
        buffer_at(0x10_0000, stride, format)
    }

    fn buffer_at(address: u64, stride: u16, format: u8) -> View {
        View::Buffer(BufferView {
            address,
            stride,
            records: 64,
            swizzle: Sel::XYZW,
            format,
            index_stride: 0,
            add_tid: false,
            swizzle_enable: 0,
            oob_select: if stride == 0 { 3 } else { 0 },
        })
    }

    #[test]
    fn a_buffer_views_word_is_its_stride_with_its_formats_integer_bits() {
        assert_eq!(word(&buffer(16, 77)), 16, "RGBA32_FLOAT");
        assert_eq!(word(&buffer(8, 69)), 8 | VIEW_INTEGER, "RGBA16_UINT");
        assert_eq!(word(&buffer(2, 12)), 2 | VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(word(&buffer(4, 55)), 4 | VIEW_INTEGER | VIEW_SIGNED, "2_10_10_10_SINT");
        assert_eq!(word(&buffer(4, 13)), 4, "R16_FLOAT");
    }

    #[test]
    fn a_raw_view_still_reads_as_a_buffer_and_others_as_none() {
        // The shader tells a buffer view by a nonzero stride (the low 30 bits).
        assert_eq!(word(&buffer(0, 0)) & VIEW_STRIDE_BITS, RAW_STRIDE);
        assert_eq!(word(&View::Null), 0);
    }

    /// A buffer not on 16 bytes has its bias in bits 24 to 27, between its stride and
    /// its format's bits (#188); one on 16 bytes has none.
    #[test]
    fn a_buffer_views_word_holds_its_bias_from_the_16_byte_line() {
        let w = word(&buffer_at(0x10_0104, 12, 0));
        assert_eq!((w & VIEW_STRIDE_BITS, w >> VIEW_BIAS_SHIFT & 15), (12, 4));
        let w = word(&buffer_at(0x10_010d, 0, 69));
        assert_eq!(w & VIEW_STRIDE_BITS, RAW_STRIDE);
        assert_eq!(w >> VIEW_BIAS_SHIFT & 15, 13);
        assert_eq!(w & VIEW_INTEGER, VIEW_INTEGER, "the format's bits stay");
        assert_eq!(word(&buffer_at(0x10_0110, 16, 77)) >> VIEW_BIAS_SHIFT & 15, 0);
        // The largest stride the console's descriptor holds stays below the bias.
        assert_eq!(word(&buffer_at(0x10_0000, u16::MAX >> 2, 0)) & !VIEW_STRIDE_BITS, 0);
    }

    #[test]
    fn only_changed_blocks_are_given_and_the_version_moves_once_per_take() {
        let mut s = Strides::new();
        assert!(s.take().is_empty());
        assert_eq!(s.version(), 0);
        s.set(5, 16);
        s.set(5, 16);
        s.set(BLOCK + 1, 8);
        s.set(10 * BLOCK, 4);
        // The same word again marks nothing.
        s.set(3 * BLOCK, 0);
        assert!(s.changed());
        let t = s.take();
        assert_eq!(t.len(), 2, "blocks 0-1 joined, block 10 apart");
        assert_eq!((t[0].0, t[0].1.len() as u32), (0, 2 * BLOCK));
        assert_eq!(t[0].1[5], 16);
        assert_eq!(t[0].1[BLOCK as usize + 1], 8);
        assert_eq!((t[1].0, t[1].1[0]), (10 * BLOCK, 4));
        assert_eq!(s.version(), 1);
        assert!(!s.changed());
        assert!(s.take().is_empty());
        assert_eq!(s.version(), 1);
        // Past the table: ignored.
        s.set(STRIDE_SLOTS, 4);
        assert!(!s.changed());
        assert_eq!(s.get(5), 16);
    }
}
