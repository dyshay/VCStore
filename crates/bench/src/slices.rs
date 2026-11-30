//! Where the probe's constant-buffer slices lie in the region, and which of
//! them the CPU rewrites in a frame. Pure: no Windows calls.
//!
//! The region is cut into one bucket per draw; each draw's slice lies at a
//! 256-byte aligned offset inside its own bucket (a constant buffer view must
//! start on 256 bytes), so slices never overlap and the bytes rewritten in a
//! frame are exactly the sum of the rewritten slices' sizes.

use crate::rng::Rng;

/// Constant buffer views start on this boundary.
pub const CBV_ALIGN: u64 = 256;
/// Largest slice a draw reads (the shader reads at most 256 `float4`).
pub const MAX_SLICE: u32 = 4096;

/// One draw's constants: `size` bytes at `offset` in the region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    pub offset: u64,
    pub size: u32,
}

/// Why a layout cannot be made.
#[derive(Debug, PartialEq, Eq)]
pub enum LayoutError {
    NoDraws,
    /// Each draw's bucket must hold the largest slice.
    RegionTooSmall { region: u64, draws: usize, needed: u64 },
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoDraws => write!(f, "no draws"),
            Self::RegionTooSmall { region, draws, needed } => write!(
                f,
                "a {region}-byte region cannot hold {draws} slices of up to {MAX_SLICE} bytes (needs {needed})"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

/// `draws` slices of 256..=4096 bytes (multiples of 256), one per bucket of
/// `region`, from `seed`.
pub fn layout(region: u64, draws: usize, seed: u64) -> Result<Vec<Slice>, LayoutError> {
    if draws == 0 {
        return Err(LayoutError::NoDraws);
    }
    let bucket = (region / draws as u64) / CBV_ALIGN * CBV_ALIGN;
    if bucket < u64::from(MAX_SLICE) {
        return Err(LayoutError::RegionTooSmall {
            region,
            draws,
            needed: u64::from(MAX_SLICE) * draws as u64,
        });
    }
    let mut rng = Rng::new(seed);
    Ok((0..draws as u64)
        .map(|i| {
            let size = (1 + rng.below(u64::from(MAX_SLICE) / CBV_ALIGN)) * CBV_ALIGN;
            let room = (bucket - size) / CBV_ALIGN;
            let offset = i * bucket + rng.below(room + 1) * CBV_ALIGN;
            Slice { offset, size: size as u32 }
        })
        .collect())
}

/// How many of `draws` slices `percent` % rewrites (rounded, at least one
/// when `percent` > 0, at most all).
#[must_use]
pub fn changed_count(draws: usize, percent: f64) -> usize {
    if percent <= 0.0 || draws == 0 {
        return 0;
    }
    ((draws as f64 * percent / 100.0).round() as usize).clamp(1, draws)
}

/// Picks `count` distinct draw indices out of `draws` into `out`, sorted.
/// `scratch` is reused between frames (a partial Fisher-Yates shuffle).
pub fn pick_changed(draws: usize, count: usize, rng: &mut Rng, scratch: &mut Vec<u32>, out: &mut Vec<u32>) {
    let count = count.min(draws);
    if scratch.len() != draws {
        scratch.clear();
        scratch.extend(0..draws as u32);
    }
    for i in 0..count {
        let j = i + rng.below((draws - i) as u64) as usize;
        scratch.swap(i, j);
    }
    out.clear();
    out.extend_from_slice(&scratch[..count]);
    out.sort_unstable();
}

/// Bytes covered by the slices at `indices`.
#[must_use]
pub fn bytes_of(slices: &[Slice], indices: &[u32]) -> u64 {
    indices.iter().map(|&i| u64::from(slices[i as usize].size)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn slices_are_aligned_sized_and_inside_their_bucket() {
        let region = 128 * MB;
        let s = layout(region, 6000, 1).unwrap();
        assert_eq!(s.len(), 6000);
        let bucket = (region / 6000) / CBV_ALIGN * CBV_ALIGN;
        for (i, sl) in s.iter().enumerate() {
            assert_eq!(sl.offset % CBV_ALIGN, 0);
            assert_eq!(u64::from(sl.size) % CBV_ALIGN, 0);
            assert!((256..=4096).contains(&sl.size));
            assert!(sl.offset >= i as u64 * bucket);
            assert!(sl.offset + u64::from(sl.size) <= (i as u64 + 1) * bucket);
            assert!(sl.offset + u64::from(sl.size) <= region);
        }
        // Sizes and offsets vary; slices never overlap.
        assert!(s.iter().any(|x| x.size == 256) && s.iter().any(|x| x.size == 4096));
        assert!(s.windows(2).all(|w| w[0].offset + u64::from(w[0].size) <= w[1].offset));
    }

    #[test]
    fn layout_is_deterministic() {
        assert_eq!(layout(64 * MB, 100, 9).unwrap(), layout(64 * MB, 100, 9).unwrap());
        assert_ne!(layout(64 * MB, 100, 9).unwrap(), layout(64 * MB, 100, 10).unwrap());
    }

    #[test]
    fn layout_refuses_a_region_too_small() {
        assert_eq!(layout(MB, 0, 1), Err(LayoutError::NoDraws));
        assert!(matches!(layout(4096 * 10 - 1, 10, 1), Err(LayoutError::RegionTooSmall { .. })));
        assert!(layout(4096 * 10, 10, 1).is_ok());
    }

    #[test]
    fn changed_count_rounds_and_clamps() {
        assert_eq!(changed_count(6000, 5.0), 300);
        assert_eq!(changed_count(6000, 0.0), 0);
        assert_eq!(changed_count(10, 1.0), 1);
        assert_eq!(changed_count(10, 250.0), 10);
        assert_eq!(changed_count(0, 5.0), 0);
    }

    #[test]
    fn pick_changed_gives_distinct_sorted_indices_in_range() {
        let mut rng = Rng::new(3);
        let (mut scratch, mut out) = (Vec::new(), Vec::new());
        for count in [0, 1, 300, 6000] {
            pick_changed(6000, count, &mut rng, &mut scratch, &mut out);
            assert_eq!(out.len(), count);
            assert!(out.windows(2).all(|w| w[0] < w[1]));
            assert!(out.iter().all(|&i| i < 6000));
        }
        // Different frames pick different sets.
        pick_changed(6000, 300, &mut rng, &mut scratch, &mut out);
        let first = out.clone();
        pick_changed(6000, 300, &mut rng, &mut scratch, &mut out);
        assert_ne!(first, out);
    }

    #[test]
    fn bytes_of_sums_sizes() {
        let s = [
            Slice { offset: 0, size: 256 },
            Slice { offset: 4096, size: 1024 },
            Slice { offset: 8192, size: 4096 },
        ];
        assert_eq!(bytes_of(&s, &[0, 2]), 4352);
        assert_eq!(bytes_of(&s, &[]), 0);
    }
}
