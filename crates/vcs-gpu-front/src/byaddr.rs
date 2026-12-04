//! A diagnostic count of the works whose programs reach title memory **by address**
//! (through the directory of the card's copies: the ray-tracing structure builder and
//! the programs that walk its structures), and of where they point.
//!
//! What such a program reads and stores at addresses it computes is named by no
//! submission; all it declares is what its root views name, and its root read-write
//! views' writes stay on the card ([`crate::encode::KEPT_ON_CARD`]). To see which title
//! memory that leaves different on the card, each recorded work notes, by 16 MiB of title
//! addresses ([`BUCKET`]): its root read-write views, and the title addresses its root
//! constants hold ([`pointer`]). The run's 5-second line prints the counts
//! ([`take`]); they go to the run's log only, never to the repository.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::PoisonError;

/// Title addresses are counted by this many bytes.
pub const BUCKET: u64 = 16 << 20;
/// Buckets printed of each kind (the most used first): enough for every range a run
/// showed so far, so that a range used rarely is not left out of the comparison with
/// the check's findings.
const SHOWN: usize = 64;

/// What was noted since the counts were last taken.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Noted {
    /// Recorded works of programs that reach title memory by address.
    pub works: u64,
    /// Of them: works whose writes through root views land (a structure's size output).
    pub size_outputs: u64,
    /// Root read-write views, by bucket (the bucket's first address).
    pub roots: BTreeMap<u64, u64>,
    /// Title addresses held in root constants, by bucket.
    pub pointers: BTreeMap<u64, u64>,
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

/// The title address two consecutive dwords of root constants hold, if they look like
/// one: 40 bits, at or above 4 GiB and below 128 GiB (the console's graphics addresses a
/// structure lies at), which is what [`crate::encode::is_size_output`] goes by.
#[must_use]
pub const fn pointer(lo: u32, hi: u32) -> Option<u64> {
    if hi >= 1 && hi < 0x20 { Some((hi as u64) << 32 | lo as u64) } else { None }
}

/// The title addresses root constants hold: of each argument (its values from its first
/// dword), every aligned pair of dwords that looks like one ([`pointer`]).
#[must_use]
pub fn pointers(constants: &[&[u32]]) -> Vec<u64> {
    constants.iter().flat_map(|c| c.as_chunks::<2>().0.iter().filter_map(|&[lo, hi]| pointer(lo, hi))).collect()
}

/// Notes a recorded work of a program that reaches title memory by address: its root
/// read-write views (`roots`), the title addresses in its root constants (`pointers`),
/// and whether it is a size output.
pub fn note(roots: &[u64], pointers: &[u64], size_output: bool) {
    let mut noted = NOTED.lock().unwrap_or_else(PoisonError::into_inner);
    let n = noted.get_or_insert_with(Noted::default);
    n.works += 1;
    n.size_outputs += u64::from(size_output);
    for &a in roots {
        *n.roots.entry(a / BUCKET * BUCKET).or_default() += 1;
    }
    for &a in pointers {
        *n.pointers.entry(a / BUCKET * BUCKET).or_default() += 1;
    }
}

/// What was noted since the last call (`None`: nothing).
#[must_use]
pub fn take() -> Option<Noted> {
    NOTED.lock().unwrap_or_else(PoisonError::into_inner).take()
}

fn most(f: &mut std::fmt::Formatter<'_>, by: &BTreeMap<u64, u64>) -> std::fmt::Result {
    let mut v: Vec<(u64, u64)> = by.iter().map(|(&a, &n)| (a, n)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    write!(f, "{} in {} ranges of 16 MiB", v.iter().map(|e| e.1).sum::<u64>(), v.len())?;
    for (i, (a, n)) in v.iter().take(SHOWN).enumerate() {
        write!(f, "{} {a:#x} x{n}", if i == 0 { ":" } else { "," })?;
    }
    if v.len() > SHOWN {
        write!(f, ", and {} more", v.len() - SHOWN)?;
    }
    Ok(())
}

impl std::fmt::Display for Noted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} works ({} size outputs); root read-write views ", self.works, self.size_outputs)?;
        most(f, &self.roots)?;
        write!(f, "; title addresses in root constants ")?;
        most(f, &self.pointers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_constants_that_hold_a_title_address_are_told_apart() {
        assert_eq!(pointer(0x1234_5000, 0x5), Some(0x5_1234_5000));
        assert_eq!(pointer(0x1234_5000, 0), None, "below 4 GiB: any small number");
        assert_eq!(pointer(0x1234_5000, 0x40), None, "past the title's graphics addresses");
        // Pairs are aligned from each argument's first dword; an odd dword is left.
        assert_eq!(pointers(&[&[0x10, 0x2, 7, 0, 0x20, 0x3, 9], &[1], &[0x30, 0x1f]]), [0x2_0000_0010, 0x3_0000_0020, 0x1f_0000_0030]);
    }

    /// The only test that touches the shared counts.
    #[test]
    fn works_are_noted_by_16_mib_of_title_addresses_and_taken_once() {
        let _ = take();
        note(&[0x5_0000_1000, 0x5_00ff_ffff, 0x5_0100_0000], &[0x6_0000_0000], false);
        note(&[0x5_0000_2000], &[], true);
        let n = take().expect("noted");
        assert_eq!((n.works, n.size_outputs), (2, 1));
        assert_eq!(n.roots, BTreeMap::from([(0x5_0000_0000, 3), (0x5_0100_0000, 1)]));
        assert_eq!(n.pointers, BTreeMap::from([(0x6_0000_0000, 1)]));
        let line = n.to_string();
        assert!(line.starts_with("2 works (1 size outputs); root read-write views 4 in 2 ranges of 16 MiB: 0x500000000 x3, 0x501000000 x1;"), "{line}");
        assert!(take().is_none(), "taken once");
    }
}
