//! Labels whose value is not known when they are submitted: set-bits, clear-bits and
//! add (read-modify-writes the title builds in raw packets) and timestamps.
//!
//! The console performs them on the GPU, at the label's point in its queue. The host
//! performs them on the CPU at the same point in order: when the label's queue passes
//! it (the lander), after the data its submission wrote has landed, on the value in
//! title memory then, as one atomic read-modify-write ([`TitleValues`]). A timestamp
//! reads the host's clock then ([`crate::Host::clock`]). Landing a value the card held
//! instead (bytes copied at submission and never changed on the card) would land a
//! stale value.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use vcs_graph::{LabelOp, TimeSource, Width, WriteLabel};

/// The value a late label leaves, from the value `before` it and a clock.
#[must_use]
pub fn perform(label: &WriteLabel, before: u64, clock: &dyn Fn(TimeSource) -> u64) -> u64 {
    match label.op {
        LabelOp::Timestamp(source) => label.width.cut(clock(source)),
        _ => label.apply(before).unwrap_or(before),
    }
}

/// Title memory as values: what performs late labels.
pub trait TitleValues: Send + Sync + 'static {
    /// Replaces the value at `addr` (`width` wide, aligned) with `f` of it, atomically
    /// with respect to the title's own atomic accesses; the new value, or `None` if the
    /// address cannot be reached.
    fn update(&self, addr: u64, width: Width, f: &mut dyn FnMut(u64) -> u64) -> Option<u64>;
}

/// Title memory in this process, at the title's own addresses (the HLE runs the title
/// in place).
pub struct InPlace(());

impl InPlace {
    /// # Safety
    ///
    /// Every label address given to [`TitleValues::update`] must be mapped, writable
    /// title memory aligned to the label's width, for as long as this value is used.
    #[must_use]
    pub const unsafe fn new() -> Self {
        Self(())
    }
}

impl TitleValues for InPlace {
    fn update(&self, addr: u64, width: Width, f: &mut dyn FnMut(u64) -> u64) -> Option<u64> {
        if addr == 0 || !addr.is_multiple_of(width.bytes()) {
            return None;
        }
        // The closure may run more than once under contention; the last run's value is
        // the one stored.
        let mut new = 0;
        match width {
            Width::W32 => {
                // SAFETY: `new`'s contract: a mapped, writable, aligned title address.
                let a = unsafe { AtomicU32::from_ptr(addr as *mut u32) };
                let _ = a.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    new = width.cut(f(u64::from(v)));
                    Some(new as u32)
                });
            }
            Width::W64 => {
                // SAFETY: as above.
                let a = unsafe { AtomicU64::from_ptr(addr as *mut u64) };
                let _ = a.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                    new = f(v);
                    Some(new)
                });
            }
        }
        Some(new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_labels_compute_from_memory_or_read_the_clock() {
        let clock = |s: TimeSource| {
            if s == TimeSource::Gpu {
                0x1_0000_0005
            } else {
                9
            }
        };
        let l = |op, v| WriteLabel::with_op(0x100, Width::W32, op, v);
        assert_eq!(perform(&l(LabelOp::SetBits, 0b100), 0b001, &clock), 0b101);
        assert_eq!(perform(&l(LabelOp::ClearBits, 0b001), 0b101, &clock), 0b100);
        assert_eq!(
            perform(&l(LabelOp::Add, 3), 0xFFFF_FFFF, &clock),
            2,
            "wraps at its width"
        );
        assert_eq!(
            perform(&l(LabelOp::Timestamp(TimeSource::Gpu), 0), 7, &clock),
            5,
            "cut to 32 bits"
        );
        assert_eq!(
            perform(&l(LabelOp::Timestamp(TimeSource::System), 0), 7, &clock),
            9
        );
    }

    #[test]
    fn in_place_updates_are_atomic_read_modify_writes() {
        let mut word: u32 = 0b001;
        let mut wide: u64 = 40;
        // SAFETY: both are live, aligned, writable locals.
        let t = unsafe { InPlace::new() };
        let a = (&raw mut word) as u64;
        let b = (&raw mut wide) as u64;
        assert_eq!(t.update(a, Width::W32, &mut |v| v | 0b100), Some(0b101));
        assert_eq!(t.update(b, Width::W64, &mut |v| v + 2), Some(42));
        assert_eq!(t.update(a + 1, Width::W32, &mut |v| v), None, "misaligned");
        assert_eq!((word, wide), (0b101, 42));
    }
}
