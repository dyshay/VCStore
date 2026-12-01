//! Labels whose value is not known when they are submitted: set-bits, clear-bits and
//! add (read-modify-writes the title builds in raw packets) and timestamps.
//!
//! The console performs them on the GPU, at the label's point in its queue. The host
//! performs them on the CPU at the same point in order: when the label's queue passes
//! it (the lander), after the data its submission wrote has landed, on the value in
//! title memory then, as one atomic read-modify-write (`vcs_mem::Mem::update_label`). A timestamp
//! reads the host's clock then ([`crate::Host::clock`]). Landing a value the card held
//! instead (bytes copied at submission and never changed on the card) would land a
//! stale value.

use vcs_graph::{LabelOp, TimeSource, WriteLabel};

/// The value a late label leaves, from the value `before` it and a clock.
#[must_use]
pub fn perform(label: &WriteLabel, before: u64, clock: &dyn Fn(TimeSource) -> u64) -> u64 {
    match label.op {
        LabelOp::Timestamp(source) => label.width.cut(clock(source)),
        _ => label.apply(before).unwrap_or(before),
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Width;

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
}
