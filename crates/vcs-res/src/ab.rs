//! The A/B switches of the bench, for the `toggled!` and `asked_for!`
//! macros (`switch.rs`): VIctory's `ab.rs` is replaced by `bench`, reached
//! through [`crate::seam::Bench`].

/// The A/B bit of `switch` when the bench cycles it.
pub fn bit(switch: &str) -> Option<u32> {
    crate::seam::bench().ab_bit(switch)
}

/// Whether A/B bit `bit` is on in this phase.
pub fn on(bit: u32) -> bool {
    crate::seam::bench().ab_on(bit)
}
