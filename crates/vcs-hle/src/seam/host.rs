//! Which processors the process and its helper threads run on.
//!
//! New code for VCStore. `VIctory` placed the process on the cores with the larger
//! last-level cache (its `cores.rs`, to be taken with the host side) and kept helper
//! threads below the frame's priority (`DirectStorage`'s) on the other half. With no
//! [`Placement`] installed nothing is placed and helpers may use every processor.

use std::sync::OnceLock;

/// The host's thread placement.
#[allow(unused_variables)]
pub trait Placement: Sync {
    /// Places the process for a run of the title.
    fn place_process(&self) {}

    /// Keeps the calling thread (`what` names it in logs) off the processors the frame's
    /// threads run on.
    fn keep_off_the_frames_cores(&self, what: &str) {}

    /// How many logical processors [`keep_off_the_frames_cores`](Self::keep_off_the_frames_cores)
    /// leaves a thread.
    fn off_the_frames_cores(&self) -> usize {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

struct Everywhere;

impl Placement for Everywhere {}

static PLACEMENT: OnceLock<&'static dyn Placement> = OnceLock::new();

/// Installs the host's placement, once; false if one was there.
pub fn install(placement: &'static dyn Placement) -> bool {
    PLACEMENT.set(placement).is_ok()
}

/// The placement installed, or one that places nothing.
pub fn placement() -> &'static dyn Placement {
    PLACEMENT.get().copied().unwrap_or(&Everywhere)
}
