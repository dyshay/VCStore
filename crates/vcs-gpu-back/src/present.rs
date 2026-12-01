//! Presentation behind a trait (design part 2, 4.6).
//!
//! The console presents several planes with scaling; the graph's present node has the
//! [`Encoder`](crate::Encoder) compose them, back to front, into the presenter's output
//! (a texture of the presenter's, not the swap chain's back buffer: the composition is
//! recorded on a worker, before the present before it has flipped the chain, so the back
//! buffer to write is not known then). At the present, on the submitting thread, the
//! presenter copies the output into the current back buffer and presents.
//! [`crate::d3d12::SwapChain`] is the flip-model one.

use vcs_graph::Plane;

use crate::host::{Host, HostQueueId};

/// What a present did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentOutcome {
    /// Presented: the first call's result code, and the retry's if there was one (a
    /// refused present is tried once more without tearing).
    Shown { first: i32, retry: Option<i32> },
    /// The device or the output was lost, with its result code.
    Lost(i32),
    /// Nothing presented (no presenter, or no window yet).
    Skipped,
}

/// Shows the composed output.
pub trait Presenter<H: Host>: Send {
    /// Presents what the composition before it on `queue` wrote. Called on the
    /// submitting thread, after the composition was executed on `queue`. Any list it
    /// runs goes on `queue` through `host`.
    fn present(&mut self, host: &H, queue: HostQueueId, planes: &[Plane]) -> PresentOutcome;
}
