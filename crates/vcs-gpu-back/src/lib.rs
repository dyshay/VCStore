//! `gpu-back`: runs `vcs-graph`'s work graph on Direct3D 12.
//!
//! New code. `VIctory`'s `victory-gpu` (queues, fences, landing, presentation) is a
//! reference for behaviour; the one file taken from it says so on its first line
//! ([`pacing`]'s present-interval window).
//!
//! The graph's runner hands this crate two jobs, through `vcs-graph`'s traits:
//!
//! - **[`Recorder`]** (`vcs_graph::Translator`), run on the graph's workers: one command
//!   list per segment, with the segment's internal transitions placed before the commands
//!   they name. What the commands are is the [`Encoder`]'s business (`gpu-front` and the
//!   resource side); this crate owns the list, its barriers and what it tells `mem`.
//! - **[`Backend`]** (`vcs_graph::Queues`), driven by the single submitting thread, which
//!   only puts things in order: per title queue a host queue, a progress fence and a
//!   fence per submission; the stitch barriers the graph's states imply (enhanced barriers
//!   where the runtime has them, legacy otherwise: [`barrier`]); `mem`'s staged uploads
//!   executed before the segment that reads them; labels and fences in title memory handed
//!   to the [`Lander`], which lands them once their fence has passed, as soon as it has.
//!
//! Around them: [`pacing`] (the title's frame count for `vcs-res`'s `FrameClock`, frames
//! in flight, present intervals), [`Presenter`] (presentation behind a trait), and
//! [`MemBridge`] (what the backend needs from `mem`, with an adapter over `vcs_mem::Mem`).
//!
//! # Everything D3D12 is behind [`Host`]
//!
//! [`Host`] is the device: queues, fences, command lists, barriers, uploads. [`d3d12`]
//! implements it on a device; [`fake::FakeHost`] runs it on the CPU and checks what it is
//! given (barrier "before" states, lists recorded on the right queue kind, races between
//! queues), so the graph's runner, its fake memory and this crate are tested together
//! without a card. Tests that need a device are gated on `VCSTORE_TEST_DEVICE`.
//!
//! # NVIDIA first
//!
//! The choices that are for NVIDIA (measured on an RTX 4090) say so where they are made,
//! with "NVIDIA:" in the comment. None of them is a path for one vendor only: each is a
//! default that is also correct elsewhere (WARP is the correctness check).

pub mod backend;
pub mod barrier;
pub mod capture;
pub mod companion;
#[cfg(windows)]
pub mod card;
#[cfg(windows)]
pub mod d3d12;
#[cfg(windows)]
pub mod directory;
pub mod fake;
pub mod host;
pub mod labels;
pub mod lander;
pub mod mem_bridge;
pub mod pacing;
pub mod present;
pub mod record;
#[cfg(windows)]
pub mod removed;
#[cfg(windows)]
pub mod tables;
pub mod resources;
pub mod ring;
pub mod timeline;

pub use backend::{Backend, BackendConfig, BackendCounters};
pub use barrier::{BarrierModel, HostBarrier};
pub use host::{Host, HostError, HostFenceId, HostKind, HostPriority, HostQueueId, ResKind};
pub use lander::Lander;
pub use mem_bridge::{MemBridge, MemOver, MemUse, Tap};
pub use pacing::{BadPeriod, FrameClockHandle, Frames, Pacer, PresentRefusal};
pub use present::{PresentOutcome, Presenter};
pub use record::{Ahead, Encoder, Recorded, Recorder};
pub use resources::{TitleResourceDesc, TitleResources};
