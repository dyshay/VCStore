//! The work graph of `VCStore` (design part 2, section 4): the title's
//! command lists, cut into segments at their memory waits, ordered across
//! queues, translated on workers and submitted in order by a thread that
//! does nothing else. Independent of D3D12: the host side is the
//! [`Translator`] and [`Queues`] traits, and `mem` is reached through
//! [`MemoryWaits`].
//!
//! - [`model`]: what the title records.
//! - [`frame`]: the title's queue calls for one frame.
//! - [`front`]: the hand-over from the command translator (`gpu-front`): queue
//!   calls in, frames out; a stub that drops them until it is plugged in.
//! - [`graph`]: segments, waits, labels, fences, presents, and their edges.
//! - [`states`]: per-segment states and the stitch lists between segments.
//! - [`queue`]: the title's queues as the console places them.
//! - [`runner`]: workers and the submitting thread; per-frame counters; the
//!   watchdog over waits that are never met.
//! - [`fake`]: a recording backend and a simulated card, for tests and the
//!   bench.

pub mod backend;
pub mod fake;
pub mod frame;
pub mod front;
pub mod graph;
pub mod model;
pub mod pool;
pub mod queue;
pub mod runner;
pub mod states;

pub use backend::{MemoryWaits, Queues, SegmentWork, Translator, Wake};
pub use frame::{Call, Frame};
pub use front::{Declared, DropFront, Front, FrontCounters};
pub use graph::{
    CallError, CpuReason, EdgeKind, Graph, Mark, NodeId, NodeKind, SegmentId, Slot, WaitResolution,
};
pub use model::*;
pub use queue::{QueueDesc, QueueError, QueuePriority, QueueSet};
pub use runner::{Config, Counters, Held, Report, Runner, Stuck};
pub use states::{Barrier, SegmentStates, Target, Tracker};
