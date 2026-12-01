//! The work graph of `VCStore` (design part 2, section 4): the title's
//! command lists, cut into segments at their memory waits, ordered across
//! queues, translated on workers and submitted in order by a thread that
//! does nothing else. Independent of D3D12: the host side is the
//! [`Translator`] and [`Queues`] traits, and `mem` is reached through
//! [`MemoryWaits`].
//!
//! - [`model`]: what the title records.
//! - [`frame`]: the title's queue calls for one frame.
//! - [`graph`]: segments, waits, labels, fences, presents, and their edges.
//! - [`states`]: per-segment states and the stitch lists between segments.
//! - [`runner`]: workers and the submitting thread; per-frame counters.
//! - [`fake`]: a recording backend and a simulated card, for tests and the
//!   bench.

pub mod backend;
pub mod fake;
pub mod frame;
pub mod graph;
pub mod model;
pub mod pool;
pub mod runner;
pub mod states;

pub use backend::{MemoryWaits, Queues, SegmentWork, Translator, Wake};
pub use frame::{Call, Frame};
pub use graph::{CpuReason, EdgeKind, Graph, Mark, NodeId, NodeKind, SegmentId, WaitResolution};
pub use model::*;
pub use runner::{Config, Counters, Report, Runner};
pub use states::{Barrier, SegmentStates, Target, Tracker};
