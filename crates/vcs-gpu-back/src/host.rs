//! The one trait D3D12 sits behind: queues, fences, command lists, barriers, uploads.
//!
//! [`crate::d3d12::D3d12Host`] implements it on a device and [`crate::fake::FakeHost`] on
//! the CPU. Methods take `&self`: lists are opened and recorded on the graph's workers
//! while the submitting thread executes others, as D3D12 allows (devices, queues and
//! fences are free-threaded; one list is recorded by one thread at a time).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use vcs_graph::{ResourceId, TimeSource};
use vcs_mem::Staging;

use crate::barrier::{BarrierModel, HostBarrier};

/// The kind of a host queue, as D3D12 has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HostKind {
    /// Draws, dispatches, copies: every barrier is legal here.
    Direct,
    /// Dispatches and copies.
    Compute,
    /// Copies only.
    Copy,
}

/// A host queue's priority (D3D12 has normal and high for a title's queues).
///
/// The console runs compute queues on pipes 1 and 3, and those given a priority above
/// the default, ahead of the others; they get the host's high priority
/// ([`vcs_graph::QueueDesc::high_priority`]). The graphics and copy queues stay normal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HostPriority {
    #[default]
    Normal,
    High,
}

/// A host queue, as the host numbered it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HostQueueId(pub u16);

/// A host fence, as the host numbered it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HostFenceId(pub u32);

/// What a title resource is on the host: barriers differ (a buffer has no layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResKind {
    Buffer,
    Texture,
}

/// Why the host refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    /// The device was lost (every fence then reads `u64::MAX`).
    Lost,
    /// A call failed, with its result code.
    Failed(&'static str, i32),
    /// Something this host does not have yet.
    Unsupported(&'static str),
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lost => write!(f, "the device was lost"),
            Self::Failed(what, hr) => write!(f, "{what} failed: {hr:#010x}"),
            Self::Unsupported(what) => write!(f, "not supported: {what}"),
        }
    }
}

impl std::error::Error for HostError {}

/// The fence value a lost device reports for every fence.
pub const LOST: u64 = u64::MAX;

/// The device.
pub trait Host: Send + Sync + 'static {
    /// An open command list and what it was opened for.
    type Recording: Send + 'static;
    /// A closed command list, ready to run.
    type List: Send + 'static;

    /// Which barriers the device takes (decided once, at start).
    fn model(&self) -> BarrierModel;

    /// A new queue of `kind` at `priority`. Each has a fence of its own, signalled after
    /// every [`execute`](Self::execute) ([`queue_fence`](Self::queue_fence)).
    fn create_queue(
        &self,
        kind: HostKind,
        priority: HostPriority,
    ) -> Result<HostQueueId, HostError>;
    /// The priority a queue was made with.
    fn queue_priority(&self, queue: HostQueueId) -> HostPriority;
    /// A reading of `source` now, on the clock the title is given for its queues (on
    /// Direct3D 12 the performance counter, `d3d12::clock_reading`): the GPU's
    /// timestamp counter or the system clock. Timestamp labels take it when their queue
    /// passes them.
    fn clock(&self, source: TimeSource) -> u64;
    /// The kind of a queue.
    fn queue_kind(&self, queue: HostQueueId) -> HostKind;
    /// The fence `execute` signals on `queue`.
    fn queue_fence(&self, queue: HostQueueId) -> HostFenceId;
    /// A new fence at `initial`.
    fn create_fence(&self, initial: u64) -> Result<HostFenceId, HostError>;

    /// An open list for a queue of `kind`: a recycled one whose run has finished, or a
    /// new one. Called on the workers.
    fn open(&self, kind: HostKind) -> Result<Self::Recording, HostError>;
    /// Records barriers.
    fn barriers(&self, rec: &mut Self::Recording, barriers: &[HostBarrier]);
    /// Records copies of a staging's slices into the card's copy of title memory, from
    /// byte `from` of the staging (its slices' title bytes, in order). `Ok(None)`: all of
    /// it is recorded. `Ok(Some(at))`: the host's upload space is full of copies this
    /// recording holds; the caller runs what is recorded and calls again, with a new
    /// recording, from `at` (a staging larger than that space goes in several calls).
    fn upload(
        &self,
        rec: &mut Self::Recording,
        staging: &Arc<Staging>,
        from: u64,
    ) -> Result<Option<u64>, HostError>;
    /// `mem`'s card side changed where title memory lies on the card (pages mapped or
    /// unmapped since the last call): those changes are made before `queue` runs
    /// anything further. Called before a submission's uploads. Default: no card side.
    fn card_map(&self, _queue: HostQueueId) {}
    /// A submission goes on `queue` next: what the host keeps of title memory besides
    /// `mem`'s card copy (the copies of the textures the card only reads) is brought up
    /// to date before it, on that queue. Default: nothing kept.
    fn before_segment(&self, _queue: HostQueueId) {}
    /// A present is made next (the frame's end), whatever the presenter does with it.
    /// Default: nothing.
    fn presented(&self) {}
    /// Whether the card side copies out what submission `seq` writes, as it was before
    /// the submission ([`card_before`](Self::card_before)) and after it
    /// ([`card_after`](Self::card_after)), so `mem` lands only the bytes it changed.
    fn card_reads_back(&self, _seq: u64) -> bool {
        false
    }
    /// Records the copy of what `seq` writes as it is before `seq` runs (after its
    /// uploads, in a call of its own).
    fn card_before(&self, _rec: &mut Self::Recording, _seq: u64) {}
    /// Records the copy of what `seq` wrote, run in a call of its own right after it;
    /// `seq` passes once that call has.
    fn card_after(&self, _rec: &mut Self::Recording, _seq: u64) {}
    /// Closes a list.
    fn close(&self, rec: Self::Recording) -> Result<Self::List, HostError>;

    /// Runs `lists` in order on `queue` (one `ExecuteCommandLists`), then signals the
    /// queue's fence; returns the value signalled. The host keeps the lists until that
    /// value has passed, then recycles them.
    fn execute(&self, queue: HostQueueId, lists: Vec<Self::List>) -> Result<u64, HostError>;
    /// The queue's fence value of the last `execute` (0 before any).
    fn executed(&self, queue: HostQueueId) -> u64;
    /// `queue` sets `fence` to `value` once its work so far is done.
    fn signal(&self, queue: HostQueueId, fence: HostFenceId, value: u64) -> Result<(), HostError>;
    /// `queue` stands until `fence` reaches `value`.
    fn wait(&self, queue: HostQueueId, fence: HostFenceId, value: u64) -> Result<(), HostError>;
    /// The CPU sets `fence` to `value`.
    fn signal_cpu(&self, fence: HostFenceId, value: u64) -> Result<(), HostError>;
    /// The value `fence` has reached ([`LOST`] once the device is lost).
    fn completed(&self, fence: HostFenceId) -> u64;
    /// Blocks until any of `targets` is reached, or `timeout`: whether one was.
    fn wait_cpu(
        &self,
        targets: &[(HostFenceId, u64)],
        timeout: Duration,
    ) -> Result<bool, HostError>;

    /// What a title resource is on the host. Unknown resources are textures (the
    /// stricter barriers).
    fn resource_kind(&self, resource: ResourceId) -> ResKind;
}
