//! What the graph needs from the outside: a translator run on workers, the
//! host queues driven by the submitting thread, and `mem`.
//!
//! `vcs-mem`'s interface is not final; [`MemoryWaits`] is the small part of
//! it the graph needs, defined here so that `vcs-mem` (or a shim over it)
//! implements it, not the other way round.

use crate::graph::SegmentId;
use crate::model::{Command, FenceId, Plane, Queue, WaitMemory, Width, WriteLabel};
use crate::states::{Barrier, SegmentStates};

/// One segment handed to a worker.
pub struct SegmentWork<'a> {
    pub id: SegmentId,
    pub queue: Queue,
    /// The segment's commands. `WriteLabel` commands among them are done by
    /// the graph (label nodes after the segment), not by the translator.
    pub commands: &'a [Command],
    /// What the segment needs and leaves; its `internal` transitions go
    /// into the buffer before the commands they name.
    pub states: &'a SegmentStates,
    /// The frame token its lists were executed with, if any.
    pub token: Option<u64>,
}

/// Translates segments into host command buffers. Runs on the workers, so
/// several calls at once.
pub trait Translator: Send + Sync + 'static {
    type Buffer: Send + 'static;

    fn translate(&self, work: &SegmentWork<'_>) -> Self::Buffer;

    /// A buffer that composes `planes`, back to front, into the output
    /// before it is shown.
    fn compose(&self, queue: Queue, planes: &[Plane]) -> Self::Buffer;
}

/// The host queues, driven by the submitting thread alone. Each call is
/// meant to be cheap: putting a ready buffer, a barrier list or a fence
/// operation on a queue.
pub trait Queues {
    type Buffer;

    /// Runs `stitch` (barriers between segments), then `buffer`.
    fn execute(&mut self, queue: Queue, stitch: &[Barrier], buffer: Self::Buffer);

    /// Sets `queue`'s progress fence to `value` once its work so far is done.
    fn signal_progress(&mut self, queue: Queue, value: u64);

    /// `queue` stands until `on`'s progress fence reaches `value`.
    fn wait_progress(&mut self, queue: Queue, on: Queue, value: u64);

    /// The title's fence calls, on the host fence that stands for it.
    fn signal_fence(&mut self, queue: Queue, fence: FenceId, value: u64, addr: Option<u64>);
    fn wait_fence(&mut self, queue: Queue, fence: FenceId, value: u64);

    /// A label: the backend has `mem` land it in title memory once the work
    /// before it on `queue` is done (on `queue` alone: other queues are not
    /// waited for), only its bytes, to every view. Labels whose value
    /// depends on memory or a clock are performed then, in that order.
    fn write_label(&mut self, queue: Queue, label: WriteLabel);

    /// Shows what the last composition wrote.
    fn present(&mut self, queue: Queue, planes: &[Plane]);

    /// A new epoch begins: the title may have written memory the work submitted from
    /// now on reads (its descriptors, say) since the last epoch began. Called when the
    /// title's calls are pushed (they were made after its earlier writes) and when a
    /// memory wait the CPU path follows is met (the title may have written before the
    /// value the wait saw). Every work submitted in an epoch was submitted by the title
    /// before the epoch began, and is behind no CPU wait met since, so what the title
    /// wrote for it (written before its submission) was written when the epoch began.
    /// Default: nothing.
    fn epoch(&mut self) {}
}

/// Called once, from any thread, when a watched value is there.
pub type Wake = Box<dyn FnOnce() + Send>;

/// What the graph needs from `mem`.
pub trait MemoryWaits: Send + Sync + 'static {
    /// The value at `addr` if only GPU writes the graph names reach it (so
    /// the graph can follow it write by write); `None` if the CPU or an
    /// unnamed GPU write may change it.
    fn known_value(&self, addr: u64, width: Width) -> Option<u64>;

    /// Calls `wake` once the value at the wait's address meets it: at once
    /// if it does now. `mem` chooses how it watches (a wake from a landed
    /// label or an HLE write, or a timed look for values the CPU writes
    /// without a call). A wait that is never met is never woken.
    fn notify_when(&self, wait: WaitMemory, wake: Wake);

    /// The value at `addr` now, for the watchdog's dump; `None` if `mem`
    /// cannot read it.
    fn peek(&self, _addr: u64, _width: Width) -> Option<u64> {
        None
    }
}
