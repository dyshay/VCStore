//! `vcs-gpu-back`'s [`Encoder`]: each work of a segment read back from its words and
//! recorded on the host, and its footprint handed to `mem`.
//!
//! The host side is one trait, [`HostCommands`]: [`crate::d3d12::D3d12Commands`] records
//! Direct3D 12 commands, [`crate::fake::FakeCommands`] logs them on the CPU and gives the
//! fake host the accesses it checks. Transitions are not this crate's: `vcs-gpu-back`'s
//! recorder puts the graph's internal transitions before the command they name, and
//! the stitch lists between segments come from the graph's tracker.

use std::sync::atomic::{AtomicU64, Ordering};

use vcs_gpu_back::record::EncodeWork;
use vcs_gpu_back::{Encoder, Host, MemUse};
use vcs_graph::{Access, ConsoleActions, Plane, Queue};

use crate::work::Work;

/// Why a work was not recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// The host cannot do it (yet): what.
    Unsupported(&'static str),
    /// An object it names is not known to the host: which kind.
    Missing(&'static str),
}

/// Records works on a host.
pub trait HostCommands<H: Host>: Send + Sync + 'static {
    /// Records `work`, whose sub-resources are already in the states `accesses` name.
    fn record(
        &self,
        host: &H,
        rec: &mut H::Recording,
        work: &Work,
        accesses: &[Access],
    ) -> Result<(), Skip>;

    /// Records the composition of `planes` into the presenter's output. Default:
    /// nothing (composition is the resource side's).
    fn compose(&self, _host: &H, _rec: &mut H::Recording, _queue: Queue, _planes: &[Plane]) {}
}

/// Counts since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeCounters {
    pub recorded: u64,
    pub skipped: u64,
    /// Works whose words could not be read.
    pub damaged: u64,
    /// Console barrier actions met (no pass is recorded for them yet).
    pub console_actions: u64,
}

/// The encoder `vcs_gpu_back::Recorder` runs on the workers.
pub struct FrontEncoder<C> {
    commands: C,
    recorded: AtomicU64,
    skipped: AtomicU64,
    damaged: AtomicU64,
    actions: AtomicU64,
}

impl<C> FrontEncoder<C> {
    pub const fn new(commands: C) -> Self {
        Self {
            commands,
            recorded: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            damaged: AtomicU64::new(0),
            actions: AtomicU64::new(0),
        }
    }

    pub const fn commands(&self) -> &C {
        &self.commands
    }

    #[must_use]
    pub fn counters(&self) -> EncodeCounters {
        EncodeCounters {
            recorded: self.recorded.load(Ordering::Relaxed),
            skipped: self.skipped.load(Ordering::Relaxed),
            damaged: self.damaged.load(Ordering::Relaxed),
            console_actions: self.actions.load(Ordering::Relaxed),
        }
    }
}

impl<H: Host, C: HostCommands<H>> Encoder<H> for FrontEncoder<C> {
    fn encode(&self, host: &H, rec: &mut H::Recording, work: &EncodeWork<'_>, memory: &mut MemUse) {
        let w = match Work::read(work.words) {
            Ok(w) => w,
            Err(e) => {
                self.damaged.fetch_add(1, Ordering::Relaxed);
                tracing::error!(segment = ?work.segment, index = work.index, error = ?e, "a work's words are damaged: not recorded");
                return;
            }
        };
        // What the work reads must be on the card whether or not it runs.
        memory.reads.extend_from_slice(&w.memory.reads);
        match self.commands.record(host, rec, &w, work.accesses) {
            Ok(()) => {
                self.recorded.fetch_add(1, Ordering::Relaxed);
                memory.writes.extend_from_slice(&w.memory.writes);
                memory.unnamed.extend_from_slice(&w.memory.unnamed);
            }
            Err(skip) => {
                // A work not recorded writes nothing: declaring its writes would land the
                // card's bytes over the title's.
                let n = self.skipped.fetch_add(1, Ordering::Relaxed);
                if n < 16 || n.is_power_of_two() {
                    tracing::warn!(segment = ?work.segment, op = ?w.op, ?skip, skipped = n + 1, "a work not recorded");
                }
            }
        }
    }

    fn footprint(&self, work: &EncodeWork<'_>) -> Option<MemUse> {
        let w = Work::read(work.words).ok()?;
        Some(MemUse {
            reads: w.memory.reads,
            writes: w.memory.writes,
            unnamed: w.memory.unnamed,
        })
    }

    fn actions(&self, _host: &H, _rec: &mut H::Recording, actions: ConsoleActions) {
        if !actions.is_empty() {
            self.actions.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn compose(
        &self,
        host: &H,
        rec: &mut H::Recording,
        queue: Queue,
        planes: &[Plane],
        _memory: &mut MemUse,
    ) {
        self.commands.compose(host, rec, queue, planes);
    }
}
