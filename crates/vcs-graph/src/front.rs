//! Where the command translator (`gpu-front`) meets the core: the title's queue calls in,
//! frames of the work graph out.
//!
//! New code. `gpu-front` turns the console's command lists into [`Command`]s and the
//! title's queue calls into [`Call`]s; the core takes each finished [`Frame`] and runs it
//! through the [`Runner`](crate::Runner). The core depends on this trait only, so it
//! builds and boots before `gpu-front` exists: [`DropFront`] takes every call, counts it
//! and drops it.
//!
//! The title reaches `gpu-front` through the device objects it makes (the HLE's GPU seam,
//! `vcs_hle::seam::gpu`); this trait is only the hand-over of what those objects recorded.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::frame::{Call, Frame};
use crate::model::{Command, ResourceId, State};

/// A title resource the graph must know before a frame names it: its id, sub-resources
/// and the state they start in ([`Runner::declare`](crate::Runner::declare)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declared {
    pub resource: ResourceId,
    pub subresources: u32,
    pub state: State,
}

/// What the front was given and what it handed on, since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrontCounters {
    /// Queue calls taken from the title.
    pub calls: u64,
    /// Lists in its `Execute` calls, and the commands in them.
    pub lists: u64,
    pub commands: u64,
    /// Presents taken.
    pub presents: u64,
    /// Frames handed to the core.
    pub frames: u64,
    /// Calls dropped (not translated).
    pub dropped: u64,
}

/// The command translator, as the core sees it. Called from the title's threads
/// ([`call`](Self::call)) and from the core's frame thread
/// ([`next_frame`](Self::next_frame)).
pub trait Front: Send + Sync + 'static {
    /// One queue call of the title, in its call order per queue.
    fn call(&self, call: Call);

    /// The next whole frame (its calls up to and with a present), waiting up to
    /// `timeout`; `None` if no frame was finished by then.
    fn next_frame(&self, timeout: Duration) -> Option<Frame>;

    /// Resources made since the last call, to declare before the next frame.
    fn take_declared(&self) -> Vec<Declared> {
        Vec::new()
    }

    /// Counters since the start.
    fn counters(&self) -> FrontCounters;

    /// The name of the front, for the run's log.
    fn name(&self) -> &'static str;
}

/// The front used until `gpu-front` is plugged in: every call is counted and dropped, and
/// no frame is ever handed on (the core's frame thread only waits).
#[derive(Default)]
pub struct DropFront {
    calls: AtomicU64,
    lists: AtomicU64,
    commands: AtomicU64,
    presents: AtomicU64,
    stop: Mutex<bool>,
    woken: Condvar,
}

impl DropFront {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ends every [`next_frame`](Front::next_frame) wait now and later (the run ends).
    pub fn stop(&self) {
        *self.stop.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.woken.notify_all();
    }
}

impl Front for DropFront {
    fn call(&self, call: Call) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        match &call {
            Call::Execute { lists, .. } => {
                self.lists.fetch_add(lists.len() as u64, Ordering::Relaxed);
                let commands: usize = lists
                    .iter()
                    .map(|l| l.iter().filter(|c| matches!(c, Command::Work { .. })).count())
                    .sum();
                self.commands.fetch_add(commands as u64, Ordering::Relaxed);
            }
            Call::Present { .. } => {
                self.presents.fetch_add(1, Ordering::Relaxed);
            }
            Call::Kickoff { commands, .. } | Call::Close { commands, .. } => {
                let works = commands.iter().filter(|c| matches!(c, Command::Work { .. })).count();
                self.commands.fetch_add(works as u64, Ordering::Relaxed);
            }
            Call::ExecuteOpen { .. } => {
                self.lists.fetch_add(1, Ordering::Relaxed);
            }
            Call::Signal { .. } | Call::WaitFence { .. } => {}
        }
    }

    fn next_frame(&self, timeout: Duration) -> Option<Frame> {
        let stop = self.stop.lock().unwrap_or_else(PoisonError::into_inner);
        if !*stop {
            let _ = self.woken.wait_timeout(stop, timeout);
        }
        None
    }

    fn counters(&self) -> FrontCounters {
        let calls = self.calls.load(Ordering::Relaxed);
        FrontCounters {
            calls,
            lists: self.lists.load(Ordering::Relaxed),
            commands: self.commands.load(Ordering::Relaxed),
            presents: self.presents.load(Ordering::Relaxed),
            frames: 0,
            dropped: calls,
        }
    }

    fn name(&self) -> &'static str {
        "none (calls dropped and counted)"
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::model::{FenceId, List, Queue};

    #[test]
    fn the_stub_counts_and_drops_every_call() {
        let f = DropFront::new();
        let list: List = vec![
            Command::Work {
                words: vec![1, 2],
                accesses: Vec::new(),
            },
            Command::Work {
                words: vec![3],
                accesses: Vec::new(),
            },
        ]
        .into();
        let mut frame = Frame::new();
        frame
            .execute(Queue::GRAPHICS, &[list.clone(), list])
            .signal(Queue::GRAPHICS, FenceId(1), 1)
            .present(Queue::GRAPHICS, &[]);
        for call in frame.calls {
            f.call(call);
        }
        let c = f.counters();
        assert_eq!(
            c,
            FrontCounters {
                calls: 3,
                lists: 2,
                commands: 4,
                presents: 1,
                frames: 0,
                dropped: 3
            }
        );
        assert!(f.take_declared().is_empty());
        let t = Instant::now();
        assert!(f.next_frame(Duration::from_millis(20)).is_none());
        assert!(t.elapsed() >= Duration::from_millis(15), "it waits for a frame");
        f.stop();
        let t = Instant::now();
        assert!(f.next_frame(Duration::from_secs(10)).is_none());
        assert!(t.elapsed() < Duration::from_secs(5), "a stopped front does not wait");
    }
}
