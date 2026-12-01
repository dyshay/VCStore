//! The title's queue calls handed to the core as frames (`vcs_graph::Front`).
//!
//! New code. The device layer's queues call [`StreamFront::call`] in the title's order.
//! A frame ends at a present; the core's frame thread also takes whatever calls are
//! waiting when it asks ([`Front::next_frame`]), so work the title submits before its
//! first present, and work it waits for on the CPU (a fence, a label) between presents,
//! reaches the card without waiting for a present that may never come.
//!
//! With no back end (`vcstore run --no-gpu`, tests) the front **completes at once**:
//! every signal writes its value where the fence's value lives as soon as it is called,
//! so a title that waits for its fences runs on.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use vcs_graph::{Call, Command, Declared, Frame, Front, FrontCounters, QueueDesc};

/// Frames handed over but not taken yet, before the oldest is warned about.
const BACKLOG_WARN: usize = 8;

#[derive(Default)]
struct Pending {
    /// Calls since the last frame handed over.
    building: Frame,
    /// Frames closed by a present.
    done: VecDeque<Frame>,
    declared: Vec<Declared>,
    queues: Vec<QueueDesc>,
    stop: bool,
}

/// The front of the device layer.
pub struct StreamFront {
    pending: Mutex<Pending>,
    woken: Condvar,
    complete_at_once: bool,
    calls: AtomicU64,
    lists: AtomicU64,
    commands: AtomicU64,
    presents: AtomicU64,
    frames: AtomicU64,
}

impl StreamFront {
    /// A front whose frames the core runs; `complete_at_once`: no core takes them (see
    /// the module documentation).
    #[must_use]
    pub fn new(complete_at_once: bool) -> Self {
        Self {
            pending: Mutex::new(Pending::default()),
            woken: Condvar::new(),
            complete_at_once,
            calls: AtomicU64::new(0),
            lists: AtomicU64::new(0),
            commands: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            frames: AtomicU64::new(0),
        }
    }

    /// Whether signals complete when they are called (no core runs the frames).
    #[must_use]
    pub fn completes_at_once(&self) -> bool {
        self.complete_at_once
    }

    /// A resource the graph must know before a frame names it.
    pub fn declare(&self, d: Declared) {
        self.lock().declared.push(d);
    }

    /// A queue the title made, to declare to the back end before a frame uses it.
    pub fn declare_queue(&self, d: QueueDesc) {
        self.lock().queues.push(d);
    }

    /// Queues made since the last call.
    pub fn take_queues(&self) -> Vec<QueueDesc> {
        std::mem::take(&mut self.lock().queues)
    }

    /// Ends every wait in [`Front::next_frame`] now and later.
    pub fn stop(&self) {
        self.lock().stop = true;
        self.woken.notify_all();
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Pending> {
        self.pending.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Front for StreamFront {
    fn call(&self, call: Call) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let present = match &call {
            Call::Execute { lists, .. } => {
                self.lists.fetch_add(lists.len() as u64, Ordering::Relaxed);
                let works: usize = lists.iter().map(|l| works(l)).sum();
                self.commands.fetch_add(works as u64, Ordering::Relaxed);
                false
            }
            Call::ExecuteOpen { .. } => {
                self.lists.fetch_add(1, Ordering::Relaxed);
                false
            }
            Call::Kickoff { commands, .. } | Call::Close { commands, .. } => {
                self.commands.fetch_add(works(commands) as u64, Ordering::Relaxed);
                false
            }
            Call::Present { .. } => {
                self.presents.fetch_add(1, Ordering::Relaxed);
                true
            }
            Call::Signal { value, addr, .. } => {
                if self.complete_at_once
                    && let Some(addr) = *addr
                {
                    // SAFETY: the fence's value, which the device layer placed in title
                    // memory (8 bytes, aligned) and keeps while the fence lives.
                    unsafe { (addr as *mut u64).write_volatile(*value) };
                }
                false
            }
            Call::WaitFence { .. } => false,
        };
        if self.complete_at_once {
            return;
        }
        let mut p = self.lock();
        p.building.calls.push(call);
        if present {
            let frame = std::mem::take(&mut p.building);
            p.done.push_back(frame);
            if p.done.len() == BACKLOG_WARN {
                tracing::warn!(frames = BACKLOG_WARN, "frames handed over and not taken yet");
            }
        }
        drop(p);
        self.woken.notify_one();
    }

    fn next_frame(&self, timeout: Duration) -> Option<Frame> {
        let mut p = self.lock();
        if p.done.is_empty() && p.building.calls.is_empty() && !p.stop {
            p = self.woken.wait_timeout(p, timeout).unwrap_or_else(PoisonError::into_inner).0;
        }
        let frame = match p.done.pop_front() {
            Some(f) => f,
            None if !p.building.calls.is_empty() => std::mem::take(&mut p.building),
            None => return None,
        };
        self.frames.fetch_add(1, Ordering::Relaxed);
        Some(frame)
    }

    fn take_declared(&self) -> Vec<Declared> {
        std::mem::take(&mut self.lock().declared)
    }

    fn counters(&self) -> FrontCounters {
        FrontCounters {
            calls: self.calls.load(Ordering::Relaxed),
            lists: self.lists.load(Ordering::Relaxed),
            commands: self.commands.load(Ordering::Relaxed),
            presents: self.presents.load(Ordering::Relaxed),
            frames: self.frames.load(Ordering::Relaxed),
            dropped: 0,
        }
    }

    fn name(&self) -> &'static str {
        if self.complete_at_once {
            "vcs-device (no back end: signals complete at once, nothing is drawn)"
        } else {
            "vcs-device (gpu-front's stream, frames to the work graph)"
        }
    }
}

fn works(commands: &[Command]) -> usize {
    commands.iter().filter(|c| matches!(c, Command::Work { .. })).count()
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use vcs_graph::{FenceId, Queue, SyncFlags, WaitEngines};

    use super::*;

    /// A present closes a frame; calls after it wait for the next; the frame thread takes
    /// calls without a present when it asks.
    #[test]
    fn frames_end_at_presents_and_when_asked() {
        let f = StreamFront::new(false);
        let mut a = Frame::new();
        a.signal(Queue::GRAPHICS, FenceId(1), 1).present(Queue::GRAPHICS, &[]);
        for c in a.calls {
            f.call(c);
        }
        f.call(Call::WaitFence {
            queue: Queue::COMPUTE,
            fence: FenceId(1),
            value: 1,
            engines: WaitEngines::ALL,
        });
        let first = f.next_frame(Duration::ZERO).expect("the presented frame");
        assert_eq!(first.calls.len(), 2);
        let second = f.next_frame(Duration::ZERO).expect("what came after, taken when asked");
        assert_eq!(second.calls.len(), 1);
        let t = Instant::now();
        assert!(f.next_frame(Duration::from_millis(20)).is_none());
        assert!(t.elapsed() >= Duration::from_millis(15));
        f.stop();
        assert!(f.next_frame(Duration::from_secs(10)).is_none());
        let c = f.counters();
        assert_eq!((c.calls, c.presents, c.frames, c.dropped), (3, 1, 2, 0));
    }

    /// With no back end a signal writes the fence's value at once.
    #[test]
    fn without_a_back_end_signals_complete_at_once() {
        let f = StreamFront::new(true);
        let value = Box::new(0u64);
        let addr = std::ptr::from_ref(&*value) as u64;
        f.call(Call::Signal {
            queue: Queue::GRAPHICS,
            fence: FenceId(3),
            value: 9,
            addr: Some(addr),
            sync: SyncFlags::NONE,
        });
        // SAFETY: our own box, written by the call.
        assert_eq!(unsafe { (addr as *const u64).read_volatile() }, 9);
        assert!(f.next_frame(Duration::ZERO).is_none(), "nothing is kept");
    }
}
