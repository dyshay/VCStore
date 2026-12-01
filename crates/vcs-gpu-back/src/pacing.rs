//! Frame pacing: the title's frame count, frames in flight, present intervals (design
//! part 2, 4.6).
//!
//! The console paces by frame events the title waits for; the HLE emulates them, and so
//! waits on our side. The rule: obey the title's pacing, and add no wait beyond what
//! emulating it needs. So:
//!
//! - [`Frames`] counts the frame events the HLE delivered: `vcs-res`'s `FrameClock`
//!   ([`FrameClockHandle`]) reads it.
//! - [`Pacer`] keeps the presents in flight, each behind the fence of its queue's last
//!   work; [`Pacing::wait_slot`] is what the HLE's frame event waits on before it lets
//!   the title begin a frame: at most [`MAX_IN_FLIGHT`] frames between the title and the
//!   screen. The submitting thread never waits here.
//! - When a frame's fence has passed, the hooks are called with its number (the
//!   descriptor ring frees by frame, `vcs_desc::Fence`).
//! - Present intervals and outcomes per window ([`Window`], taken from `VIctory`).

mod window;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use window::Window;

use crate::host::{Host, HostError, HostFenceId};
use crate::mem_bridge::lock;
use crate::present::PresentOutcome;

/// Frames between the title and the screen, at most (flip model with a waitable object).
pub const MAX_IN_FLIGHT: usize = 2;

/// The title's frame count.
#[derive(Debug, Default)]
pub struct Frames {
    begun: AtomicU64,
    presented: AtomicU64,
}

impl Frames {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The HLE delivered a frame event: a frame begins. Returns its number.
    pub fn frame_event(&self) -> u64 {
        self.begun.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Frames begun.
    #[must_use]
    pub fn current(&self) -> u64 {
        self.begun.load(Ordering::Acquire)
    }

    /// Presents made.
    #[must_use]
    pub fn presented(&self) -> u64 {
        self.presented.load(Ordering::Acquire)
    }

    fn present(&self) -> u64 {
        self.presented.fetch_add(1, Ordering::AcqRel) + 1
    }
}

/// `vcs-res`'s frame clock over [`Frames`].
pub struct FrameClockHandle(pub Arc<Frames>);

impl vcs_res::seam::FrameClock for FrameClockHandle {
    fn current(&self) -> u64 {
        self.0.current()
    }
}

/// Presents in flight and the present window.
#[derive(Debug)]
pub struct Pacer {
    max: usize,
    in_flight: VecDeque<(u64, HostFenceId, u64)>,
    window: Window,
    last: Option<Instant>,
}

impl Pacer {
    #[must_use]
    pub fn new(max: usize) -> Self {
        Self {
            max: max.max(1),
            in_flight: VecDeque::new(),
            window: Window::default(),
            last: None,
        }
    }

    /// Present `frame` was made, behind `at`.
    pub fn presented(&mut self, frame: u64, at: (HostFenceId, u64), outcome: &PresentOutcome) {
        let now = Instant::now();
        let interval = self.last.map(|t| now - t);
        self.last = Some(now);
        let (first, retry) = match *outcome {
            PresentOutcome::Shown { first, retry } => (first, retry),
            PresentOutcome::Lost(hr) => (hr, None),
            PresentOutcome::Skipped => (0, None),
        };
        self.window.observe(interval, first, retry);
        self.in_flight.push_back((frame, at.0, at.1));
    }

    /// Frames whose fence has passed, taken off the list.
    pub fn retire(&mut self, completed: impl Fn(HostFenceId) -> u64) -> Vec<u64> {
        let mut out = Vec::new();
        while let Some(&(frame, f, v)) = self.in_flight.front() {
            if completed(f) < v {
                break;
            }
            self.in_flight.pop_front();
            out.push(frame);
        }
        out
    }

    /// The fence to wait for before another frame may begin, if one must.
    #[must_use]
    pub fn must_wait(&self) -> Option<(HostFenceId, u64)> {
        (self.in_flight.len() >= self.max)
            .then(|| self.in_flight.front().map(|&(_, f, v)| (f, v)))
            .flatten()
    }

    /// Frames in flight.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    /// The window since the last call.
    pub fn take_window(&mut self) -> Window {
        std::mem::take(&mut self.window)
    }
}

type FrameHook = Box<dyn Fn(u64) + Send>;

/// [`Pacer`] shared between the submitting thread (presents) and the HLE's frame events
/// (waits).
pub struct Pacing<H> {
    host: Arc<H>,
    frames: Arc<Frames>,
    pacer: Mutex<Pacer>,
    hooks: Mutex<Vec<FrameHook>>,
}

impl<H: Host> Pacing<H> {
    pub fn new(host: Arc<H>, frames: Arc<Frames>, max: usize) -> Self {
        Self {
            host,
            frames,
            pacer: Mutex::new(Pacer::new(max)),
            hooks: Mutex::new(Vec::new()),
        }
    }

    #[must_use]
    pub fn frames(&self) -> &Arc<Frames> {
        &self.frames
    }

    /// Called with each frame whose work has passed on the card.
    pub fn on_frame_passed(&self, hook: impl Fn(u64) + Send + 'static) {
        lock(&self.hooks).push(Box::new(hook));
    }

    /// A present was made behind `at` (submitting thread).
    pub fn presented(&self, at: (HostFenceId, u64), outcome: &PresentOutcome) {
        let frame = self.frames.present();
        lock(&self.pacer).presented(frame, at, outcome);
        self.retire();
    }

    /// Runs the hooks of frames that have passed.
    pub fn retire(&self) {
        let passed = lock(&self.pacer).retire(|f| self.host.completed(f));
        if passed.is_empty() {
            return;
        }
        let hooks = lock(&self.hooks);
        for frame in passed {
            for h in hooks.iter() {
                h(frame);
            }
        }
    }

    /// Blocks until another frame may begin (at most `timeout`); whether it may. Called by
    /// the HLE's frame event, never by the submitting thread.
    pub fn wait_slot(&self, timeout: Duration) -> Result<bool, HostError> {
        let end = Instant::now() + timeout;
        loop {
            self.retire();
            let Some(target) = lock(&self.pacer).must_wait() else {
                return Ok(true);
            };
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(false);
            }
            self.host.wait_cpu(&[target], left)?;
        }
    }

    /// The present window since the last call.
    pub fn take_window(&self) -> Window {
        lock(&self.pacer).take_window()
    }

    /// Frames in flight now.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        lock(&self.pacer).in_flight()
    }
}

/// The descriptor ring's fence for a frame: `desc` frees ring space by frame.
#[must_use]
pub const fn desc_fence(frame: u64) -> vcs_desc::Fence {
    vcs_desc::Fence(frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_frames_in_flight_then_a_wait_for_the_oldest() {
        let f = HostFenceId(3);
        let mut p = Pacer::new(MAX_IN_FLIGHT);
        let shown = PresentOutcome::Shown {
            first: 0,
            retry: None,
        };
        p.presented(1, (f, 10), &shown);
        assert_eq!(p.must_wait(), None);
        p.presented(2, (f, 20), &shown);
        assert_eq!(p.must_wait(), Some((f, 10)));
        assert_eq!(p.retire(|_| 15), vec![1]);
        assert_eq!(p.must_wait(), None);
        assert_eq!(p.retire(|_| 25), vec![2]);
        let w = p.take_window();
        assert_eq!((w.attempts, w.accepted, w.intervals), (2, 2, 1));
    }

    #[test]
    fn the_frame_clock_counts_frame_events() {
        use vcs_res::seam::FrameClock;
        let frames = Frames::new();
        let clock = FrameClockHandle(Arc::clone(&frames));
        assert_eq!(clock.current(), 0);
        frames.frame_event();
        frames.frame_event();
        assert_eq!(clock.current(), 2);
        assert_eq!(desc_fence(2), vcs_desc::Fence(2));
    }
}
