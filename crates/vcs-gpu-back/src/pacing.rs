//! Frame pacing: the title's frame count, frames in flight, frame tokens, present
//! intervals.
//!
//! The console paces by frame events the title waits for; the HLE emulates them, and so
//! waits on our side. The rule: obey the title's pacing, and add no wait beyond what
//! emulating it needs. So:
//!
//! - [`Frames`] counts the frame events the HLE delivered: `vcs-res`'s `FrameClock`
//!   ([`FrameClockHandle`]) reads it.
//! - The title sets a **period** of 1 to 4 intervals from a frame's origin to its
//!   display ([`Pacing::set_period`]); the CPU may run `period - 1` frames ahead (0 to
//!   3). [`Pacer`] keeps the presents in flight, each behind the fence of its queue's
//!   last work; [`Pacing::wait_slot`] is what the HLE's frame event waits on before it
//!   lets the title begin a frame. The submitting thread never waits here.
//! - Each origin event gives the title a new frame token ([`Pacing::new_token`]):
//!   non-zero, never given twice. [`Pacing::admit_present`] checks a present as the
//!   console does when the title calls it: at most [`MAX_PLANES`] planes, tokens in the
//!   order they were given (no reordering; a skipped token is a dropped frame, counted),
//!   and with "do not wait", "still drawing" when a plane's resource is on screen or
//!   queued for it.
//! - When a frame's fence has passed, the hooks are called with its number (the
//!   descriptor ring frees by frame, `vcs_desc::Fence`).
//! - Present intervals and outcomes per window ([`Window`], taken from `VIctory`).
//! - Every present-to-present time of the run, for its frame rate ([`FrameTimes`]).
//! - When origins are signalled and presents may return, from the title's frame
//!   interval ([`Cadence`]): the title runs at the interval it asked for.

mod cadence;
mod frametimes;
mod window;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use cadence::{Cadence, DEFAULT_INTERVAL};
pub use frametimes::{FrameTimes, Fps};
use vcs_graph::{MAX_PLANES, PresentFlags, Subresource};
pub use window::Window;

use crate::host::{Host, HostError, HostFenceId};
use crate::mem_bridge::lock;
use crate::present::PresentOutcome;

/// The period a title runs with until it sets one (the usual console setting: one
/// frame ahead).
pub const DEFAULT_PERIOD: u8 = 2;

/// The most frames a title's period lets the CPU run ahead (period 4).
pub const MAX_AHEAD: usize = 3;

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

/// Why a present was refused, as the console refuses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresentRefusal {
    /// More planes than a present shows.
    Planes(usize),
    /// "Do not wait" and a plane's resource is on screen or queued: "still drawing".
    StillDrawing,
    /// A token never given. (The null token is a present outside the token order.)
    UnknownToken(u64),
    /// A token older than one already presented: frames are presented in token order.
    OutOfOrder { token: u64, last: u64 },
}

/// A period outside 1-4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadPeriod(pub u8);

/// Presents in flight and the present window.
#[derive(Debug)]
pub struct Pacer {
    ahead: usize,
    in_flight: VecDeque<(u64, HostFenceId, u64, Vec<Subresource>)>,
    /// What the last present that passed shows.
    on_screen: Vec<Subresource>,
    window: Window,
    /// The run's present-to-present times.
    times: FrameTimes,
    last: Option<Instant>,
    /// Tokens: the last given, and the last presented.
    issued: u64,
    shown_token: u64,
    dropped: u64,
}

impl Pacer {
    /// A pacer letting the CPU run `ahead` frames ahead (0-3).
    #[must_use]
    pub fn new(ahead: usize) -> Self {
        Self {
            ahead: ahead.min(MAX_AHEAD),
            in_flight: VecDeque::new(),
            on_screen: Vec::new(),
            window: Window::default(),
            times: FrameTimes::default(),
            last: None,
            issued: 0,
            shown_token: 0,
            dropped: 0,
        }
    }

    /// The title's period (1-4 intervals from origin to display).
    pub fn set_period(&mut self, period: u8) -> Result<(), BadPeriod> {
        if !(1..=4).contains(&period) {
            return Err(BadPeriod(period));
        }
        self.ahead = usize::from(period - 1);
        Ok(())
    }

    /// Frames the CPU may run ahead.
    #[must_use]
    pub const fn ahead(&self) -> usize {
        self.ahead
    }

    /// A new frame token: non-zero, never given before.
    pub fn new_token(&mut self) -> u64 {
        self.issued += 1;
        self.issued
    }

    /// Checks a present the title makes now, with these planes (resource and token)
    /// and flags; on success its tokens are the last presented.
    pub fn admit(
        &mut self,
        planes: &[(Subresource, u64)],
        flags: PresentFlags,
    ) -> Result<(), PresentRefusal> {
        if planes.len() > MAX_PLANES {
            return Err(PresentRefusal::Planes(planes.len()));
        }
        let mut newest = self.shown_token;
        for &(_, token) in planes {
            // The null token: a present the title makes outside the frame pipeline (it
            // presents so while it starts, before it waits for a frame event), made in
            // the order it comes, neither moving the token order nor counting a drop.
            if token == 0 {
                continue;
            }
            if token > self.issued {
                return Err(PresentRefusal::UnknownToken(token));
            }
            if token < self.shown_token {
                return Err(PresentRefusal::OutOfOrder {
                    token,
                    last: self.shown_token,
                });
            }
            newest = newest.max(token);
        }
        if flags.contains(PresentFlags::DO_NOT_WAIT) {
            let busy = planes.iter().any(|(sub, _)| {
                self.on_screen.contains(sub) || self.in_flight.iter().any(|f| f.3.contains(sub))
            });
            if busy {
                return Err(PresentRefusal::StillDrawing);
            }
        }
        if self.shown_token > 0 && newest > self.shown_token + 1 {
            self.dropped += newest - self.shown_token - 1;
        }
        self.shown_token = newest;
        Ok(())
    }

    /// Tokens skipped by presents (frames the title dropped; the console allows none).
    #[must_use]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Present `frame` of `shown` was made, behind `at`.
    pub fn presented(
        &mut self,
        frame: u64,
        at: (HostFenceId, u64),
        outcome: &PresentOutcome,
        shown: Vec<Subresource>,
    ) {
        let now = Instant::now();
        let interval = self.last.map(|t| now - t);
        self.last = Some(now);
        if let Some(dt) = interval {
            self.times.add(dt);
        }
        let (first, retry) = match *outcome {
            PresentOutcome::Shown { first, retry } => (first, retry),
            PresentOutcome::Lost(hr) => (hr, None),
            PresentOutcome::Skipped => (0, None),
        };
        self.window.observe(interval, first, retry);
        self.in_flight.push_back((frame, at.0, at.1, shown));
    }

    /// Frames whose fence has passed, taken off the list.
    pub fn retire(&mut self, completed: impl Fn(HostFenceId) -> u64) -> Vec<u64> {
        let mut out = Vec::new();
        while let Some((frame, f, v, _)) = self.in_flight.front() {
            if completed(*f) < *v {
                break;
            }
            out.push(*frame);
            if let Some((_, _, _, shown)) = self.in_flight.pop_front() {
                self.on_screen = shown;
            }
        }
        out
    }

    /// The fence to wait for before another frame may begin, if one must: with `ahead`
    /// frames allowed ahead, a frame begins once at most `ahead` are in flight.
    #[must_use]
    pub fn must_wait(&self) -> Option<(HostFenceId, u64)> {
        (self.in_flight.len() > self.ahead)
            .then(|| self.in_flight.front().map(|&(_, f, v, _)| (f, v)))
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
/// (waits) and present calls.
pub struct Pacing<H> {
    host: Arc<H>,
    frames: Arc<Frames>,
    pacer: Mutex<Pacer>,
    hooks: Mutex<Vec<FrameHook>>,
}

impl<H: Host> Pacing<H> {
    /// Pacing with the title's period (1-4; out of range: the default).
    pub fn new(host: Arc<H>, frames: Arc<Frames>, period: u8) -> Self {
        let mut pacer = Pacer::new(usize::from(DEFAULT_PERIOD - 1));
        let _ = pacer.set_period(period);
        Self {
            host,
            frames,
            pacer: Mutex::new(pacer),
            hooks: Mutex::new(Vec::new()),
        }
    }

    #[must_use]
    pub fn frames(&self) -> &Arc<Frames> {
        &self.frames
    }

    /// The title set its frame period (the HLE's frame-interval call).
    pub fn set_period(&self, period: u8) -> Result<(), BadPeriod> {
        lock(&self.pacer).set_period(period)
    }

    /// A new frame token, for the HLE's origin event.
    pub fn new_token(&self) -> u64 {
        lock(&self.pacer).new_token()
    }

    /// Checks a present when the title makes it (the HLE's present call), before it is
    /// queued: its planes' resources and tokens, and its flags.
    pub fn admit_present(
        &self,
        planes: &[(Subresource, u64)],
        flags: PresentFlags,
    ) -> Result<(), PresentRefusal> {
        self.retire();
        lock(&self.pacer).admit(planes, flags)
    }

    /// Tokens the title skipped.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        lock(&self.pacer).dropped()
    }

    /// Called with each frame whose work has passed on the card.
    pub fn on_frame_passed(&self, hook: impl Fn(u64) + Send + 'static) {
        lock(&self.hooks).push(Box::new(hook));
    }

    /// A present of `shown` was made behind `at` (submitting thread).
    pub fn presented(
        &self,
        at: (HostFenceId, u64),
        outcome: &PresentOutcome,
        shown: Vec<Subresource>,
    ) {
        let frame = self.frames.present();
        lock(&self.pacer).presented(frame, at, outcome, shown);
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

    /// The frame rate over the presents from the `from`-th on (0: the whole run), and the
    /// presents measured so far (the next call's `from` for what comes after this one).
    pub fn fps(&self, from: usize) -> (Option<Fps>, usize) {
        let p = lock(&self.pacer);
        (p.times.fps(from), p.times.len())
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

    const SHOWN: PresentOutcome = PresentOutcome::Shown {
        first: 0,
        retry: None,
    };

    #[test]
    fn period_two_runs_one_frame_ahead_then_waits_for_the_oldest() {
        let f = HostFenceId(3);
        let mut p = Pacer::new(usize::from(DEFAULT_PERIOD - 1));
        p.presented(1, (f, 10), &SHOWN, Vec::new());
        assert_eq!(p.must_wait(), None);
        p.presented(2, (f, 20), &SHOWN, Vec::new());
        assert_eq!(p.must_wait(), Some((f, 10)));
        assert_eq!(p.retire(|_| 15), vec![1]);
        assert_eq!(p.must_wait(), None);
        assert_eq!(p.retire(|_| 25), vec![2]);
        let w = p.take_window();
        assert_eq!((w.attempts, w.accepted, w.intervals), (2, 2, 1));
    }

    #[test]
    fn frames_in_flight_follow_the_titles_period() {
        let f = HostFenceId(1);
        let mut p = Pacer::new(1);
        assert_eq!(p.set_period(0), Err(BadPeriod(0)));
        assert_eq!(p.set_period(5), Err(BadPeriod(5)));
        // Period 1: no frame ahead; each frame waits for the one before.
        p.set_period(1).unwrap();
        p.presented(1, (f, 1), &SHOWN, Vec::new());
        assert_eq!(p.must_wait(), Some((f, 1)));
        // Period 4: three frames ahead.
        p.set_period(4).unwrap();
        assert_eq!(p.ahead(), 3);
        p.presented(2, (f, 2), &SHOWN, Vec::new());
        p.presented(3, (f, 3), &SHOWN, Vec::new());
        assert_eq!(p.must_wait(), None, "three in flight, three ahead");
        p.presented(4, (f, 4), &SHOWN, Vec::new());
        assert_eq!(p.must_wait(), Some((f, 1)));
    }

    /// A title presents with the null token while it starts (no frame-event token yet):
    /// the present is made, outside the token order, as the console makes it.
    #[test]
    fn a_present_without_a_frame_token_is_made() {
        let f = HostFenceId(0);
        let (a, b) = (Subresource::new(1, 0), Subresource::new(2, 0));
        let none = PresentFlags::NONE;
        let mut p = Pacer::new(1);
        p.admit(&[(a, 0)], none).unwrap();
        p.admit(&[(a, 0)], none).unwrap();
        assert_eq!(p.dropped(), 0, "no token, no frame dropped");
        // Tokens given later keep their order; a null-token present between them neither
        // moves it nor counts a drop.
        let t1 = p.new_token();
        let t2 = p.new_token();
        p.admit(&[(a, t1)], none).unwrap();
        p.admit(&[(a, 0)], none).unwrap();
        p.admit(&[(b, t2)], none).unwrap();
        assert_eq!(p.dropped(), 0);
        assert_eq!(
            p.admit(&[(a, t1)], none),
            Err(PresentRefusal::OutOfOrder { token: t1, last: t2 })
        );
        // "Do not wait" still answers "still drawing" for a resource being shown.
        p.presented(1, (f, 1), &SHOWN, vec![a]);
        assert_eq!(
            p.admit(&[(a, 0)], PresentFlags::DO_NOT_WAIT),
            Err(PresentRefusal::StillDrawing)
        );
    }

    #[test]
    fn presents_follow_token_order_and_do_not_wait_says_still_drawing() {
        let f = HostFenceId(0);
        let (a, b) = (Subresource::new(1, 0), Subresource::new(2, 0));
        let mut p = Pacer::new(1);
        let t1 = p.new_token();
        let t2 = p.new_token();
        assert!(t1 != 0 && t2 > t1);
        let none = PresentFlags::NONE;
        let dnw = PresentFlags::DO_NOT_WAIT;
        assert_eq!(
            p.admit(&[(a, 9)], none),
            Err(PresentRefusal::UnknownToken(9))
        );
        assert_eq!(
            p.admit(&[(a, t1), (b, t1), (a, t1)], none),
            Err(PresentRefusal::Planes(3))
        );
        p.admit(&[(a, t1)], none).unwrap();
        p.presented(1, (f, 5), &SHOWN, vec![a]);
        // `a` is queued for the screen: do-not-wait refuses, a plain present waits.
        assert_eq!(p.admit(&[(a, t2)], dnw), Err(PresentRefusal::StillDrawing));
        p.admit(&[(b, t2)], dnw).unwrap();
        p.presented(2, (f, 6), &SHOWN, vec![b]);
        // Token order: t1 after t2 is refused.
        assert_eq!(
            p.admit(&[(a, t1)], none),
            Err(PresentRefusal::OutOfOrder {
                token: t1,
                last: t2
            })
        );
        // Once both passed, `b` is on screen and `a` is free.
        assert_eq!(p.retire(|_| 6), vec![1, 2]);
        assert_eq!(p.admit(&[(b, t2)], dnw), Err(PresentRefusal::StillDrawing));
        p.admit(&[(a, t2)], dnw).unwrap();
        // A skipped token is a dropped frame, counted.
        let _t3 = p.new_token();
        let t4 = p.new_token();
        p.admit(&[(a, t4)], none).unwrap();
        assert_eq!(p.dropped(), 1);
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
