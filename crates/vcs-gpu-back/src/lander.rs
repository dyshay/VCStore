//! The thread that lands what the card finished: `mem`'s G→C writes and labels, each
//! submission as soon as its own queue has passed it.
//!
//! The submitting thread only places submissions on the [`Timeline`]; this thread waits
//! on the host fences they stand behind, and when a submission has passed, tells `mem`
//! ([`MemBridge::passed`]), which lands it and performs its labels whose value depends on
//! memory or a clock; then, when the prefix all of whose submissions passed has grown,
//! the hooks (descriptor ring, tests). A label lands at its own queue's fence, not at
//! the end of a frame and not behind other queues: labels and fences the title polls in
//! memory are landed early, which is what lets a title thread that spins on one see it
//! while another queue waits for that thread.
//!
//! With nothing placed it sleeps on a condition variable; with work in flight it waits on
//! the fences themselves, 2 ms at a time so that a submission placed meanwhile, behind
//! another fence, is not missed for long.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vcs_graph::WriteLabel;

use crate::host::{Host, HostFenceId};
use crate::mem_bridge::{MemBridge, lock};
use crate::timeline::Timeline;

type Hook = Box<dyn Fn(u64) + Send>;

struct Shared {
    timeline: Mutex<Timeline>,
    cv: Condvar,
    stop: AtomicBool,
    hooks: Mutex<Vec<Hook>>,
    /// The last number landed, and a condition for those waiting on it.
    landed: Mutex<u64>,
    landed_cv: Condvar,
}

/// The landing thread and the timeline it follows.
pub struct Lander {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

const SLICE: Duration = Duration::from_millis(2);

impl Lander {
    /// Starts the thread.
    pub fn spawn<H: Host, B: MemBridge>(host: Arc<H>, bridge: Arc<B>) -> Self {
        let shared = Arc::new(Shared {
            timeline: Mutex::new(Timeline::new()),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
            hooks: Mutex::new(Vec::new()),
            landed: Mutex::new(0),
            landed_cv: Condvar::new(),
        });
        let s = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("vcs-gpu-back-lander".into())
            .spawn(move || run(&s, &*host, &*bridge))
            .expect("spawning the lander");
        Self {
            shared,
            thread: Some(thread),
        }
    }

    /// A new submission with these labels; its number.
    #[must_use = "the number places the submission"]
    pub fn push(&self, labels: Vec<WriteLabel>) -> u64 {
        lock(&self.shared.timeline).push(labels)
    }

    /// Submission `seq` is done once `at` passes (`None`: once those before it are).
    pub fn place(&self, seq: u64, at: Option<(HostFenceId, u64)>) {
        lock(&self.shared.timeline).place(seq, at);
        self.shared.cv.notify_all();
    }

    /// Called with each landed prefix (every submission up to it has passed), after
    /// `mem` has landed it.
    pub fn on_landed(&self, hook: impl Fn(u64) + Send + 'static) {
        lock(&self.shared.hooks).push(Box::new(hook));
    }

    /// The last number below which every submission has landed.
    #[must_use]
    pub fn landed(&self) -> u64 {
        *lock(&self.shared.landed)
    }

    /// The last number given.
    #[must_use]
    pub fn last(&self) -> u64 {
        lock(&self.shared.timeline).last()
    }

    /// Waits until `seq` has landed, or `timeout`: whether it has.
    pub fn wait_landed(&self, seq: u64, timeout: Duration) -> bool {
        let end = Instant::now() + timeout;
        let mut landed = lock(&self.shared.landed);
        while *landed < seq {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            landed = self
                .shared
                .landed_cv
                .wait_timeout(landed, left)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
        true
    }
}

impl Drop for Lander {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.cv.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run<H: Host, B: MemBridge>(s: &Shared, host: &H, bridge: &B) {
    let mut announced = 0;
    loop {
        // `VCSTORE_TRACE_ADDR`: a change seen here, with no traced submission passed, is
        // not one of the card's writes that we landed.
        vcs_mem::traced::look("the lander, between passes");
        let mut timeline = lock(&s.timeline);
        let passed = timeline.take_passed(|f| host.completed(f));
        let upto = timeline.landed();
        if !passed.is_empty() || upto > announced {
            drop(timeline);
            let clock = |source| host.clock(source);
            for (seq, labels) in &passed {
                bridge.passed(*seq, labels, &clock);
                if vcs_mem::traced::on() {
                    crate::verify::passed(*seq, vcs_mem::traced::read_into);
                }
                if vcs_mem::traced::passed(*seq) {
                    tracing::info!(
                        seq,
                        "trace-addr passed: its queue passed it and mem landed it"
                    );
                    vcs_mem::traced::landed(*seq);
                }
            }
            vcs_mem::traced::look("the lander, after landing");
            if upto > announced {
                announced = upto;
                for hook in lock(&s.hooks).iter() {
                    hook(upto);
                }
                *lock(&s.landed) = upto;
                s.landed_cv.notify_all();
            }
            continue;
        }
        if s.stop.load(Ordering::Acquire) {
            return;
        }
        let targets = timeline.next_targets();
        if targets.is_empty() {
            let _ = s.cv.wait_timeout(timeline, SLICE * 5);
            continue;
        }
        drop(timeline);
        if host.wait_cpu(&targets, SLICE).is_err() {
            // A lost device: fences read `u64::MAX`, so everything placed lands on the
            // next pass; nothing to wait for.
            std::thread::sleep(SLICE);
        }
    }
}
