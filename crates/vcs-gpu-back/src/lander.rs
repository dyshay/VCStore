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
//!
//! For the run's 5-second line it measures, per host queue ([`take_latency`]): how long a
//! submission waits from its fence being seen passed to its labels and fence reaching the
//! title (the end of `MemBridge::passed`), and how many passed submissions wait when a
//! retire begins. After each retire it looks at the fences again (without taking
//! anything), so a submission the card passed while the lander was busy landing others is
//! stamped then, not when the lander is free again.

use std::collections::BTreeMap;
use std::fmt;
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
    /// The queue each host fence is, for the log ([`Lander::name_fence`]).
    names: Mutex<BTreeMap<HostFenceId, String>>,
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
            names: Mutex::new(BTreeMap::new()),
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

    /// Names the queue that `fence` is the host fence of, for the 5-second line.
    pub fn name_fence(&self, fence: HostFenceId, name: String) {
        lock(&self.shared.names).insert(fence, name);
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
        let passed = timeline.take_passed_entries(|f| host.completed(f), Instant::now());
        let upto = timeline.landed();
        if !passed.is_empty() || upto > announced {
            drop(timeline);
            let clock = |source| host.clock(source);
            // Passed submissions not taken yet, as the last look after a retire found them.
            let mut waiting = 0;
            for (i, p) in passed.iter().enumerate() {
                let seq = p.seq;
                // The log's look: passed submissions waiting as this retire begins (the
                // rest of this batch, and those the card passed since it was taken).
                let backlog = passed.len() - i - 1 + waiting;
                bridge.passed(seq, &p.labels, &clock);
                note_retire(s, p, backlog, Instant::now());
                // What the card passed during this retire is stamped now, not when the
                // lander is free again.
                waiting = lock(&s.timeline).stamp_passed(|f| host.completed(f), Instant::now());
                if vcs_mem::traced::passed(seq) {
                    tracing::info!(
                        seq,
                        "trace-addr passed: its queue passed it and mem landed it"
                    );
                    vcs_mem::traced::landed(seq);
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

/// One queue's retires since the last [`take_latency`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueueLatency {
    /// Submissions retired.
    pub retires: u64,
    /// Labels they gave the title.
    pub labels: u64,
    /// For each retired submission with labels, microseconds from its fence seen passed
    /// to its labels and fence given to the title.
    pub label_us: Vec<u64>,
    /// The same for every retired submission: summed, and the longest.
    pub all_us: u64,
    pub all_most_us: u64,
    /// Passed submissions (all queues) waiting when each retire began: summed, and the
    /// most.
    pub backlog: u64,
    pub backlog_most: u64,
}

/// What [`take_latency`] gives: by queue name (`at once` for a submission nothing came
/// before on its queue).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Latency(pub BTreeMap<String, QueueLatency>);

static LATENCY: Mutex<BTreeMap<String, QueueLatency>> = Mutex::new(BTreeMap::new());

/// For the run's 5-second line: each queue's retires since the last call.
#[must_use]
pub fn take_latency() -> Latency {
    Latency(std::mem::take(&mut *lock(&LATENCY)))
}

fn note_retire(s: &Shared, p: &crate::timeline::Passed, backlog: usize, done: Instant) {
    let us = u64::try_from(done.saturating_duration_since(p.seen).as_micros()).unwrap_or(u64::MAX);
    let name = p.fence.map_or_else(
        || "at once".to_owned(),
        |f| lock(&s.names).get(&f).cloned().unwrap_or_else(|| format!("fence {}", f.0)),
    );
    let mut all = lock(&LATENCY);
    let q = all.entry(name).or_default();
    q.retires += 1;
    q.labels += p.labels.len() as u64;
    if !p.labels.is_empty() {
        q.label_us.push(us);
    }
    q.all_us += us;
    q.all_most_us = q.all_most_us.max(us);
    q.backlog += backlog as u64;
    q.backlog_most = q.backlog_most.max(backlog as u64);
}

impl fmt::Display for Latency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |us: u64| us as f64 / 1000.0;
        for (i, (name, q)) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str("; ")?;
            }
            let mut sorted = q.label_us.clone();
            sorted.sort_unstable();
            let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0);
            let longest = sorted.last().copied().unwrap_or(0);
            let sum: u64 = sorted.iter().sum();
            write!(
                f,
                "{name}: retires={} labels={} labelled={} label_ms sum={:.1} median={:.2} longest={:.1} all_ms sum={:.1} longest={:.1} backlog mean={:.2} most={}",
                q.retires,
                q.labels,
                sorted.len(),
                ms(sum),
                ms(median),
                ms(longest),
                ms(q.all_us),
                ms(q.all_most_us),
                q.backlog as f64 / q.retires.max(1) as f64,
                q.backlog_most,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_latency_line_gives_each_queue_its_median_and_longest() {
        let mut queues = BTreeMap::new();
        queues.insert(
            "Graphics0".to_owned(),
            QueueLatency {
                retires: 4,
                labels: 3,
                label_us: vec![3000, 1000, 2000],
                all_us: 6500,
                all_most_us: 3000,
                backlog: 6,
                backlog_most: 3,
            },
        );
        queues.insert("at once".to_owned(), QueueLatency { retires: 1, ..QueueLatency::default() });
        let line = Latency(queues).to_string();
        assert!(
            line.starts_with("Graphics0: retires=4 labels=3 labelled=3 label_ms sum=6.0 median=2.00 longest=3.0 all_ms sum=6.5 longest=3.0 backlog mean=1.50 most=3; at once: retires=1"),
            "{line}"
        );
    }
}
