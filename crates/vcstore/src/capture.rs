//! Frame captures for sharing progress: PNGs of the image the swap chain presents, in
//! the run folder's `frames\` (never the repository: run folders are refused inside it).
//!
//! The first presented frame and the last image are always captured;
//! `VCSTORE_CAPTURE_EVERY_S=<seconds>` (off by default) adds one every so many seconds.
//! At most [`CAP`] a run. The swap chain copies the image into a read-back buffer on the
//! list that presents it (`vcs_gpu_back::d3d12::SwapChain`); a thread of ours waits for
//! the card and writes the file, so a capture costs the frame one copy.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use vcs_gpu_back::d3d12::{CaptureSink, D3d12Host, Readback};

/// Captures a run writes at most.
pub const CAP: u32 = 200;

/// The capture interval asked for (`VCSTORE_CAPTURE_EVERY_S`), if any.
fn every_from(value: Option<&str>) -> Option<Duration> {
    let s: f64 = value?.trim().parse().ok()?;
    (s.is_finite() && s > 0.0).then(|| Duration::from_secs_f64(s))
}

/// Which frames are captured.
pub struct Policy {
    every: Option<Duration>,
    last: Option<Instant>,
    taken: u32,
}

impl Policy {
    #[must_use]
    pub fn new(every: Option<Duration>) -> Self {
        Self { every, last: None, taken: 0 }
    }

    /// From the environment.
    #[must_use]
    pub fn from_env() -> Self {
        Self::new(every_from(std::env::var("VCSTORE_CAPTURE_EVERY_S").ok().as_deref()))
    }

    /// Whether the frame presented `now` is captured (and counts it if so).
    pub fn wanted(&mut self, now: Instant) -> bool {
        if self.taken >= CAP {
            return false;
        }
        let due = match (self.last, self.every) {
            (None, _) => true,
            (Some(last), Some(every)) => now.duration_since(last) >= every,
            (Some(_), None) => false,
        };
        if due {
            self.last = Some(now);
            self.taken += 1;
        }
        due
    }

    /// Whether another capture fits under the cap (the one at the end).
    pub fn take_last(&mut self) -> bool {
        if self.taken >= CAP {
            return false;
        }
        self.taken += 1;
        true
    }
}

/// The sink the swap chain calls.
struct Sink {
    policy: Arc<std::sync::Mutex<Policy>>,
    tx: Sender<Readback>,
}

impl CaptureSink for Sink {
    fn wanted(&mut self) -> bool {
        self.policy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).wanted(Instant::now())
    }
    fn taken(&mut self, readback: Readback) {
        let _ = self.tx.send(readback);
    }
}

/// The writer thread and what feeds it.
pub struct Captures {
    policy: Arc<std::sync::Mutex<Policy>>,
    tx: Option<Sender<Readback>>,
    thread: Option<JoinHandle<u32>>,
}

/// `frames\frame-00001.png` and on.
fn name(dir: &std::path::Path, n: u32) -> PathBuf {
    dir.join(format!("frame-{n:05}.png"))
}

fn write_all(host: &D3d12Host, rx: &Receiver<Readback>, dir: &std::path::Path) -> u32 {
    let mut n = 0;
    for r in rx {
        let start = Instant::now();
        while host.queue_completed(r.queue) < r.value {
            if start.elapsed() > Duration::from_secs(10) {
                tracing::warn!("a frame capture's copy did not finish: left out");
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        if host.queue_completed(r.queue) < r.value {
            continue;
        }
        let Some(png) = r.rgba().and_then(|rgba| vcs_gpu_back::capture::png_rgba(r.width, r.height, &rgba, 1)) else {
            tracing::warn!("a frame capture did not read back");
            continue;
        };
        n += 1;
        let path = name(dir, n);
        match std::fs::write(&path, png) {
            Ok(()) => tracing::info!(path = %path.display(), "frame captured"),
            Err(e) => tracing::warn!(%e, path = %path.display(), "frame capture not written"),
        }
    }
    n
}

impl Captures {
    /// Starts the writer for the run folder `run`; the sink to give the swap chain.
    pub fn start(host: Arc<D3d12Host>, run: &std::path::Path) -> std::io::Result<(Self, Box<dyn CaptureSink>)> {
        let dir = run.join("frames");
        vcs_core::ensure_outside_repo(&dir).map_err(|e| std::io::Error::other(e.to_string()))?;
        std::fs::create_dir_all(&dir)?;
        let policy = Arc::new(std::sync::Mutex::new(Policy::from_env()));
        let (tx, rx) = channel();
        let thread = std::thread::Builder::new()
            .name("vcstore-captures".into())
            .spawn(move || write_all(&host, &rx, &dir))?;
        let sink = Box::new(Sink {
            policy: Arc::clone(&policy),
            tx: tx.clone(),
        });
        Ok((
            Self {
                policy,
                tx: Some(tx),
                thread: Some(thread),
            },
            sink,
        ))
    }

    /// The capture at the end (if under the cap), then waits for every file.
    pub fn finish(mut self, last: Option<Readback>) -> u32 {
        let fits = self.policy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take_last();
        if let (true, Some(r), Some(tx)) = (fits, last, self.tx.as_ref()) {
            let _ = tx.send(r);
        }
        self.tx = None;
        self.thread.take().and_then(|t| t.join().ok()).unwrap_or(0)
    }

    /// Whether another capture fits (the swap chain asks before copying the last image).
    #[must_use]
    pub fn room(&self) -> bool {
        self.policy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).taken < CAP
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_are_read_and_bad_values_turn_it_off() {
        assert_eq!(every_from(Some(" 2.5 ")), Some(Duration::from_millis(2500)));
        for bad in [None, Some(""), Some("0"), Some("-1"), Some("x"), Some("inf")] {
            assert_eq!(every_from(bad), None, "{bad:?}");
        }
    }

    /// The first frame always; then one per interval; never past the cap.
    #[test]
    fn the_first_frame_then_one_per_interval_up_to_the_cap() {
        let t = Instant::now();
        let mut off = Policy::new(None);
        assert!(off.wanted(t));
        assert!(!off.wanted(t + Duration::from_secs(100)), "off: the first frame only");
        assert!(off.take_last());
        let mut p = Policy::new(Some(Duration::from_secs(1)));
        assert!(p.wanted(t));
        assert!(!p.wanted(t + Duration::from_millis(500)));
        assert!(p.wanted(t + Duration::from_millis(1000)));
        let mut n = 2;
        for s in 2..1000 {
            if p.wanted(t + Duration::from_secs(s)) {
                n += 1;
            }
        }
        assert_eq!(n, CAP);
        assert!(!p.take_last(), "the cap holds the one at the end too");
    }

    /// What the writer writes is a PNG of the frame (the encoder's own test is in
    /// `vcs-gpu-back`).
    #[test]
    fn frame_names_are_numbered() {
        assert!(name(std::path::Path::new("r"), 7).ends_with("frame-00007.png"));
    }
}
