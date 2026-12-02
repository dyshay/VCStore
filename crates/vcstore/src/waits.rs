//! The work graph's memory waits, met on the CPU (`vcs_graph::MemoryWaits`).
//!
//! Milestone A sends every memory wait the CPU path (label→fence is cut
//! from A): the graph knows no value ahead ([`MemoryWaits::known_value`] is `None`), and a
//! wait is met when the title's memory holds a value that meets it. A thread looks at the
//! waits pending every millisecond, and at once when it is poked (a label landed); a wait
//! met when it is asked for is met at once, on the asking thread.
//!
//! How often and with what latency is measured from the counters.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use vcs_graph::{MemoryWaits, WaitMemory, Wake, Width};

/// Reads `out.len()` bytes of title memory at an address; false if it cannot.
pub type Reader = Box<dyn Fn(u64, &mut [u8]) -> bool + Send + Sync>;

const LOOK: Duration = Duration::from_millis(1);

struct Inner {
    pending: Mutex<Vec<(WaitMemory, Wake)>>,
    poked: Condvar,
    stop: AtomicBool,
    read: Reader,
    /// Waits met at once, met later by the thread, and looks at memory.
    met_at_once: AtomicU64,
    met_later: AtomicU64,
    looks: AtomicU64,
}

impl Inner {
    fn holds(&self, wait: &WaitMemory) -> bool {
        self.looks.fetch_add(1, Ordering::Relaxed);
        self.value(wait.addr, wait.width).is_some_and(|v| wait.holds_for(v))
    }

    /// The value at `addr` now, if it can be read.
    fn value(&self, addr: u64, width: Width) -> Option<u64> {
        let bytes = match width {
            Width::W32 => 4,
            Width::W64 => 8,
        };
        let mut buf = [0u8; 8];
        (self.read)(addr, &mut buf[..bytes]).then(|| u64::from_le_bytes(buf))
    }
}

/// Counters, for the run's log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitCounters {
    pub met_at_once: u64,
    pub met_later: u64,
    pub pending: u64,
    pub looks: u64,
}

/// The CPU path of memory waits (module documentation).
pub struct CpuWaits {
    inner: Arc<Inner>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl CpuWaits {
    /// Starts the looking thread over `read`.
    pub fn spawn(read: Reader) -> Arc<Self> {
        let inner = Arc::new(Inner {
            pending: Mutex::new(Vec::new()),
            poked: Condvar::new(),
            stop: AtomicBool::new(false),
            read,
            met_at_once: AtomicU64::new(0),
            met_later: AtomicU64::new(0),
            looks: AtomicU64::new(0),
        });
        let i = Arc::clone(&inner);
        let thread = std::thread::Builder::new()
            .name("vcstore-waits".into())
            .spawn(move || look(&i))
            .ok();
        Arc::new(Self {
            inner,
            thread: Mutex::new(thread),
        })
    }

    /// Something landed: look now.
    pub fn poke(&self) {
        self.inner.poked.notify_all();
    }

    pub fn counters(&self) -> WaitCounters {
        WaitCounters {
            met_at_once: self.inner.met_at_once.load(Ordering::Relaxed),
            met_later: self.inner.met_later.load(Ordering::Relaxed),
            pending: self.inner.pending.lock().unwrap_or_else(PoisonError::into_inner).len() as u64,
            looks: self.inner.looks.load(Ordering::Relaxed),
        }
    }

    /// Ends the looking thread (waits still pending are never met).
    pub fn stop(&self) {
        self.inner.stop.store(true, Ordering::Release);
        self.inner.poked.notify_all();
        if let Some(t) = self.thread.lock().unwrap_or_else(PoisonError::into_inner).take() {
            let _ = t.join();
        }
    }
}

impl Drop for CpuWaits {
    fn drop(&mut self) {
        self.stop();
    }
}

fn look(inner: &Inner) {
    let mut pending = inner.pending.lock().unwrap_or_else(PoisonError::into_inner);
    while !inner.stop.load(Ordering::Acquire) {
        if pending.is_empty() {
            pending = inner.poked.wait_timeout(pending, LOOK * 50).unwrap_or_else(PoisonError::into_inner).0;
            continue;
        }
        let mut met = Vec::new();
        let mut i = 0;
        while i < pending.len() {
            if inner.holds(&pending[i].0) {
                met.push(pending.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
        if !met.is_empty() {
            drop(pending);
            inner.met_later.fetch_add(met.len() as u64, Ordering::Relaxed);
            for wake in met {
                wake();
            }
            pending = inner.pending.lock().unwrap_or_else(PoisonError::into_inner);
            continue;
        }
        pending = inner.poked.wait_timeout(pending, LOOK).unwrap_or_else(PoisonError::into_inner).0;
    }
}

impl MemoryWaits for CpuWaits {
    fn known_value(&self, _addr: u64, _width: Width) -> Option<u64> {
        None
    }

    fn notify_when(&self, wait: WaitMemory, wake: Wake) {
        if self.inner.holds(&wait) {
            self.inner.met_at_once.fetch_add(1, Ordering::Relaxed);
            wake();
            return;
        }
        self.inner.pending.lock().unwrap_or_else(PoisonError::into_inner).push((wait, wake));
        self.inner.poked.notify_all();
    }

    /// The value a held wait sees, in the run's line when the graph is stuck.
    fn peek(&self, addr: u64, width: Width) -> Option<u64> {
        self.inner.value(addr, width)
    }
}

/// Reads title memory with the OS's copy, which fails instead of faulting.
#[cfg(windows)]
pub fn title_reader() -> Reader {
    use vcs_mem::{Backing, PhysSpan, Span, TitleMemory};
    Box::new(|at, out| {
        let mut t = vcs_mem::win::ProcessTitle;
        t.read(at, PhysSpan::new(Backing::Section(0), Span::new(0, 0)), out).is_ok()
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;
    use std::sync::mpsc;

    use vcs_graph::Compare;

    use super::*;

    #[test]
    fn waits_are_met_at_once_or_when_memory_holds_the_value() {
        let cell = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&cell);
        let at = Arc::as_ptr(&cell) as u64;
        let waits = CpuWaits::spawn(Box::new(move |addr, out| {
            assert_eq!(addr, at);
            out.copy_from_slice(&c.load(Ordering::SeqCst).to_le_bytes()[..out.len()]);
            true
        }));
        assert_eq!(waits.known_value(at, Width::W32), None);
        assert_eq!(waits.peek(at, Width::W32), Some(0), "what a stuck line shows");

        let (tx, rx) = mpsc::channel();
        let t = tx.clone();
        waits.notify_when(WaitMemory::new(at, Width::W32, Compare::Equal, 0), Box::new(move || t.send(0).unwrap()));
        assert_eq!(rx.try_recv(), Ok(0), "met at once, on this thread");

        let t = tx.clone();
        waits.notify_when(
            WaitMemory::new(at, Width::W32, Compare::GreaterEqual, 5),
            Box::new(move || t.send(5).unwrap()),
        );
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err(), "not yet");
        cell.store(7, Ordering::SeqCst);
        waits.poke();
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(5));
        let c = waits.counters();
        assert_eq!((c.met_at_once, c.met_later, c.pending), (1, 1, 0));

        // Pending at the end: never met, and the thread ends.
        waits.notify_when(WaitMemory::new(at, Width::W32, Compare::Equal, 1), Box::new(move || tx.send(1).unwrap()));
        waits.stop();
        assert!(rx.try_recv().is_err());
    }
}
