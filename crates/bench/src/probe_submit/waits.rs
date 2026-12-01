//! The work graph's memory waits met on the CPU, as `vcstore run` meets them: the same
//! code as `crates/vcstore/src/waits.rs` (a binary crate, so it cannot be imported),
//! less its counters and tests. A thread looks at the pending waits every millisecond,
//! and at once when poked (a label landed); a wait met when asked for is met at once.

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
    met_at_once: AtomicU64,
    met_later: AtomicU64,
}

impl Inner {
    fn holds(&self, wait: &WaitMemory) -> bool {
        let bytes = match wait.width {
            Width::W32 => 4,
            Width::W64 => 8,
        };
        let mut buf = [0u8; 8];
        (self.read)(wait.addr, &mut buf[..bytes]) && wait.holds_for(u64::from_le_bytes(buf))
    }
}

/// The CPU path of memory waits.
pub struct CpuWaits {
    inner: Arc<Inner>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl CpuWaits {
    /// Starts the looking thread over `read`; `started` runs first on that thread.
    pub fn spawn(read: Reader, started: impl FnOnce() + Send + 'static) -> Arc<Self> {
        let inner = Arc::new(Inner {
            pending: Mutex::new(Vec::new()),
            poked: Condvar::new(),
            stop: AtomicBool::new(false),
            read,
            met_at_once: AtomicU64::new(0),
            met_later: AtomicU64::new(0),
        });
        let i = Arc::clone(&inner);
        let thread = std::thread::Builder::new()
            .name("probe-waits".into())
            .spawn(move || {
                started();
                look(&i);
            })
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

    /// Waits met when asked for, and met later.
    pub fn met(&self) -> (u64, u64) {
        (self.inner.met_at_once.load(Ordering::Relaxed), self.inner.met_later.load(Ordering::Relaxed))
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
}

/// Reads title memory with the OS's copy, which fails instead of faulting.
pub fn title_reader() -> Reader {
    use vcs_mem::{Backing, PhysSpan, Span, TitleMemory};
    Box::new(|at, out| {
        let mut t = vcs_mem::win::ProcessTitle;
        t.read(at, PhysSpan::new(Backing::Section(0), Span::new(0, 0)), out).is_ok()
    })
}
