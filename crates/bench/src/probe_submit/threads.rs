//! Busy time per thread, from the CPU cycles Windows charges each thread
//! (`QueryThreadCycleTime`): time a thread waits is not counted, time it spins is.
//! Cycles are turned into time with a rate measured at start against the performance
//! counter.

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::System::WindowsProgramming::QueryThreadCycleTime;

/// What a thread is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// The title's thread: records the lists, writes constants, executes them.
    Title,
    /// The frame thread: the work graph's submitting thread.
    Submit,
    /// A worker translating segments.
    Worker,
    /// The back end's lander (labels and `mem`'s landings after each fence).
    Lander,
    /// The CPU path of memory waits.
    Waits,
}

/// The threads of a run (module documentation).
#[derive(Default)]
pub struct Threads {
    list: Mutex<Vec<(Role, usize)>>,
}

fn cycles_of(handle: usize) -> u64 {
    let mut c = 0u64;
    // SAFETY: a handle of ours with query access, kept open for the run; the out
    // pointer is a local.
    let _ = unsafe { QueryThreadCycleTime(HANDLE(handle as *mut _), &raw mut c) };
    c
}

impl Threads {
    /// The calling thread, as `role`.
    pub fn register(&self, role: Role) {
        // SAFETY: opens the calling thread for queries; the handle is kept for the run.
        let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, false, GetCurrentThreadId()) };
        if let Ok(h) = h {
            self.list.lock().unwrap_or_else(PoisonError::into_inner).push((role, h.0 as usize));
        }
    }

    /// Cycles of every thread registered so far, in registration order.
    pub fn snapshot(&self) -> Vec<(Role, u64)> {
        let list = self.list.lock().unwrap_or_else(PoisonError::into_inner).clone();
        list.into_iter().map(|(r, h)| (r, cycles_of(h))).collect()
    }
}

/// Thread cycles per nanosecond on this PC: a thread spun for 200 ms.
#[must_use]
pub fn cycles_per_ns() -> f64 {
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    let t = Instant::now();
    // SAFETY: the calling thread's pseudo handle; out pointers are locals.
    unsafe {
        let me = GetCurrentThread();
        let _ = QueryThreadCycleTime(me, &raw mut c0);
        while t.elapsed() < Duration::from_millis(200) {
            std::hint::spin_loop();
        }
        let _ = QueryThreadCycleTime(me, &raw mut c1);
    }
    (c1 - c0) as f64 / t.elapsed().as_nanos() as f64
}
