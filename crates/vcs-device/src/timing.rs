//! Time the title's threads spend in the device's methods: for each method timed, the
//! calls, their total and their longest, since the last [`take`] (the run's 5-second
//! line). Only methods that can take time are timed (submissions, presents, frame events,
//! fence waits, list closes and resets, resource creation), not the many that only note
//! a command or read a value (a fence's completed value, polled in loops).

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Per method: calls, total, longest.
static TIMES: Mutex<BTreeMap<&'static str, (u64, Duration, Duration)>> = Mutex::new(BTreeMap::new());

/// Times a method call until it is dropped.
pub struct Timed {
    what: &'static str,
    since: Instant,
}

impl Timed {
    #[must_use]
    pub fn new(what: &'static str) -> Self {
        Self { what, since: Instant::now() }
    }
}

impl Drop for Timed {
    fn drop(&mut self) {
        let took = self.since.elapsed();
        let mut t = TIMES.lock().unwrap_or_else(PoisonError::into_inner);
        let e = t.entry(self.what).or_default();
        e.0 += 1;
        e.1 += took;
        e.2 = e.2.max(took);
    }
}

/// The times since the last call, by method: (method, calls, total ms, longest ms), the
/// longest total first.
#[must_use]
pub fn take() -> Vec<(&'static str, u64, f64, f64)> {
    let t = std::mem::take(&mut *TIMES.lock().unwrap_or_else(PoisonError::into_inner));
    let mut v: Vec<_> = t.into_iter().map(|(k, (n, total, most))| (k, n, total.as_secs_f64() * 1e3, most.as_secs_f64() * 1e3)).collect();
    v.sort_by(|a, b| b.2.total_cmp(&a.2));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_are_counted_with_their_total_and_longest() {
        for ms in [2, 6] {
            let _t = Timed::new("test::method");
            std::thread::sleep(Duration::from_millis(ms));
        }
        let got = take();
        let (_, n, total, most) = got.iter().find(|e| e.0 == "test::method").copied().expect("timed");
        assert_eq!(n, 2);
        assert!(total >= 8.0 && most >= 6.0 && most <= total, "{total} {most}");
        assert!(take().iter().all(|e| e.0 != "test::method"), "taken");
    }
}
