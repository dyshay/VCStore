// VCStore: the console CPU's user-mode monitor and wait (MONITORX / MWAITX).
// Copyright (C) 2026 the VCStore contributors
//
// This program is free software: you can redistribute it and/or modify it under the terms of
// the GNU General Public License as published by the Free Software Foundation, either version 3
// of the License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
// without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See
// the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along with this program.
// If not, see <https://www.gnu.org/licenses/>.
//
// Clean-room implementation from AMD's public manuals; written without reading VIctory's or XCL's console_insn

//! `MONITORX` and `MWAITX` (AMD64 Architecture Programmer's Manual, vol. 3, ch. 3), for
//! `console_insn`.
//!
//! What the manual promises, restated:
//! - `MONITORX` arms a monitor on the address range (a cache line) holding rAX.
//! - `MWAITX` then waits until a store to that range, or another event: an interrupt, the
//!   optional timer, or an implementation-specific reason. It may end early for any of those,
//!   so code around it checks its own condition in a loop. A store made between `MONITORX`
//!   and `MWAITX` ends the wait at once. Without an armed monitor it does not wait.
//! - `ECX[1]` enables the timer and `EBX` then holds the longest wait, counted at the rate of
//!   the time-stamp counter.
//!
//! Here `MONITORX` keeps the line's address and a copy of its 64 bytes, per thread. `MWAITX`
//! waits until the line's bytes differ from the copy (a store that wrote the same bytes is
//! not seen; the title's loop re-checks anyway), the timer runs out, the page stops being
//! readable, or [`WAIT_CAP`] passes, which stands for the interrupts that end a console
//! thread's wait now and then. The wait spins a little, then yields the processor.
//!
//! What the waits did is told every 5 s in the log (`monitor/wait in the last 5 s`): which
//! lines were waited on and the value there, how long, and how each wait ended.

use std::cell::Cell;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The line a monitor covers (as `CLZERO`'s, `CPUID Fn8000_0005_ECX` on Zen 2).
const LINE: u64 = 64;

/// The longest one emulated `MWAITX` waits with no store and no timer: then it ends as an
/// interrupt would end it on the console.
pub(crate) const WAIT_CAP: Duration = Duration::from_millis(2);

/// Checks done spinning before yielding the processor.
const SPINS: u32 = 256;

/// What a thread's `MONITORX` armed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Armed {
    /// rAX as `MONITORX` saw it (the place the title reads).
    pub addr: u64,
    /// The line's bytes then.
    pub bytes: [u64; 8],
}

thread_local! {
    static ARMED: Cell<Option<Armed>> = const { Cell::new(None) };
}

/// The 64 bytes of the line at `line` (aligned).
///
/// # Safety
/// The line is readable.
unsafe fn read_line(line: u64) -> [u64; 8] {
    let p = line as *const u64;
    // SAFETY: the caller's line.
    std::array::from_fn(|i| unsafe { p.add(i).read_volatile() })
}

/// `MONITORX` at `addr`: arms this thread's monitor if the line can be read, disarms it
/// otherwise (a following `MWAITX` then does not wait). `readable` says whether the page
/// holding the line can be read now.
pub(crate) fn monitor(addr: u64, readable: impl Fn(u64) -> bool) {
    let line = addr & !(LINE - 1);
    let armed = readable(line).then(|| Armed {
        addr,
        // SAFETY: readable, checked just above.
        bytes: unsafe { read_line(line) },
    });
    ARMED.set(armed);
    STATS.monitors();
}

/// How a wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum End {
    /// No monitor armed (or its page no longer readable at the start): no wait.
    Unarmed,
    /// The line had already changed when `MWAITX` came.
    AtOnce,
    /// The line changed while waiting.
    Changed,
    /// The timer (`ECX[1]`, `EBX`) ran out.
    Timer,
    /// [`WAIT_CAP`] passed (or the page stopped being readable): an early end.
    Cap,
}

/// `MWAITX` with `ecx` and `ebx` as the thread holds them: waits as the module says and
/// disarms the monitor (a monitor serves one wait).
pub(crate) fn mwaitx(ecx: u32, ebx: u32, readable: impl Fn(u64) -> bool) {
    let timer = (ecx & 2 != 0).then_some(u64::from(ebx));
    let armed = ARMED.take();
    let start = Instant::now();
    let end = match armed {
        Some(armed) => wait(&armed, timer, WAIT_CAP, &readable),
        None => {
            std::hint::spin_loop();
            End::Unarmed
        }
    };
    if let Some(armed) = armed {
        let line = armed.addr & !(LINE - 1);
        let value = readable(line).then(|| {
            // SAFETY: readable, checked just above. Reads the quadword holding rAX.
            unsafe { ((armed.addr & !7) as *const u64).read_volatile() }
        });
        STATS.waited(armed.addr, value, end, timer, start.elapsed());
    } else {
        STATS.waited(0, None, end, timer, start.elapsed());
    }
}

/// The time-stamp counter.
fn tsc() -> u64 {
    // SAFETY: RDTSC is in every x86-64 CPU and has no side effects.
    unsafe { std::arch::x86_64::_rdtsc() }
}

/// Waits for the line `armed` names to differ from its copy, for `timer` time-stamp counts
/// at most (0 ends at once), and for `cap` at most. `readable` is asked before each read
/// after the spinning start, so a page made unreadable meanwhile ends the wait instead of
/// faulting here.
pub(crate) fn wait(
    armed: &Armed,
    timer: Option<u64>,
    cap: Duration,
    readable: &impl Fn(u64) -> bool,
) -> End {
    let line = armed.addr & !(LINE - 1);
    if !readable(line) {
        return End::Unarmed;
    }
    // SAFETY: (every read) readable, checked before.
    if unsafe { read_line(line) } != armed.bytes {
        return End::AtOnce;
    }
    let deadline = timer.map(|t| tsc().saturating_add(t));
    let start = Instant::now();
    let mut n = 0u32;
    loop {
        if deadline.is_some_and(|d| tsc() >= d) {
            return End::Timer;
        }
        if n < SPINS {
            std::hint::spin_loop();
            n += 1;
        } else {
            if start.elapsed() >= cap || !readable(line) {
                return End::Cap;
            }
            std::thread::yield_now();
        }
        // SAFETY: readable (checked at the start, and again before each read while yielding;
        // the window between is the title's own load's).
        if unsafe { read_line(line) } != armed.bytes {
            return End::Changed;
        }
    }
}

/// What the waits of the last 5 s did, for the log.
struct Window {
    since: Option<Instant>,
    monitors: u64,
    ends: [u64; 5],
    waited: Duration,
    longest: Duration,
    timer_min: u64,
    timer_max: u64,
    /// The places waited on most: (rAX, waits, last value read there).
    places: [(u64, u64, Option<u64>); 4],
    /// Waits on places beyond those four.
    other_places: u64,
}

impl Window {
    const fn new() -> Self {
        Window {
            since: None,
            monitors: 0,
            ends: [0; 5],
            waited: Duration::ZERO,
            longest: Duration::ZERO,
            timer_min: u64::MAX,
            timer_max: 0,
            places: [(0, 0, None); 4],
            other_places: 0,
        }
    }

    fn line(&self, now: Instant) -> String {
        let waits: u64 = self.ends.iter().sum();
        let secs = self.since.map_or(0.0, |s| (now - s).as_secs_f64());
        let mut places: Vec<String> = self
            .places
            .iter()
            .filter(|p| p.1 > 0)
            .map(|&(addr, n, value)| match value {
                Some(v) => format!("{addr:#x} x{n} value {v:#x}"),
                None => format!("{addr:#x} x{n} unreadable"),
            })
            .collect();
        if self.other_places > 0 {
            places.push(format!("{} on other places", self.other_places));
        }
        let timer = if self.timer_max > 0 || self.timer_min == 0 {
            format!("{}..{} counts", self.timer_min, self.timer_max)
        } else {
            "none".to_owned()
        };
        format!(
            "{waits} waits, {} monitors in {secs:.1} s; ended: changed {}, at once {}, timer {}, \
             cap {}, unarmed {}; waiting {:.1} ms in all, longest {} us; timer asked {timer}; \
             places: {}",
            self.monitors,
            self.ends[End::Changed as usize],
            self.ends[End::AtOnce as usize],
            self.ends[End::Timer as usize],
            self.ends[End::Cap as usize],
            self.ends[End::Unarmed as usize],
            self.waited.as_secs_f64() * 1e3,
            self.longest.as_micros(),
            places.join("; "),
        )
    }
}

struct Stats(Mutex<Window>);

static STATS: Stats = Stats(Mutex::new(Window::new()));

/// How often the log hears of the waits.
const LOG_EVERY: Duration = Duration::from_secs(5);

impl Stats {
    fn monitors(&self) {
        // A thread that finds the window taken skips its note rather than wait in a handler.
        if let Ok(mut w) = self.0.try_lock() {
            w.monitors += 1;
        }
    }

    fn waited(&self, addr: u64, value: Option<u64>, end: End, timer: Option<u64>, took: Duration) {
        let Ok(mut w) = self.0.try_lock() else {
            return;
        };
        let now = Instant::now();
        let since = *w.since.get_or_insert(now);
        w.ends[end as usize] += 1;
        w.waited += took;
        w.longest = w.longest.max(took);
        if let Some(t) = timer {
            w.timer_min = w.timer_min.min(t);
            w.timer_max = w.timer_max.max(t);
        }
        if end != End::Unarmed {
            match w.places.iter().position(|p| p.1 > 0 && p.0 == addr) {
                Some(i) => w.places[i] = (addr, w.places[i].1 + 1, value),
                None => match w.places.iter().position(|p| p.1 == 0) {
                    Some(i) => w.places[i] = (addr, 1, value),
                    None => w.other_places += 1,
                },
            }
        }
        if now - since >= LOG_EVERY {
            let line = w.line(now);
            *w = Window::new();
            drop(w);
            tracing::info!("monitor/wait in the last 5 s: {line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[repr(align(64))]
    struct Line([AtomicU64; 8]);

    fn line() -> Arc<Line> {
        Arc::new(Line(std::array::from_fn(|_| AtomicU64::new(7))))
    }

    fn armed_on(l: &Line) -> Armed {
        let addr = l.0.as_ptr() as u64 + 8;
        monitor(addr, |_| true);
        ARMED.get().expect("armed")
    }

    const READABLE: fn(u64) -> bool = |_| true;

    #[test]
    fn without_a_monitor_there_is_no_wait() {
        ARMED.set(None);
        let t = Instant::now();
        mwaitx(0, 0, READABLE);
        assert!(t.elapsed() < Duration::from_millis(1));
        assert_eq!(wait_end_unarmed(), End::Unarmed);
    }

    fn wait_end_unarmed() -> End {
        let l = line();
        let armed = armed_on(&l);
        wait(&armed, None, WAIT_CAP, &|_| false)
    }

    #[test]
    fn a_store_before_the_wait_ends_it_at_once() {
        let l = line();
        let armed = armed_on(&l);
        l.0[3].store(8, Ordering::Relaxed);
        assert_eq!(
            wait(&armed, None, Duration::from_secs(10), &READABLE),
            End::AtOnce
        );
    }

    #[test]
    fn a_store_from_another_thread_ends_the_wait() {
        let l = line();
        let armed = armed_on(&l);
        let other = Arc::clone(&l);
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            other.0[1].store(1, Ordering::Release);
        });
        let t = Instant::now();
        let end = wait(&armed, None, Duration::from_secs(10), &READABLE);
        let took = t.elapsed();
        writer.join().unwrap();
        assert_eq!(end, End::Changed);
        assert!(
            took >= Duration::from_millis(25) && took < Duration::from_secs(5),
            "{took:?}"
        );
    }

    #[test]
    fn a_store_of_the_same_bytes_is_not_a_change_and_the_cap_ends_the_wait() {
        let l = line();
        let armed = armed_on(&l);
        l.0[0].store(7, Ordering::Relaxed);
        let t = Instant::now();
        assert_eq!(
            wait(&armed, None, Duration::from_millis(20), &READABLE),
            End::Cap
        );
        assert!(t.elapsed() >= Duration::from_millis(20));
    }

    #[test]
    fn the_timer_is_honoured() {
        let l = line();
        let armed = armed_on(&l);
        // About 20 ms of counts, measured on this host.
        let (t0, c0) = (Instant::now(), tsc());
        std::thread::sleep(Duration::from_millis(20));
        let counts = tsc() - c0;
        let per_ms = counts as f64 / (t0.elapsed().as_secs_f64() * 1e3);
        let timer = (per_ms * 20.0) as u64;
        let t = Instant::now();
        let c = tsc();
        assert_eq!(
            wait(&armed, Some(timer), Duration::from_secs(10), &READABLE),
            End::Timer
        );
        assert!(tsc() - c >= timer);
        assert!(t.elapsed() < Duration::from_secs(1));
        // A timer of 0 counts ends it at once.
        assert_eq!(
            wait(&armed, Some(0), Duration::from_secs(10), &READABLE),
            End::Timer
        );
    }

    #[test]
    fn a_monitor_serves_one_wait_and_an_unreadable_line_is_not_armed() {
        let l = line();
        armed_on(&l);
        mwaitx(2, 0, READABLE); // timer 0: ends at once, and disarms
        assert_eq!(ARMED.get(), None);
        monitor(l.0.as_ptr() as u64, |_| false);
        assert_eq!(ARMED.get(), None);
    }

    #[test]
    fn the_log_line_names_places_and_ends() {
        let mut w = Window::new();
        let t = Instant::now();
        w.since = Some(t);
        w.ends[End::Changed as usize] = 3;
        w.ends[End::Timer as usize] = 2;
        w.places[0] = (0x1000, 5, Some(0x2a));
        let line = w.line(t + Duration::from_secs(5));
        assert!(
            line.starts_with("5 waits, 0 monitors in 5.0 s; ended: changed 3"),
            "{line}"
        );
        assert!(line.contains("timer 2"), "{line}");
        assert!(line.contains("0x1000 x5 value 0x2a"), "{line}");
    }

    /// Cost of an emulated `MONITORX` + `MWAITX` pair when the line changes at once, and the
    /// time from another thread's store to the end of a wait.
    ///
    /// `cargo test -p vcs-loader --release -- --ignored --nocapture monitor_wait_cost`
    #[test]
    #[ignore = "a measurement; run by hand"]
    fn monitor_wait_cost() {
        let l = line();
        let addr = l.0.as_ptr() as u64;
        const N: u32 = 100_000;
        let t = Instant::now();
        for i in 0..N {
            monitor(addr, READABLE);
            l.0[0].store(u64::from(i), Ordering::Relaxed);
            mwaitx(0, 0, READABLE);
        }
        let pair_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(N);
        // Wake-up latency: the writer stores the time-stamp counter; the waiter reads it back.
        let mut latencies = Vec::new();
        for _ in 0..200 {
            let armed = {
                monitor(addr, READABLE);
                ARMED.take().unwrap()
            };
            let other = Arc::clone(&l);
            let writer = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_micros(200));
                other.0[0].store(tsc(), Ordering::Release);
            });
            let end = wait(&armed, None, Duration::from_secs(1), &READABLE);
            let woke = tsc();
            writer.join().unwrap();
            assert_eq!(end, End::Changed);
            latencies.push(woke.saturating_sub(l.0[0].load(Ordering::Acquire)));
        }
        latencies.sort_unstable();
        println!(
            "monitor/wait: pair {pair_us:.3} us; wake-up after a store: median {} counts, \
             p99 {} counts",
            latencies[latencies.len() / 2],
            latencies[latencies.len() * 99 / 100]
        );
    }
}
