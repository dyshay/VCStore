// Argument orders follow VIctory (GPL-3.0), crates/victory-gpu/src/frame.rs at
// 3126bff1; the rest is new.
//! Frame pacing as the console has it: an interval (60 Hz unless the title sets one),
//! the frame origin on that interval, and a token per frame.
//!
//! - `SetFrameIntervalX(output, interval in µs, period, flags)`: the interval and the
//!   period (1-4).
//! - `ScheduleFrameEventX(kind, offset in µs, extra events, flags)`: the origin's offset
//!   into the interval.
//! - `WaitFrameEventX(kind, timeout in ms, extra events, flags, token)`: returns when an
//!   origin is signalled, or at the time-out (`S_FALSE`); an origin gives a new non-zero
//!   token, one per frame. With "process the token on time-out" a timed-out wait gives
//!   one too, bound to the next origin: a present with it blocks until that origin.
//! - `PresentX`: blocks for an early token's origin; a present without a token returns at
//!   most once an interval; an immediate one signals the next origin.
//! - `GetFrameStatisticsX`: no statistics yet (count 0).
//!
//! When origins are signalled and presents return is `vcs_gpu_back::pacing::Cadence`,
//! on the time since the first frame call: the title runs at the interval it asked for,
//! not as fast as it can. `VCSTORE_UNPACED=1` (off, for measuring a frame's own cost):
//! every origin is signalled at once and presents do not wait.
//!
//! With a back end the tokens and the frames in flight are the pacer's
//! (`vcs_gpu_back::pacing::Pacing`): the period sets how far the CPU runs ahead, an
//! origin waits for a free frame slot and takes the pacer's next token, and a present is
//! admitted by it (tokens in order, "still drawing" for do-not-wait). Without one (no
//! device, tests) the tokens are counted here.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use vcs_gpu_back::d3d12::D3d12Host;
use vcs_gpu_back::pacing::{Cadence, Pacing, PresentRefusal};
use vcs_graph::{Plane, PresentFlags};

use vcs_res::object::{HRESULT, S_FALSE, S_OK, This};

const ORIGIN: u32 = 0;
/// Flag of `WaitFrameEventX`: take a token even on a time-out (the frame begins early).
/// (0x1 is "wait for all the extra events".)
const TOKEN_ON_TIMEOUT: u32 = 0x2;
/// `WaitFrameEventX`'s time-out that never ends.
const INFINITE: u32 = u32::MAX;

static INTERVAL_US: AtomicU32 = AtomicU32::new(16_667);
static PERIOD: AtomicU32 = AtomicU32::new(1);
static TOKEN: AtomicU64 = AtomicU64::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);
static PACING: OnceLock<Arc<Pacing<D3d12Host>>> = OnceLock::new();

/// The back end's pacer, before the title runs.
pub fn set_pacing(pacing: Arc<Pacing<D3d12Host>>) {
    let _ = PACING.set(pacing);
}

/// The pacer's check of a present (always admitted without a back end).
pub fn admit_present(planes: &[Plane], flags: PresentFlags) -> Result<(), PresentRefusal> {
    match PACING.get() {
        Some(p) => p.admit_present(&planes.iter().map(|p| (p.sub, p.token)).collect::<Vec<_>>(), flags),
        None => Ok(()),
    }
}

/// The frame cadence. `VCSTORE_UNPACED=1` (off by default; for measuring what a frame
/// costs, not for playing): origins are signalled at once and presents never wait, so
/// the title runs as fast as it can instead of at the interval it asked for.
fn cadence() -> std::sync::MutexGuard<'static, Cadence> {
    static CADENCE: OnceLock<Mutex<Cadence>> = OnceLock::new();
    CADENCE
        .get_or_init(|| Mutex::new(Cadence::new(std::env::var("VCSTORE_UNPACED").is_ok_and(|v| v == "1"))))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Blocks a present until the cadence lets it return (early tokens, presents without a
/// token, immediate presents).
pub fn pace_present(planes: &[Plane], flags: PresentFlags) {
    let tokens: Vec<u64> = planes.iter().map(|p| p.token).collect();
    let now = start().elapsed();
    let until = cadence().present(now, &tokens, flags.contains(PresentFlags::IMMEDIATE));
    let wait = until.saturating_sub(start().elapsed());
    if !wait.is_zero() {
        std::thread::sleep(wait);
    }
}

fn start() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// The time to the next tick after `elapsed`, for an interval of `interval`.
#[must_use]
pub fn to_next_tick(elapsed: Duration, interval: Duration) -> Duration {
    let i = interval.as_nanos().max(1);
    let next = (elapsed.as_nanos() / i + 1) * i;
    Duration::from_nanos(u64::try_from(next - elapsed.as_nanos()).unwrap_or(u64::MAX))
}

/// Device method `SetFrameIntervalX`.
pub extern "system" fn set_interval(_: This, _output: This, interval_us: u32, period: u32, _flags: u32) -> HRESULT {
    let us = if interval_us == 0 { 16_667 } else { interval_us };
    INTERVAL_US.store(us, Ordering::Relaxed);
    cadence().set_interval(Duration::from_micros(u64::from(us)));
    PERIOD.store(period.clamp(1, 4), Ordering::Relaxed);
    if let Some(p) = PACING.get()
        && p.set_period(period.clamp(1, 4) as u8).is_err()
    {
        tracing::warn!(period, "frame period refused by the pacer");
    }
    tracing::info!(interval_us = us, period, "frame interval");
    S_OK
}

/// Device method `ScheduleFrameEventX`.
pub extern "system" fn schedule(_: This, kind: u32, offset_us: u32, _extra: *const u8, _flags: u32) -> HRESULT {
    if kind == ORIGIN {
        cadence().set_offset(Duration::from_micros(u64::from(offset_us)));
        tracing::info!(offset_us, "frame origin scheduled");
    }
    S_OK
}

/// Device method `WaitFrameEventX`.
pub extern "system" fn wait(_: This, kind: u32, timeout_ms: u32, _extra: *const u8, flags: u32, token: *mut u64) -> HRESULT {
    let _timed = crate::timing::Timed::new("device WaitFrameEventX");
    let started = Instant::now();
    let end = (timeout_ms != INFINITE).then(|| started + Duration::from_millis(u64::from(timeout_ms)));
    let left = || end.map_or(Duration::MAX, |e| e.saturating_duration_since(Instant::now()));
    let mut hr = if kind == ORIGIN {
        wait_origin(&left)
    } else {
        // Other events (the display's) on the interval's grid.
        let interval = Duration::from_micros(u64::from(INTERVAL_US.load(Ordering::Relaxed)));
        let to_tick = to_next_tick(start().elapsed(), interval);
        if to_tick > left() {
            std::thread::sleep(left());
            S_FALSE
        } else {
            std::thread::sleep(to_tick);
            S_OK
        }
    };
    // Whether an origin was signalled (and taken), before the frame slot is waited for.
    let signalled = hr == S_OK;
    let pacing = PACING.get().filter(|_| kind == ORIGIN);
    if hr == S_OK
        && let Some(p) = pacing
        && !matches!(p.wait_slot(left()), Ok(true))
    {
        hr = S_FALSE;
    }
    if kind == ORIGIN && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) && !token.is_null() {
        let t = match pacing {
            Some(p) => p.new_token(),
            None => TOKEN.fetch_add(1, Ordering::Relaxed) + 1,
        };
        if !signalled {
            // The frame begins before its origin: its present waits for it.
            cadence().take_early(t, start().elapsed());
        }
        // SAFETY: checked non-null; the title's token.
        unsafe { token.write(t) };
    }
    hr
}

/// Waits for the next origin the title has not taken, at most `left()`: `S_OK` once one
/// is signalled (taken), `S_FALSE` at the time-out.
fn wait_origin(left: &dyn Fn() -> Duration) -> HRESULT {
    loop {
        let to_origin = match cadence().origin(start().elapsed()) {
            Ok(_) => return S_OK,
            Err(d) => d,
        };
        let rest = left();
        if rest.is_zero() {
            return S_FALSE;
        }
        std::thread::sleep(to_origin.min(rest));
    }
}

/// Device method `GetFrameStatisticsX(token, kinds, count, out)`.
pub extern "system" fn statistics(_: This, _token: u64, _kinds: u32, count: *mut u32, _out: *mut u8) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

/// A queue presented.
pub fn presented() {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
}

/// Presents so far.
#[must_use]
pub fn presents() -> u64 {
    PRESENTS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_are_on_the_interval() {
        let i = Duration::from_millis(10);
        assert_eq!(to_next_tick(Duration::from_millis(3), i), Duration::from_millis(7));
        assert_eq!(to_next_tick(Duration::from_millis(10), i), Duration::from_millis(10));
    }

    /// Origins give new non-zero tokens; a time-out shorter than the tick gives none.
    #[test]
    fn origins_give_tokens_and_time_outs_do_not() {
        let mut a = 0;
        assert_eq!(wait(std::ptr::null(), ORIGIN, 1000, std::ptr::null(), 0, &mut a), S_OK);
        let mut b = 0;
        assert_eq!(wait(std::ptr::null(), ORIGIN, 1000, std::ptr::null(), 0, &mut b), S_OK);
        assert!(a != 0 && b > a);
        let mut c = 0;
        // 16.7 ms ticks: a zero time-out lands between them.
        assert_eq!(wait(std::ptr::null(), ORIGIN, 0, std::ptr::null(), 0, &mut c), S_FALSE);
        assert_eq!(c, 0);
        // "Wait for all" is not "take the token on time-out".
        assert_eq!(wait(std::ptr::null(), ORIGIN, 0, std::ptr::null(), 0x1, &mut c), S_FALSE);
        assert_eq!(c, 0);
        // With it, a timed-out wait begins a frame early, with a new token.
        assert_eq!(wait(std::ptr::null(), ORIGIN, 0, std::ptr::null(), TOKEN_ON_TIMEOUT, &mut c), S_FALSE);
        assert!(c > b);
    }
}
