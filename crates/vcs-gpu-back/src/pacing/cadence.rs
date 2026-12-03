//! The console's frame cadence: when a frame's origin is signalled and when a present
//! may return, from the title's frame interval. Pure time arithmetic over a clock the
//! caller reads (`now`, the time since a fixed epoch), so it is tested with a fake one;
//! the HLE's frame events and presents sleep for what it answers.
//!
//! What the console does, restated:
//!
//! - The title sets an interval (for example 33,333 µs, 30 Hz) and schedules the origin
//!   at an offset into it. Origins are signalled on that grid: `offset + k × interval`.
//! - A wait for the origin returns at once if an origin was signalled since the last one
//!   the title took, else it blocks until the next one (or its time-out). When the title
//!   was late and more than one passed, it gets the latest (the phase shifts; missed
//!   origins are not handed out in a burst).
//! - A wait that times out may still hand out a token ("process the token on time-out"):
//!   the frame begins early, bound to the next origin, and a present with that token
//!   blocks until that origin is signalled.
//! - An immediate present signals the next origin at once.
//! - A present with no token (the title presents so while it starts, outside the frame
//!   pipeline) is flipped at most once an interval: it returns no sooner than one
//!   interval after the previous one.
//!
//! Unpaced ([`Cadence::unpaced`], for measuring the frame's own cost): every origin is
//! signalled at once and presents never block.

use std::time::Duration;

/// The interval until the title sets one (60 Hz).
pub const DEFAULT_INTERVAL: Duration = Duration::from_micros(16_667);

/// Early tokens remembered at most (a title has at most a few frames ahead).
const MAX_EARLY: usize = 8;

/// The frame cadence. Times are since the caller's epoch.
#[derive(Debug)]
pub struct Cadence {
    interval: Duration,
    offset: Duration,
    /// The origin the title took last.
    taken: Option<Duration>,
    /// An immediate present signalled the next origin.
    immediate: bool,
    /// The last present without a token returned at this time.
    last_untokened: Option<Duration>,
    /// Tokens handed out before their origin, with that origin's time.
    early: Vec<(u64, Duration)>,
    unpaced: bool,
}

impl Default for Cadence {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Cadence {
    /// A 60 Hz cadence with the origin at the start of the interval; `unpaced`: nothing
    /// waits.
    #[must_use]
    pub const fn new(unpaced: bool) -> Self {
        Self {
            interval: DEFAULT_INTERVAL,
            offset: Duration::ZERO,
            taken: None,
            immediate: false,
            last_untokened: None,
            early: Vec::new(),
            unpaced,
        }
    }

    /// Whether nothing waits.
    #[must_use]
    pub const fn unpaced(&self) -> bool {
        self.unpaced
    }

    /// The title's frame interval (0: the default).
    pub fn set_interval(&mut self, interval: Duration) {
        self.interval = if interval.is_zero() {
            DEFAULT_INTERVAL
        } else {
            interval
        };
    }

    #[must_use]
    pub const fn interval(&self) -> Duration {
        self.interval
    }

    /// The origin's offset into the interval (taken modulo the interval).
    pub fn set_offset(&mut self, offset: Duration) {
        self.offset = offset;
    }

    fn phase(&self) -> u128 {
        self.offset.as_nanos() % self.interval.as_nanos().max(1)
    }

    /// The latest origin on the grid at or before `t`, if one is.
    fn origin_at_or_before(&self, t: Duration) -> Option<Duration> {
        let (i, p, t) = (self.interval.as_nanos().max(1), self.phase(), t.as_nanos());
        (t >= p).then(|| nanos(p + (t - p) / i * i))
    }

    /// The first origin on the grid strictly after `t`.
    fn origin_after(&self, t: Duration) -> Duration {
        let (i, p, t) = (self.interval.as_nanos().max(1), self.phase(), t.as_nanos());
        if t < p {
            nanos(p)
        } else {
            nanos(p + ((t - p) / i + 1) * i)
        }
    }

    /// The next origin the title has not taken.
    fn next_origin(&self) -> Duration {
        match self.taken {
            Some(t) => self.origin_after(t),
            None => nanos(self.phase()),
        }
    }

    /// A wait for the origin at `now`: `Ok(origin)` if one is signalled (the title takes
    /// it), else `Err(time left)` until the next.
    pub fn origin(&mut self, now: Duration) -> Result<Duration, Duration> {
        if self.unpaced || std::mem::take(&mut self.immediate) {
            self.taken = Some(self.taken.map_or(now, |t| t.max(now)));
            return Ok(now);
        }
        let next = self.next_origin();
        if next > now {
            return Err(next.saturating_sub(now));
        }
        // Late: take the latest one signalled, not each one missed.
        let latest = self.origin_at_or_before(now).unwrap_or(next).max(next);
        self.taken = Some(latest);
        Ok(latest)
    }

    /// A wait timed out and the title takes a token anyway: `token` begins early, bound to
    /// the next origin, which it takes. Returns that origin's time.
    pub fn take_early(&mut self, token: u64, now: Duration) -> Duration {
        if self.unpaced {
            return now;
        }
        let at = self.next_origin().max(now);
        self.taken = Some(at);
        if token != 0 && at > now {
            if self.early.len() == MAX_EARLY {
                self.early.remove(0);
            }
            self.early.push((token, at));
        }
        at
    }

    /// A present at `now` with these planes' tokens: the time it may return (`now` or
    /// later). `immediate`: the present flips now and signals the next origin.
    pub fn present(&mut self, now: Duration, tokens: &[u64], immediate: bool) -> Duration {
        if self.unpaced {
            return now;
        }
        // Early tokens: the present waits for its frame's origin.
        let mut until = now;
        self.early.retain(|&(token, at)| {
            if tokens.contains(&token) {
                until = until.max(at);
                false
            } else {
                // Tokens are presented in order: an older early token is not coming back.
                at > now
            }
        });
        if immediate {
            self.immediate = true;
            return until;
        }
        if tokens.iter().all(|&t| t == 0) {
            if let Some(last) = self.last_untokened {
                until = until.max(last + self.interval);
            }
            self.last_untokened = Some(until);
        }
        until
    }
}

fn nanos(n: u128) -> Duration {
    Duration::from_nanos(u64::try_from(n).unwrap_or(u64::MAX))
}

#[cfg(test)]
// Exact times on a fake clock: a subtraction that underflows is a failed test.
#[allow(clippy::unchecked_time_subtraction)]
mod tests {
    use super::*;

    const MS: Duration = Duration::from_millis(1);
    const I30: Duration = Duration::from_micros(33_333);

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// A fake clock and a title that waits for each origin with an infinite time-out and
    /// works `work` per frame: the times its frames begin.
    fn run(c: &mut Cadence, work: Duration, frames: usize) -> Vec<Duration> {
        let mut now = Duration::ZERO;
        let mut begun = Vec::new();
        while begun.len() < frames {
            match c.origin(now) {
                Ok(_) => {
                    begun.push(now);
                    now += work;
                }
                Err(left) => now += left,
            }
        }
        begun
    }

    #[test]
    fn origins_come_once_an_interval_for_a_fast_title() {
        let mut c = Cadence::default();
        c.set_interval(I30);
        let begun = run(&mut c, MS, 31);
        // 30 frames after the first take 30 intervals: 30 Hz, not as fast as possible.
        assert_eq!(begun[30] - begun[0], I30 * 30);
        for w in begun.windows(2) {
            assert_eq!(w[1] - w[0], I30);
        }
    }

    #[test]
    fn a_late_title_gets_the_signalled_origin_at_once_and_skips_missed_ones() {
        let mut c = Cadence::default();
        c.set_interval(I30);
        // 40 ms of work a frame at 30 Hz: no wait, the origin was already signalled.
        let begun = run(&mut c, ms(40), 5);
        for w in begun.windows(2) {
            assert_eq!(w[1] - w[0], ms(40), "a signalled origin does not wait");
        }
        // 100 ms late: the origins missed are not handed out in a burst.
        let mut c = Cadence::default();
        c.set_interval(I30);
        assert_eq!(c.origin(Duration::ZERO), Ok(Duration::ZERO));
        assert_eq!(c.origin(ms(100)), Ok(I30 * 3));
        assert_eq!(c.origin(ms(101)), Err(I30 * 4 - ms(101)));
    }

    #[test]
    fn the_origin_is_at_its_scheduled_offset() {
        let mut c = Cadence::default();
        c.set_interval(I30);
        c.set_offset(ms(10));
        assert_eq!(c.origin(Duration::ZERO), Err(ms(10)));
        assert_eq!(c.origin(ms(10)), Ok(ms(10)));
        assert_eq!(c.origin(ms(11)), Err(ms(10) + I30 - ms(11)));
        // An offset past the interval wraps.
        c.set_offset(I30 + ms(10));
        assert_eq!(c.origin(ms(10) + I30), Ok(ms(10) + I30));
    }

    /// A title that polls the origin with a zero time-out and takes the token on
    /// time-out presents each frame at once: its presents wait for their origins, so it
    /// runs at the interval.
    #[test]
    fn early_tokens_make_the_present_wait_for_their_origin() {
        let mut c = Cadence::default();
        c.set_interval(I30);
        let mut now = Duration::ZERO;
        let mut token = 0;
        let mut presented = Vec::new();
        for _ in 0..10 {
            token += 1;
            if c.origin(now).is_err() {
                c.take_early(token, now);
            }
            now += MS; // the frame's work
            now = c.present(now, &[token], false);
            presented.push(now);
        }
        // The first frame's origin was signalled; each one after waits for its own.
        for w in presented[1..].windows(2) {
            assert_eq!(w[1] - w[0], I30);
        }
        // A token whose origin has passed does not wait.
        let mut c = Cadence::default();
        c.set_interval(I30);
        c.origin(Duration::ZERO).unwrap();
        assert_eq!(c.take_early(7, ms(1)), I30);
        assert_eq!(c.present(ms(40), &[7], false), ms(40));
    }

    #[test]
    fn presents_without_a_token_are_flipped_once_an_interval() {
        let mut c = Cadence::default();
        c.set_interval(I30);
        assert_eq!(c.present(ms(5), &[0], false), ms(5));
        assert_eq!(c.present(ms(6), &[0], false), ms(5) + I30);
        // Slower than the interval: no wait.
        let at = ms(5) + I30 * 3;
        assert_eq!(c.present(at, &[], false), at);
        // Tokened presents are not held to it.
        assert_eq!(c.present(at + MS, &[3], false), at + MS);
    }

    #[test]
    fn an_immediate_present_signals_the_next_origin_now() {
        let mut c = Cadence::default();
        c.set_interval(I30);
        c.origin(Duration::ZERO).unwrap();
        assert_eq!(c.present(ms(2), &[1], true), ms(2));
        assert_eq!(c.origin(ms(3)), Ok(ms(3)));
        // Then the grid again.
        assert_eq!(c.origin(ms(4)), Err(I30 - ms(4)));
    }

    #[test]
    fn unpaced_nothing_waits() {
        let mut c = Cadence::new(true);
        c.set_interval(I30);
        assert_eq!(c.origin(ms(1)), Ok(ms(1)));
        assert_eq!(c.origin(ms(2)), Ok(ms(2)));
        assert_eq!(c.take_early(1, ms(2)), ms(2));
        assert_eq!(c.present(ms(3), &[0], false), ms(3));
        assert_eq!(c.present(ms(3), &[0], false), ms(3));
    }

    #[test]
    fn the_interval_defaults_to_60_hz() {
        let mut c = Cadence::default();
        assert_eq!(c.interval(), DEFAULT_INTERVAL);
        c.set_interval(I30);
        c.set_interval(Duration::ZERO);
        assert_eq!(c.interval(), DEFAULT_INTERVAL);
        let begun = run(&mut c, MS, 3);
        assert_eq!(begun[2] - begun[0], DEFAULT_INTERVAL * 2);
    }
}
