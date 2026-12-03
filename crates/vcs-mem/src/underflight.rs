//! `VCSTORE_STALE_IN_FLIGHT=1` (off by default; a diagnostic): title bytes a submission
//! reads that are not copied to the card because a card write in flight covers them,
//! although the title stored to them since the card last had them.
//!
//! A submission's copy leaves out what an earlier submission still in flight may write
//! (the card's copy is the newer one there). A declared write names what the card *may*
//! write, a whole buffer at times: the title's stores to the bytes of it the card does
//! not touch then stay off the card until that write lands. With the switch on, each
//! such copy is counted ([`totals`], in the run's 5-second line) and the first
//! [`LINES`] are logged with their first spans. Addresses are the title's data: they go
//! to the run's log, never into the repository.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::span::{Addr, PhysSpan, Span};

/// The switch's name.
pub const SWITCH: &str = "VCSTORE_STALE_IN_FLIGHT";
/// Lines logged over a run.
pub const LINES: u64 = 2000;
/// Spans named in a line.
const TOLD: usize = 4;

static COPIES: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether the switch is on.
#[must_use]
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var(SWITCH).is_ok_and(|v| v == "1");
        if on {
            tracing::info!("stale in flight: copies that leave title-written bytes under a card write in flight are counted ({SWITCH})");
        }
        on
    })
}

/// The parts of `flight` (card writes in flight) within `read` that `known` (bytes the
/// card holds: fresh, or left on it) does not cover: what the title wrote and the copy
/// leaves out.
#[must_use]
pub fn left_out(read: Span, flight: &[Span], known: &mut [Span]) -> Vec<Span> {
    flight
        .iter()
        .filter_map(|f| f.intersect(read))
        .flat_map(|f| crate::span::uncovered(f, known))
        .collect()
}

/// A copy of `read` (reached at `va`) left `parts` out; `fence` is the submission's.
pub fn note(fence: u64, va: Addr, read: PhysSpan, parts: &[Span]) {
    let bytes: u64 = parts.iter().map(|s| s.len()).sum();
    if bytes == 0 {
        return;
    }
    BYTES.fetch_add(bytes, Ordering::Relaxed);
    if COPIES.fetch_add(1, Ordering::Relaxed) < LINES {
        let at = |s: &Span| va + (s.start - read.span.start);
        let first: Vec<String> = parts.iter().take(TOLD).map(|s| format!("{:#x}+{:#x}", at(s), s.len())).collect();
        tracing::info!(
            fence,
            read = format_args!("{:#x}+{:#x}", va, read.span.len()),
            backing = ?read.backing,
            parts = parts.len(),
            bytes,
            ?first,
            "stale in flight: title-written bytes not copied, under a card write in flight"
        );
    }
}

/// Copies that left such bytes out, and the bytes, over the run.
#[must_use]
pub fn totals() -> (u64, u64) {
    (COPIES.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_card_does_not_hold_under_a_write_in_flight_is_left_out() {
        let read = Span::new(0x1000, 0x3000);
        // A write in flight over more than the read; the card holds two parts of it.
        let flight = [Span::new(0, 0x2000), Span::new(0x2800, 0x2900)];
        let mut known = [Span::new(0x1800, 0x1900), Span::new(0x2800, 0x2880)];
        assert_eq!(
            left_out(read, &flight, &mut known),
            [Span::new(0x1000, 0x1800), Span::new(0x1900, 0x2000), Span::new(0x2880, 0x2900)]
        );
        assert_eq!(left_out(read, &[], &mut known), [], "nothing in flight");
        let mut all = [Span::new(0, 0x4000)];
        assert_eq!(left_out(read, &flight, &mut all), [], "the card holds it all");
    }
}
