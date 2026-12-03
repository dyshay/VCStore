//! `VCSTORE_TRACE_ADDR` (off by default; a diagnostic): every GPU-side write that names a
//! few bytes of title memory, followed from the list call that makes it to the value a
//! CPU load sees there.
//!
//! The switch holds one or more `address:bytes` pairs, comma-separated, each number in
//! hex (`0x`) or decimal; `bytes` defaults to 8 (`VCSTORE_TRACE_ADDR=0x12340:8`). With it
//! set, the crates that carry a write log a line starting with `trace-addr` at each step:
//!
//! - **decoded** (`vcs-gpu-front`): a value write (top of pipe, end of stage, bottom of
//!   pipe, a clock or a value, its width and value), a memory wait, a memory copy or fill
//!   whose bytes overlap;
//! - **encoded** (`vcs-gpu-front`): a work whose named or unnamed writes overlap, recorded
//!   or skipped (a skipped work writes nothing);
//! - **submitted** (`vcs-gpu-back`): a label or a fence signal, or a segment whose writes
//!   overlap, with its submission number and the host fence value it stands behind;
//! - **passed** (`vcs-gpu-back`'s lander): such a submission's queue passed it and `mem`
//!   landed it;
//! - **seen** (the lander): the bytes as a CPU load reads them now, logged each time they
//!   change, with the submissions that passed since the last look (none: the change came
//!   from elsewhere, a CPU store through another address or the system's own write);
//! - **device** (`vcs-device`): a fence whose value lives there, or a block of the
//!   device's that holds the bytes, and the CPU's own signals of such a fence.
//!
//! It costs one check of an empty list per call when off. Values are the title's data:
//! they go to the run's log, never into the repository.

use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::span::Span;

/// The switch's name.
pub const SWITCH: &str = "VCSTORE_TRACE_ADDR";

/// The spans a switch's text names; malformed pairs are skipped.
#[must_use]
pub fn parse(text: &str) -> Vec<Span> {
    fn number(s: &str) -> Option<u64> {
        let s = s.trim();
        match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u64::from_str_radix(&hex.replace('_', ""), 16).ok(),
            None => s.replace('_', "").parse().ok(),
        }
    }
    text.split(',')
        .filter(|p| !p.trim().is_empty())
        .filter_map(|pair| {
            let (at, len) = match pair.split_once(':') {
                Some((at, len)) => (number(at)?, number(len)?),
                None => (number(pair)?, 8),
            };
            Span::at(at, len).filter(|s| !s.is_empty())
        })
        .collect()
}

/// The traced spans (empty: the switch is off).
#[must_use]
pub fn spans() -> &'static [Span] {
    static SPANS: OnceLock<Vec<Span>> = OnceLock::new();
    SPANS.get_or_init(|| {
        let spans = std::env::var(SWITCH).map(|t| parse(&t)).unwrap_or_default();
        if !spans.is_empty() {
            tracing::info!(?spans, "trace-addr: on ({SWITCH})");
        }
        spans
    })
}

/// Whether the switch is on.
#[must_use]
pub fn on() -> bool {
    !spans().is_empty()
}

/// Whether `len` bytes at `at` touch a traced span.
#[must_use]
pub fn hits(at: u64, len: u64) -> bool {
    let traced = spans();
    !traced.is_empty() && Span::at(at, len.max(1)).is_some_and(|s| touches(traced, s))
}

/// Whether one of `spans` touches a traced span.
#[must_use]
pub fn hits_any(spans: &[Span]) -> bool {
    let traced = self::spans();
    !traced.is_empty() && spans.iter().any(|&s| touches(traced, s))
}

fn touches(traced: &[Span], s: Span) -> bool {
    traced.iter().any(|t| t.overlaps(s))
}

/// The most spans [`touching`] names: a work can write thousands.
const TOLD: usize = 8;

/// Those of `spans` that touch a traced span (the first few), for a log line to say
/// which of a work's writes reached the traced bytes and how wide it was declared.
#[must_use]
pub fn touching(spans: &[Span]) -> Vec<Span> {
    touching_of(self::spans(), spans)
}

fn touching_of(traced: &[Span], spans: &[Span]) -> Vec<Span> {
    if traced.is_empty() {
        return Vec::new();
    }
    spans
        .iter()
        .copied()
        .filter(|&s| touches(traced, s))
        .take(TOLD)
        .collect()
}

/// Submissions that carry a traced write, until they pass.
static SUBMITTED: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());

/// Submission `seq` carries a traced write: its pass is logged.
pub fn submitted(seq: u64) {
    SUBMITTED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(seq);
}

/// Whether submission `seq` carried a traced write (asked once, when it passes).
#[must_use]
pub fn passed(seq: u64) -> bool {
    on() && SUBMITTED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&seq)
}

/// What a CPU load of the traced spans saw last.
struct Seen {
    values: Vec<Option<u64>>,
    /// Submissions passed since the last look.
    since: Vec<u64>,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

/// Notes that traced submission `seq` passed, for the next [`look`].
pub fn landed(seq: u64) {
    let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    seen.get_or_insert_with(|| Seen {
        values: Vec::new(),
        since: Vec::new(),
    })
    .since
    .push(seq);
}

/// Reads each traced span (its first 8 bytes) as a CPU load would now, through `read`,
/// and logs those whose value changed since the last look, with the traced submissions
/// passed meanwhile; `why` says who looks.
pub fn look_with(why: &str, read: impl Fn(Span) -> Option<u64>) {
    let traced = spans();
    if traced.is_empty() {
        return;
    }
    let now: Vec<Option<u64>> = traced.iter().map(|&s| read(s)).collect();
    let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    let seen = seen.get_or_insert_with(|| Seen {
        values: Vec::new(),
        since: Vec::new(),
    });
    if seen.values.len() != now.len() {
        seen.values = vec![None; now.len()];
        for (s, v) in traced.iter().zip(&now) {
            tracing::info!(span = ?s, value = ?v.map(|v| format!("{v:#x}")), "trace-addr seen: first look ({why})");
        }
        seen.values.clone_from(&now);
        seen.since.clear();
        return;
    }
    for ((s, was), v) in traced.iter().zip(&mut seen.values).zip(&now) {
        if was != v {
            let from = if seen.since.is_empty() {
                "no traced submission passed since the last look: not a GPU write we landed"
            } else {
                "after traced submissions passed"
            };
            tracing::info!(
                span = ?s,
                was = ?was.map(|v| format!("{v:#x}")),
                now = ?v.map(|v| format!("{v:#x}")),
                passed = ?seen.since,
                "trace-addr seen: a CPU load reads a new value ({why}; {from})"
            );
            *was = *v;
        }
    }
    seen.since.clear();
}

/// [`look_with`] reading the process's own memory (the title's), through the system's
/// copy so that a guard of `mem`'s over it fails the read instead of faulting.
#[cfg(windows)]
pub fn look(why: &str) {
    look_with(why, read_own);
}

/// The first (up to 8) bytes of `span` in this process, little-endian; `None` if the
/// system would not copy them (unmapped or no access).
#[cfg(windows)]
#[must_use]
pub fn read_own(span: Span) -> Option<u64> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let n = span.len().min(8) as usize;
    let mut buf = [0u8; 8];
    let mut done = 0usize;
    // SAFETY: our own process; the system checks the range and fails instead of faulting.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            span.start as *const std::ffi::c_void,
            buf.as_mut_ptr().cast(),
            n,
            &raw mut done,
        )
    };
    (ok != 0 && done == n).then(|| u64::from_le_bytes(buf))
}

/// The bytes at `at` in this process into `out`, through the system's copy (a guard of
/// `mem`'s there fails the read instead of faulting); false if it would not copy them.
#[cfg(windows)]
#[must_use]
pub fn read_into(at: u64, out: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0usize;
    // SAFETY: our own process; the system checks the range and fails instead of faulting.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const std::ffi::c_void, out.as_mut_ptr().cast(), out.len(), &raw mut done) };
    ok != 0 && done == out.len()
}

/// Without the system's copy (tests on other hosts), nothing is read.
#[cfg(not(windows))]
#[must_use]
pub fn read_into(_at: u64, _out: &mut [u8]) -> bool {
    false
}

/// Without the system's copy (tests on other hosts), nothing is read.
#[cfg(not(windows))]
pub fn look(why: &str) {
    look_with(why, |_| None);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairs_parse_in_hex_or_decimal_with_eight_bytes_by_default() {
        assert_eq!(
            parse("0x1000:8, 4096:4,0x2_0000"),
            [
                Span::new(0x1000, 0x1008),
                Span::new(4096, 4100),
                Span::new(0x2_0000, 0x2_0008)
            ]
        );
        assert_eq!(parse(""), []);
        assert_eq!(
            parse("zz:8,0x10:0,0x20:x"),
            [],
            "malformed or empty pairs are skipped"
        );
        assert_eq!(
            parse("0xffffffffffffffff:8"),
            [],
            "past the end of the space"
        );
    }

    #[test]
    fn touching_names_the_first_spans_that_overlap() {
        let traced = [Span::new(0x1000, 0x1008)];
        let wide = Span::new(0, 0x10_0000);
        let beside = Span::new(0x1008, 0x2000);
        let inside = Span::new(0x1004, 0x1005);
        assert_eq!(touching_of(&traced, &[beside, wide, inside]), [wide, inside]);
        assert_eq!(touching_of(&[], &[wide]), [], "off: nothing");
        assert_eq!(touching_of(&traced, &[wide; 20]).len(), TOLD);
    }

    #[test]
    fn spans_touch_by_overlap() {
        let traced = [Span::new(0x1000, 0x1008)];
        assert!(touches(&traced, Span::new(0x1004, 0x1008)));
        assert!(touches(&traced, Span::new(0, 0x2000)));
        assert!(!touches(&traced, Span::new(0x1008, 0x1010)));
        assert!(!touches(&traced, Span::new(0xff8, 0x1000)));
    }
}
