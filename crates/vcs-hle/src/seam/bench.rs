//! What `bench` measures inside the HLE: timeline spans and in-run A/B switches.
//!
//! New code for VCStore (`VIctory`'s GPU crate had both). With no [`Bench`] installed, a
//! span costs nothing and no switch is picked by A/B.

use std::sync::OnceLock;

/// The measuring side, as `bench` provides it.
#[allow(unused_variables)]
pub trait Bench: Sync {
    /// A span named `name` began on this thread; the number is handed back at its end.
    fn span_begin(&self, name: &'static str) -> u64 {
        0
    }

    /// The span begun with `token` ended.
    fn span_end(&self, name: &'static str, token: u64) {}

    /// Whether `switch` is on now, if the in-run A/B names it.
    fn ab_pick(&self, switch: &str) -> Option<bool> {
        None
    }

    /// `hook` is told each change of a switch the in-run A/B names, after it changed.
    fn ab_on_change(&self, hook: fn(&str, bool)) {}
}

static BENCH: OnceLock<&'static dyn Bench> = OnceLock::new();

/// Installs the measuring side, once; false if one was there.
pub fn install(bench: &'static dyn Bench) -> bool {
    BENCH.set(bench).is_ok()
}

/// A span of the timeline ([`span`]), ended when dropped.
#[must_use = "the span ends when this is dropped"]
pub struct Span {
    name: &'static str,
    token: Option<u64>,
}

impl Span {
    /// Ends the span here (as dropping it does).
    pub fn end(self) {}
}

impl Drop for Span {
    fn drop(&mut self) {
        if let (Some(bench), Some(token)) = (BENCH.get(), self.token) {
            bench.span_end(self.name, token);
        }
    }
}

/// Begins a span named `name` of this thread's timeline.
pub fn span(name: &'static str) -> Span {
    Span {
        name,
        token: BENCH.get().map(|bench| bench.span_begin(name)),
    }
}

/// Whether `switch` is on now, if the in-run A/B names it.
pub fn ab_pick(switch: &str) -> Option<bool> {
    BENCH.get().and_then(|bench| bench.ab_pick(switch))
}

/// `hook` is told each change of a switch the in-run A/B names.
pub fn ab_on_change(hook: fn(&str, bool)) {
    if let Some(bench) = BENCH.get() {
        bench.ab_on_change(hook);
    }
}
