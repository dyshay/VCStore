//! Where `desc`'s checks spend their time, for the 5-second line ([`crate::descs`]).
//!
//! A check runs on the submitting thread before every submission; when it is slow, the
//! title's frames wait for it. Its time is split by what it calls: the title memory it
//! asks for writes (`written`, with `mem`'s lock where the system does not watch the
//! heap) and reads (`read`), and the host's view calls (`make`, `generation`, which looks
//! the resource up, `copy`, `null`). The rest is the check's own work (decoding, the view
//! cache). With `VCSTORE_DESC_BATCH=1` (`crate::descs`), `ask` is the time of the
//! check's batched questions to `mem` (its lock included): the written parts of the heaps
//! it does not watch and the view copies' sweep asked together before the check, and
//! whether `mem` maps the image views about to be placed. Two clock reads per call:
//! always on.

use std::cell::Cell;
use std::fmt::Write as _;
use std::ops::Range;
use std::time::{Duration, Instant};

use vcs_desc::{Host, HostSlot, Interpreted, MakeError, Sampler, Staged, Usage, View};

/// The parts a check's time is split into.
pub const PARTS: [&str; 7] = ["written", "read", "make", "generation", "copy", "null", "ask"];
const WRITTEN: usize = 0;
const READ: usize = 1;
const MAKE: usize = 2;
const GENERATION: usize = 3;
const COPY: usize = 4;
const NULL: usize = 5;
pub const ASK: usize = 6;

/// One check's time by part, and calls.
#[derive(Default)]
pub struct Split {
    ns: [Cell<u64>; PARTS.len()],
    calls: [Cell<u64>; PARTS.len()],
}

impl Split {
    /// Runs `f`, its time and call counted under part `part`.
    pub fn time<R>(&self, part: usize, f: impl FnOnce() -> R) -> R {
        let start = Instant::now();
        let r = f();
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.ns[part].set(self.ns[part].get().saturating_add(ns));
        self.calls[part].set(self.calls[part].get() + 1);
        r
    }
}

/// The checks' time since the run began: by part, the time outside the parts, and the
/// longest check with its split.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckTimes {
    pub ns: [u64; PARTS.len()],
    pub calls: [u64; PARTS.len()],
    /// Textures added or removed since the last check, marked (`resource_moved`).
    pub moved_ns: u64,
    pub all_ns: u64,
    pub longest_ns: u64,
    pub longest: [u64; PARTS.len()],
}

impl CheckTimes {
    /// Adds one check that took `all` (of it `moved` marking moved textures), split as
    /// `split` says.
    pub fn add(&mut self, split: &Split, moved: Duration, all: Duration) {
        let ns: [u64; PARTS.len()] = std::array::from_fn(|k| split.ns[k].get());
        for (k, &n) in ns.iter().enumerate() {
            self.ns[k] = self.ns[k].saturating_add(n);
            self.calls[k] += split.calls[k].get();
        }
        let all = u64::try_from(all.as_nanos()).unwrap_or(u64::MAX);
        self.moved_ns = self.moved_ns.saturating_add(u64::try_from(moved.as_nanos()).unwrap_or(u64::MAX));
        self.all_ns = self.all_ns.saturating_add(all);
        if all > self.longest_ns {
            self.longest_ns = all;
            self.longest = ns;
        }
    }

    /// For the line: `written 12 ms (40), ..., moved 0 ms, rest 3 ms; longest 400 ms
    /// (written 1, ...)`, times in milliseconds and calls in brackets.
    #[must_use]
    pub fn line(&self) -> String {
        let ms = |ns: u64| ns / 1_000_000;
        let mut s = String::new();
        for (k, name) in PARTS.iter().enumerate() {
            let _ = write!(s, "{name} {} ms ({}), ", ms(self.ns[k]), self.calls[k]);
        }
        let parts: u64 = self.ns.iter().sum::<u64>() + self.moved_ns;
        let _ = write!(s, "moved {} ms, rest {} ms; longest {} ms (", ms(self.moved_ns), ms(self.all_ns.saturating_sub(parts)), ms(self.longest_ns));
        for (k, name) in PARTS.iter().enumerate() {
            let _ = write!(s, "{}{name} {}", if k == 0 { "" } else { ", " }, ms(self.longest[k]));
        }
        s.push(')');
        s
    }
}

/// Told of the views a check is about to place (`vcs_desc::Host::will_place`).
pub type Prepare = dyn Fn(&[View]) + Send + Sync;

/// A [`Host`] whose calls are timed into a [`Split`]; `prepare`, if any, is told of the
/// views about to be placed (`Host::will_place`), timed as `ask`.
pub struct TimedHost<'a, H: Host + ?Sized> {
    pub host: &'a mut H,
    pub split: &'a Split,
    pub prepare: Option<&'a Prepare>,
}

impl<H: Host + ?Sized> Host for TimedHost<'_, H> {
    fn views(&self) -> u32 {
        self.host.views()
    }
    fn staging(&self) -> u32 {
        self.host.staging()
    }
    fn null(&mut self, slot: HostSlot) {
        self.split.time(NULL, || self.host.null(slot));
    }
    fn null_as(&mut self, slot: HostSlot, dim: vcs_desc::views::HostDim, uav: bool) {
        self.split.time(NULL, || self.host.null_as(slot, dim, uav));
    }
    fn copy(&mut self, slot: HostSlot, from: Staged) {
        self.split.time(COPY, || self.host.copy(slot, from));
    }
    fn copy_run(&mut self, first: HostSlot, from: &[Staged]) {
        self.split.time(COPY, || self.host.copy_run(first, from));
    }
    fn generation(&self, view: &View) -> u32 {
        self.split.time(GENERATION, || self.host.generation(view))
    }
    fn make(&mut self, view: &View, usage: Usage, into: Staged) -> Result<(), MakeError> {
        self.split.time(MAKE, || self.host.make(view, usage, into))
    }
    fn will_place(&mut self, views: &[View]) {
        self.host.will_place(views);
        if let Some(p) = self.prepare {
            self.split.time(ASK, || p(views));
        }
    }
    fn samplers(&self) -> u32 {
        self.host.samplers()
    }
    fn make_sampler(&mut self, slot: HostSlot, sampler: &Sampler) -> Result<(), MakeError> {
        self.host.make_sampler(slot, sampler)
    }
}

/// An [`Interpreted`] whose calls are timed into a [`Split`].
pub struct TimedMem<'a, I: Interpreted + ?Sized> {
    pub mem: &'a mut I,
    pub split: &'a Split,
}

impl<I: Interpreted + ?Sized> Interpreted for TimedMem<'_, I> {
    fn written(&mut self, within: Range<u64>) -> Vec<Range<u64>> {
        self.split.time(WRITTEN, || self.mem.written(within))
    }
    fn read(&mut self, at: u64, out: &mut [u8]) -> bool {
        self.split.time(READ, || self.mem.read(at, out))
    }
}

#[cfg(test)]
mod tests {
    use vcs_desc::{DescHeap, FakeHost, FakeTitle, Layout, TitleHeap};

    use super::*;

    #[test]
    fn a_check_through_the_timed_parts_is_counted_and_its_split_kept_as_the_longest() {
        let layout = Layout::new(64, 32).expect("a layout");
        let mut host = FakeHost::new(64, 16);
        let mut heap = DescHeap::new(layout, &mut host);
        let id = heap.register(TitleHeap { base: 0x10_0000, slots: 32 });
        heap.set_direct(Some(id));
        let mut title = FakeTitle::default();
        let mut times = CheckTimes::default();
        let split = Split::default();
        let start = Instant::now();
        heap.check_at_submission(&mut TimedMem { mem: &mut title, split: &split }, &mut TimedHost { host: &mut host, split: &split, prepare: None });
        times.add(&split, Duration::ZERO, start.elapsed());
        // The heap was asked for writes once, read, and its direct slots placed (null).
        assert_eq!(times.calls[WRITTEN], 1);
        assert!(times.calls[READ] >= 1);
        assert!(times.calls[NULL] >= 1, "{times:?}");
        assert!(times.longest_ns > 0 && times.longest_ns == times.all_ns);
        let line = times.line();
        assert!(line.starts_with("written 0 ms (1), read"), "{line}");
        assert!(line.contains("; longest 0 ms (written 0, read 0"), "{line}");
        // A shorter check leaves the longest as it was.
        let mut more = times;
        more.add(&Split::default(), Duration::ZERO, Duration::ZERO);
        assert_eq!(more.longest_ns, times.longest_ns);
        assert_eq!(more.calls, times.calls);
    }
}
