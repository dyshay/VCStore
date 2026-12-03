//! What the title itself uses of its memory, as the console counts it for
//! `XMemGetWorkingSetStatistics` and `GlobalMemoryStatusEx`: the memory it
//! committed through XMem (`XMemVirtualAlloc`, and `XMemAlloc`'s blocks,
//! which go through it or the heap), its physical pages, and its images.
//! Our own memory (the GPU side's copies, the host driver's, our heaps) is
//! not the title's: counting the whole process (as before) told the title
//! it was far over its budget.
//!
//! Each use is charged to a bandwidth class (GPU-optimal or standard) by the
//! XMem flags it was asked with; the console fills the preferred class first
//! and spills into the other, which [`split`] does at report time.
// shortcut: memory the title takes past XMem is not counted: its own
// `VirtualAlloc` (not routed to us), the process heap (shared with our
// code) and the heaps `XMemCreateWin32Heap` makes, thread stacks
// (`StackUsed` stays 0). Route and count those if a title's figure is
// visibly short.

use std::collections::BTreeMap;
use std::sync::Mutex;

/// The two bandwidth classes of a Series console's title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    GpuOptimal = 0,
    Standard = 1,
}

/// The XMem flags' bandwidth field and its four values.
const BANDWIDTH: u64 = 0x380;
const STANDARD_REQUIRED: u64 = 0x080;
const STANDARD_PREFERRED: u64 = 0x180;
const GPU_OPTIMAL_REQUIRED: u64 = 0x280;
const GPU_OPTIMAL_PREFERRED: u64 = 0x380;

/// The class memory asked for with XMem `flags` goes to first. Without a
/// bandwidth value, graphics memory prefers GPU-optimal memory and other
/// memory standard memory.
pub(super) fn class(flags: u64, graphics: bool) -> Class {
    match flags & BANDWIDTH {
        STANDARD_REQUIRED | STANDARD_PREFERRED => Class::Standard,
        GPU_OPTIMAL_REQUIRED | GPU_OPTIMAL_PREFERRED => Class::GpuOptimal,
        _ if graphics => Class::GpuOptimal,
        _ => Class::Standard,
    }
}

/// Committed address ranges (start to end and class), never overlapping,
/// and their bytes by class. Committing committed memory again counts it
/// once; decommitting memory that is not counted changes nothing.
#[derive(Debug, Default)]
pub(super) struct Committed {
    ranges: BTreeMap<usize, (usize, Class)>,
    bytes: [usize; 2],
}

impl Committed {
    pub(super) fn commit(&mut self, at: usize, len: usize, class: Class) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        self.decommit(at, len);
        let (mut start, mut stop) = (at, end);
        // Joined to a neighbour of its class, so the map stays small.
        if let Some((&b, &(e, c))) = self.ranges.range(..at).next_back()
            && e == at
            && c == class
        {
            self.take(b);
            start = b;
        }
        if let Some(&(e, c)) = self.ranges.get(&end)
            && c == class
        {
            self.take(end);
            stop = e;
        }
        self.put(start, stop, class);
    }

    pub(super) fn decommit(&mut self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        let mut cut: Vec<usize> = self
            .ranges
            .range(..at)
            .next_back()
            .filter(|(_, (e, _))| *e > at)
            .map(|(&b, _)| b)
            .into_iter()
            .collect();
        cut.extend(self.ranges.range(at..end).map(|(&b, _)| b));
        for b in cut {
            let (e, c) = self.take(b);
            if b < at {
                self.put(b, at, c);
            }
            if e > end {
                self.put(end, e, c);
            }
        }
    }

    /// The class of the committed byte at `at`, if it is counted.
    #[cfg(test)]
    pub(super) fn class_at(&self, at: usize) -> Option<Class> {
        self.ranges.range(..=at).next_back().filter(|(_, (e, _))| at < *e).map(|(_, &(_, c))| c)
    }

    pub(super) fn bytes(&self, class: Class) -> usize {
        self.bytes[class as usize]
    }

    fn take(&mut self, start: usize) -> (usize, Class) {
        let (end, class) = self.ranges.remove(&start).expect("a counted range");
        self.bytes[class as usize] -= end - start;
        (end, class)
    }

    fn put(&mut self, start: usize, end: usize, class: Class) {
        self.ranges.insert(start, (end, class));
        self.bytes[class as usize] += end - start;
    }
}

/// The title's own memory: committed ranges, physical pages and `XMemAlloc`
/// heap blocks, by class; and the most it has had at once.
#[derive(Debug, Default)]
pub(super) struct Use {
    pub(super) committed: Committed,
    /// 64 KiB physical pages by class.
    pub(super) physical_pages: [usize; 2],
    /// `XMemAlloc` blocks taken from the host heap (standard memory).
    pub(super) heap: usize,
    pub(super) peak: usize,
}

impl Use {
    /// Bytes by class, without the images.
    pub(super) fn by_class(&self) -> [usize; 2] {
        let of = |c: Class| self.committed.bytes(c) + self.physical_pages[c as usize] * super::PAGE;
        [of(Class::GpuOptimal), of(Class::Standard) + self.heap]
    }

    fn noted(&mut self) {
        let [g, s] = self.by_class();
        self.peak = self.peak.max(g + s);
    }

    pub(super) fn commit(&mut self, at: usize, len: usize, class: Class) {
        self.committed.commit(at, len, class);
        self.noted();
    }

    pub(super) fn physical(&mut self, pages: usize, class: Class) {
        self.physical_pages[class as usize] += pages;
        self.noted();
    }

    pub(super) fn heap(&mut self, bytes: usize) {
        self.heap += bytes;
        self.noted();
    }
}

static USE: Mutex<Use> = Mutex::new(Use {
    committed: Committed { ranges: BTreeMap::new(), bytes: [0; 2] },
    physical_pages: [0; 2],
    heap: 0,
    peak: 0,
});

pub(super) fn title_use() -> std::sync::MutexGuard<'static, Use> {
    USE.lock().unwrap_or_else(|e| e.into_inner())
}

/// What the title is told: its limit, its use (at most the limit: on the
/// console an allocation past it fails), the GPU-optimal part of both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Figures {
    pub(super) limit: usize,
    pub(super) used: usize,
    pub(super) gpu_optimal_limit: usize,
    pub(super) gpu_optimal_used: usize,
}

/// The figures for use `by_class` (GPU-optimal, standard) against the
/// limits of each class. Each class's use fills its own range first; what
/// does not fit spills into the other's.
pub(super) fn split(by_class: [usize; 2], gpu_optimal_limit: usize, standard_limit: usize) -> Figures {
    let [gpu, standard] = by_class;
    let limit = gpu_optimal_limit + standard_limit;
    let spilled = standard.saturating_sub(standard_limit);
    Figures {
        limit,
        used: (gpu + standard).min(limit),
        gpu_optimal_limit,
        gpu_optimal_used: (gpu + spilled).min(gpu_optimal_limit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Class::{GpuOptimal, Standard};

    #[test]
    fn the_bandwidth_flags_choose_the_class_and_graphics_memory_prefers_gpu_optimal() {
        assert_eq!(class(0x3, true), GpuOptimal, "graphics memory by default");
        assert_eq!(class(0x1, false), Standard, "CPU memory by default");
        assert_eq!(class(0x3 | STANDARD_REQUIRED, true), Standard);
        assert_eq!(class(0x3 | STANDARD_PREFERRED, true), Standard);
        assert_eq!(class(0x1 | GPU_OPTIMAL_REQUIRED, false), GpuOptimal);
        assert_eq!(class(0x1 | GPU_OPTIMAL_PREFERRED, false), GpuOptimal);
    }

    #[test]
    fn memory_committed_twice_counts_once_and_decommits_split_ranges() {
        let mut c = Committed::default();
        c.commit(0x10000, 0x4000, GpuOptimal);
        c.commit(0x11000, 0x1000, GpuOptimal);
        assert_eq!(c.bytes(GpuOptimal), 0x4000);
        // Adjacent: one range.
        c.commit(0x14000, 0x2000, GpuOptimal);
        assert_eq!((c.ranges.len(), c.bytes(GpuOptimal)), (1, 0x6000));
        // A hole in the middle.
        c.decommit(0x12000, 0x1000);
        assert_eq!((c.ranges.len(), c.bytes(GpuOptimal)), (2, 0x5000));
        // Across both ends.
        c.decommit(0x11000, 0x4000);
        assert_eq!(c.bytes(GpuOptimal), 0x2000);
        // Memory never counted.
        c.decommit(0x90000, 0x1000);
        assert_eq!(c.bytes(GpuOptimal), 0x2000);
        c.commit(0x20000, 0x1000, Standard);
        assert_eq!((c.bytes(GpuOptimal), c.bytes(Standard)), (0x2000, 0x1000));
        c.decommit(0, usize::MAX);
        assert_eq!((c.ranges.len(), c.bytes(GpuOptimal), c.bytes(Standard)), (0, 0, 0));
    }

    #[test]
    fn a_commit_over_another_class_takes_its_place() {
        let mut c = Committed::default();
        c.commit(0x10000, 0x3000, Standard);
        c.commit(0x11000, 0x1000, GpuOptimal);
        assert_eq!((c.bytes(GpuOptimal), c.bytes(Standard)), (0x1000, 0x2000));
        assert_eq!(c.ranges.len(), 3);
    }

    #[test]
    fn use_counts_pages_heap_and_commits_and_keeps_its_peak() {
        let mut u = Use::default();
        u.commit(0x10000, 0x10000, GpuOptimal);
        u.physical(2, GpuOptimal);
        u.physical(1, Standard);
        u.heap(0x1000);
        assert_eq!(u.by_class(), [0x10000 + 2 * super::super::PAGE, super::super::PAGE + 0x1000]);
        let top = u.by_class().iter().sum::<usize>();
        assert_eq!(u.peak, top);
        u.committed.decommit(0x10000, 0x10000);
        u.physical_pages[0] -= 2;
        assert_eq!(u.peak, top, "the peak stays");
    }

    #[test]
    fn standard_use_past_its_range_spills_into_gpu_optimal_memory_and_use_stops_at_the_limit() {
        const G: usize = 1 << 30;
        // Within both ranges.
        let f = split([4 * G, G], 10 * G, 3 * G);
        assert_eq!(f, Figures { limit: 13 * G, used: 5 * G, gpu_optimal_limit: 10 * G, gpu_optimal_used: 4 * G });
        // Standard memory past its 3 GiB lands in the GPU-optimal range.
        assert_eq!(split([4 * G, 5 * G], 10 * G, 3 * G).gpu_optimal_used, 6 * G);
        // GPU-optimal memory past its range lands in standard memory: the
        // GPU-optimal range is full, no more.
        assert_eq!(split([12 * G, 0], 10 * G, 3 * G).gpu_optimal_used, 10 * G);
        // Never more than the limit.
        let f = split([20 * G, 20 * G], 10 * G, 3 * G);
        assert_eq!((f.used, f.gpu_optimal_used), (13 * G, 10 * G));
    }
}
