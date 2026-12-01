//! The "Interpreted" memory class, as `desc` needs it from `mem`.
//!
//! Descriptor heaps live in title memory and the title writes them with plain stores
//! and copies. They are class **Interpreted** (design part 1, "Memory model"): no host
//! copy of them goes to the card; `desc` reads them and checks them at each submission,
//! and only the ranges written since the last one (design part 2, 5.3: no scan of
//! 400,000 slots).
//!
//! In `vcs-mem` a range becomes Interpreted when the title describes it as descriptors
//! (`Mem::allocate` or `Mem::set_attrs` with `UseHint::Descriptors`, which
//! `Class::initial` maps to `Class::Interpreted`). [`Interpreted`] is the question
//! `desc` asks at submission: which bytes of an Interpreted range were written since it
//! last asked. `vcs-mem`'s `ClassMem` answers it (below) from the bookkeeping its copies
//! to the card use: write-watch by OS page where the OS gives it, else a guard per
//! 64 KiB block; card writes and changes of mapping count as writes.
//!
//! On the console, titles write descriptors with plain CPU stores, straight into the
//! heaps shaders read, or copy them there from heaps shaders do not read; indirect
//! arguments may also be written by the card. Both are seen here as writes.

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

/// Granularity of the fake's write tracking, as `mem`'s pages.
pub const PAGE: u64 = 64 * 1024;

/// What `desc` asks of `mem` for Interpreted ranges.
pub trait Interpreted {
    /// The parts of `within` written since the last call that covered them, at any
    /// granularity (64 KiB pages are fine); they are forgotten once given. A part may
    /// pass the ends of `within`.
    fn written(&mut self, within: Range<u64>) -> Vec<Range<u64>>;
    /// Reads title memory at `at` into `out`; false if a byte of it cannot be read
    /// (never a fault).
    fn read(&mut self, at: u64, out: &mut [u8]) -> bool;
}

/// [`Interpreted`] over a sparse memory of 64 KiB pages, for tests and tools.
#[derive(Default)]
pub struct FakeTitle {
    pages: HashMap<u64, Box<[u8]>>,
    dirty: BTreeSet<u64>,
    /// Calls to [`Interpreted::read`].
    pub reads: u64,
}

impl FakeTitle {
    /// An empty memory: nothing mapped.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps zeroed pages over `range` (pages already mapped keep their bytes).
    pub fn map(&mut self, range: Range<u64>) {
        for page in range.start / PAGE..range.end.div_ceil(PAGE) {
            self.pages
                .entry(page)
                .or_insert_with(|| vec![0; PAGE as usize].into_boxed_slice());
        }
    }

    /// Unmaps the pages over `range`.
    pub fn unmap(&mut self, range: Range<u64>) {
        for page in range.start / PAGE..range.end.div_ceil(PAGE) {
            self.pages.remove(&page);
            self.dirty.insert(page);
        }
    }

    /// The title writes `bytes` at `at`.
    ///
    /// # Panics
    /// If a page is not mapped.
    pub fn write(&mut self, at: u64, bytes: &[u8]) {
        for (k, b) in bytes.iter().enumerate() {
            let a = at + k as u64;
            let page = self
                .pages
                .get_mut(&(a / PAGE))
                .expect("write to an unmapped page");
            page[(a % PAGE) as usize] = *b;
        }
        if !bytes.is_empty() {
            for page in at / PAGE..=(at + bytes.len() as u64 - 1) / PAGE {
                self.dirty.insert(page);
            }
        }
    }

    /// The title writes dwords at `at`.
    pub fn write_words(&mut self, at: u64, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.write(at, &bytes);
    }
}

impl Interpreted for FakeTitle {
    fn written(&mut self, within: Range<u64>) -> Vec<Range<u64>> {
        if within.is_empty() {
            return Vec::new();
        }
        let pages: Vec<u64> = self
            .dirty
            .range(within.start / PAGE..within.end.div_ceil(PAGE))
            .copied()
            .collect();
        let mut out: Vec<Range<u64>> = Vec::new();
        for page in pages {
            self.dirty.remove(&page);
            let r = page * PAGE..(page + 1) * PAGE;
            match out.last_mut() {
                Some(last) if last.end == r.start => last.end = r.end,
                _ => out.push(r),
            }
        }
        out
    }

    fn read(&mut self, at: u64, out: &mut [u8]) -> bool {
        self.reads += 1;
        for (k, b) in out.iter_mut().enumerate() {
            let a = at + k as u64;
            match self.pages.get(&(a / PAGE)) {
                Some(page) => *b = page[(a % PAGE) as usize],
                None => return false,
            }
        }
        true
    }
}

impl<T, C, O> Interpreted for vcs_mem::ClassMem<T, C, O>
where
    T: vcs_mem::TitleMemory,
    C: vcs_mem::CardMemory,
    O: vcs_mem::Guards,
{
    fn written(&mut self, within: Range<u64>) -> Vec<Range<u64>> {
        if within.is_empty() {
            return Vec::new();
        }
        self.interpreted_written(vcs_mem::Span::new(within.start, within.end))
            .into_iter()
            .map(|s| s.start..s.end)
            .collect()
    }

    fn read(&mut self, at: u64, out: &mut [u8]) -> bool {
        self.read_unfaulting(at, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn written_pages_are_given_once_and_merged() {
        let mut m = FakeTitle::new();
        m.map(0..4 * PAGE);
        m.write(10, &[1, 2, 3]);
        m.write(PAGE + 5, &[4]);
        m.write(3 * PAGE, &[5]);
        assert_eq!(m.written(0..2 * PAGE), vec![0..2 * PAGE]);
        assert!(m.written(0..2 * PAGE).is_empty());
        assert_eq!(m.written(0..4 * PAGE), vec![3 * PAGE..4 * PAGE]);
        let mut out = [0u8; 3];
        assert!(m.read(10, &mut out));
        assert_eq!(out, [1, 2, 3]);
        assert!(!m.read(4 * PAGE - 1, &mut [0u8; 2]));
    }

    #[test]
    fn class_mem_answers_what_desc_asks() {
        use vcs_mem::{Attrs, FakeClassMem, GpuAccess, Harness, Mem, Span, UseHint};
        let mut m = FakeClassMem::fake(vcs_mem::Config::default());
        let heap = Span::new(0x100 * PAGE, 0x102 * PAGE);
        m.allocate(
            heap,
            Attrs {
                gpu: GpuAccess::Read,
                hint: UseHint::Descriptors,
                ..Attrs::default()
            },
        )
        .unwrap();
        let all = heap.start..heap.end;
        assert_eq!(m.written(all.clone()), vec![all.clone()]);
        assert!(m.written(all.clone()).is_empty());
        m.cpu_write(Span::new(heap.start + 0x10, heap.start + 0x20), 7)
            .unwrap();
        assert_eq!(
            m.written(all.clone()),
            vec![heap.start..heap.start + 0x1000]
        );
        let mut words = [0u8; 16];
        assert!(m.read(heap.start + 0x10, &mut words));
        assert!(words.iter().any(|&b| b != 0));
        assert!(!m.read(heap.end - 8, &mut words));
        assert_eq!(m.stats().faults, 0);
    }
}
