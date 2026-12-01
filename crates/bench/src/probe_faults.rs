//! `bench probe-faults`: what one guard fault, one re-arm and one write-watch ask cost on
//! this PC, through `vcs-mem`'s own Windows guards ([`WinGuards`]) and its one fault
//! handler, against copying the bytes instead (`docs/faults-2026-12-01.md`).
//!
//! The probe sets the handler's sink to a [`SharedMem`] over a small [`Mem`] that does
//! what `ClassMem::fault` does to the OS on a write fault: it opens the 64 KiB block
//! (`set_guard(.., Guard::Open)`). The two real paths are measured:
//!
//! - **Read-only guard** (the cold machine and interpreted ranges): the handler opens the
//!   one 4 KiB page written, with no lock, and notes the fault in the ring; the core opens
//!   the rest of the block when it next drains the ring. A write over the whole block
//!   before that drain faults once per page. With `VCSTORE_FAULT_OPENS_BLOCK` (set here
//!   through `set_opens_block` for its own cases) the handler opens the whole block.
//! - **No-access guard** (S left on the card): the handler waits for the core, which
//!   opens the whole 64 KiB block; the rest of the block is then written without a fault.
//!
//! Nothing here is the title's: CPU only, our own pages. Threads are left to the OS's
//! scheduler (`bench` has no helper to pin them).

use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::{Arc, Barrier, OnceLock};
use std::time::Instant;

use vcs_mem::guard::{Guard, Guards, OS_PAGE};
use vcs_mem::win::{WinGuards, set_opens_block, set_sink};
use vcs_mem::{
    Addr, Attrs, ClassCounters, Fence, KernelWrite, LockId, Mem, MemError, PAGE_64K, PhysSpan,
    Protection, SectionId, SharedMem, Span, Submission,
};
use windows::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE,
    VIRTUAL_ALLOCATION_TYPE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
};

use crate::probe_inplace::memory::{Block, Section};
use crate::rng::Rng;
use crate::stats::percentile_sorted;

const BLOCK: usize = PAGE_64K as usize;
const PAGE: usize = OS_PAGE as usize;
const PAGES_PER_BLOCK: usize = BLOCK / PAGE;
/// Faults per round, below the ring's 4,096 slots so the handler never falls back to
/// waiting for the core because the ring is full.
const RING_BUDGET: usize = 3000;

/// What `bench probe-faults` was asked.
#[derive(Clone, Debug)]
pub struct Options {
    /// Samples per fault case (each thread count shares them).
    pub samples: usize,
    /// Write-watch on 4 GB too.
    pub big: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            samples: 20_000,
            big: true,
        }
    }
}

impl Options {
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut o = Self::default();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            match a.as_str() {
                "--quick" => {
                    o.samples = 600;
                    o.big = false;
                }
                "--samples" => {
                    o.samples = it
                        .next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&n: &usize| n > 0)
                        .ok_or("--samples needs a count")?;
                }
                "--no-4gb" => o.big = false,
                other => return Err(format!("unknown argument {other}")),
            }
        }
        Ok(o)
    }
}

/// The core behind the handler's sink: on a fault, opens the 64 KiB block as
/// `ClassMem::fault` does (through the same [`WinGuards`]).
struct Opener(WinGuards);

macro_rules! ok {
    ($($name:ident($($t:ty),*)),*) => {
        $(fn $name(&mut self, $(_: $t),*) -> Result<(), MemError> { Ok(()) })*
    };
}

impl Mem for Opener {
    ok!(reserve(Span), release(Span), section_created(SectionId, u64), section_gone(SectionId),
        map_pages(Addr, &[u64], Protection), pages_freed(&[u64]),
        map_view(Span, SectionId, u64, Protection), unmap(Span), protect(Span, Protection),
        allocate(Span, Attrs), set_attrs(Span, Attrs), free(Span), kernel_write_end(KernelWrite),
        kernel_wrote(Span), kernel_wrote_phys(PhysSpan), unlock(LockId), submit(&Submission),
        retire(Fence), settle(Span));
    fn kernel_write_begin(&mut self, _: Span) -> Result<KernelWrite, MemError> {
        Ok(KernelWrite::new(1))
    }
    fn lock(&mut self, _: Span) -> Result<LockId, MemError> {
        Ok(LockId(1))
    }
    fn counters(&self) -> ClassCounters {
        ClassCounters::default()
    }
    fn fault(&mut self, at: Addr, _write: bool) -> Result<bool, MemError> {
        let start = at & !(PAGE_64K - 1);
        self.0.set_guard(Span::new(start, start + PAGE_64K), Guard::Open);
        Ok(true)
    }
}

fn shared() -> Result<&'static Arc<SharedMem>, String> {
    static SHARED: OnceLock<Arc<SharedMem>> = OnceLock::new();
    if let Some(s) = SHARED.get() {
        return Ok(s);
    }
    let s = SharedMem::new(Box::new(Opener(WinGuards::new())));
    if !set_sink(Arc::clone(&s)) {
        return Err("the fault handler's sink was already set in this process".into());
    }
    Ok(SHARED.get_or_init(|| s))
}

/// Takes the faults the ring holds (the core opens their blocks).
fn drain() {
    if let Ok(s) = shared() {
        s.with(|_| ());
    }
}

/// Microseconds since `t`.
fn us(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e6
}

/// One line of results: count, median, p90, p99, max, mean (µs).
fn line(out: &mut String, name: &str, v: &mut [f64], per: f64) {
    eprintln!("  {name}");
    v.sort_by(f64::total_cmp);
    let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
    let _ = writeln!(
        out,
        "  {name:<44} n={:>7}  median {:>9.2}  p90 {:>9.2}  p99 {:>9.2}  max {:>10.2}  mean {:>9.2}{}",
        v.len(),
        percentile_sorted(v, 50.0),
        percentile_sorted(v, 90.0),
        percentile_sorted(v, 99.0),
        v.last().copied().unwrap_or(f64::NAN),
        mean,
        if per > 1.0 {
            format!("  (median per fault {:.2})", percentile_sorted(v, 50.0) / per)
        } else {
            String::new()
        },
    );
}

/// Memory to fault in: plain private commit, or a view of a pagefile-backed section
/// (how pages and sections are held).
struct Arena {
    kind: ArenaKind,
    len: usize,
}

enum ArenaKind {
    Private(Block),
    Section(Section),
}

impl Arena {
    fn new(len: usize, section: bool) -> Result<Self, String> {
        let kind = if section {
            ArenaKind::Section(Section::new(len).map_err(|e| e.to_string())?)
        } else {
            ArenaKind::Private(Block::new(len).map_err(|e| e.to_string())?)
        };
        let a = Self { kind, len };
        // Resident and written before anything is guarded (the title's memory is in use).
        let p = a.ptr();
        for off in (0..len).step_by(PAGE) {
            // SAFETY: inside the arena.
            unsafe { p.add(off).write_volatile(1) };
        }
        Ok(a)
    }

    fn ptr(&self) -> *mut u8 {
        match &self.kind {
            ArenaKind::Private(b) => b.ptr(),
            ArenaKind::Section(s) => s.ptr(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Read-only guard; one write; one fault, the handler opens 4 KiB.
    ReadOnlyOne,
    /// Read-only guard; a write in each of the 16 pages: 16 faults.
    ReadOnlyWhole,
    /// No-access guard; one write; one fault, the core opens 64 KiB.
    NoAccessOne,
    /// No-access guard; a write in each of the 16 pages: one fault.
    NoAccessWhole,
    /// Read-only guard, the handler opening the whole block; one write; one fault.
    BlockOne,
    /// The same; a write in each of the 16 pages: one fault.
    BlockWhole,
}

impl Kind {
    const fn guard(self) -> Guard {
        match self {
            Self::ReadOnlyOne | Self::ReadOnlyWhole | Self::BlockOne | Self::BlockWhole => Guard::ReadOnly,
            Self::NoAccessOne | Self::NoAccessWhole => Guard::NoAccess,
        }
    }
    const fn writes(self) -> usize {
        match self {
            Self::ReadOnlyOne | Self::NoAccessOne | Self::BlockOne => 1,
            Self::ReadOnlyWhole | Self::NoAccessWhole | Self::BlockWhole => PAGES_PER_BLOCK,
        }
    }
    const fn faults(self) -> usize {
        match self {
            Self::ReadOnlyWhole => PAGES_PER_BLOCK,
            _ => 1,
        }
    }
    const fn name(self) -> &'static str {
        match self {
            Self::ReadOnlyOne => "read-only 4 KiB opened, 1 write",
            Self::ReadOnlyWhole => "read-only 4 KiB opened, block written",
            Self::NoAccessOne => "no-access 64 KiB opened, 1 write",
            Self::NoAccessWhole => "no-access 64 KiB opened, block written",
            Self::BlockOne => "read-only 64 KiB opened, 1 write",
            Self::BlockWhole => "read-only 64 KiB opened, block written",
        }
    }
    const fn opens_block(self) -> bool {
        matches!(self, Self::BlockOne | Self::BlockWhole)
    }
}

/// Lets `WinGuards` forget the arenas' pages before they are freed (the OS may give the
/// addresses to the next ones).
fn forget(arenas: &[Arena]) {
    let mut os = WinGuards::new();
    for a in arenas {
        let at = a.ptr() as u64;
        os.set_guard(Span::new(at, at + a.len as u64), Guard::Open);
        os.forget(Span::new(at, at + a.len as u64));
    }
}

/// Faults `kind` on `threads` threads at once, each on its own blocks; µs per block
/// (from the first write to the last one done).
fn faults(kind: Kind, threads: usize, samples: usize, section: bool) -> Result<Vec<f64>, String> {
    let ring_blocks = if kind.guard() == Guard::ReadOnly {
        RING_BUDGET / kind.faults()
    } else {
        2000
    };
    let per_thread = (ring_blocks / threads).clamp(1, 2000);
    set_opens_block(kind.opens_block());
    let rounds = samples.div_ceil(per_thread * threads);
    let arenas: Vec<Arena> = (0..threads)
        .map(|_| Arena::new(per_thread * BLOCK, section))
        .collect::<Result<_, _>>()?;
    let bases: Vec<usize> = arenas.iter().map(|a| a.ptr() as usize).collect();
    let barrier = Barrier::new(threads);
    let times = std::thread::scope(|s| {
        let handles: Vec<_> = bases
            .iter()
            .enumerate()
            .map(|(id, &base)| {
                let barrier = &barrier;
                s.spawn(move || {
                    let mut os = WinGuards::new();
                    let mut mine = Vec::with_capacity(rounds * per_thread);
                    for _ in 0..rounds {
                        for b in 0..per_thread {
                            let at = (base + b * BLOCK) as u64;
                            os.set_guard(Span::new(at, at + PAGE_64K), kind.guard());
                        }
                        barrier.wait();
                        for b in 0..per_thread {
                            let at = base + b * BLOCK;
                            let t = Instant::now();
                            for p in 0..kind.writes() {
                                // SAFETY: our own committed page, guarded: the write
                                // faults, the handler opens the page or the block, and the
                                // write is made again.
                                unsafe { ((at + p * PAGE + 8) as *mut u64).write_volatile(p as u64) };
                            }
                            mine.push(us(t));
                        }
                        barrier.wait();
                        if id == 0 {
                            drain();
                        }
                        barrier.wait();
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect::<Vec<f64>>()
    });
    set_opens_block(false);
    forget(&arenas);
    drop(arenas);
    Ok(times)
}

/// Re-arming: `set_guard(ReadOnly)` on blocks written and open, one at a time and 1,000
/// at once; and one `VirtualProtect` alone for comparison.
fn rearm(out: &mut String, samples: usize) -> Result<(), String> {
    const N: usize = 2000;
    let arena = Arena::new(N * 2 * BLOCK, false)?;
    let base = arena.ptr() as usize;
    let mut os = WinGuards::new();
    let span = |b: usize| {
        let at = (base + b * BLOCK) as u64;
        Span::new(at, at + PAGE_64K)
    };
    let dirty = |from: usize, n: usize, step: usize| {
        for b in (from..from + n * step).step_by(step) {
            for p in 0..PAGES_PER_BLOCK {
                // SAFETY: inside the arena, open.
                unsafe { ((base + b * BLOCK + p * PAGE) as *mut u64).write_volatile(b as u64) };
            }
        }
    };
    let open_all = |os: &mut WinGuards| os.set_guard(Span::new(base as u64, (base + 2 * N * BLOCK) as u64), Guard::Open);

    // One block at a time, through WinGuards. The first guard of a block the table
    // knows nothing of asks the OS for its pages' protection (`VirtualQuery`, once per
    // region of pages alike), whose cost grows with the pages alike after it in the
    // allocation: here 256 MB. A guard put back on a block opened since (the class
    // mechanisms' re-arm) takes the protection from the table.
    let all = Span::new(base as u64, (base + 2 * N * BLOCK) as u64);
    let mut first = Vec::new();
    while first.len() < samples.min(N) {
        os.forget(all);
        dirty(0, N, 2);
        for b in (0..2 * N).step_by(2) {
            let t = Instant::now();
            os.set_guard(span(b), Guard::ReadOnly);
            first.push(us(t));
        }
        open_all(&mut os);
    }
    line(out, "set_guard(ReadOnly), first guard, one block", &mut first, 1.0);
    let mut one = Vec::new();
    while one.len() < samples {
        dirty(0, N, 2);
        for b in (0..2 * N).step_by(2) {
            let t = Instant::now();
            os.set_guard(span(b), Guard::ReadOnly);
            one.push(us(t));
        }
        open_all(&mut os);
    }
    line(out, "set_guard(ReadOnly), re-arm (opened before), one block", &mut one, 1.0);

    // One VirtualProtect over one block, no table.
    let mut raw = Vec::new();
    while raw.len() < samples {
        dirty(0, N, 2);
        for b in (0..2 * N).step_by(2) {
            let mut old = PAGE_PROTECTION_FLAGS(0);
            let t = Instant::now();
            // SAFETY: our own committed pages.
            let _ = unsafe { VirtualProtect((base + b * BLOCK) as *const _, BLOCK, PAGE_READONLY, &raw mut old) };
            raw.push(us(t));
        }
        for b in (0..2 * N).step_by(2) {
            let mut old = PAGE_PROTECTION_FLAGS(0);
            // SAFETY: as above.
            let _ = unsafe { VirtualProtect((base + b * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &raw mut old) };
        }
    }
    line(out, "VirtualProtect alone, one block", &mut raw, 1.0);

    // VirtualQuery alone, one page of each block, in the 256 MB allocation.
    let mut query = Vec::new();
    for b in (0..2 * N).step_by(2).take(samples.min(N)) {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let t = Instant::now();
        // SAFETY: a valid out pointer of its size.
        let _ = unsafe { VirtualQuery(Some((base + b * BLOCK) as *const _), &raw mut info, size_of_val(&info)) };
        query.push(us(t));
    }
    line(out, "VirtualQuery alone, one page (256 MB region)", &mut query, 1.0);

    // set_guard on blocks that are each their own 64 KiB allocation (re-arms).
    let own: Vec<Arena> = (0..N).map(|_| Arena::new(BLOCK, false)).collect::<Result<_, _>>()?;
    let mut small = Vec::new();
    while small.len() < samples {
        for a in &own {
            let at = a.ptr() as u64;
            for p in 0..PAGES_PER_BLOCK {
                // SAFETY: inside the block, open.
                unsafe { a.ptr().add(p * PAGE).write_volatile(1) };
            }
            let t = Instant::now();
            os.set_guard(Span::new(at, at + PAGE_64K), Guard::ReadOnly);
            small.push(us(t));
            os.set_guard(Span::new(at, at + PAGE_64K), Guard::Open);
        }
    }
    forget(&own);
    drop(own);
    line(out, "set_guard(ReadOnly), block its own allocation", &mut small, 1.0);

    // 1,000 separate blocks (every other one), one call each.
    let batches = 10;
    let mut apart = Vec::new();
    let mut together = Vec::new();
    for _ in 0..batches {
        dirty(0, 1000, 2);
        let t = Instant::now();
        for b in (0..2000).step_by(2) {
            os.set_guard(span(b), Guard::ReadOnly);
        }
        apart.push(us(t));
        open_all(&mut os);
        dirty(0, 1000, 1);
        let t = Instant::now();
        os.set_guard(Span::new(base as u64, (base + 1000 * BLOCK) as u64), Guard::ReadOnly);
        together.push(us(t));
        open_all(&mut os);
    }
    line(out, "1,000 blocks apart, a set_guard each", &mut apart, 1000.0);
    line(out, "1,000 blocks side by side, one set_guard", &mut together, 1000.0);
    forget(std::slice::from_ref(&arena));
    Ok(())
}

/// Committed read-write memory with write-watch.
struct Watched {
    at: usize,
    len: usize,
}

impl Watched {
    fn new(len: usize) -> Result<Self, String> {
        // SAFETY: a fresh allocation with write-watch.
        let p = unsafe {
            VirtualAlloc(
                None,
                len,
                MEM_COMMIT | MEM_RESERVE | VIRTUAL_ALLOCATION_TYPE(0x20_0000),
                PAGE_READWRITE,
            )
        };
        if p.is_null() {
            return Err(format!("could not commit {} MB with write-watch", len >> 20));
        }
        for off in (0..len).step_by(PAGE) {
            // SAFETY: inside the allocation.
            unsafe { p.cast::<u8>().add(off).write_volatile(1) };
        }
        Ok(Self { at: p as usize, len })
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        // SAFETY: the allocation this value owns.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE).ok() };
    }
}

fn write_watch(out: &mut String, big: bool) -> Result<(), String> {
    let mut sizes = vec![(64usize << 20, 200usize), (512 << 20, 60)];
    if big {
        sizes.push((4 << 30, 15));
    }
    let mut os = WinGuards::new();
    let mut rng = Rng::new(0x5EED);
    for (len, n) in sizes {
        let w = Watched::new(len)?;
        let va = Span::new(w.at as u64, (w.at + w.len) as u64);
        if !os.start_watch(va) {
            return Err("the OS does not watch the allocation".into());
        }
        let pages = len / PAGE;
        for pct in [0.0, 0.1, 1.0, 10.0] {
            let dirty = ((pages as f64) * pct / 100.0).round() as usize;
            let mut v = Vec::with_capacity(n);
            let mut found = 0usize;
            let _ = os.take_written(va);
            for _ in 0..n {
                for _ in 0..dirty {
                    let p = rng.below(pages as u64) as usize;
                    // SAFETY: inside the allocation.
                    unsafe { ((w.at + p * PAGE) as *mut u8).write_volatile(2) };
                }
                let t = Instant::now();
                let spans = os.take_written(va);
                v.push(us(t));
                found += spans.iter().map(|s| (s.len() / OS_PAGE) as usize).sum::<usize>();
            }
            let name = format!(
                "{:>4} MB, {pct:>4} % dirty (~{} pages found)",
                len >> 20,
                found / n
            );
            line(out, &name, &mut v, 1.0);
        }
    }
    Ok(())
}

fn copies(out: &mut String, samples: usize) -> Result<(), String> {
    const POOL: usize = 512 << 20;
    let src = Block::new(POOL).map_err(|e| e.to_string())?;
    let dst = Block::new(POOL).map_err(|e| e.to_string())?;
    // SAFETY: both blocks are POOL bytes.
    unsafe {
        std::ptr::write_bytes(src.ptr(), 0x5a, POOL);
        std::ptr::write_bytes(dst.ptr(), 0, POOL);
    }
    for (len, n) in [(BLOCK, samples), (4 << 20, (samples / 10).max(200))] {
        for cold in [false, true] {
            let slots = if cold { POOL / len } else { 1 };
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let off = ((i * 7919) % slots) * len;
                let t = Instant::now();
                // SAFETY: `off + len` <= POOL in both blocks; they do not overlap.
                unsafe { std::ptr::copy_nonoverlapping(src.ptr().add(off), dst.ptr().add(off), len) };
                black_box(dst.ptr());
                v.push(us(t));
            }
            let name = format!(
                "memcpy {} {}",
                if len == BLOCK { "64 KiB".to_string() } else { format!("{} MB", len >> 20) },
                if cold { "(rotating over 512 MB)" } else { "(same buffers)" }
            );
            line(out, &name, &mut v, 1.0);
            let med = {
                let mut s = v.clone();
                s.sort_by(f64::total_cmp);
                percentile_sorted(&s, 50.0)
            };
            let _ = writeln!(out, "    = {:.1} GB/s at the median", len as f64 / med / 1e3);
        }
    }
    Ok(())
}

/// Runs every case; the report as text.
pub fn run(o: &Options) -> Result<String, String> {
    shared()?;
    let mut out = String::new();
    let started = Instant::now();
    let _ = writeln!(out, "bench probe-faults: µs per sample (a sample is one block unless said)");
    let _ = writeln!(out, "logical processors: {}", std::thread::available_parallelism().map_or(0, std::num::NonZero::get));

    // Baseline: the same writes with no guard (the timer and the store).
    let arena = Arena::new(2000 * BLOCK, false)?;
    let mut base = Vec::new();
    while base.len() < o.samples {
        for b in 0..2000 {
            let at = arena.ptr() as usize + b * BLOCK;
            let t = Instant::now();
            // SAFETY: inside the arena, open.
            unsafe { ((at + 8) as *mut u64).write_volatile(b as u64) };
            base.push(us(t));
        }
    }
    drop(arena);
    let _ = writeln!(out, "\n[0] no guard");
    line(&mut out, "one write, open page (timer floor)", &mut base, 1.0);

    for threads in [1usize, 8, 16] {
        let _ = writeln!(out, "\n[{}] faults, {threads} thread(s) at once", if threads == 1 { 1 } else { 2 });
        for kind in [
            Kind::ReadOnlyOne,
            Kind::ReadOnlyWhole,
            Kind::BlockOne,
            Kind::BlockWhole,
            Kind::NoAccessOne,
            Kind::NoAccessWhole,
        ] {
            let mut v = faults(kind, threads, o.samples, false)?;
            line(&mut out, kind.name(), &mut v, kind.faults() as f64);
        }
        if threads == 1 {
            for kind in [Kind::ReadOnlyOne, Kind::BlockWhole, Kind::NoAccessOne] {
                let mut v = faults(kind, 1, o.samples, true)?;
                line(&mut out, &format!("{} (section view)", kind.name()), &mut v, 1.0);
            }
        }
    }
    let c = shared()?.counters();
    let _ = writeln!(out, "  (ring: {} faults taken through it; {} waited for the core)", c.faults_ring, c.faults_waited);

    let _ = writeln!(out, "\n[3] re-arming (blocks written and open)");
    rearm(&mut out, o.samples)?;
    let _ = writeln!(out, "\n[4] write-watch: WinGuards::take_written (GetWriteWatch with reset) over all of it");
    write_watch(&mut out, o.big)?;
    let _ = writeln!(out, "\n[5] copies");
    copies(&mut out, o.samples)?;
    let _ = writeln!(out, "\ntook {:.1} s", started.elapsed().as_secs_f64());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_reads_every_flag() {
        let a = |s: &[&str]| s.iter().map(ToString::to_string).collect::<Vec<_>>();
        let o = Options::parse(&a(&["--samples", "50", "--no-4gb"])).unwrap();
        assert_eq!(o.samples, 50);
        assert!(!o.big);
        assert!(Options::parse(&a(&["--samples", "0"])).is_err());
        assert!(Options::parse(&a(&["--what"])).is_err());
    }

    /// The only test that sets the handler's sink in this test binary.
    #[test]
    fn faults_go_through_the_real_handler_and_open_what_they_should() {
        shared().unwrap();
        for kind in [
            Kind::ReadOnlyOne,
            Kind::ReadOnlyWhole,
            Kind::BlockOne,
            Kind::BlockWhole,
            Kind::NoAccessOne,
            Kind::NoAccessWhole,
        ] {
            let v = faults(kind, 2, 40, false).unwrap();
            assert!(v.len() >= 40);
        }
        let c = shared().unwrap().counters();
        assert!(c.faults_ring > 0, "read-only faults went through the ring");
        assert!(c.faults_waited > 0, "no-access faults waited for the core");
    }
}
