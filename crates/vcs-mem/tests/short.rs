//! Short holds of `mem`'s lock (`vcs_mem::short`): a landing whose card bytes are read
//! back outside the lock, and a submission whose title bytes are copied outside it, land
//! and copy what holding the lock throughout would, whatever happens in between.

#![allow(clippy::many_single_char_names)]

use std::sync::mpsc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use vcs_mem::{
    Attrs, Backing, CardMemory, CardSubmission, ClassMem, Config, FakeCard, FakeOs, Fence,
    GpuAccess, Guard, Guards, LandSource, Mem, MemError, PAGE_64K, PhysSpan, Protection, SharedMem,
    SharedTitle, Span, Staging, Submission, TitleMemory, TitleRead, Told,
};

const P: u64 = PAGE_64K;
const BASE: u64 = 0x1000_0000;

fn sec(id: u64, a: u64, b: u64) -> PhysSpan {
    PhysSpan::new(Backing::Section(id), Span::new(a, b))
}

fn pattern_of(seed: u64, phys: PhysSpan) -> Vec<u8> {
    (phys.span.start..phys.span.end)
        .map(|o| vcs_mem::card::pattern(seed, phys.backing, o))
        .collect()
}

fn rw() -> Attrs {
    Attrs {
        gpu: GpuAccess::ReadWrite,
        ..Attrs::default()
    }
}

type Classes = ClassMem<SharedTitle, FakeCard, FakeOs>;

/// Sections 1 and 2 (8 blocks each); section 1 mapped at `BASE`, filled with seed 7;
/// section 2 filled with seed 9, not mapped.
fn classes() -> (Classes, SharedTitle) {
    let title = SharedTitle::default();
    let m = ClassMem::new(title.clone(), FakeCard::default(), FakeOs::default(), Config::default());
    laid_out(m, &title)
}

/// [`classes`] over a title side that fails its reads when told to.
fn flaky() -> (ClassMem<Flaky, FakeCard, FakeOs>, SharedTitle, Arc<AtomicBool>) {
    let title = SharedTitle::default();
    let fail = Arc::new(AtomicBool::new(false));
    let side = Flaky {
        title: title.clone(),
        fail: Arc::clone(&fail),
    };
    let m = ClassMem::new(side, FakeCard::default(), FakeOs::default(), Config::default());
    let (m, title) = laid_out(m, &title);
    (m, title, fail)
}

fn laid_out<T: TitleMemory>(mut m: ClassMem<T, FakeCard, FakeOs>, title: &SharedTitle) -> (ClassMem<T, FakeCard, FakeOs>, SharedTitle) {
    let span = Span::new(BASE, BASE + 8 * P);
    m.reserve(span).unwrap();
    m.section_created(1, 8 * P).unwrap();
    m.section_created(2, 8 * P).unwrap();
    m.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
    m.set_attrs(span, rw()).unwrap();
    let mut t = title.clone();
    vcs_mem::card::FakeTitleSide::fill(&mut t, sec(1, 0, 8 * P), 7);
    vcs_mem::card::FakeTitleSide::fill(&mut t, sec(2, 0, 8 * P), 9);
    (m, title.clone())
}

/// A title side whose reads fail while `fail` is set (an address the title unmapped from
/// the OS before `mem` heard of it).
#[derive(Clone)]
struct Flaky {
    title: SharedTitle,
    fail: Arc<AtomicBool>,
}

impl Flaky {
    fn read_now(&self, at: u64, phys: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        if self.fail.load(Ordering::Relaxed) {
            return Err(MemError::Unmapped(Span::new(at, at + out.len() as u64)));
        }
        self.title.load(phys, out);
        Ok(())
    }
}

impl TitleMemory for Flaky {
    fn read(&mut self, at: u64, phys: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.read_now(at, phys, out)
    }
    fn write(&mut self, _at: u64, phys: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        self.title.store(phys, bytes);
        Ok(())
    }
    fn shared_reader(&self) -> Option<Arc<dyn TitleRead>> {
        Some(Arc::new(self.clone()))
    }
}

impl TitleRead for Flaky {
    fn read(&self, at: u64, phys: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.read_now(at, phys, out)
    }
}

fn reads(fence: u64, r: Span) -> Submission {
    Submission {
        fence: Fence(fence),
        reads: vec![r],
        ..Submission::default()
    }
}

fn card_bytes<T: TitleMemory>(m: &ClassMem<T, FakeCard, FakeOs>, phys: PhysSpan) -> Vec<u8> {
    let mut b = vec![0; phys.span.len() as usize];
    m.card().pages.read(phys, &mut b);
    b
}

/// The queue goes through a submission copied outside the lock: bytes fresh by a copy
/// queue 0 has not run yet are copied again for queue 1, as under the lock.
#[test]
fn a_submission_copied_outside_keeps_its_queue() {
    let (mut m, _title) = classes();
    let x = Span::new(BASE, BASE + P);
    let mut out = m.submit_begin(Some(0), &reads(1, x), &[]).unwrap().expect("bytes to copy");
    out.run();
    m.submit_end(out).unwrap();
    let before = m.stats().bytes_in;
    let mut out = m.submit_begin(Some(1), &reads(2, x), &[]).unwrap().expect("queue 0's copy is in flight");
    out.run();
    m.submit_end(out).unwrap();
    assert_eq!(m.stats().bytes_in - before, P);
    assert_eq!(m.stats().bytes_in_other_queue, P);
    // Every copy passed: fresh for every queue, nothing to copy.
    m.retire(Fence(2)).unwrap();
    assert!(m.submit_begin(Some(0), &reads(3, x), &[]).unwrap().is_none());
}

/// A copy that fails outside the lock: the submission is made again under it, and the
/// card gets the title's bytes.
#[test]
fn a_copy_failing_outside_is_made_again() {
    let (mut m, _title, fail) = flaky();
    let x = Span::new(BASE, BASE + P);
    let mut out = m.submit_begin(None, &reads(1, x), &[]).unwrap().expect("bytes to copy");
    fail.store(true, Ordering::Relaxed);
    out.run();
    fail.store(false, Ordering::Relaxed);
    m.submit_end(out).unwrap();
    assert_eq!(m.stats().short_submits_redone, 1);
    assert_eq!(card_bytes(&m, sec(1, 0, P)), pattern_of(7, sec(1, 0, P)));
}

/// A copy that fails under the lock leaves nothing fresh (the card never got the bytes),
/// so the next submission copies them.
#[test]
fn a_failed_copy_leaves_nothing_fresh() {
    let (mut m, _title, fail) = flaky();
    let x = Span::new(BASE, BASE + P);
    fail.store(true, Ordering::Relaxed);
    assert!(m.submit(&reads(1, x)).is_err());
    assert!(!m.is_fresh(sec(1, 0, P)), "marked fresh with no staging");
    fail.store(false, Ordering::Relaxed);
    m.submit(&reads(1, x)).unwrap();
    assert_eq!(card_bytes(&m, sec(1, 0, P)), pattern_of(7, sec(1, 0, P)));
}

/// Unmapped and mapped back to the same pages between the decision and the end: made
/// again all the same (the copy may have read the address while it showed nothing).
#[test]
fn a_submission_unmapped_and_mapped_back_is_made_again() {
    let (mut m, _title) = classes();
    let x = Span::new(BASE, BASE + P);
    let mut out = m.submit_begin(None, &reads(1, x), &[]).unwrap().expect("bytes to copy");
    m.unmap(x).unwrap();
    m.map_view(x, 1, 0, Protection::READ_WRITE).unwrap();
    out.run();
    m.submit_end(out).unwrap();
    assert_eq!(m.stats().short_submits_redone, 1);
    assert_eq!(card_bytes(&m, sec(1, 0, P)), pattern_of(7, sec(1, 0, P)));
}

/// A lock taken over the span between the decision and the end refuses the submission,
/// as one over a locked range is, and leaves nothing fresh; after the unlock it goes.
#[test]
fn a_lock_taken_in_the_submit_window_refuses_it() {
    let (mut m, _title) = classes();
    let x = Span::new(BASE, BASE + P);
    let mut out = m.submit_begin(None, &reads(1, x), &[]).unwrap().expect("bytes to copy");
    let lock = m.lock(x).unwrap();
    out.run();
    assert!(matches!(m.submit_end(out), Err(MemError::Locked(_))));
    assert!(!m.is_fresh(sec(1, 0, P)));
    m.unlock(lock).unwrap();
    m.submit(&reads(1, x)).unwrap();
    assert_eq!(card_bytes(&m, sec(1, 0, P)), pattern_of(7, sec(1, 0, P)));
}

/// A submission begun, then another made whole before it ended: the first one's end is
/// refused, and what it marked fresh is not.
#[test]
fn a_begun_submission_overtaken_is_refused_at_its_end() {
    let (mut m, _title) = classes();
    let x = Span::new(BASE, BASE + P);
    let y = Span::new(BASE + 2 * P, BASE + 3 * P);
    let mut out = m.submit_begin(None, &reads(1, x), &[]).unwrap().expect("bytes to copy");
    out.run();
    m.submit(&reads(2, y)).unwrap();
    assert!(m.submit_end(out).is_err());
    assert!(!m.is_fresh(sec(1, 0, P)));
    assert!(matches!(m.submit(&reads(1, x)), Err(MemError::FenceOrder { .. })));
}

/// A settle, a retire or a lock and unlock between the fetch and the end: the landing
/// happens once, under the lock, and the end lands nothing stale.
#[test]
fn settle_retire_and_unlock_between_fetch_and_end() {
    let x = Span::new(BASE, BASE + P);
    for case in 0..3 {
        let (mut m, title) = classes();
        m.submit(&writes(1, x)).unwrap();
        let mut out = m.land_begin(Fence(1)).unwrap().expect("a write to fetch");
        out.fetch();
        match case {
            0 => m.settle(x).unwrap(),
            1 => m.retire_one(Fence(1)).unwrap(),
            _ => {
                let lock = m.lock(x).unwrap();
                m.land_end(out).unwrap();
                assert_eq!(title_bytes(&title, sec(1, 0, P)), pattern_of(7, sec(1, 0, P)), "held back by the lock");
                m.unlock(lock).unwrap();
                m.settle(x).unwrap();
                assert_eq!(title_bytes(&title, sec(1, 0, P)), pattern_of(1, sec(1, 0, P)));
                continue;
            }
        }
        m.land_end(out).unwrap();
        m.settle(x).unwrap();
        assert_eq!(title_bytes(&title, sec(1, 0, P)), pattern_of(1, sec(1, 0, P)), "case {case}");
        assert_eq!(m.stats().short_land_hits, 0, "case {case}: landed before the end");
    }
}

fn writes(fence: u64, w: Span) -> Submission {
    Submission {
        fence: Fence(fence),
        writes: vec![w],
        ..Submission::default()
    }
}

fn title_bytes(title: &SharedTitle, phys: PhysSpan) -> Vec<u8> {
    let mut b = vec![0; phys.span.len() as usize];
    title.load(phys, &mut b);
    b
}

/// Begun, fetched with nothing in between, ended: the card's bytes land, every question
/// of the landing answered from the fetch.
#[test]
fn a_landing_fetched_outside_lands_what_the_card_wrote() {
    let (mut m, title) = classes();
    let x = Span::new(BASE, BASE + P);
    m.submit(&writes(1, x)).unwrap();
    let mut out = m.land_begin(Fence(1)).unwrap().expect("a write to fetch");
    assert_eq!(out.jobs(), 1);
    out.fetch();
    m.land_end(out).unwrap();
    m.settle(Span::new(BASE, BASE + P)).unwrap();
    assert_eq!(title_bytes(&title, sec(1, 0, P)), pattern_of(1, sec(1, 0, P)));
    let st = m.stats();
    assert_eq!((st.short_lands, st.short_land_misses), (1, 0));
    assert!(st.short_land_hits >= 1);
    assert_eq!(m.card().held(), 0, "released once landed");
}

/// The span is remapped to another section between the fetch and the end: the card's
/// bytes for section 1 land into section 1 (the remap lands them first, under the lock),
/// never into section 2, which the address shows now.
#[test]
fn a_span_remapped_between_snapshot_and_commit_is_not_landed_stale() {
    let (mut m, title) = classes();
    let x = Span::new(BASE, BASE + P);
    m.submit(&writes(1, x)).unwrap();
    let mut out = m.land_begin(Fence(1)).unwrap().expect("a write to fetch");
    out.fetch();
    m.map_view(x, 2, 0, Protection::READ_WRITE).unwrap();
    m.land_end(out).unwrap();
    assert_eq!(title_bytes(&title, sec(1, 0, P)), pattern_of(1, sec(1, 0, P)));
    assert_eq!(title_bytes(&title, sec(2, 0, P)), pattern_of(9, sec(2, 0, P)), "section 2 untouched");
    assert_eq!(m.stats().short_land_hits, 0, "nothing landed from the fetch");
}

/// The kernel writes half the span between the fetch and the end: that half keeps the
/// kernel's bytes, the other half lands the card's.
#[test]
fn a_kernel_write_between_snapshot_and_commit_survives() {
    let (mut m, title) = classes();
    let x = Span::new(BASE, BASE + P);
    m.submit(&writes(1, x)).unwrap();
    let mut out = m.land_begin(Fence(1)).unwrap().expect("a write to fetch");
    out.fetch();
    let half = sec(1, 0, P / 2);
    let kernel = pattern_of(5, half);
    title.store(half, &kernel);
    m.kernel_wrote(Span::new(BASE, BASE + P / 2)).unwrap();
    m.land_end(out).unwrap();
    assert_eq!(title_bytes(&title, half), kernel, "the kernel's bytes stay");
    let rest = sec(1, P / 2, P);
    m.settle(Span::new(BASE, BASE + P)).unwrap();
    assert_eq!(title_bytes(&title, half), kernel, "and stay once what the card holds lands");
    assert_eq!(title_bytes(&title, rest), pattern_of(1, rest));
    assert_eq!(m.stats().short_land_misses, 0, "the rest is within what was fetched");
}

/// A later submission writes the span between the fetch and the end: the earlier one
/// lands nothing over it, and the later one's bytes are what stays (submission order).
#[test]
fn a_span_submitted_again_between_snapshot_and_commit_lands_in_order() {
    let (mut m, title) = classes();
    let x = Span::new(BASE, BASE + P);
    m.submit(&writes(1, x)).unwrap();
    let mut out = m.land_begin(Fence(1)).unwrap().expect("a write to fetch");
    out.fetch();
    m.submit(&writes(2, x)).unwrap();
    m.land_end(out).unwrap();
    assert_eq!(title_bytes(&title, sec(1, 0, P)), pattern_of(7, sec(1, 0, P)), "fence 1 landed nothing");
    m.retire_one(Fence(2)).unwrap();
    m.settle(Span::new(BASE, BASE + P)).unwrap();
    assert_eq!(title_bytes(&title, sec(1, 0, P)), pattern_of(2, sec(1, 0, P)));
}

/// Labels land after their submission's writes, from the end.
#[test]
fn labels_land_after_the_writes_fetched_outside() {
    let (mut m, title) = classes();
    let x = Span::new(BASE, BASE + P);
    let sub = Submission {
        fence: Fence(1),
        writes: vec![x],
        labels: vec![vcs_mem::Label {
            at: BASE + 0x100,
            bytes: 8,
            value: 0x1122_3344_5566_7788,
        }],
        ..Submission::default()
    };
    m.submit(&sub).unwrap();
    let mut out = m.land_begin(Fence(1)).unwrap().expect("a write to fetch");
    out.fetch();
    m.land_end(out).unwrap();
    let mut v = [0u8; 8];
    m.settle(Span::new(BASE, BASE + P)).unwrap();
    title.load(sec(1, 0x100, 0x108), &mut v);
    assert_eq!(u64::from_le_bytes(v), 0x1122_3344_5566_7788);
}

/// A submission whose read span is remapped between its decision and its end is made
/// again under the lock: the card gets section 2's bytes, and what the decision marked
/// fresh in section 1 is not fresh any more.
#[test]
fn a_submission_remapped_between_decision_and_end_is_made_again() {
    let (mut m, _title) = classes();
    let x = Span::new(BASE, BASE + P);
    let sub = Submission {
        fence: Fence(1),
        reads: vec![x],
        ..Submission::default()
    };
    let mut out = m.submit_begin(None, &sub, &[]).unwrap().expect("bytes to copy");
    m.map_view(x, 2, 0, Protection::READ_WRITE).unwrap();
    out.run();
    m.submit_end(out).unwrap();
    let st = m.stats();
    assert_eq!((st.short_submits, st.short_submits_redone), (1, 1));
    let mut card = vec![0; P as usize];
    m.card().pages.read(sec(2, 0, P), &mut card);
    assert_eq!(card, pattern_of(9, sec(2, 0, P)), "the card has what the address shows now");
    assert!(!m.is_fresh(sec(1, 0, P)), "section 1 was never copied");
    assert!(m.is_fresh(sec(2, 0, P)));
}

/// With nothing in between, a submission copied outside the lock is published as one
/// copied under it: the card holds the title's bytes, and the fence order holds.
#[test]
fn a_submission_copied_outside_is_published_in_order() {
    let (mut m, _title) = classes();
    let x = Span::new(BASE, BASE + 2 * P);
    let sub = Submission {
        fence: Fence(3),
        reads: vec![x],
        ..Submission::default()
    };
    let mut out = m.submit_begin(None, &sub, &[]).unwrap().expect("bytes to copy");
    out.run();
    m.submit_end(out).unwrap();
    let mut card = vec![0; 2 * P as usize];
    m.card().pages.read(sec(1, 0, 2 * P), &mut card);
    assert_eq!(card, pattern_of(7, sec(1, 0, 2 * P)));
    assert!(matches!(
        m.submit(&Submission { fence: Fence(3), ..Submission::default() }),
        Err(MemError::FenceOrder { .. })
    ));
    assert_eq!(m.stats().short_submits_redone, 0);
}

/// A [`FakeCard`] the test can look into while `mem` owns it.
#[derive(Clone, Default)]
struct Card(Arc<Mutex<FakeCard>>);

impl Card {
    fn get(&self) -> std::sync::MutexGuard<'_, FakeCard> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl CardMemory for Card {
    fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        self.get().upload(to, bytes)
    }
    fn upload_staged(&mut self, staging: &Arc<Staging>) -> Result<(), MemError> {
        self.get().upload_staged(staging)
    }
    fn execute(&mut self, sub: &CardSubmission) -> Result<(), MemError> {
        self.get().execute(sub)
    }
    fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
        self.get().wait(fence)
    }
    fn read_back(&mut self, fence: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.get().read_back(fence, from, out)
    }
    fn changed(&mut self, fence: Fence, from: PhysSpan) -> Result<Vec<Span>, MemError> {
        self.get().changed(fence, from)
    }
    fn release(&mut self, fence: Fence) {
        self.get().release(fence);
    }
    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.get().read_now(from, out)
    }
    fn land_source(&self, fence: Fence) -> Option<Arc<dyn LandSource>> {
        self.get().land_source(fence)
    }
}

/// The OS in RAM, shared with the test's CPU writer (guards and write-watch as `mem` sets
/// and asks them, and the writes the writer makes).
#[derive(Clone, Default)]
struct Os(Arc<Mutex<FakeOs>>);

impl Os {
    fn get(&self) -> std::sync::MutexGuard<'_, FakeOs> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Guards for Os {
    fn set_guard(&mut self, va: Span, guard: Guard) {
        self.get().set_guard(va, guard);
    }
    fn forget(&mut self, va: Span) {
        self.get().forget(va);
    }
    fn start_watch(&mut self, va: Span) -> bool {
        self.get().start_watch(va)
    }
    fn stop_watch(&mut self, va: Span) {
        self.get().stop_watch(va);
    }
    fn take_written(&mut self, va: Span) -> Vec<Span> {
        self.get().take_written(va)
    }
}

/// Where the private allocation lies (watched by the OS: its writes are learnt by
/// write-watch), after the section's 8 blocks.
const PRIVATE: u64 = BASE + 0x100_0000;

/// The submitting thread, the lander and a CPU writer at once, through the shared front:
/// at the end, every byte the card holds of what a last submission reads is the title's
/// (what `mem` held fresh was), each range the card wrote holds its last writer's bytes
/// (landing order), and each range the CPU wrote its last write. The CPU writer stores as
/// a title thread does: a store into a block `mem` guards faults first (the fault handler
/// asks `mem`), a store into watched memory is seen by write-watch, and some are kernel
/// writes `mem` is told of after. Short holds off, then on.
#[test]
fn submitter_lander_and_cpu_writer_at_once_end_as_the_reference() {
    for short in [false, true] {
        for round in 0..4 {
            run_concurrently(short, round);
        }
    }
}

/// A block the CPU writer writes: its address and where its bytes live.
fn cpu_block(i: u64) -> (Span, PhysSpan) {
    if i < 2 {
        // Section blocks 4 and 5: no write-watch, guarded by `mem` once quiet.
        let at = BASE + (4 + i) * P;
        (Span::new(at, at + P), sec(1, (4 + i) * P, (5 + i) * P))
    } else {
        // The private allocation's blocks: watched.
        let at = PRIVATE + (i - 2) * P;
        let phys = PhysSpan::new(Backing::Private(1), Span::new((i - 2) * P, (i - 1) * P));
        (Span::new(at, at + P), phys)
    }
}

fn run_concurrently(short: bool, round: u64) {
    const N: u64 = 300;
    let title = SharedTitle::default();
    let card = Card::default();
    let os = Os::default();
    let mut m = ClassMem::new(title.clone(), card.clone(), os.clone(), Config::quiet(4));
    let span = Span::new(BASE, BASE + 8 * P);
    m.reserve(span).unwrap();
    m.section_created(1, 8 * P).unwrap();
    m.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
    m.set_attrs(span, rw()).unwrap();
    let private = Span::new(PRIVATE, PRIVATE + 2 * P);
    m.reserve(private).unwrap();
    m.allocate(private, rw()).unwrap();
    let shared = SharedMem::new(Box::new(m));
    shared.set_short_holds(short);
    // Blocks 0-3 of the section the card writes; the CPU writes blocks 4-5 and the
    // private allocation. Every submission reads all the CPU's and one of the card's
    // blocks, and writes another of the card's.
    let block = |i: u64| Span::new(BASE + i * P, BASE + (i + 1) * P);
    let gpu_block = |f: u64| (f + round) % 4;

    let (to_lander, lander_rx) = mpsc::channel::<u64>();
    let lander = {
        let s = Arc::clone(&shared);
        std::thread::spawn(move || {
            for f in lander_rx {
                s.retire_one(Fence(f)).unwrap();
            }
        })
    };
    let stop = Arc::new(AtomicBool::new(false));
    let writer = {
        let (s, t, os, stop) = (Arc::clone(&shared), title.clone(), os.clone(), Arc::clone(&stop));
        std::thread::spawn(move || {
            let mut last = [0u64; 4];
            let mut k = 1000;
            while !stop.load(Ordering::Relaxed) {
                k += 1;
                let i = k % 4;
                let (va, phys) = cpu_block(i);
                let bytes = pattern_of(k, phys);
                if k % 3 == 0 {
                    // A kernel write: bytes first, `mem` told after.
                    t.store(phys, &bytes);
                    s.tell(Told::KernelWrote(va));
                } else {
                    // A CPU store: while a guard refuses it, the fault handler asks `mem`
                    // (which opens the block); the store itself and its write-watch note
                    // happen with no guard change in between, as on the OS.
                    loop {
                        let o = os.get();
                        if let Some(at) = o.blocked(va, true) {
                            drop(o);
                            s.fault_now(at, true);
                            continue;
                        }
                        t.store(phys, &bytes);
                        drop(o);
                        os.get().wrote(va);
                        break;
                    }
                }
                last[i as usize] = k;
                std::thread::yield_now();
            }
            last
        })
    };
    let mut last_gpu = [0u64; 4];
    let cpu: Vec<Span> = (0..4).map(|i| cpu_block(i).0).collect();
    for f in 1..=N {
        let w = gpu_block(f);
        let mut r = cpu.clone();
        r.push(block((w + 1) % 4));
        let sub = Submission {
            fence: Fence(f),
            reads: r,
            writes: vec![block(w)],
            labels: Vec::new(),
        };
        // Two queues, as the back end has: copies on one are not ordered with the other.
        shared.submit(Some((f % 2) as u32), &sub, &[]).unwrap();
        last_gpu[w as usize] = f;
        to_lander.send(f).unwrap();
    }
    drop(to_lander);
    lander.join().unwrap();
    stop.store(true, Ordering::Relaxed);
    let last_cpu = writer.join().unwrap();

    // The reference: each range holds its last writer's bytes, once what the card holds
    // has landed.
    shared.with(|m| m.settle(span)).unwrap();
    for (i, &f) in last_gpu.iter().enumerate() {
        let phys = sec(1, i as u64 * P, (i as u64 + 1) * P);
        assert_eq!(title_bytes(&title, phys), pattern_of(f, phys), "short {short}: card block {i}");
    }
    for (i, &k) in last_cpu.iter().enumerate() {
        if k == 0 {
            continue;
        }
        let phys = cpu_block(i as u64).1;
        assert_eq!(title_bytes(&title, phys), pattern_of(k, phys), "short {short}: CPU block {i}");
    }
    // A last submission reading everything: the card's copy must then be the title's.
    let mut all_reads = cpu;
    all_reads.push(Span::new(BASE, BASE + 4 * P));
    let all = Submission {
        fence: Fence(N + 1),
        reads: all_reads,
        ..Submission::default()
    };
    shared.submit(None, &all, &[]).unwrap();
    shared.retire_one(Fence(N + 1)).unwrap();
    for i in 0..8 {
        let phys = if i < 4 { sec(1, i * P, (i + 1) * P) } else { cpu_block(i - 4).1 };
        let mut on_card = vec![0; P as usize];
        card.get().pages.read(phys, &mut on_card);
        assert!(
            on_card == title_bytes(&title, phys),
            "short {short}, round {round}: block {i}: the card's copy differs from the title's"
        );
    }
}
