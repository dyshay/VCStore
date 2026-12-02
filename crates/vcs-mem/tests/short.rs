//! Short holds of `mem`'s lock (`vcs_mem::short`): a landing whose card bytes are read
//! back outside the lock, and a submission whose title bytes are copied outside it, land
//! and copy what holding the lock throughout would, whatever happens in between.

#![allow(clippy::many_single_char_names)]

use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};

use vcs_mem::{
    Attrs, Backing, CardMemory, CardSubmission, ClassMem, Config, FakeCard, FakeOs, Fence,
    GpuAccess, LandSource, Mem, MemError, PAGE_64K, PhysSpan, Protection, SharedMem,
    SharedTitle, Span, Staging, Submission, Told,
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
    let mut m = ClassMem::new(title.clone(), FakeCard::default(), FakeOs::default(), Config::default());
    let span = Span::new(BASE, BASE + 8 * P);
    m.reserve(span).unwrap();
    m.section_created(1, 8 * P).unwrap();
    m.section_created(2, 8 * P).unwrap();
    m.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
    m.set_attrs(span, rw()).unwrap();
    let mut t = title.clone();
    vcs_mem::card::FakeTitleSide::fill(&mut t, sec(1, 0, 8 * P), 7);
    vcs_mem::card::FakeTitleSide::fill(&mut t, sec(2, 0, 8 * P), 9);
    (m, title)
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
    let mut out = m.submit_begin(&sub, &[]).unwrap().expect("bytes to copy");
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
    let mut out = m.submit_begin(&sub, &[]).unwrap().expect("bytes to copy");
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

/// The submitting thread, the lander and a CPU writer at once, through the shared front:
/// at the end, every byte the card holds of what a last submission reads is the title's
/// (what `mem` held fresh was), each range the card wrote holds its last writer's bytes
/// (landing order), and each range the CPU wrote its last write. Short holds off, then on.
#[test]
fn submitter_lander_and_cpu_writer_at_once_end_as_the_reference() {
    for short in [false, true] {
        for round in 0..4 {
            run_concurrently(short, round);
        }
    }
}

fn run_concurrently(short: bool, round: u64) {
    const N: u64 = 300;
    let title = SharedTitle::default();
    let card = Card::default();
    let mut m = ClassMem::new(title.clone(), card.clone(), FakeOs::default(), Config::default());
    let span = Span::new(BASE, BASE + 8 * P);
    m.reserve(span).unwrap();
    m.section_created(1, 8 * P).unwrap();
    m.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
    m.set_attrs(span, rw()).unwrap();
    let shared = SharedMem::new(Box::new(m));
    shared.set_short_holds(short);
    // Blocks 0-3 the card writes, 4-7 the CPU writes; every submission reads 4-7 and one
    // of 0-3, and writes another of 0-3.
    let block = |i: u64| Span::new(BASE + i * P, BASE + (i + 1) * P);
    let gpu_block = |f: u64| (f + round) % 4;
    let cpu = block(4).start..block(8).start;

    let (to_lander, lander_rx) = mpsc::channel::<u64>();
    let lander = {
        let s = Arc::clone(&shared);
        std::thread::spawn(move || {
            for f in lander_rx {
                s.retire_one(Fence(f)).unwrap();
            }
        })
    };
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let writer = {
        let (s, t, stop) = (Arc::clone(&shared), title.clone(), Arc::clone(&stop));
        std::thread::spawn(move || {
            let mut last = [0u64; 4];
            let mut k = 1000;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                k += 1;
                let i = (k % 4) as usize;
                let phys = sec(1, (4 + i as u64) * P, (5 + i as u64) * P);
                t.store(phys, &pattern_of(k, phys));
                s.tell(Told::KernelWrote(Span::new(BASE + phys.span.start, BASE + phys.span.end)));
                last[i] = k;
                std::thread::yield_now();
            }
            last
        })
    };
    let mut last_gpu = [0u64; 4];
    for f in 1..=N {
        let w = gpu_block(f);
        let sub = Submission {
            fence: Fence(f),
            reads: vec![Span::new(cpu.start, cpu.end), block((w + 1) % 4)],
            writes: vec![block(w)],
            labels: Vec::new(),
        };
        shared.submit(&sub, &[]).unwrap();
        last_gpu[w as usize] = f;
        to_lander.send(f).unwrap();
    }
    drop(to_lander);
    lander.join().unwrap();
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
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
        let phys = sec(1, (4 + i as u64) * P, (5 + i as u64) * P);
        assert_eq!(title_bytes(&title, phys), pattern_of(k, phys), "short {short}: CPU block {i}");
    }
    // A last submission reading everything: the card's copy must then be the title's.
    let all = Submission {
        fence: Fence(N + 1),
        reads: vec![span],
        ..Submission::default()
    };
    shared.submit(&all, &[]).unwrap();
    shared.retire_one(Fence(N + 1)).unwrap();
    let mut on_card = vec![0; 8 * P as usize];
    card.get().pages.read(sec(1, 0, 8 * P), &mut on_card);
    assert!(
        on_card == title_bytes(&title, sec(1, 0, 8 * P)),
        "short {short}, round {round}: the card's copy differs from the title's"
    );
}
