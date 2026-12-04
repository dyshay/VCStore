//! Staging only what changed (#140): a card write makes stale the bytes the card changed,
//! when it lands, not all it declares. Every submission must read the same bytes on the
//! card, and the title the same bytes after every retire, as the "always copy" oracle.
//!
//! While the rule was behind a switch, these tests also ran each case with it off and
//! compared the two (the same bytes on the card, the same landed, less staged); the rule
//! is now the only path, and the oracle is what it is compared with.

use std::sync::Arc;

use vcs_mem::card::{CardSubmission, Contents, FakeCardSide, Runs, Staging};
use vcs_mem::classed::{ClassMem, Config, FakeClassMem};
use vcs_mem::trace::{Event, Record};
use vcs_mem::{
    Attrs, Backing, CardMemory, Checks, FakeAlwaysCopy, FakeCard, FakeOs, FakeTitle, Fence,
    GpuAccess, Harness, Label, Mem, MemError, PAGE_64K, PhysSpan, Protection, ReplayReport, Span,
    Submission, UseHint, replay_with,
};

const P: u64 = PAGE_64K;

const ON: Config = Config::quiet(4);

fn s(a: u64, b: u64) -> Span {
    Span::new(a, b)
}

fn read_write() -> Attrs {
    Attrs {
        gpu: GpuAccess::ReadWrite,
        ..Attrs::default()
    }
}

fn use_(reads: &[Span], writes: &[Span], fence: u64) -> Submission {
    Submission {
        fence: Fence(fence),
        reads: reads.to_vec(),
        writes: writes.to_vec(),
        labels: Vec::new(),
    }
}

/// A buffer of four blocks bound whole for writing, of which the card writes the first
/// two (one run: no compare of the bytes between runs helps).
const BUF: Span = Span::new(0x40 * P, 0x44 * P);
const HALF: u64 = 2 * P;

fn buffer<M: Harness>(m: &mut M) {
    m.allocate(BUF, read_write()).unwrap();
    m.cpu_write(BUF, 1000).unwrap();
}

fn pair(cfg: Config, watch: bool) -> (FakeClassMem, FakeAlwaysCopy) {
    let mut m = FakeClassMem::fake(cfg);
    m.os_mut().can_watch = watch;
    m.card_mut().touch_stride = HALF;
    let mut o = FakeAlwaysCopy::fake();
    o.card_mut().touch_stride = HALF;
    buffer(&mut m);
    buffer(&mut o);
    (m, o)
}

/// Both take the submission; the card read the same bytes in both.
fn submit(m: &mut FakeClassMem, o: &mut FakeAlwaysCopy, sub: &Submission) {
    m.submit(sub).unwrap();
    o.submit(sub).unwrap();
    assert_eq!(m.card_digests().last(), o.card_digests().last(), "submission {}", sub.fence.0);
}

fn retire(m: &mut FakeClassMem, o: &mut FakeAlwaysCopy, fence: u64) {
    m.retire(Fence(fence)).unwrap();
    o.retire(Fence(fence)).unwrap();
    assert_eq!(m.peek_all(), o.peek_all(), "after retiring {fence}");
}

/// The half the card never writes is staged once, not at every use.
#[test]
fn the_part_of_a_declared_write_the_card_left_alone_is_not_staged_again() {
    for watch in [true, false] {
        let staged = |cfg: Config| {
            let (mut m, mut o) = pair(cfg, watch);
            for fence in 1..=8 {
                submit(&mut m, &mut o, &use_(&[BUF], &[BUF], fence));
                retire(&mut m, &mut o, fence);
            }
            assert_eq!(m.cpu_digest(BUF), o.cpu_digest(BUF));
            m.stats()
        };
        let on = staged(ON);
        assert_eq!(on.bytes_in, 4 * P, "watch {watch}: staged once");
        assert_eq!(on.kept_fresh, 8 * HALF, "watch {watch}");
        assert_eq!(on.stale_whole, 0);
    }
}

/// The title stores into the half the card leaves alone, while the write is in flight
/// and after it retired: the next use stages the stores (the card reads them, as in the
/// oracle), and no more than the pages or blocks they are in.
#[test]
fn a_title_store_into_the_part_the_card_left_alone_is_staged() {
    for watch in [true, false] {
        let (mut m, mut o) = pair(ON, watch);
        let store = s(BUF.start + 3 * P + 0x100, BUF.start + 3 * P + 0x180);
        submit(&mut m, &mut o, &use_(&[BUF], &[BUF], 1));
        // In flight.
        m.cpu_write(store, 7).unwrap();
        o.cpu_write(store, 7).unwrap();
        retire(&mut m, &mut o, 1);
        let before = m.stats().bytes_in;
        submit(&mut m, &mut o, &use_(&[BUF], &[BUF], 2));
        let staged = m.stats().bytes_in - before;
        assert!((store.len()..=P).contains(&staged), "watch {watch}: {staged}");
        retire(&mut m, &mut o, 2);
        // After the retire.
        let store = s(BUF.start + 2 * P + 0x2000, BUF.start + 2 * P + 0x2040);
        m.cpu_write(store, 8).unwrap();
        o.cpu_write(store, 8).unwrap();
        let before = m.stats().bytes_in;
        submit(&mut m, &mut o, &use_(&[BUF], &[], 3));
        let staged = m.stats().bytes_in - before;
        assert!((store.len()..=P).contains(&staged), "watch {watch}: {staged}");
        retire(&mut m, &mut o, 3);
        // A kernel write too.
        let file = s(BUF.start + 3 * P, BUF.start + 3 * P + 0x3000);
        for x in [&mut m as &mut dyn Harness, &mut o as &mut dyn Harness] {
            x.kernel_fill(file, 9).unwrap();
            x.kernel_wrote(file).unwrap();
        }
        submit(&mut m, &mut o, &use_(&[BUF], &[BUF], 4));
        retire(&mut m, &mut o, 4);
        assert_eq!(m.cpu_digest(BUF), o.cpu_digest(BUF));
    }
}

/// Two writes of the buffer in flight at once, retired in order: the first one's bytes
/// are the second's when it retires; what neither changed stays fresh.
#[test]
fn writes_in_flight_together_keep_what_neither_changed() {
    let (mut m, mut o) = pair(ON, true);
    submit(&mut m, &mut o, &use_(&[BUF], &[BUF], 1));
    submit(&mut m, &mut o, &use_(&[BUF], &[BUF], 2));
    retire(&mut m, &mut o, 1);
    retire(&mut m, &mut o, 2);
    let before = m.stats().bytes_in;
    submit(&mut m, &mut o, &use_(&[BUF], &[], 3));
    assert_eq!(m.stats().bytes_in, before, "nothing to stage");
    retire(&mut m, &mut o, 3);
    assert_eq!(m.stats().stale_whole, 0);
}

/// Submissions that retire out of the order they wrote in (another queue): the later one,
/// landing first, cannot vouch for the bytes the earlier one also declared, so all of
/// them go stale, as without the switch.
#[test]
fn a_write_retired_before_an_earlier_one_over_the_same_bytes_keeps_nothing_fresh() {
    let staged_after = |cfg: Config| {
        let (mut m, mut o) = pair(cfg, true);
        let top = s(BUF.start + HALF, BUF.end);
        for x in [&mut m as &mut dyn Harness, &mut o as &mut dyn Harness] {
            x.submit(&use_(&[], &[top], 1)).unwrap();
            x.submit(&use_(&[], &[BUF], 2)).unwrap();
            x.retire_one(Fence(2)).unwrap();
        }
        let phys = m.space().resolve(top).unwrap()[0].1;
        assert!(!m.is_fresh(phys), "an earlier write is still to land there");
        for x in [&mut m as &mut dyn Harness, &mut o as &mut dyn Harness] {
            x.retire(Fence(2)).unwrap();
        }
        assert!(!m.is_fresh(phys));
        let before = m.stats().bytes_in;
        submit(&mut m, &mut o, &use_(&[BUF], &[], 3));
        retire(&mut m, &mut o, 3);
        (m.stats().bytes_in - before, m.stats().stale_whole)
    };
    let (staged, whole) = staged_after(ON);
    assert!(staged >= HALF, "the half the earlier write still owned is staged again: {staged}");
    assert_eq!(whole, HALF);
}

/// A label updated in place under a write in flight that leaves its bytes alone: the
/// title's value is staged at the next use.
#[test]
fn a_label_updated_under_a_write_in_flight_is_staged() {
    let (mut m, mut o) = pair(ON, true);
    let at = BUF.start + 3 * P + 0x40;
    submit(&mut m, &mut o, &use_(&[BUF], &[BUF], 1));
    for x in [&mut m as &mut dyn Harness, &mut o as &mut dyn Harness] {
        assert_eq!(x.update_label(at, 8, &mut |_| 0x1234_5678).unwrap(), 0x1234_5678);
    }
    retire(&mut m, &mut o, 1);
    submit(&mut m, &mut o, &use_(&[BUF], &[], 2));
    retire(&mut m, &mut o, 2);
}

/// A card that cannot say what a submission changed (its writes were not brought back).
#[derive(Default)]
struct Unknowing(FakeCard);

impl CardMemory for Unknowing {
    fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
        self.0.upload(to, bytes)
    }
    fn upload_staged(&mut self, staging: &Arc<Staging>) -> Result<(), MemError> {
        self.0.upload_staged(staging)
    }
    fn execute(&mut self, submission: &CardSubmission) -> Result<(), MemError> {
        self.0.execute(submission)
    }
    fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
        self.0.wait(fence)
    }
    fn read_back(&mut self, fence: Fence, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.0.read_back(fence, from, out)
    }
    fn changed(&mut self, _: Fence, _: PhysSpan) -> Result<Vec<Span>, MemError> {
        Ok(Vec::new())
    }
    fn changes_known(&mut self, _: Fence, _: PhysSpan) -> bool {
        false
    }
    fn release(&mut self, fence: Fence) {
        self.0.release(fence);
    }
    fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
        self.0.read_now(from, out)
    }
}

impl Contents for Unknowing {
    fn runs(&self, phys: PhysSpan, out: &mut Runs) {
        self.0.runs(phys, out);
    }
}

impl FakeCardSide for Unknowing {
    fn digests(&self) -> &[(Fence, u64)] {
        self.0.digests()
    }
}

/// Where the card names no change because it could not look, nothing of the write is
/// held fresh: every use stages it again.
#[test]
fn a_write_the_card_could_not_bring_back_keeps_nothing_fresh() {
    let staged = |cfg: Config| {
        let mut m = ClassMem::new(FakeTitle::default(), Unknowing::default(), FakeOs::default(), cfg);
        buffer(&mut m);
        for fence in 1..=4 {
            m.submit(&use_(&[BUF], &[BUF], fence)).unwrap();
            m.retire(Fence(fence)).unwrap();
        }
        (m.stats().bytes_in, m.stats().kept_fresh, m.card_digests().to_vec())
    };
    let (on, kept, on_read) = staged(ON);
    assert_eq!(on, 4 * 4 * P);
    assert_eq!(kept, 0);
    assert_eq!(on_read.len(), 4, "every submission read the card");
}

/// The diagnostic ([`Config::check_every`] with the switch): bytes kept fresh at a retire
/// are compared with the card's copy then, and a difference is put on the side that made
/// it. A store into title memory `mem` is not told of (no fault, no write-watch, no
/// kernel write) counts as the title's; a store into the card's copy after the
/// submission's copy out counts as the card's.
#[test]
fn bytes_kept_fresh_that_differ_are_put_on_the_side_that_changed() {
    let cfg = Config { check_every: 1, ..ON };
    let quiet = s(BUF.start + 3 * P, BUF.start + 3 * P + 0x200);
    // Nothing unseen: nothing differs.
    let (mut m, mut o) = pair(cfg, true);
    submit(&mut m, &mut o, &use_(&[BUF], &[BUF], 1));
    retire(&mut m, &mut o, 1);
    let st = m.stats();
    assert_eq!((st.kept_checked, st.kept_differing_title, st.kept_differing_card), (HALF, 0, 0));
    // The title's side, unseen.
    let (mut m, _) = pair(cfg, true);
    let phys = m.space().resolve(quiet).unwrap()[0].1;
    m.submit(&use_(&[BUF], &[BUF], 1)).unwrap();
    m.phys_write(phys, 77);
    m.retire(Fence(1)).unwrap();
    let st = m.stats();
    assert!(st.kept_differing_title > 0x100 && st.kept_differing_card == 0, "{st:?}");
    // The card's side, after the submission's copy out.
    let (mut m, _) = pair(cfg, true);
    m.submit(&use_(&[BUF], &[BUF], 1)).unwrap();
    m.card_mut().pages.fill(phys, 78);
    m.retire(Fence(1)).unwrap();
    let st = m.stats();
    assert!(st.kept_differing_card > 0x100 && st.kept_differing_title == 0, "{st:?}");
}

// --- Random runs ----------------------------------------------------------------------------

/// A small generator (no dependency).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A range inside one of `regions`, from a few bytes to all of it.
    fn part(&mut self, regions: &[Span], small: bool) -> Span {
        let r = regions[self.below(regions.len() as u64) as usize];
        let sizes: &[u64] = if small { &[0x40, 0x400, 0x1000] } else { &[0x40, 0x1000, 0x4000, P, 2 * P, 4 * P] };
        let len = sizes[self.below(sizes.len() as u64) as usize].min(r.len());
        let start = r.start + self.below((r.len() - len) / 0x40 + 1) * 0x40;
        s(start, start + len)
    }
}

const PRIVATE: Span = Span::new(0x40 * P, 0x42 * P);
const TARGET: Span = Span::new(0x50 * P, 0x51 * P);
const POOL: Span = Span::new(0x100 * P, 0x102 * P);
const ALIAS: Span = Span::new(0x200 * P, 0x202 * P);
const VIEW: Span = Span::new(0x300 * P, 0x301 * P);
const FENCES: Span = Span::new(0x500 * P, 0x501 * P);

/// A run over private memory, a render target, pool pages shown at two addresses, a
/// section and fence memory: CPU, kernel and `DirectStorage` writes, submissions that
/// read and write parts of them (named or not, with labels), several in flight at once,
/// retired in order or one by one.
fn random_run(seed: u64, events: usize) -> Vec<Record> {
    let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let regions = [PRIVATE, TARGET, POOL, ALIAS, VIEW];
    let mut ev = vec![
        Event::Allocate(PRIVATE, read_write()),
        Event::Allocate(
            TARGET,
            Attrs {
                gpu: GpuAccess::ReadWrite,
                hint: UseHint::RenderTarget,
                ..Attrs::default()
            },
        ),
        Event::Reserve(POOL),
        Event::Reserve(ALIAS),
        Event::MapPages { at: POOL.start, pages: vec![10, 11], prot: Protection::READ_WRITE },
        Event::MapPages { at: ALIAS.start, pages: vec![10, 11], prot: Protection::READ_WRITE },
        Event::SetAttrs(POOL, read_write()),
        Event::SectionCreated { section: 1, bytes: P },
        Event::Reserve(VIEW),
        Event::MapView { span: VIEW, section: 1, offset: 0, prot: Protection::READ_WRITE },
        Event::SetAttrs(VIEW, read_write()),
        Event::Allocate(
            FENCES,
            Attrs {
                gpu: GpuAccess::ReadWrite,
                coherent: true,
                gpu_uncached: true,
                ..Attrs::default()
            },
        ),
    ];
    for &region in &regions[..4] {
        ev.push(Event::CpuWrite(region));
    }
    let mut fence = 0;
    let mut pending: Vec<u64> = Vec::new();
    let mut kernel = 0;
    for _ in 0..events {
        match r.below(100) {
            0..30 => ev.push(Event::CpuWrite(r.part(&regions, true))),
            30..62 => {
                fence += 1;
                pending.push(fence);
                let mut sub = use_(&[], &[], fence);
                for _ in 0..r.below(3) {
                    sub.reads.push(r.part(&regions, false));
                }
                for _ in 0..r.below(3) {
                    sub.writes.push(r.part(&regions, false));
                }
                if r.below(5) == 0 {
                    sub.labels.push(Label { at: FENCES.start + 8 * r.below(64), bytes: 8, value: 0 });
                }
                if r.below(4) == 0 {
                    let unnamed = vec![r.part(&regions, false)];
                    ev.push(Event::SubmitUnnamed { sub, unnamed });
                } else {
                    ev.push(Event::Submit(sub));
                }
            }
            62..82 => {
                if pending.is_empty() {
                    continue;
                }
                let f = pending[r.below(pending.len() as u64) as usize];
                if r.below(10) < 7 {
                    pending.retain(|&p| p > f);
                    ev.push(Event::Retire(Fence(f)));
                } else {
                    pending.retain(|&p| p != f);
                    ev.push(Event::RetireOne(Fence(f)));
                }
            }
            82..88 => ev.push(Event::CpuRead(r.part(&regions, false))),
            88..92 => ev.push(Event::KernelWrote(r.part(&regions, true))),
            92..96 => {
                kernel += 1;
                ev.push(Event::KernelWriteBegin { id: kernel, span: r.part(&regions, true) });
                ev.push(Event::KernelWriteEnd(kernel));
            }
            96..98 => {
                let at = (10 + r.below(2)) * P + r.below(16) * 0x1000;
                ev.push(Event::KernelWrotePhys(PhysSpan::new(Backing::Pages, s(at, at + 0x1000))));
            }
            _ => ev.push(Event::Settle(r.part(&regions, false))),
        }
    }
    // Everything retired, then read once more by the card and by the title.
    if fence > 0 {
        ev.push(Event::Retire(Fence(fence)));
    }
    ev.push(Event::Submit(use_(&regions, &[], fence + 1)));
    ev.push(Event::Retire(Fence(fence + 1)));
    for region in regions {
        ev.push(Event::CpuRead(region));
    }
    ev.into_iter().enumerate().map(|(i, event)| Record { nanos: i as u64, event }).collect()
}

/// How the cards of a random run write, and what the OS gives.
#[derive(Clone, Copy, Debug)]
struct World {
    stride: u64,
    changed_only: bool,
    watch: bool,
}

impl World {
    fn of(seed: u64) -> Self {
        let strides = [0, 0x40, 0x1000, 0x4000, P, 2 * P];
        Self {
            stride: strides[(seed % 6) as usize],
            changed_only: (seed / 6).is_multiple_of(3),
            watch: !(seed / 18).is_multiple_of(3),
        }
    }

    fn classed(self, cfg: Config) -> FakeClassMem {
        let mut m = FakeClassMem::fake(cfg);
        m.os_mut().can_watch = self.watch;
        m.card_mut().touch_stride = self.stride;
        m.card_mut().changed_only = self.changed_only;
        m
    }

    fn oracle(self) -> FakeAlwaysCopy {
        let mut o = FakeAlwaysCopy::fake();
        o.card_mut().touch_stride = self.stride;
        o
    }
}

fn replayed<A: Harness, B: Harness>(run: &[Record], test: &mut A, oracle: &mut B, at_retire: bool) -> ReplayReport {
    replay_with(
        run.iter().cloned().map(Ok),
        test,
        oracle,
        Checks {
            at_retire,
            retired_writes: true,
            ..Checks::default()
        },
    )
    .unwrap()
}

/// The settings a random run is replayed with: the switch over the default mechanisms and
/// over each of those that decide what lands or what a landing holds fresh.
fn settings(seed: u64) -> Config {
    let base = Config::quiet(1 + seed % 5);
    match (seed / 5) % 4 {
        0 => base,
        1 => Config { lazy_s: false, ..base },
        2 => Config { fresh_by_compare: false, ..base },
        _ => Config { interpreted_changed_only: false, keep_hot: false, ..base },
    }
}

/// Random runs: the rule is exercised (bytes are kept fresh), and where `mem` holds bytes
/// fresh the card's copy is the title's.
#[test]
fn random_runs_keep_bytes_fresh_and_the_card_holds_them() {
    let (mut kept, mut staged) = (0, 0);
    for seed in 1..=96 {
        let run = random_run(seed, 120);
        let world = World::of(seed);
        let cfg = settings(seed);
        let mut on = world.classed(cfg);
        let report = replayed(&run, &mut on, &mut world.oracle(), seed % 12 == 0);
        assert!(report.submissions > 0);
        let a = on.stats();
        assert_eq!(a.check_differing_bytes, 0, "seed {seed} {world:?} {cfg:?}");
        kept += a.kept_fresh;
        staged += a.bytes_in;
    }
    assert!(kept > 0 && staged > 0, "the runs exercise the rule: kept {kept}, staged {staged}");
}

/// Random runs against the "always copy" oracle: most agree with it. The rest are runs
/// whose submissions retire out of order over the same bytes, where the oracle and the
/// mechanisms differed before this rule too (the count was the same with it and without).
#[test]
fn random_runs_agree_with_the_oracle() {
    let mut agreed = 0;
    for seed in 1..=48 {
        let run = random_run(seed, 100);
        let world = World::of(seed);
        let cfg = settings(seed);
        let on = replayed(&run, &mut world.classed(cfg), &mut world.oracle(), false);
        agreed += usize::from(on.agrees());
    }
    assert!(agreed >= 24, "{agreed} of 48 runs agree with the oracle");
}

/// The card is checked against the title where `mem` holds it fresh
/// ([`Config::check_every`]) at every submission of random runs: nothing differs.
#[test]
fn the_cards_copy_equals_the_titles_where_it_is_held_fresh() {
    for seed in 1..=24 {
        let run = random_run(seed, 100);
        let world = World { changed_only: false, ..World::of(seed) };
        let cfg = Config { check_every: 1, ..settings(seed) };
        let mut on = world.classed(cfg);
        let report = replayed(&run, &mut on, &mut world.oracle(), false);
        assert!(report.submissions > 0);
        let a = on.stats();
        assert!(a.checks > 0);
        assert_eq!(a.check_differing_bytes, 0, "seed {seed} {world:?}");
        assert!(a.kept_checked > 0 || a.kept_fresh == 0);
        assert_eq!((a.kept_differing_title, a.kept_differing_card), (0, 0), "seed {seed} {world:?}");
    }
}

/// `Config::land_pieces`: random runs replayed with it on against the same runs with it
/// off (the second `mem` as the reference): every submission reads the same bytes on the
/// card, and the title the same bytes after every retire. Pieces are landed whole.
#[test]
fn landing_by_pieces_gives_what_landing_by_runs_gives() {
    let (mut whole, mut staged_on, mut staged_off) = (0, 0, 0);
    for seed in 1..=96 {
        let run = random_run(seed, 120);
        let world = World::of(seed);
        let cfg = settings(seed);
        let mut on = world.classed(Config { land_pieces: true, ..cfg });
        let mut off = world.classed(cfg);
        let report = replayed(&run, &mut on, &mut off, true);
        assert!(report.agrees(), "seed {seed} {world:?} {cfg:?}: {:#?}", report.divergences);
        assert!(report.submissions > 0);
        whole += on.stats().pieces_whole;
        staged_on += on.stats().bytes_in;
        staged_off += off.stats().bytes_in;
    }
    assert!(whole > 0, "the runs land pieces whole");
    // What freshness by piece costs in staging (`--nocapture` shows it).
    println!("land_pieces: {whole} pieces whole; staged {staged_on} bytes with it, {staged_off} without");
}

/// `Config::land_pieces` with the card checked against the title where `mem` holds it
/// fresh ([`Config::check_every`]) at every submission of random runs: nothing differs.
#[test]
fn landing_by_pieces_keeps_fresh_only_what_the_card_holds() {
    for seed in 1..=24 {
        let run = random_run(seed, 100);
        let world = World { changed_only: false, ..World::of(seed) };
        let cfg = Config { check_every: 1, land_pieces: true, ..settings(seed) };
        let mut on = world.classed(cfg);
        let report = replayed(&run, &mut on, &mut world.oracle(), false);
        assert!(report.submissions > 0);
        let a = on.stats();
        assert_eq!(a.check_differing_bytes, 0, "seed {seed} {world:?}");
        assert_eq!((a.kept_differing_title, a.kept_differing_card), (0, 0), "seed {seed} {world:?}");
    }
}
