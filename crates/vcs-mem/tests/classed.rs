//! The class mechanisms of `ClassMem`, each replayed against the "always copy" oracle on
//! synthetic traces: the same trace into both, every submission's reads and every CPU
//! read compared, and every mapped byte compared after each retire. Counters show what
//! each mechanism saves over the oracle.

// Views are a, b, c, d; the two `mem`s are m (under test) and o (the oracle).
#![allow(clippy::many_single_char_names)]

use std::collections::BTreeSet;

use vcs_mem::classed::{Config, FakeClassMem, Phase};
use vcs_mem::trace::{Event, Record, TraceReader, TraceWriter};
use vcs_mem::{
    Attrs, Backing, Checks, Class, FakeAlwaysCopy, Fence, GpuAccess, Mem, MemError, PAGE_64K,
    PhysSpan, Protection, ReplayReport, Span, Submission, UseHint, replay_with,
};

const P: u64 = PAGE_64K;

fn s(a: u64, b: u64) -> Span {
    Span::new(a, b)
}

fn texture() -> Attrs {
    Attrs {
        gpu: GpuAccess::Read,
        hint: UseHint::Texture,
        ..Attrs::default()
    }
}

/// A trace being written by a test.
#[derive(Default)]
struct Script {
    ev: Vec<Event>,
    fence: u64,
}

impl Script {
    fn push(&mut self, e: Event) -> &mut Self {
        self.ev.push(e);
        self
    }

    /// One submission and its retire.
    fn use_(&mut self, reads: &[Span], writes: &[Span]) -> u64 {
        let fence = self.submit(reads, writes);
        self.ev.push(Event::Retire(Fence(fence)));
        fence
    }

    fn submit(&mut self, reads: &[Span], writes: &[Span]) -> u64 {
        self.fence += 1;
        self.ev.push(Event::Submit(Submission {
            fence: Fence(self.fence),
            reads: reads.to_vec(),
            writes: writes.to_vec(),
            labels: Vec::new(),
        }));
        self.fence
    }

    /// Through the trace format and back, so what is replayed is what a file holds.
    fn records(&self) -> Vec<Record> {
        let mut w = TraceWriter::new(Vec::new()).unwrap();
        for (i, e) in self.ev.iter().enumerate() {
            w.write(&Record {
                nanos: i as u64,
                event: e.clone(),
            })
            .unwrap();
        }
        let bytes = w.finish().unwrap();
        TraceReader::new(bytes.as_slice())
            .unwrap()
            .map(Result::unwrap)
            .collect()
    }
}

/// Replays `script` into a fresh `ClassMem` and a fresh oracle; with `merged_spans`,
/// each submission's spans merged first, as the backend hands them.
fn replay_once(
    script: &Script,
    cfg: Config,
    watch: bool,
    merged_spans: bool,
) -> (ReplayReport, FakeClassMem, FakeAlwaysCopy) {
    let mut test = FakeClassMem::fake(cfg);
    test.os_mut().can_watch = watch;
    let mut oracle = FakeAlwaysCopy::fake();
    let report = replay_with(
        script.records().into_iter().map(Ok),
        &mut test,
        &mut oracle,
        Checks {
            at_retire: true,
            merged_spans,
            ..Checks::default()
        },
    )
    .unwrap();
    assert!(
        report.agrees(),
        "merged spans: {merged_spans}: {:#?}",
        report.divergences
    );
    (report, test, oracle)
}

/// Classes over `backings` as disjoint runs of one class each.
fn classes(m: &FakeClassMem) -> Vec<(PhysSpan, Class)> {
    let mut out: Vec<(PhysSpan, Class)> = Vec::new();
    for b in [Backing::Pages]
        .into_iter()
        .chain((0..64).map(Backing::Section))
        .chain((0..256).map(Backing::Private))
    {
        let all = PhysSpan::new(b, Span::new(0, u64::MAX));
        for (p, r) in m.ranges().book().records(all) {
            match out.last_mut() {
                Some((l, c)) if l.backing == p.backing && l.span.end == p.span.start && *c == r.class => {
                    l.span.end = p.span.end;
                }
                _ => out.push((p, r.class)),
            }
        }
    }
    out
}

/// Replays `script` into a fresh `ClassMem` and a fresh oracle, and again with each
/// submission's spans merged: both agree with the oracle, and `ClassMem` copies, lands
/// and classes the same bytes either way.
fn run(script: &Script, cfg: Config, watch: bool) -> (ReplayReport, FakeClassMem, FakeAlwaysCopy) {
    let (report, test, oracle) = replay_once(script, cfg, watch, false);
    let (merged, test_m, _) = replay_once(script, cfg, watch, true);
    assert_eq!(report.submissions, merged.submissions);
    assert_eq!(report.refused_alike, merged.refused_alike);
    let (a, b) = (test.stats(), test_m.stats());
    assert_eq!((a.bytes_in, a.bytes_out), (b.bytes_in, b.bytes_out), "copied and landed");
    assert_eq!(classes(&test), classes(&test_m), "classes");
    (report, test, oracle)
}

const QUIET: Config = Config::quiet(4);

#[test]
fn freeing_an_unrepresentable_physical_page_returns_an_error_in_both_models() {
    let page = u64::MAX;
    let valid_page = 12;
    let at = 0x1000_0000;
    let mapping = s(at, at + P);

    let mut always = FakeAlwaysCopy::fake();
    always.reserve(mapping).unwrap();
    always
        .map_pages(at, &[valid_page], Protection::READ_WRITE)
        .unwrap();
    always.unmap(mapping).unwrap();
    assert_eq!(
        always.pages_freed(&[valid_page, page]),
        Err(MemError::BadPage(page))
    );
    assert_eq!(
        always.book().counters().get(Class::S).bytes,
        P,
        "the valid page is not freed when a later page number is invalid"
    );

    let mut classed = FakeClassMem::fake(Config::default());
    classed.reserve(mapping).unwrap();
    classed
        .map_pages(at, &[valid_page], Protection::READ_WRITE)
        .unwrap();
    classed.unmap(mapping).unwrap();
    assert_eq!(
        classed.pages_freed(&[valid_page, page]),
        Err(MemError::BadPage(page))
    );
    assert_eq!(
        classed.counters().get(Class::S).bytes,
        P,
        "the valid page is not freed when a later page number is invalid"
    );
}

/// Four pool pages shown at three addresses (two writable, one read-only), described as
/// a texture.
fn aliased_texture(sc: &mut Script) -> [Span; 3] {
    let views = [
        s(0x100 * P, 0x104 * P),
        s(0x200 * P, 0x204 * P),
        s(0x300 * P, 0x304 * P),
    ];
    for (i, v) in views.iter().enumerate() {
        sc.push(Event::Reserve(s(v.start, v.start + 0x10 * P)));
        sc.push(Event::MapPages {
            at: v.start,
            pages: vec![10, 11, 12, 13],
            prot: if i == 2 {
                Protection::READ
            } else {
                Protection::READ_WRITE
            },
        });
    }
    sc.push(Event::SetAttrs(views[0], texture()));
    views
}

// --- C→G cold ---------------------------------------------------------------------------

#[test]
fn cold_textures_on_aliased_pages_are_copied_once() {
    let mut sc = Script::default();
    let [a, b, c] = aliased_texture(&mut sc);
    sc.push(Event::CpuWrite(a));
    for i in 0..40 {
        // The card reads through each alias in turn.
        let v = [a, b, c][i % 3];
        sc.use_(&[s(v.start + 0x8000, v.end - 0x8000)], &[]);
    }
    sc.push(Event::CpuRead(c));
    let (_, m, o) = run(&sc, QUIET, false);
    let (ms, os) = (m.stats(), o.stats());
    assert_eq!(ms.bytes_in, 4 * P - 0x1_0000, "copied once");
    assert_eq!(os.bytes_in, 40 * (4 * P - 0x1_0000));
    assert!(
        ms.watched() + ms.bytes_in < os.bytes_in / 5,
        "{ms:?} vs {os:?}"
    );
    assert_eq!(ms.faults, 0);
    assert_eq!(m.block_at(b.start).unwrap().phase, Phase::Cold);
}

#[test]
fn the_census_sees_a_cold_texture_shown_at_three_addresses() {
    let mut sc = Script::default();
    let [a, ..] = aliased_texture(&mut sc);
    sc.push(Event::CpuWrite(a));
    sc.use_(&[a], &[]);
    let (_, m, _) = run(&sc, QUIET, false);
    let shared = vcs_mem::SharedMem::new(Box::new(m));
    let census = shared.with(|m| m.census()).expect("ClassMem keeps a census");
    let cold = census.of(Class::ColdCtoG);
    assert_eq!((cold.bytes, cold.aliased), (4 * P, 4 * P), "{census:?}");
    assert_eq!(census.upload_heap(), 0, "aliased, and not yet stable");
}

#[test]
fn a_write_through_any_alias_of_a_cold_block_faults_reopens_and_reclassifies() {
    let mut sc = Script::default();
    let [a, b, _] = aliased_texture(&mut sc);
    sc.push(Event::CpuWrite(a));
    for _ in 0..8 {
        sc.use_(&[a], &[]);
    }
    // Through the second writable alias.
    sc.push(Event::CpuWrite(s(b.start + 0x1_2340, b.start + 0x1_2380)));
    sc.use_(&[a], &[]);
    // A fourth view mapped after the block went cold, written at once.
    let d = s(0x400 * P, 0x401 * P);
    sc.push(Event::Reserve(d));
    sc.push(Event::MapPages {
        at: d.start,
        pages: vec![12],
        prot: Protection::READ_WRITE,
    });
    for _ in 0..8 {
        sc.use_(&[a], &[]);
    }
    sc.push(Event::CpuWrite(s(d.start + 0x10, d.start + 0x20)));
    sc.use_(&[s(a.start + 2 * P, a.start + 3 * P)], &[]);
    // Unmapping one alias leaves the others guarded.
    sc.push(Event::Unmap(b));
    for _ in 0..8 {
        sc.use_(&[a], &[]);
    }
    sc.push(Event::CpuWrite(s(a.start + 3 * P, a.start + 3 * P + 8)));
    sc.use_(&[a], &[]);
    let (_, m, o) = run(&sc, QUIET, false);
    let ms = m.stats();
    assert!(ms.reopened >= 3, "{ms:?}");
    assert!(ms.bytes_in < o.stats().bytes_in / 8, "{ms:?}");
    // Each reopened block went cold → S, for a CPU access, and was seen in the book.
    let flips: Vec<_> = m
        .ranges()
        .transitions()
        .iter()
        .filter(|t| t.from == Some(Class::ColdCtoG) && t.to == Class::S)
        .collect();
    assert!(flips.len() >= 3, "{flips:?}");
    assert!(
        flips
            .iter()
            .all(|t| t.cause == vcs_mem::Cause::CpuAccess && t.phys.backing == Backing::Pages)
    );
}

#[test]
fn kernel_fills_into_cold_blocks_open_them_and_count_as_writes() {
    let mut sc = Script::default();
    let [a, b, _] = aliased_texture(&mut sc);
    sc.push(Event::CpuWrite(a));
    for _ in 0..8 {
        sc.use_(&[a], &[]);
    }
    // A file read announced before, through one alias...
    sc.push(Event::KernelWriteBegin {
        id: 1,
        span: s(b.start + 0x100, b.start + 0x2100),
    });
    sc.push(Event::KernelWriteEnd(1));
    sc.use_(&[a], &[]);
    for _ in 0..8 {
        sc.use_(&[a], &[]);
    }
    // ...DirectStorage through a view of its own, reported after...
    sc.push(Event::KernelWrote(s(a.start + P, a.start + P + 0x400)));
    sc.use_(&[a], &[]);
    for _ in 0..8 {
        sc.use_(&[a], &[]);
    }
    // ...and into physical pages with no address.
    sc.push(Event::KernelWrotePhys(PhysSpan::new(
        Backing::Pages,
        s(13 * P + 0x40, 13 * P + 0x80),
    )));
    sc.use_(&[a], &[]);
    sc.push(Event::CpuRead(a));
    let (_, m, _) = run(&sc, QUIET, false);
    let ms = m.stats();
    assert_eq!(
        ms.kernel_refused, 0,
        "announced kernel writes found no guard"
    );
    assert_eq!(ms.faults, 0, "the kernel takes no fault");
    assert!(ms.reopened == 0 && ms.kernel_writes == 3, "{ms:?}");
    // Kernel writes into cold blocks reclassified them.
    let to_s = m
        .ranges()
        .transitions()
        .iter()
        .filter(|t| t.from == Some(Class::ColdCtoG) && t.to == Class::S)
        .count();
    assert!(to_s >= 2, "{to_s}");
}

#[test]
fn private_textures_go_cold_by_write_watch_and_stop_being_asked() {
    let mut sc = Script::default();
    let tex = s(0x40 * P, 0x48 * P);
    sc.push(Event::Allocate(tex, texture()));
    sc.push(Event::CpuWrite(tex));
    for _ in 0..50 {
        sc.use_(&[tex], &[]);
    }
    // A late update, then quiet again.
    sc.push(Event::CpuWrite(s(
        tex.start + 5 * P,
        tex.start + 5 * P + 0x40,
    )));
    for _ in 0..50 {
        sc.use_(&[tex], &[]);
    }
    let (_, m, o) = run(&sc, QUIET, true);
    let ms = m.stats();
    // 8 blocks asked until cold (4 uses) plus one arm-ask each; not 100 uses × 8 blocks.
    assert!(ms.watch_asks < 8 * 6, "{ms:?}");
    assert_eq!(ms.faults, 1);
    // The fill, then the page written in the reopened block (now S, watched).
    assert_eq!(ms.bytes_in, 8 * P + 0x1000);
    assert_eq!(o.stats().bytes_in, 100 * 8 * P);
}

// --- C→G hot ----------------------------------------------------------------------------

fn constants() -> Attrs {
    Attrs {
        gpu: GpuAccess::Read,
        cpu: vcs_mem::CpuCaching::WriteCombined,
        hint: UseHint::Constants,
        ..Attrs::default()
    }
}

#[test]
fn hot_rings_copy_only_their_changed_slices() {
    let mut sc = Script::default();
    let ring = s(0x60 * P, 0x62 * P);
    sc.push(Event::Allocate(ring, constants()));
    sc.push(Event::CpuWrite(ring));
    for frame in 0..30u64 {
        // The CPU writes a slice in each block, at a place that moves every frame...
        let at = (frame % 16) * 0x1000;
        // ...and two segments read all of it, the second submitted before the first is
        // retired, with a write between them.
        sc.push(Event::CpuWrite(s(ring.start + at, ring.start + at + 0x800)));
        let f1 = sc.submit(&[ring], &[]);
        sc.push(Event::CpuWrite(s(
            ring.start + P + at + 0x400,
            ring.start + P + at + 0xc00,
        )));
        let f2 = sc.submit(&[ring], &[]);
        sc.push(Event::Retire(Fence(f1)));
        sc.push(Event::Retire(Fence(f2)));
    }
    let (_, m, o) = run(&sc, QUIET, true);
    let (ms, os) = (m.stats(), o.stats());
    assert_eq!(os.bytes_in, 60 * 2 * P);
    // First use: both blocks; then the one 4 KiB page written in each block (the first
    // frame's second block write comes after the first use).
    assert_eq!(ms.bytes_in, 2 * P + 59 * 0x1000, "{ms:?}");
    assert_eq!(ms.faults, 0, "hot ranges are never guarded");
    assert_eq!(ms.staged_live, 0, "stagings go when their fence passes");
    assert_eq!(
        ms.staged_peak_subs, 2,
        "two segments in flight, each with its own"
    );
    assert_eq!(
        m.block_at(ring.start).unwrap().phase,
        Phase::Open,
        "written every frame: never quiet"
    );
}

#[test]
fn a_hot_ring_left_alone_goes_cold() {
    let mut sc = Script::default();
    let ring = s(0x60 * P, 0x61 * P);
    sc.push(Event::Allocate(ring, constants()));
    for _ in 0..3 {
        sc.push(Event::CpuWrite(s(ring.start, ring.start + 0x100)));
        sc.use_(&[ring], &[]);
    }
    for _ in 0..20 {
        sc.use_(&[ring], &[]);
    }
    let (_, m, _) = run(&sc, QUIET, true);
    assert_eq!(m.block_at(ring.start).unwrap().phase, Phase::Cold);
    assert!(
        m.ranges()
            .transitions()
            .iter()
            .any(|t| t.from == Some(Class::HotCtoG) && t.to == Class::ColdCtoG),
        "hot → cold for a quiet time"
    );
}

#[test]
fn hot_pages_without_write_watch_copy_what_is_read_through_any_alias() {
    let mut sc = Script::default();
    let (a, b) = (s(0x100 * P, 0x101 * P), s(0x200 * P, 0x201 * P));
    for v in [a, b] {
        sc.push(Event::Reserve(v));
        sc.push(Event::MapPages {
            at: v.start,
            pages: vec![30],
            prot: Protection::READ_WRITE,
        });
    }
    sc.push(Event::SetAttrs(a, constants()));
    for frame in 0..10u64 {
        sc.push(Event::CpuWrite(s(
            b.start + frame * 0x100,
            b.start + frame * 0x100 + 0x40,
        )));
        sc.use_(&[s(a.start, a.start + 0x1000)], &[]);
    }
    let (_, m, o) = run(&sc, QUIET, true);
    assert_eq!(m.stats().faults, 0);
    assert_eq!(
        m.stats().bytes_in,
        o.stats().bytes_in,
        "no way to tell: all it reads"
    );
}

mod deferred {
    //! A card that runs nothing until waited for, as a real queue would be behind.

    use std::collections::VecDeque;
    use std::sync::Arc;

    use vcs_mem::{CardMemory, CardSubmission, FakeCard, Fence, MemError, PhysSpan, Staging};

    enum Op {
        Up(PhysSpan, Vec<u8>),
        Staged(Arc<Staging>),
        Exec(CardSubmission),
    }

    #[derive(Default)]
    pub struct DeferredCard {
        pub card: FakeCard,
        queue: VecDeque<Op>,
        /// Stagings queued and still held by `mem` too, the most at once.
        pub shared_peak: usize,
    }

    impl CardMemory for DeferredCard {
        fn upload(&mut self, to: PhysSpan, bytes: &[u8]) -> Result<(), MemError> {
            self.queue.push_back(Op::Up(to, bytes.to_vec()));
            Ok(())
        }

        fn upload_staged(&mut self, staging: &Arc<Staging>) -> Result<(), MemError> {
            self.queue.push_back(Op::Staged(Arc::clone(staging)));
            let shared = self
                .queue
                .iter()
                .filter(|op| matches!(op, Op::Staged(st) if Arc::strong_count(st) > 1))
                .count();
            self.shared_peak = self.shared_peak.max(shared);
            Ok(())
        }

        fn execute(&mut self, submission: &CardSubmission) -> Result<(), MemError> {
            self.queue.push_back(Op::Exec(submission.clone()));
            Ok(())
        }

        fn wait(&mut self, fence: Fence) -> Result<(), MemError> {
            while let Some(op) = self.queue.pop_front() {
                match op {
                    Op::Up(to, bytes) => self.card.upload(to, &bytes)?,
                    Op::Staged(st) => {
                        for (to, bytes) in st.slices() {
                            self.card.upload(to, bytes)?;
                        }
                    }
                    Op::Exec(sub) => {
                        let done = sub.fence >= fence;
                        self.card.execute(&sub)?;
                        if done {
                            break;
                        }
                    }
                }
            }
            self.card.wait(fence)
        }

        fn read_back(
            &mut self,
            fence: Fence,
            from: PhysSpan,
            out: &mut [u8],
        ) -> Result<(), MemError> {
            self.card.read_back(fence, from, out)
        }

        fn changed(
            &mut self,
            fence: Fence,
            from: PhysSpan,
        ) -> Result<Vec<vcs_mem::Span>, MemError> {
            self.card.changed(fence, from)
        }

        fn release(&mut self, fence: Fence) {
            self.card.release(fence);
        }

        fn read_now(&mut self, from: PhysSpan, out: &mut [u8]) -> Result<(), MemError> {
            self.card.read_now(from, out)
        }
    }
}

#[test]
fn submission_n_plus_1_is_prepared_while_n_is_in_flight() {
    use vcs_mem::{ClassMem, FakeOs, FakeTitle, Harness, Mem};
    let ring = s(0x60 * P, 0x61 * P);
    let mut m = ClassMem::new(
        FakeTitle::default(),
        deferred::DeferredCard::default(),
        FakeOs::default(),
        QUIET,
    );
    let mut o = FakeAlwaysCopy::fake();
    m.allocate(ring, constants()).unwrap();
    o.allocate(ring, constants()).unwrap();
    let phys = m.space().resolve(ring).unwrap()[0].1;
    for (fence, seed) in [(1, 11), (2, 22), (3, 33)] {
        // The CPU rewrites the ring for the next segment while the earlier ones have not
        // run on the card.
        m.title_mut().pages.fill(phys, seed);
        m.os_mut().wrote(ring);
        o.cpu_write(ring, seed).unwrap();
        let sub = Submission {
            fence: Fence(fence),
            reads: vec![ring],
            ..Submission::default()
        };
        m.submit(&sub).unwrap();
        o.submit(&sub).unwrap();
    }
    assert_eq!(m.stats().staged_peak_subs, 3);
    m.retire(Fence(3)).unwrap();
    o.retire(Fence(3)).unwrap();
    assert_eq!(
        m.card().card.digests(),
        o.card_digests(),
        "each segment read the bytes of its own time"
    );
    assert_eq!(m.card().shared_peak, 3);
    assert_eq!(m.stats().staged_live, 0);
}

// --- G→C: landing what the card wrote, leaving card-only bytes there --------------------

fn render_target() -> Attrs {
    Attrs {
        gpu: GpuAccess::ReadWrite,
        hint: UseHint::RenderTarget,
        ..Attrs::default()
    }
}

/// Two pool pages at three addresses, described as a render target.
fn aliased_target(sc: &mut Script) -> [Span; 3] {
    let views = [
        s(0x500 * P, 0x502 * P),
        s(0x600 * P, 0x602 * P),
        s(0x700 * P, 0x702 * P),
    ];
    for v in views {
        sc.push(Event::Reserve(v));
        sc.push(Event::MapPages {
            at: v.start,
            pages: vec![40, 41],
            prot: Protection::READ_WRITE,
        });
    }
    sc.push(Event::SetAttrs(views[0], render_target()));
    views
}

#[test]
fn card_only_bytes_stay_on_the_card_and_a_rare_reader_faults_once() {
    let mut sc = Script::default();
    let [a, b, c] = aliased_target(&mut sc);
    let other = s(0x40 * P, 0x41 * P);
    sc.push(Event::Allocate(other, texture()));
    sc.push(Event::CpuWrite(other));
    for _ in 0..30 {
        // Drawn through one address, read by the next pass through another (before the
        // draw is retired).
        sc.submit(&[], &[a]);
        sc.use_(&[b], &[]);
    }
    // A long quiet window, then the title reads it once, through the third address.
    for _ in 0..40 {
        sc.use_(&[other], &[]);
    }
    sc.push(Event::CpuRead(s(c.start + 0x100, c.start + 0x200)));
    sc.push(Event::CpuRead(c));
    // Read once, it now lands after every fence.
    for _ in 0..3 {
        sc.use_(&[], &[a]);
    }
    sc.push(Event::CpuRead(b));
    let (_, m, o) = run(&sc, QUIET, true);
    let (ms, os) = (m.stats(), o.stats());
    assert_eq!(ms.faults, 1, "one fault for the rare reader");
    assert_eq!(ms.landed_on_fault, 2 * P, "the block lands in full");
    assert_eq!(ms.left_on_card, 30 * 2 * P);
    assert_eq!(
        ms.bytes_out,
        2 * P + 3 * 2 * P,
        "the fault, then three landings"
    );
    assert_eq!(os.bytes_out, 33 * 2 * P);
    assert!(ms.bytes_in < os.bytes_in / 10, "{ms:?} {os:?}");
    assert!(
        m.ranges()
            .transitions()
            .iter()
            .any(|t| t.from == Some(Class::G)
                && t.to == Class::GtoC
                && t.cause == vcs_mem::Cause::CpuAccess)
    );
}

#[test]
fn a_cpu_write_next_to_bytes_left_on_the_card_lands_them_first() {
    let mut sc = Script::default();
    let [a, b, _] = aliased_target(&mut sc);
    // The card writes the first half of the first page...
    sc.use_(&[], &[s(a.start, a.start + 0x8000)]);
    // ...the CPU writes into the second half through another address...
    sc.push(Event::CpuWrite(s(b.start + 0x9000, b.start + 0x9100)));
    // ...and the card reads all of it.
    sc.use_(&[a], &[]);
    sc.push(Event::CpuRead(a));
    let (_, m, _) = run(&sc, QUIET, true);
    assert_eq!(m.stats().faults, 1);
    assert!(
        m.ranges()
            .transitions()
            .iter()
            .any(|t| t.from == Some(Class::G) && t.to == Class::S)
    );
}

#[test]
fn labels_and_fence_memory_land_after_their_fence() {
    let mut sc = Script::default();
    let [a, _, _] = aliased_target(&mut sc);
    let fences = s(0x80 * P, 0x81 * P);
    sc.push(Event::Allocate(
        fences,
        Attrs {
            gpu: GpuAccess::ReadWrite,
            coherent: true,
            gpu_uncached: true,
            ..Attrs::default()
        },
    ));
    for frame in 0..10u64 {
        sc.fence += 1;
        sc.push(Event::Submit(Submission {
            fence: Fence(sc.fence),
            reads: vec![],
            writes: vec![a, s(fences.start + 0x100, fences.start + 0x140)],
            labels: vec![vcs_mem::Label {
                at: fences.start + 8 * frame,
                bytes: 8,
                value: 0,
            }],
        }));
        sc.push(Event::Settle(s(
            fences.start + 8 * frame,
            fences.start + 8 * frame + 8,
        )));
        sc.push(Event::CpuRead(s(
            fences.start + 0x100,
            fences.start + 0x140,
        )));
    }
    let (_, m, o) = run(&sc, QUIET, true);
    let ms = m.stats();
    assert_eq!(ms.faults, 0);
    assert_eq!(
        ms.bytes_out,
        10 * (0x40 + 8),
        "the readback and the labels only"
    );
    assert_eq!(o.stats().bytes_out, 10 * (2 * P + 0x40 + 8));
}

#[test]
fn kernel_writes_and_unmaps_around_bytes_left_on_the_card() {
    let mut sc = Script::default();
    let [a, b, c] = aliased_target(&mut sc);
    sc.use_(&[], &[a]);
    // A file read into part of it: the rest of the block lands first.
    sc.push(Event::KernelWriteBegin {
        id: 1,
        span: s(b.start + 0x100, b.start + 0x200),
    });
    sc.push(Event::KernelWriteEnd(1));
    sc.use_(&[a], &[a]);
    // DirectStorage into the second page, reported after: its bytes win.
    sc.push(Event::KernelWrote(s(c.start + P, c.start + P + 0x800)));
    sc.push(Event::KernelWrotePhys(PhysSpan::new(
        Backing::Pages,
        s(41 * P + 0x1000, 41 * P + 0x1100),
    )));
    sc.use_(&[a], &[]);
    sc.use_(&[], &[a]);
    // Unmapping two views keeps the bytes on the card (the third shows them)...
    sc.push(Event::Unmap(a));
    sc.push(Event::Unmap(b));
    sc.use_(&[c], &[c]);
    // ...and unmapping the last lands them.
    sc.push(Event::Unmap(c));
    sc.push(Event::Reserve(s(0x900 * P, 0x902 * P)));
    sc.push(Event::MapPages {
        at: 0x900 * P,
        pages: vec![41, 40],
        prot: Protection::READ,
    });
    sc.push(Event::CpuRead(s(0x900 * P, 0x902 * P)));
    let (_, m, _) = run(&sc, QUIET, true);
    assert_eq!(m.stats().kernel_refused, 0);
}

#[test]
fn our_own_code_reads_the_card_copy_without_landing() {
    use vcs_mem::{Harness, Mem};
    let mut m = FakeClassMem::fake(QUIET);
    let t = s(0x500 * P, 0x501 * P);
    m.reserve(t).unwrap();
    m.map_pages(t.start, &[40], Protection::READ_WRITE).unwrap();
    m.set_attrs(t, render_target()).unwrap();
    m.submit(&Submission {
        fence: Fence(1),
        writes: vec![t],
        ..Submission::default()
    })
    .unwrap();
    let mut ours = vec![0; 0x100];
    m.read_current(s(t.start, t.start + 0x100), &mut ours)
        .unwrap();
    let want: Vec<u8> = (0..0x100)
        .map(|o| vcs_mem::card::pattern(1, Backing::Pages, 40 * P + o))
        .collect();
    assert_eq!(ours, want, "the card's bytes");
    let st = m.stats();
    assert_eq!((st.bytes_out, st.faults, st.card_reads), (0, 0, 0x100));
    // The title's first read still faults and lands.
    m.cpu_digest(t).unwrap();
    assert_eq!(m.stats().faults, 1);
}

// --- S: write-watch, guards elsewhere, and the safety rule -----------------------------

fn unknown() -> Attrs {
    Attrs {
        gpu: GpuAccess::ReadWrite,
        ..Attrs::default()
    }
}

#[test]
fn s_ranges_are_watched_not_copied() {
    let mut sc = Script::default();
    let heap = s(0x70 * P, 0x74 * P);
    sc.push(Event::Allocate(heap, unknown()));
    sc.push(Event::CpuWrite(heap));
    for frame in 0..40u64 {
        // A few bytes of the first block; the other three are left alone.
        let at = heap.start + (frame % 7) * 0x2000;
        sc.push(Event::CpuWrite(s(at, at + 0x30)));
        sc.use_(&[heap], &[]);
    }
    let (_, m, o) = run(&sc, QUIET, true);
    let (ms, os) = (m.stats(), o.stats());
    assert_eq!(os.bytes_in, 40 * 4 * P);
    assert_eq!(
        ms.bytes_in,
        4 * P + 39 * 0x1000,
        "the fill, then one page a frame"
    );
    assert!(ms.watched() < os.bytes_in, "{ms:?}");
}

#[test]
fn s_pages_without_write_watch_are_guarded_then_hot_then_cold() {
    let mut sc = Script::default();
    let [a, b] = [s(0x100 * P, 0x101 * P), s(0x200 * P, 0x201 * P)];
    for v in [a, b] {
        sc.push(Event::Reserve(v));
        sc.push(Event::MapPages {
            at: v.start,
            pages: vec![50],
            prot: Protection::READ_WRITE,
        });
    }
    sc.push(Event::CpuWrite(a));
    // Written through the alias at every use: guarded, a fault per use, then hot.
    for frame in 0..10u64 {
        sc.push(Event::CpuWrite(s(
            b.start + frame * 0x40,
            b.start + frame * 0x40 + 8,
        )));
        sc.use_(&[a], &[]);
    }
    // Then left alone: still hot (no write-watch to tell), copied at every use.
    for _ in 0..10 {
        sc.use_(&[a], &[]);
    }
    let (_, m, o) = run(&sc, QUIET, false);
    let ms = m.stats();
    assert!(
        ms.faults <= 3,
        "a fault per use only until it is hot: {ms:?}"
    );
    let t = m.ranges().transitions();
    assert!(
        t.iter()
            .any(|t| t.from == Some(Class::S) && t.to == Class::HotCtoG)
    );
    assert!(ms.bytes_in <= o.stats().bytes_in);
}

#[test]
fn quiet_s_goes_cold_and_a_write_brings_it_back() {
    let mut sc = Script::default();
    let heap = s(0x70 * P, 0x71 * P);
    sc.push(Event::Allocate(heap, unknown()));
    sc.push(Event::CpuWrite(heap));
    for _ in 0..10 {
        sc.use_(&[heap], &[]);
    }
    sc.push(Event::CpuWrite(s(heap.start + 0x10, heap.start + 0x20)));
    for _ in 0..10 {
        sc.use_(&[heap], &[]);
    }
    let (_, m, o) = run(&sc, QUIET, true);
    let classes: Vec<(Option<Class>, Class)> = m
        .ranges()
        .transitions()
        .iter()
        .map(|t| (t.from, t.to))
        .collect();
    assert_eq!(
        classes,
        vec![
            (None, Class::S),
            (Some(Class::S), Class::ColdCtoG),
            (Some(Class::ColdCtoG), Class::S),
            (Some(Class::S), Class::ColdCtoG),
        ]
    );
    assert_eq!(m.stats().bytes_in, P + 0x1000);
    assert_eq!(o.stats().bytes_in, 20 * P);
}

#[test]
fn an_unnamed_card_write_makes_s_and_lands_in_full() {
    use vcs_mem::{Harness, Mem};
    let mut m = FakeClassMem::fake(QUIET);
    let mut o = FakeAlwaysCopy::fake();
    let t = s(0x500 * P, 0x502 * P);
    let alias = s(0x600 * P, 0x602 * P);
    for x in [&mut m as &mut dyn Mem, &mut o as &mut dyn Mem] {
        x.reserve(t).unwrap();
        x.reserve(alias).unwrap();
        x.map_pages(t.start, &[40, 41], Protection::READ_WRITE)
            .unwrap();
        x.map_pages(alias.start, &[40, 41], Protection::READ_WRITE)
            .unwrap();
        x.set_attrs(t, render_target()).unwrap();
    }
    // A named write: left on the card.
    let named = Submission {
        fence: Fence(1),
        writes: vec![s(t.start, t.start + 0x1000)],
        ..Submission::default()
    };
    m.submit(&named).unwrap();
    o.submit(&named).unwrap();
    m.retire(Fence(1)).unwrap();
    o.retire(Fence(1)).unwrap();
    assert_eq!(m.stats().left_on_card, 0x1000);
    // A write the graph cannot name, anywhere in the target: the oracle copies it all
    // anyway; ClassMem makes it S and lands it in full.
    let unnamed = Submission {
        fence: Fence(2),
        reads: vec![t],
        ..Submission::default()
    };
    m.submit_with_unnamed(&unnamed, &[t]).unwrap();
    o.submit(&Submission {
        writes: vec![t],
        ..unnamed.clone()
    })
    .unwrap();
    m.retire(Fence(2)).unwrap();
    o.retire(Fence(2)).unwrap();
    let st = m.stats();
    assert_eq!(st.unnamed_bytes, 2 * P);
    assert_eq!(st.bytes_out, 2 * P, "landed in full, not left on the card");
    assert_eq!(m.card_digests(), o.card_digests());
    assert_eq!(m.peek_all(), o.peek_all());
    // The title reads it with no fault.
    assert_eq!(m.cpu_digest(alias), o.cpu_digest(alias));
    assert_eq!(m.stats().faults, 0);
    assert_eq!(
        m.ranges()
            .class_at(PhysSpan::new(Backing::Pages, s(40 * P, 40 * P + 1))),
        Some(Class::S)
    );
}

/// With [`Config::lazy_unnamed`], what an unnamed write changed stays on the card: nothing
/// lands at the retire, the card and the title's reads are the oracle's, and the title's
/// first read lands it by a fault.
#[test]
fn an_unnamed_card_write_left_on_the_card_lands_at_the_first_access() {
    use vcs_mem::{Harness, Mem};
    let mut m = FakeClassMem::fake(Config { lazy_unnamed: true, ..QUIET });
    let mut o = FakeAlwaysCopy::fake();
    let t = s(0x500 * P, 0x502 * P);
    let alias = s(0x600 * P, 0x602 * P);
    for x in [&mut m as &mut dyn Mem, &mut o as &mut dyn Mem] {
        x.reserve(t).unwrap();
        x.reserve(alias).unwrap();
        x.map_pages(t.start, &[40, 41], Protection::READ_WRITE).unwrap();
        x.map_pages(alias.start, &[40, 41], Protection::READ_WRITE).unwrap();
    }
    let unnamed = Submission { fence: Fence(1), reads: vec![t], ..Submission::default() };
    m.submit_with_unnamed(&unnamed, &[t]).unwrap();
    o.submit(&Submission { writes: vec![t], ..unnamed.clone() }).unwrap();
    m.retire(Fence(1)).unwrap();
    o.retire(Fence(1)).unwrap();
    let st = m.stats();
    assert_eq!(st.unnamed_bytes, 2 * P);
    assert_eq!((st.left_on_card_s, st.bytes_out), (2 * P, 0), "left on the card, not landed: {st:?}");
    assert_eq!(
        m.ranges().class_at(PhysSpan::new(Backing::Pages, s(40 * P, 40 * P + 1))),
        Some(Class::S),
        "still made S"
    );
    assert_eq!(m.card_digests(), o.card_digests());
    assert_eq!(m.peek_all(), o.peek_all());
    // The title reads it through the other view: a fault lands it.
    assert_eq!(m.cpu_digest(alias), o.cpu_digest(alias));
    let st = m.stats();
    assert!(st.faults > 0 && st.landed_on_fault == 2 * P, "{st:?}");
    // The next submission reads what the title reads.
    let next = Submission { fence: Fence(2), reads: vec![t], ..Submission::default() };
    m.submit(&next).unwrap();
    o.submit(&next).unwrap();
    assert_eq!(m.card_digests(), o.card_digests());
}

/// Unnamed writes over pool pages, between the title's reads and writes of the same bytes,
/// replayed against the oracle with [`Config::lazy_unnamed`]: every submission reads the
/// oracle's bytes and so does the title, with and without write-watch, spans merged or not.
#[test]
fn unnamed_writes_left_on_the_card_replay_as_the_oracle() {
    let mut sc = Script::default();
    let v = s(0x700 * P, 0x704 * P);
    sc.push(Event::Reserve(v));
    sc.push(Event::MapPages { at: v.start, pages: vec![50, 51, 52, 53], prot: Protection::READ_WRITE });
    let mut rng = Rng(0x184);
    for i in 0..80u64 {
        let a = v.start + rng.below(3 * P);
        let part = s(a, a + 1 + rng.below(P));
        match rng.below(4) {
            0 => {
                sc.push(Event::CpuWrite(part));
            }
            1 => {
                sc.push(Event::CpuRead(part));
            }
            _ => {}
        }
        sc.fence += 1;
        let sub = Submission { fence: Fence(sc.fence), reads: vec![part], writes: Vec::new(), labels: Vec::new() };
        let first = v.start + (i % 3) * P;
        sc.push(Event::SubmitUnnamed { sub, unnamed: vec![s(first, first + 2 * P)] });
        sc.push(Event::Retire(Fence(sc.fence)));
    }
    sc.push(Event::CpuRead(v));
    for watch in [false, true] {
        for merged in [false, true] {
            let (_, m, _) = replay_once(&sc, Config { lazy_unnamed: true, ..QUIET }, watch, merged);
            assert!(m.stats().left_on_card_s > 0, "something stayed on the card: {:?}", m.stats());
            let (_, m, _) = replay_once(&sc, QUIET, watch, merged);
            assert_eq!(m.stats().left_on_card_s, 0, "nothing does without the switch");
        }
    }
}

// --- Follow-up of the replay: interpreted, lazy S, hot kept hot -------------------------

fn descriptors() -> Attrs {
    Attrs {
        gpu: GpuAccess::Read,
        hint: UseHint::Descriptors,
        ..Attrs::default()
    }
}

/// A descriptor heap of four blocks, filled, then one small write a frame in a block that
/// moves, and every frame the card reads all of it. `pages`: on pool pages shown at two
/// addresses (no write-watch); else a private allocation (write-watched).
fn descriptor_frames(pages: bool) -> (Script, Span) {
    let mut sc = Script::default();
    let heap = s(0x100 * P, 0x104 * P);
    if pages {
        let alias = s(0x200 * P, 0x204 * P);
        for v in [heap, alias] {
            sc.push(Event::Reserve(v));
            sc.push(Event::MapPages {
                at: v.start,
                pages: vec![60, 61, 62, 63],
                prot: Protection::READ_WRITE,
            });
        }
        sc.push(Event::SetAttrs(heap, descriptors()));
    } else {
        sc.push(Event::Allocate(heap, descriptors()));
    }
    sc.push(Event::CpuWrite(heap));
    for frame in 0..20u64 {
        let at = heap.start + (frame % 4) * P + 0x3000;
        sc.push(Event::CpuWrite(s(at, at + 0x40)));
        sc.use_(&[heap], &[]);
    }
    (sc, heap)
}

#[test]
fn interpreted_ranges_copy_only_what_changed() {
    for pages in [false, true] {
        let (sc, _) = descriptor_frames(pages);
        let (_, m, o) = run(&sc, QUIET, !pages);
        let (ms, os) = (m.stats(), o.stats());
        assert_eq!(os.bytes_in, 20 * 4 * P);
        if pages {
            // No write-watch: guarded, the written block faults and is copied whole.
            assert_eq!(ms.bytes_in, 4 * P + 19 * P, "{ms:?}");
            assert_eq!(ms.faults, 19);
        } else {
            // Write-watch: the written page only, and no fault.
            assert_eq!(ms.bytes_in, 4 * P + 19 * 0x1000, "{ms:?}");
            assert_eq!(ms.faults, 0);
        }
        // Before: copied whole at every use, like the oracle.
        let (_, b, _) = run(&sc, Config::BEFORE, !pages);
        assert_eq!(b.stats().bytes_in, os.bytes_in);
    }
}

#[test]
fn desc_is_told_what_was_written_and_reads_without_a_fault() {
    use vcs_mem::{Harness, Mem};
    for watch in [true, false] {
        let mut m = FakeClassMem::fake(QUIET);
        m.os_mut().can_watch = watch;
        let heap = s(0x100 * P, 0x102 * P);
        if watch {
            m.allocate(heap, descriptors()).unwrap();
        } else {
            m.reserve(heap).unwrap();
            m.map_pages(heap.start, &[70, 71], Protection::READ_WRITE)
                .unwrap();
            m.set_attrs(heap, descriptors()).unwrap();
        }
        m.cpu_write(heap, 1).unwrap();
        assert_eq!(m.interpreted_written(heap), vec![heap], "all of it, once");
        // The card uses it: from now on the block is watched or guarded.
        m.submit(&Submission {
            fence: Fence(1),
            reads: vec![heap],
            ..Submission::default()
        })
        .unwrap();
        m.retire(Fence(1)).unwrap();
        assert!(m.interpreted_written(heap).is_empty());
        let at = heap.start + P + 0x2345;
        m.cpu_write(s(at, at + 0x40), 2).unwrap();
        let page = if watch {
            s(heap.start + P + 0x2000, heap.start + P + 0x3000)
        } else {
            s(heap.start + P, heap.end)
        };
        assert_eq!(m.interpreted_written(heap), vec![page]);
        assert!(m.interpreted_written(heap).is_empty(), "given once");
        // The copy to the card still finds the write, though desc asked first.
        let before = m.stats().bytes_in;
        m.submit(&Submission {
            fence: Fence(2),
            reads: vec![heap],
            ..Submission::default()
        })
        .unwrap();
        assert_eq!(m.stats().bytes_in - before, page.len());
        // A card write there is a write too (where the title lets the GPU write: #139).
        let written = s(heap.start, heap.start + 0x100);
        m.set_attrs(written, Attrs { gpu: GpuAccess::ReadWrite, ..descriptors() }).unwrap();
        m.submit(&Submission {
            fence: Fence(3),
            writes: vec![s(heap.start, heap.start + 0x100)],
            ..Submission::default()
        })
        .unwrap();
        m.retire(Fence(3)).unwrap();
        assert_eq!(
            m.interpreted_written(heap),
            vec![s(heap.start, heap.start + 0x100)]
        );
        // Reads take no fault, and fail outside what is mapped.
        let faults = m.stats().faults;
        let mut out = vec![0u8; 0x40];
        assert!(m.read_unfaulting(at, &mut out));
        assert!(out.iter().any(|&b| b != 0));
        assert!(!m.read_unfaulting(heap.end - 0x10, &mut out));
        assert_eq!(m.stats().faults, faults);
        // Unmapped parts are given as written.
        let wider = s(heap.start, heap.end + P);
        assert_eq!(
            m.interpreted_written(wider),
            vec![s(heap.end, heap.end + P)]
        );
    }
}

/// A block the card left in many small runs (a world's first streaming writes) lands with
/// one read of the card when the title first touches it, not one read per run: each read
/// waits for the card, and a fault on such a block held `mem`'s lock a frame's time per
/// run (a video stalled for 150 ms).
#[test]
fn a_fault_lands_a_blocks_many_small_runs_with_one_read_of_the_card() {
    let mut sc = Script::default();
    let heap = s(0x70 * P, 0x74 * P);
    let block = heap.start + P;
    // 64 runs of 0x10 bytes, 0x100 apart, all in one block.
    let runs: Vec<Span> = (0..64).map(|i| s(block + i * 0x100, block + i * 0x100 + 0x10)).collect();
    sc.push(Event::Allocate(heap, unknown()));
    for _ in 0..5 {
        // The CPU writes the heap and the card writes the runs in the same frame: S.
        sc.push(Event::CpuWrite(s(heap.start, heap.start + 0x100)));
        sc.use_(&[heap], &runs);
    }
    sc.push(Event::CpuRead(s(block + 0x20, block + 0x30)));
    let (_, m, _) = run(&sc, QUIET, true);
    let ms = m.stats();
    assert_eq!(ms.left_on_card, 5 * 64 * 0x10, "{ms:?}");
    assert_eq!(
        (ms.faults, ms.landed_on_fault, ms.card_reads_now),
        (1, 64 * 0x10, 1),
        "one fault, every run landed, one read of the card: {ms:?}"
    );
}

#[test]
fn s_bytes_the_card_wrote_wait_on_the_card_for_their_first_reader() {
    let mut sc = Script::default();
    let heap = s(0x70 * P, 0x74 * P);
    let part = s(heap.start + P, heap.start + 3 * P);
    sc.push(Event::Allocate(heap, unknown()));
    for _ in 0..5 {
        // The CPU writes the heap and the card writes part of it in the same frame: S.
        sc.push(Event::CpuWrite(s(heap.start, heap.start + 0x100)));
        sc.use_(&[heap], &[part]);
    }
    // The card reads what it wrote: nothing to copy, it holds the bytes.
    sc.use_(&[part], &[]);
    sc.push(Event::CpuRead(s(part.start + 0x10, part.start + 0x20)));
    let (_, m, o) = run(&sc, QUIET, true);
    let (ms, os) = (m.stats(), o.stats());
    assert_eq!(os.bytes_out, 5 * 2 * P);
    // The first four writes found the CPU busy in their blocks (S); by the fifth, the
    // CPU had left them alone for the quiet time (card only). Both wait on the card.
    assert_eq!(ms.left_on_card, os.bytes_out);
    assert_eq!(ms.left_on_card_s, 4 * 2 * P);
    // One fault lands the run the title read, once.
    assert_eq!(
        (ms.faults, ms.landed_on_fault, ms.bytes_out),
        (1, 2 * P, 2 * P),
        "{ms:?}"
    );
    let (_, b, _) = run(&sc, Config::BEFORE, true);
    // Before: the four S writes landed in full, and the read landed the fifth.
    assert_eq!(b.stats().bytes_out, os.bytes_out);
}

#[test]
fn a_hot_range_the_card_also_writes_stays_hot() {
    let mut sc = Script::default();
    let ring = s(0x60 * P, 0x62 * P);
    sc.push(Event::Allocate(ring, unknown()));
    for frame in 0..20u64 {
        let at = ring.start + (frame % 8) * 0x1000;
        sc.push(Event::CpuWrite(s(at, at + 0x100)));
        sc.use_(&[ring], &[s(ring.start + 0x9000, ring.start + 0xa000)]);
    }
    let changes = |m: &FakeClassMem| {
        m.ranges()
            .transitions()
            .iter()
            .filter(|t| t.from.is_some())
            .count()
    };
    let (_, m, _) = run(&sc, QUIET, true);
    let (_, b, _) = run(&sc, Config::BEFORE, true);
    assert!(
        m.ranges().kept_hot() > 0 && changes(&m) < changes(&b),
        "{} against {}",
        changes(&m),
        changes(&b)
    );
    assert!(
        b.ranges()
            .transitions()
            .iter()
            .any(|t| t.from == Some(Class::HotCtoG) && t.to == Class::S),
        "before: the flip"
    );
    assert!(
        !m.ranges()
            .transitions()
            .iter()
            .any(|t| t.from == Some(Class::HotCtoG) && t.to == Class::S)
    );
}

// --- Landing only what the card changed ---------------------------------------------------

/// A buffer bound whole for writing, of which the card writes only every other 256 bytes;
/// the title stores into the others while the submission is in flight. Those stores must
/// survive the landing, in the oracle and in `ClassMem` (all classes that land: S, G→C,
/// and G, which a later read lands from the card).
#[test]
fn landing_keeps_the_titles_stores_to_bytes_the_card_did_not_write() {
    use vcs_mem::{FakeCard, Harness, TitleMemory, card::pattern};
    for (attrs, lazy) in [
        (unknown(), false),
        (unknown(), true),
        (render_target(), true),
        (
            Attrs {
                gpu: GpuAccess::ReadWrite,
                coherent: true,
                gpu_uncached: true,
                ..Attrs::default()
            },
            true,
        ),
    ] {
        let cfg = Config {
            lazy_s: lazy,
            ..QUIET
        };
        let mut m = FakeClassMem::fake(cfg);
        let mut o = FakeAlwaysCopy::fake();
        for card in [m.card_mut() as &mut FakeCard, o.card_mut()] {
            card.touch_stride = 0x100;
        }
        let buf = s(0x80 * P, 0x80 * P + 0x1000);
        for x in [&mut m as &mut dyn Harness, &mut o as &mut dyn Harness] {
            x.allocate(buf, attrs).unwrap();
            x.cpu_write(buf, 100).unwrap();
            x.submit(&Submission {
                fence: Fence(1),
                writes: vec![buf],
                ..Submission::default()
            })
            .unwrap();
            // In flight: the title stores into a run the card does not touch.
            x.cpu_write(s(buf.start + 0x100, buf.start + 0x200), 200)
                .unwrap();
            x.retire(Fence(1)).unwrap();
        }
        assert_eq!(m.peek_all(), o.peek_all(), "{attrs:?}");
        assert_eq!(m.cpu_digest(buf), o.cpu_digest(buf));
        // The oracle: the title's store survived, and the card's bytes landed.
        let phys = o.space().resolve(buf).unwrap()[0].1;
        let mut got = vec![0u8; 0x1000];
        o.title_mut().read(buf.start, phys, &mut got).unwrap();
        let byte = |seed, off: u64| pattern(seed, phys.backing, phys.span.start + off);
        assert_eq!(
            &got[0x100..0x200],
            &(0x100..0x200).map(|o| byte(200, o)).collect::<Vec<_>>()[..],
            "the title's store stays"
        );
        assert_eq!(
            &got[..0x100],
            &(0..0x100).map(|o| byte(1, o)).collect::<Vec<_>>()[..],
            "the card wrote 0x0..0x100"
        );
        assert_eq!(
            &got[0x300..0x400],
            &(0x300..0x400).map(|o| byte(100, o)).collect::<Vec<_>>()[..],
            "the card did not write 0x300..0x400"
        );
        // `ClassMem` landed half, or left it on the card.
        let st = m.stats();
        assert_eq!(st.unchanged, 0x800, "{attrs:?}");
        assert_eq!(st.bytes_out + st.left_on_card, 0x800 + st.landed_on_fault);
    }
}

/// A small generator for the randomised tests (no dependency).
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
}

/// A view heap on pool pages the OS does not watch (as the title's 32-bit window), shown
/// at two addresses, written in scattered slots between checks, through either view, and
/// read by the card now and then: `desc`'s question to `mem` gives exactly the 64 KiB
/// blocks written since the last check, and what `desc` keeps from reading only those
/// equals a full read of the heap after every check.
#[test]
fn desc_reads_only_the_blocks_written_and_sees_what_a_full_read_sees() {
    use vcs_mem::{Harness, Mem};
    const BLOCKS: u64 = 16;
    const SLOT: u64 = 32;
    for seed in [1u64, 0x9e37_79b9_7f4a_7c15, 0xdead_beef] {
        let mut rng = Rng(seed);
        let mut m = FakeClassMem::fake(QUIET);
        m.os_mut().can_watch = false;
        let heap = s(0x100 * P, (0x100 + BLOCKS) * P);
        let alias = s(0x200 * P, (0x200 + BLOCKS) * P);
        let pages: Vec<u64> = (500..500 + BLOCKS).collect();
        for view in [heap, alias] {
            m.reserve(view).unwrap();
            m.map_pages(view.start, &pages, Protection::READ_WRITE).unwrap();
            m.set_attrs(view, descriptors()).unwrap();
        }
        let len = heap.len() as usize;
        let mut kept = vec![0u8; len];
        let mut full = vec![0u8; len];
        let mut fence = 0;
        for round in 0..300 {
            // Scattered writes (none in some rounds), a slot each, through either view.
            let mut written = BTreeSet::new();
            for _ in 0..rng.below(6) {
                let off = rng.below(heap.len() / SLOT) * SLOT;
                let base = if rng.below(2) == 0 { heap.start } else { alias.start };
                m.cpu_write(s(base + off, base + off + SLOT), rng.next()).unwrap();
                written.insert(off / P);
            }
            if rng.below(4) == 0 {
                fence += 1;
                m.submit(&Submission {
                    fence: Fence(fence),
                    reads: vec![heap],
                    ..Submission::default()
                })
                .unwrap();
                m.retire(Fence(fence)).unwrap();
            }
            let given = Mem::interpreted_written(&mut m, heap).expect("mem keeps the bookkeeping");
            if round == 0 {
                assert_eq!(given, vec![heap], "all of it, the first time");
            } else {
                let blocks: BTreeSet<u64> = given
                    .iter()
                    .flat_map(|g| (g.start - heap.start) / P..(g.end - heap.start).div_ceil(P))
                    .collect();
                assert_eq!(blocks, written, "seed {seed:#x} round {round}: only the blocks written");
            }
            for g in &given {
                let at = (g.start - heap.start) as usize;
                assert!(m.read_unfaulting(g.start, &mut kept[at..at + g.len() as usize]));
            }
            assert!(m.read_unfaulting(heap.start, &mut full));
            assert!(kept == full, "seed {seed:#x} round {round}: what desc keeps differs from a full read");
        }
        assert_eq!(m.stats().kernel_refused, 0);
    }
}

/// `mem` says it cannot tell (`desc` then reads whole) when it does not map all of the
/// range, and the oracle, which keeps no bookkeeping, never can.
#[test]
fn desc_is_told_none_where_mem_cannot_say() {
    use vcs_mem::{Harness, Mem};
    let mut m = FakeClassMem::fake(QUIET);
    let heap = s(0x100 * P, 0x102 * P);
    m.allocate(heap, descriptors()).unwrap();
    assert_eq!(Mem::interpreted_written(&mut m, heap), Some(vec![heap]));
    assert_eq!(Mem::interpreted_written(&mut m, s(heap.start, heap.end + P)), None);
    let mut o = FakeAlwaysCopy::fake();
    o.allocate(heap, descriptors()).unwrap();
    o.cpu_write(heap, 1).unwrap();
    assert_eq!(o.interpreted_written(heap), None);
}

/// Each watcher is given the writes since its own last question: `desc` asking does not
/// hide a write from the fills, and the other way round.
#[test]
fn each_watcher_is_given_the_writes_since_its_own_last_question() {
    use vcs_mem::{Harness, Watcher};
    let mut m = FakeClassMem::fake(QUIET);
    m.os_mut().can_watch = true;
    let heap = s(0x100 * P, 0x102 * P);
    m.allocate(heap, descriptors()).unwrap();
    assert_eq!(m.written_for(Watcher::Fill, heap), vec![heap], "all of it, the first time");
    assert_eq!(m.written_for(Watcher::Desc, heap), vec![heap]);
    assert!(m.written_for(Watcher::Fill, heap).is_empty());
    let page = s(heap.start + P, heap.start + P + 0x1000);
    m.cpu_write(page, 7).unwrap();
    let fill = m.written_for(Watcher::Fill, heap);
    assert!(fill.iter().any(|w| w.start <= page.start && page.end <= w.end), "the write is given to the fills: {fill:?}");
    assert!(m.written_for(Watcher::Fill, heap).is_empty(), "given once");
    let desc = m.written_for(Watcher::Desc, heap);
    assert!(desc.iter().any(|w| w.start <= page.start && page.end <= w.end), "and still to desc: {desc:?}");
}

/// A page shared by a render target's bytes left on the card and bytes no view maps (an
/// allocation smaller than a page, and the gap after it): the page is no-access for the
/// card-only bytes, and a title write into the gap faults on it. The fault is the page's
/// guarded block's: answered (its bytes land), never passed on. Before, `mem` answered
/// only faults on mapped bytes, and the title died on a write into its own gap.
#[test]
fn a_fault_in_a_gap_beside_bytes_left_on_the_card_is_answered() {
    let cfg = Config { lazy_s: true, ..QUIET };
    let mut m = FakeClassMem::fake(cfg);
    let page = 0x90 * P;
    let target = s(page, page + 0x80);
    let rest = s(page + 0x100, page + 0x1_0000);
    m.allocate(target, render_target()).unwrap();
    m.allocate(rest, render_target()).unwrap();
    for f in 1..=30 {
        m.submit(&Submission { fence: Fence(f), writes: vec![target], ..Submission::default() }).unwrap();
        m.retire(Fence(f)).unwrap();
    }
    assert!(m.stats().left_on_card > 0, "the target's bytes are left on the card");
    let gap = page + 0xc0;
    assert!(m.space().mapping_at(gap).is_none(), "no view maps the gap");
    assert_eq!(m.fault(gap, true), Ok(true), "the fault in the gap is answered");
    assert!(m.stats().landed_on_fault > 0, "the block's bytes landed");
}
