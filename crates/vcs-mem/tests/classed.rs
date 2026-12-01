//! The class mechanisms of `ClassMem`, each replayed against the "always copy" oracle on
//! synthetic traces: the same trace into both, every submission's reads and every CPU
//! read compared, and every mapped byte compared after each retire. Counters show what
//! each mechanism saves over the oracle.

// Views are a, b, c, d; the two `mem`s are m (under test) and o (the oracle).
#![allow(clippy::many_single_char_names)]

use vcs_mem::classed::{Config, FakeClassMem, Phase};
use vcs_mem::trace::{Event, Record, TraceReader, TraceWriter};
use vcs_mem::{
    Attrs, Backing, Checks, Class, FakeAlwaysCopy, Fence, GpuAccess, PAGE_64K, PhysSpan,
    Protection, ReplayReport, Span, Submission, UseHint, replay_with,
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

/// Replays `script` into a fresh `ClassMem` and a fresh oracle.
fn run(script: &Script, cfg: Config, watch: bool) -> (ReplayReport, FakeClassMem, FakeAlwaysCopy) {
    let mut test = FakeClassMem::fake(cfg);
    test.os_mut().can_watch = watch;
    let mut oracle = FakeAlwaysCopy::fake();
    let report = replay_with(
        script.records().into_iter().map(Ok),
        &mut test,
        &mut oracle,
        Checks { at_retire: true },
    )
    .unwrap();
    assert!(report.agrees(), "{:#?}", report.divergences);
    (report, test, oracle)
}

const QUIET: Config = Config { quiet_epochs: 4 };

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
    assert!(ms.bytes_in < o.stats().bytes_in / 2, "{ms:?}");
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
    assert_eq!(ms.kernel_refused, 0, "announced kernel writes found no guard");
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
    sc.push(Event::CpuWrite(s(tex.start + 5 * P, tex.start + 5 * P + 0x40)));
    for _ in 0..50 {
        sc.use_(&[tex], &[]);
    }
    let (_, m, o) = run(&sc, QUIET, true);
    let ms = m.stats();
    // 8 blocks asked until cold (4 uses) plus one arm-ask each; not 100 uses × 8 blocks.
    assert!(ms.watch_asks < 8 * 6, "{ms:?}");
    assert_eq!(ms.faults, 1);
    // The fill, then the reopened block, now S: copied at every use (S has no mechanism
    // yet).
    assert_eq!(ms.bytes_in, 8 * P + 50 * P);
    assert_eq!(o.stats().bytes_in, 100 * 8 * P);
}
