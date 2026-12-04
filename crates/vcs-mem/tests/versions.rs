//! The replay on version sides (what replays a recorded run) against the replay on byte
//! sides (what the class mechanisms were proven with): same trace, same findings, same
//! bytes moved. And what trace version 2 adds: unnamed card writes, accesses through an
//! alias, reads racing the card.

use vcs_mem::classed::{Config, FakeClassMem};
use vcs_mem::trace::{CpuAccess, Event, Record, TraceReader, TraceWriter};
use vcs_mem::{
    Attrs, Checks, CpuCaching, FakeAlwaysCopy, Fence, GpuAccess, Harness, Label, PAGE_64K,
    PhysSpan, Protection, ReplayReport, Span, Submission, UseHint, VersionAlwaysCopy,
    VersionClassMem, replay_with,
};

const P: u64 = PAGE_64K;

fn s(a: u64, b: u64) -> Span {
    Span::new(a, b)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// A part of `whole`: 4 KiB pages, sometimes a few bytes.
fn part(r: &mut Rng, whole: Span) -> Span {
    let pages = whole.len() / 0x1000;
    let first = r.next(pages);
    let n = 1 + r.next((pages - first).min(24));
    let start = whole.start + first * 0x1000;
    if r.next(5) == 0 {
        let off = r.next(0x800);
        s(start + off, start + off + 1 + r.next(0x200))
    } else {
        s(start, start + n * 0x1000)
    }
}

/// A trace that touches every mechanism: a section shown at two addresses (one view
/// read-only), physical pages mapped twice, private textures, a write-combined constant
/// ring and fences; CPU, kernel and `DirectStorage` writes; submissions that read, write,
/// write what they cannot name and write labels; late retires, settles and CPU reads,
/// some racing the card.
fn synthetic(seed: u64) -> Vec<Event> {
    let mut r = Rng(seed);
    let a = s(0x100 * P, 0x108 * P);
    let b = s(0x200 * P, 0x208 * P);
    let pool = s(0x300 * P, 0x304 * P);
    let alias = s(0x400 * P, 0x402 * P);
    let tex = s(0x500 * P, 0x504 * P);
    let ring = s(0x600 * P, 0x602 * P);
    let fences = s(0x700 * P, 0x701 * P);
    let texture = Attrs {
        gpu: GpuAccess::Read,
        hint: UseHint::Texture,
        ..Attrs::default()
    };
    let constants = Attrs {
        gpu: GpuAccess::Read,
        cpu: CpuCaching::WriteCombined,
        hint: UseHint::Constants,
        ..Attrs::default()
    };
    let labels = Attrs {
        gpu: GpuAccess::ReadWrite,
        hint: UseHint::Labels,
        ..Attrs::default()
    };
    let mut ev = vec![
        Event::SectionCreated {
            section: 1,
            bytes: 8 * P,
        },
        Event::MapView {
            span: a,
            section: 1,
            offset: 0,
            prot: Protection::READ_WRITE,
        },
        Event::MapView {
            span: b,
            section: 1,
            offset: 0,
            prot: Protection::READ,
        },
        Event::Reserve(pool),
        Event::Reserve(alias),
        Event::MapPages {
            at: pool.start,
            pages: vec![10, 11, 12, 13],
            prot: Protection::READ_WRITE,
        },
        Event::MapPages {
            at: alias.start,
            pages: vec![12, 13],
            prot: Protection::READ_WRITE,
        },
        Event::Allocate(tex, texture),
        Event::Allocate(ring, constants),
        Event::Allocate(fences, labels),
    ];
    let areas = [a, b, pool, alias, tex, ring];
    let writable = [a, pool, alias, tex, ring];
    let mut fence = 0;
    let mut retired = 0;
    let mut kernel = 0;
    for step in 0..400 {
        match r.next(12) {
            0..=2 => {
                let i = r.next(5) as usize;
                let span = part(&mut r, writable[i]);
                ev.push(Event::CpuWrite(span));
            }
            3 => {
                // Through the read-write view of the section, named by the read-only one.
                let at = part(&mut r, b);
                ev.push(Event::CpuAccess(CpuAccess {
                    span: at,
                    via: at.start - b.start + a.start,
                    write: true,
                    racing: false,
                }));
            }
            4 => {
                kernel += 1;
                let span = part(&mut r, tex);
                ev.push(Event::KernelWriteBegin { id: kernel, span });
                ev.push(Event::KernelWriteEnd(kernel));
            }
            5 => {
                if r.next(2) == 0 {
                    ev.push(Event::KernelWrote(part(&mut r, pool)));
                } else {
                    let p = 10 + r.next(4);
                    ev.push(Event::KernelWrotePhys(PhysSpan::new(
                        vcs_mem::Backing::Pages,
                        s(p * P + 0x100, p * P + 0x900),
                    )));
                }
            }
            6..=8 => {
                fence += 1;
                let mut reads = Vec::new();
                for _ in 0..=r.next(3) {
                    let i = r.next(6) as usize;
                    reads.push(part(&mut r, areas[i]));
                }
                let mut writes = Vec::new();
                for _ in 0..r.next(3) {
                    let i = r.next(3) as usize;
                    writes.push(part(&mut r, [a, pool, alias][i]));
                }
                let sub = Submission {
                    fence: Fence(fence),
                    reads,
                    writes,
                    labels: vec![Label {
                        at: fences.start + 8 * (fence % 64),
                        bytes: 8,
                        value: 0,
                    }],
                };
                if r.next(4) == 0 {
                    ev.push(Event::SubmitUnnamed {
                        sub,
                        unnamed: vec![part(&mut r, pool)],
                    });
                } else {
                    ev.push(Event::Submit(sub));
                }
            }
            9 => {
                if fence > retired {
                    retired += 1 + r.next(fence - retired);
                    ev.push(Event::Retire(Fence(retired)));
                }
            }
            10 => {
                let i = r.next(6) as usize;
                let span = part(&mut r, areas[i]);
                if r.next(2) == 0 {
                    ev.push(Event::Settle(span));
                } else {
                    ev.push(Event::CpuRead(span));
                }
            }
            _ => {
                // Remap the alias to other pages now and then; a read racing the card.
                if step % 50 == 0 {
                    ev.push(Event::MapPages {
                        at: alias.start,
                        pages: vec![10 + r.next(4), 12],
                        prot: Protection::READ_WRITE,
                    });
                } else {
                    let at = part(&mut r, pool);
                    ev.push(Event::CpuAccess(CpuAccess {
                        span: at,
                        via: at.start,
                        write: false,
                        racing: true,
                    }));
                }
            }
        }
    }
    if fence > retired {
        ev.push(Event::Retire(Fence(fence)));
    }
    ev
}

/// Through the trace format and back, so what is replayed is what a file holds.
fn records(events: &[Event]) -> Vec<Record> {
    let mut w = TraceWriter::new(Vec::new()).unwrap();
    for (i, e) in events.iter().enumerate() {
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

fn run<A: Harness, B: Harness>(events: &[Event], test: &mut A, oracle: &mut B) -> ReplayReport {
    replay_with(
        records(events).into_iter().map(Ok),
        test,
        oracle,
        Checks {
            at_retire: true,
            retired_writes: true,
            merged_spans: false,
        },
    )
    .unwrap()
}

/// The first seed makes `ClassMem` wait for the card early (a CPU read faults on bytes it
/// left there while a later submission writes them), so at the next retire it has landed
/// a submission the oracle still has in flight: the retire-point comparisons must leave
/// those bytes out on both sides.
///
/// Version sides move no bytes, so `ClassMem` lands by runs over them
/// (`Config::land_by_runs` is implied): the byte sides compared with them land by runs
/// too. Landed by piece (the default), the byte sides agree with the oracle as well.
#[test]
fn versions_find_what_bytes_find_and_move_as_much() {
    let cfg = Config { quiet_epochs: 4, ..Config::BY_RUNS };
    for seed in [0x9e37_79b9_7f4a_7c15, 0x2545_f491_4f6c_dd1d, 7] {
        let events = synthetic(seed);
        let (mut bm, mut bo) = (FakeClassMem::fake(cfg), FakeAlwaysCopy::fake());
        let bytes = run(&events, &mut bm, &mut bo);
        let by_pieces = run(&events, &mut FakeClassMem::fake(Config::quiet(4)), &mut FakeAlwaysCopy::fake());
        assert!(by_pieces.agrees(), "by piece: {:#?}", by_pieces.divergences);
        let (mut vm, mut vo) = (
            VersionClassMem::versions(cfg),
            VersionAlwaysCopy::versions(),
        );
        let versions = run(&events, &mut vm, &mut vo);
        assert!(bytes.agrees(), "{:#?}", bytes.divergences);
        assert!(versions.agrees(), "{:#?}", versions.divergences);
        assert_eq!(bytes.compared, versions.compared);
        assert_eq!(bytes.racing_reads, versions.racing_reads);
        assert_eq!(bytes.refused_alike, versions.refused_alike);
        assert!(versions.racing_reads > 0, "the trace races the card");
        assert_eq!(bytes.racing_writes, versions.racing_writes);
        assert!(versions.submissions > 50);
        let (b, v) = (bm.stats(), vm.stats());
        assert_eq!(
            (
                b.bytes_in,
                b.bytes_out,
                b.faults,
                b.watched(),
                b.unnamed_bytes
            ),
            (
                v.bytes_in,
                v.bytes_out,
                v.faults,
                v.watched(),
                v.unnamed_bytes
            )
        );
        assert!(v.unnamed_bytes > 0 && v.faults > 0 && v.bytes_out > 0);
        assert_eq!(bo.stats(), vo.stats());
        assert!(v.bytes_in < vo.stats().bytes_in, "the classes copy less");
    }
}

/// A `mem` that copies nothing in after the first time: the card reads stale bytes. The
/// version sides catch it as the byte sides do.
#[test]
fn versions_catch_a_stale_card() {
    struct CopiesOnce(VersionAlwaysCopy, std::collections::HashSet<Span>);
    impl vcs_mem::Mem for CopiesOnce {
        fn reserve(&mut self, span: Span) -> Result<(), vcs_mem::MemError> {
            self.0.reserve(span)
        }
        fn release(&mut self, span: Span) -> Result<(), vcs_mem::MemError> {
            self.0.release(span)
        }
        fn section_created(&mut self, id: u64, bytes: u64) -> Result<(), vcs_mem::MemError> {
            self.0.section_created(id, bytes)
        }
        fn section_gone(&mut self, id: u64) -> Result<(), vcs_mem::MemError> {
            self.0.section_gone(id)
        }
        fn map_pages(
            &mut self,
            at: u64,
            p: &[u64],
            prot: Protection,
        ) -> Result<(), vcs_mem::MemError> {
            self.0.map_pages(at, p, prot)
        }
        fn pages_freed(&mut self, p: &[u64]) -> Result<(), vcs_mem::MemError> {
            self.0.pages_freed(p)
        }
        fn map_view(
            &mut self,
            span: Span,
            id: u64,
            off: u64,
            prot: Protection,
        ) -> Result<(), vcs_mem::MemError> {
            self.0.map_view(span, id, off, prot)
        }
        fn unmap(&mut self, span: Span) -> Result<(), vcs_mem::MemError> {
            self.0.unmap(span)
        }
        fn protect(&mut self, span: Span, prot: Protection) -> Result<(), vcs_mem::MemError> {
            self.0.protect(span, prot)
        }
        fn allocate(&mut self, span: Span, attrs: Attrs) -> Result<(), vcs_mem::MemError> {
            self.0.allocate(span, attrs)
        }
        fn set_attrs(&mut self, span: Span, attrs: Attrs) -> Result<(), vcs_mem::MemError> {
            self.0.set_attrs(span, attrs)
        }
        fn free(&mut self, span: Span) -> Result<(), vcs_mem::MemError> {
            self.0.free(span)
        }
        fn kernel_write_begin(
            &mut self,
            span: Span,
        ) -> Result<vcs_mem::KernelWrite, vcs_mem::MemError> {
            self.0.kernel_write_begin(span)
        }
        fn kernel_write_end(&mut self, w: vcs_mem::KernelWrite) -> Result<(), vcs_mem::MemError> {
            self.0.kernel_write_end(w)
        }
        fn kernel_wrote(&mut self, span: Span) -> Result<(), vcs_mem::MemError> {
            self.0.kernel_wrote(span)
        }
        fn kernel_wrote_phys(&mut self, p: PhysSpan) -> Result<(), vcs_mem::MemError> {
            self.0.kernel_wrote_phys(p)
        }
        fn lock(&mut self, span: Span) -> Result<vcs_mem::LockId, vcs_mem::MemError> {
            self.0.lock(span)
        }
        fn unlock(&mut self, l: vcs_mem::LockId) -> Result<(), vcs_mem::MemError> {
            self.0.unlock(l)
        }
        fn submit(&mut self, sub: &Submission) -> Result<(), vcs_mem::MemError> {
            // Reads seen before are not copied again.
            let mut sub = sub.clone();
            sub.reads.retain(|r| self.1.insert(*r));
            self.0.submit(&sub)
        }
        fn retire(&mut self, f: Fence) -> Result<(), vcs_mem::MemError> {
            self.0.retire(f)
        }
        fn settle(&mut self, span: Span) -> Result<(), vcs_mem::MemError> {
            self.0.settle(span)
        }
        fn counters(&self) -> vcs_mem::ClassCounters {
            self.0.counters()
        }
    }
    impl Harness for CopiesOnce {
        fn cpu_write(&mut self, span: Span, seed: u64) -> Result<(), vcs_mem::MemError> {
            self.0.cpu_write(span, seed)
        }
        fn phys_write(&mut self, phys: PhysSpan, seed: u64) {
            self.0.phys_write(phys, seed);
        }
        fn cpu_digest(&mut self, span: Span) -> Result<u64, vcs_mem::MemError> {
            self.0.cpu_digest(span)
        }
        fn card_digests(&self) -> &[(Fence, u64)] {
            self.0.card_digests()
        }
    }
    let buf = s(0x10 * P, 0x11 * P);
    let events = vec![
        Event::Allocate(buf, Attrs::default()),
        Event::CpuWrite(buf),
        Event::Submit(Submission {
            fence: Fence(1),
            reads: vec![buf],
            ..Submission::default()
        }),
        Event::CpuWrite(s(buf.start, buf.start + 0x10)),
        Event::Submit(Submission {
            fence: Fence(2),
            reads: vec![buf],
            ..Submission::default()
        }),
    ];
    let report = replay_with(
        records(&events).into_iter().map(Ok),
        &mut CopiesOnce(
            VersionAlwaysCopy::versions(),
            std::collections::HashSet::new(),
        ),
        &mut VersionAlwaysCopy::versions(),
        Checks::default(),
    )
    .unwrap();
    assert_eq!(report.divergent, 1, "{:#?}", report.divergences);
    assert!(report.divergences[0].what.contains("submission 2"));
}

#[test]
fn reads_racing_the_card_are_not_compared() {
    let buf = s(0x10 * P, 0x11 * P);
    let events = vec![
        Event::Allocate(buf, Attrs::default()),
        Event::CpuWrite(buf),
        Event::Submit(Submission {
            fence: Fence(1),
            writes: vec![s(buf.start, buf.start + 0x100)],
            ..Submission::default()
        }),
        // A write in flight covers it: racing, though not flagged.
        Event::CpuRead(buf),
        Event::Retire(Fence(1)),
        // Flagged by the recorder: not compared either.
        Event::CpuAccess(CpuAccess {
            span: buf,
            via: buf.start,
            write: false,
            racing: true,
        }),
        // Compared.
        Event::CpuRead(buf),
    ];
    let mut m = VersionClassMem::versions(Config::default());
    let report = replay_with(
        records(&events).into_iter().map(Ok),
        &mut m,
        &mut VersionAlwaysCopy::versions(),
        Checks {
            retired_writes: true,
            ..Checks::default()
        },
    )
    .unwrap();
    assert!(report.agrees(), "{:#?}", report.divergences);
    assert_eq!(report.racing_reads, 2);
    // One submission, one retired write, one CPU read.
    assert_eq!(report.compared, 3);
}

/// The recorded run, if `VCSTORE_TRACE` names it (title data: never in the repository).
/// Its first records replay through both `mem`s with no difference.
#[test]
#[ignore = "needs a recorded trace in VCSTORE_TRACE"]
fn a_recorded_run_replays_without_difference() {
    let Some(path) = std::env::var_os("VCSTORE_TRACE").filter(|p| !p.is_empty()) else {
        eprintln!("VCSTORE_TRACE is not set: skipped");
        return;
    };
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let trace = TraceReader::new(file).unwrap().take(500_000);
    let report = replay_with(
        trace,
        &mut VersionClassMem::versions(Config::default()),
        &mut VersionAlwaysCopy::versions(),
        Checks {
            retired_writes: true,
            ..Checks::default()
        },
    )
    .unwrap();
    assert!(report.agrees(), "{} differences", report.divergent);
    assert!(report.submissions > 0);
}
