//! Record a trace through the interface, read it back, replay it against the oracle; and
//! check the replay catches a `mem` that lands late.

use vcs_mem::trace::TraceReader;
use vcs_mem::{
    Attrs, ClassCounters, CpuCaching, FakeAlwaysCopy, Fence, GpuAccess, Harness, KernelWrite,
    Label, LockId, Mem, MemError, PAGE_64K, PhysSpan, Protection, Recorder, SectionId, Span,
    Submission, UseHint, replay, replay_against_oracle,
};

const P: u64 = PAGE_64K;

fn s(a: u64, b: u64) -> Span {
    Span::new(a, b)
}

/// A small run: pages aliased at two addresses, a section, a constant ring, kernel and
/// `DirectStorage` writes, labels, a lock, CPU writes and reads, and one refused call.
fn record() -> Vec<u8> {
    let mut m = Recorder::new(FakeAlwaysCopy::fake(), Vec::new()).unwrap();
    let pool = s(0x100 * P, 0x110 * P);
    let alias = s(0x200 * P, 0x210 * P);
    m.reserve(pool).unwrap();
    m.reserve(alias).unwrap();
    m.map_pages(pool.start, &[10, 11, 12, 13], Protection::READ_WRITE)
        .unwrap();
    m.map_pages(alias.start, &[12, 13], Protection::READ)
        .unwrap();
    m.section_created(1, 4 * P).unwrap();
    m.map_view(s(0x300 * P, 0x304 * P), 1, 0, Protection::READ_WRITE)
        .unwrap();
    let ring = Attrs {
        gpu: GpuAccess::Read,
        cpu: CpuCaching::WriteCombined,
        hint: UseHint::Constants,
        ..Attrs::default()
    };
    m.allocate(s(0x400 * P, 0x401 * P), ring).unwrap();
    let fences = Attrs {
        gpu: GpuAccess::ReadWrite,
        coherent: true,
        gpu_uncached: true,
        ..Attrs::default()
    };
    m.allocate(s(0x500 * P, 0x501 * P), fences).unwrap();

    let mut fence = 0;
    for frame in 0..6u64 {
        // The CPU fills the ring and writes into the aliased pages.
        m.cpu_wrote(s(0x400 * P, 0x400 * P + 0x800));
        m.cpu_wrote(s(
            0x102 * P + frame * 0x100,
            0x102 * P + frame * 0x100 + 0x80,
        ));
        // A file read into the section.
        let w = m
            .kernel_write_begin(s(0x300 * P, 0x300 * P + 0x1000))
            .unwrap();
        m.kernel_write_end(w).unwrap();
        // Two segments: one writes the pool through the first address, the next reads it
        // through the alias before the first is retired.
        fence += 1;
        let label = Label {
            at: 0x500 * P + 8 * frame,
            bytes: 8,
            value: fence,
        };
        m.submit(&Submission {
            fence: Fence(fence),
            reads: vec![
                s(0x400 * P, 0x400 * P + 0x800),
                s(0x300 * P, 0x300 * P + 0x1000),
            ],
            writes: vec![s(0x103 * P, 0x103 * P + 0x400)],
            labels: vec![label],
        })
        .unwrap();
        fence += 1;
        m.submit(&Submission {
            fence: Fence(fence),
            reads: vec![
                s(0x201 * P, 0x201 * P + 0x400),
                s(0x202 * P - 0x100, 0x202 * P),
            ],
            writes: vec![s(0x301 * P, 0x301 * P + 0x200)],
            labels: Vec::new(),
        })
        .unwrap();
        // DirectStorage into physical pages with no address.
        m.kernel_wrote_phys(PhysSpan::new(
            vcs_mem::Backing::Pages,
            s(10 * P, 10 * P + 0x100),
        ))
        .unwrap();
        if frame % 2 == 0 {
            let lock = m.lock(s(0x103 * P, 0x103 * P + 0x10)).unwrap();
            m.retire(Fence(fence - 1)).unwrap();
            m.unlock(lock).unwrap();
        }
        m.retire(Fence(fence)).unwrap();
        // The title polls its label and reads what the GPU wrote.
        m.settle(s(0x500 * P + 8 * frame, 0x500 * P + 8 * frame + 8))
            .unwrap();
        m.cpu_read(s(0x201 * P, 0x201 * P + 0x400));
        m.settle(s(0x301 * P, 0x301 * P + 0x200)).unwrap();
    }
    // A call both sides refuse.
    assert!(
        m.submit(&Submission {
            fence: Fence(1),
            ..Submission::default()
        })
        .is_err()
    );
    m.unmap(alias).unwrap();
    m.pages_freed(&[99]).unwrap();
    m.release(pool).unwrap();
    let (_, bytes) = m.finish().unwrap();
    bytes
}

#[test]
fn a_recorded_trace_replays_against_the_oracle() {
    let bytes = record();
    let report = replay_against_oracle(TraceReader::new(bytes.as_slice()).unwrap()).unwrap();
    assert!(report.agrees(), "{:#?}", report.divergences);
    assert_eq!(report.submissions, 13);
    assert!(report.compared >= 24, "{report:?}");
    assert_eq!(report.refused_alike, 1);
}

#[test]
fn whole_memories_compare_at_every_retire() {
    let bytes = record();
    let report = vcs_mem::replay_with(
        TraceReader::new(bytes.as_slice()).unwrap(),
        &mut FakeAlwaysCopy::fake(),
        &mut FakeAlwaysCopy::fake(),
        vcs_mem::Checks {
            at_retire: true,
            ..vcs_mem::Checks::default()
        },
    )
    .unwrap();
    assert!(report.agrees(), "{:#?}", report.divergences);
    // 13 submissions, 6 frames of 2 retires, 6 settles + 6 CPU reads + 6 more settles,
    // and 12 whole-memory checks.
    assert!(report.compared >= 24 + 12, "{report:?}");
}

/// A `mem` that never lands GPU writes: retire and settle do nothing.
struct NeverLands(FakeAlwaysCopy);

impl Mem for NeverLands {
    fn reserve(&mut self, span: Span) -> Result<(), MemError> {
        self.0.reserve(span)
    }
    fn release(&mut self, span: Span) -> Result<(), MemError> {
        self.0.release(span)
    }
    fn section_created(&mut self, section: SectionId, bytes: u64) -> Result<(), MemError> {
        self.0.section_created(section, bytes)
    }
    fn section_gone(&mut self, section: SectionId) -> Result<(), MemError> {
        self.0.section_gone(section)
    }
    fn map_pages(&mut self, at: u64, pages: &[u64], prot: Protection) -> Result<(), MemError> {
        self.0.map_pages(at, pages, prot)
    }
    fn pages_freed(&mut self, pages: &[u64]) -> Result<(), MemError> {
        self.0.pages_freed(pages)
    }
    fn map_view(
        &mut self,
        span: Span,
        section: SectionId,
        offset: u64,
        prot: Protection,
    ) -> Result<(), MemError> {
        self.0.map_view(span, section, offset, prot)
    }
    fn unmap(&mut self, span: Span) -> Result<(), MemError> {
        self.0.unmap(span)
    }
    fn protect(&mut self, span: Span, prot: Protection) -> Result<(), MemError> {
        self.0.protect(span, prot)
    }
    fn allocate(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        self.0.allocate(span, attrs)
    }
    fn set_attrs(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        self.0.set_attrs(span, attrs)
    }
    fn free(&mut self, span: Span) -> Result<(), MemError> {
        self.0.free(span)
    }
    fn kernel_write_begin(&mut self, span: Span) -> Result<KernelWrite, MemError> {
        self.0.kernel_write_begin(span)
    }
    fn kernel_write_end(&mut self, write: KernelWrite) -> Result<(), MemError> {
        self.0.kernel_write_end(write)
    }
    fn kernel_wrote(&mut self, span: Span) -> Result<(), MemError> {
        self.0.kernel_wrote(span)
    }
    fn kernel_wrote_phys(&mut self, phys: PhysSpan) -> Result<(), MemError> {
        self.0.kernel_wrote_phys(phys)
    }
    fn lock(&mut self, span: Span) -> Result<LockId, MemError> {
        self.0.lock(span)
    }
    fn unlock(&mut self, lock: LockId) -> Result<(), MemError> {
        self.0.unlock(lock)
    }
    fn submit(&mut self, submission: &Submission) -> Result<(), MemError> {
        self.0.submit(submission)
    }
    fn retire(&mut self, _fence: Fence) -> Result<(), MemError> {
        Ok(())
    }
    fn settle(&mut self, _span: Span) -> Result<(), MemError> {
        Ok(())
    }
    fn counters(&self) -> ClassCounters {
        self.0.counters()
    }
}

impl Harness for NeverLands {
    fn cpu_write(&mut self, span: Span, seed: u64) -> Result<(), MemError> {
        self.0.cpu_write(span, seed)
    }
    fn phys_write(&mut self, phys: PhysSpan, seed: u64) {
        self.0.phys_write(phys, seed);
    }
    fn cpu_digest(&mut self, span: Span) -> Result<u64, MemError> {
        self.0.cpu_digest(span)
    }
    fn card_digests(&self) -> &[(Fence, u64)] {
        self.0.card_digests()
    }
}

#[test]
fn the_replay_catches_a_mem_that_never_lands() {
    let bytes = record();
    let mut broken = NeverLands(FakeAlwaysCopy::fake());
    let report = replay(
        TraceReader::new(bytes.as_slice()).unwrap(),
        &mut broken,
        &mut FakeAlwaysCopy::fake(),
    )
    .unwrap();
    assert!(!report.agrees());
    assert!(
        report
            .divergences
            .iter()
            .any(|d| d.what.contains("after settle")),
        "{:#?}",
        report.divergences
    );
}
