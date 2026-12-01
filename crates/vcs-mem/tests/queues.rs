//! Submissions that finish out of order, as the console's queues do: a label one queue
//! passed lands while a submission made earlier on another queue still runs, and bytes
//! two submissions wrote stay with the later one.

use vcs_mem::classed::{Config, FakeClassMem};
use vcs_mem::{
    Attrs, FakeAlwaysCopy, Fence, GpuAccess, Harness, Label, Mem, MemError, Protection, Span,
    Submission,
};

const BASE: u64 = 0x10_0000;

fn setup<M: Mem>(m: &mut M) {
    let span = Span::new(BASE, BASE + 0x1_0000);
    m.reserve(span).unwrap();
    m.section_created(1, 0x1_0000).unwrap();
    m.map_view(span, 1, 0, Protection::READ_WRITE).unwrap();
    m.set_attrs(
        span,
        Attrs {
            gpu: GpuAccess::ReadWrite,
            ..Attrs::default()
        },
    )
    .unwrap();
}

fn label(fence: u64, at: u64, value: u64) -> Submission {
    Submission {
        fence: Fence(fence),
        reads: Vec::new(),
        writes: Vec::new(),
        labels: vec![Label {
            at,
            bytes: 4,
            value,
        }],
    }
}

fn four(at: u64) -> Span {
    Span::new(at, at + 4)
}

fn out_of_order<M: Mem + Harness>(mem: &mut M) -> u64 {
    setup(mem);
    let (first, second) = (BASE + 0x100, BASE + 0x200);
    // Queue 1 submits first (it will wait for the CPU); queue 2 then writes a label.
    mem.submit(&label(1, first, 7)).unwrap();
    mem.submit(&label(2, second, 9)).unwrap();
    assert!(mem.in_flight(four(first)) && mem.in_flight(four(second)));
    // Queue 2 passed its label: it lands although submission 1 has not finished.
    mem.retire_one(Fence(2)).unwrap();
    assert!(
        !mem.in_flight(four(second)),
        "the label of the queue that passed it landed"
    );
    assert!(
        mem.in_flight(four(first)),
        "the other queue's label waits for its queue"
    );
    mem.retire_one(Fence(1)).unwrap();
    assert!(!mem.in_flight(four(first)));

    // Both write one label; the later one finishes first: the earlier one's bytes
    // never land over it.
    let shared = BASE + 0x300;
    mem.submit(&label(3, shared, 1)).unwrap();
    mem.submit(&label(4, shared, 2)).unwrap();
    mem.retire_one(Fence(4)).unwrap();
    assert!(!mem.in_flight(four(shared)));
    let after_4 = mem.cpu_digest(four(shared)).unwrap();
    mem.retire_one(Fence(3)).unwrap();
    assert_eq!(
        mem.cpu_digest(four(shared)).unwrap(),
        after_4,
        "3 does not land over 4"
    );

    // Settling a range waits for its writers only, not for earlier submissions.
    let other = BASE + 0x400;
    mem.submit(&label(5, first, 3)).unwrap();
    mem.submit(&label(6, other, 4)).unwrap();
    mem.settle(four(other)).unwrap();
    assert!(!mem.in_flight(four(other)));
    assert!(
        mem.in_flight(four(first)),
        "5 is not waited for by a settle of 6's bytes"
    );
    // In-order retire still means everything up to it.
    mem.retire(Fence(6)).unwrap();
    assert!(!mem.in_flight(four(first)));
    assert_eq!(
        mem.retire_one(Fence(7)),
        Err(MemError::FenceNotSubmitted(Fence(7)))
    );
    after_4
}

#[test]
fn labels_land_when_their_own_queue_passes_them() {
    let mut o = FakeAlwaysCopy::fake();
    let mut m = FakeClassMem::fake(Config::default());
    let a = out_of_order(&mut o);
    let b = out_of_order(&mut m);
    assert_eq!(a, b, "the class model lands as the oracle does");
}
