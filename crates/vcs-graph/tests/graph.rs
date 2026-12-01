//! The graph as built: segments, waits and labels, fences.

mod common;

use common::{label, list, wait, work};
use vcs_graph::graph::{KnownValues, NothingKnown};
use vcs_graph::{
    Compare, CpuReason, EdgeKind, FenceId, Frame, Graph, LabelOp, Mark, NodeKind, Queue, State,
    Subresource, TimeSource, WaitEngine, WaitError, WaitMemory, WaitResolution, Width, WriteLabel,
};

const A: u64 = 0x1000;

/// Every address holds zero and only the GPU writes it.
struct Zero;
impl KnownValues for Zero {
    fn known(&self, _: u64, _: Width) -> Option<(u64, Option<Mark>)> {
        Some((0, None))
    }
}

fn rt() -> vcs_graph::Command {
    work(&[(Subresource::new(1, 0), State::RENDER_TARGET)])
}

fn resolution(g: &Graph) -> Vec<WaitResolution> {
    g.nodes()
        .iter()
        .filter_map(|n| match n.kind {
            NodeKind::WaitMemory { resolution, .. } => Some(resolution),
            _ => None,
        })
        .collect()
}

#[test]
fn lists_are_cut_at_waits_and_labels_follow_their_segment() {
    let l = list(vec![
        rt(),
        label(WriteLabel::set(A, Width::W32, 1)),
        rt(),
        wait(WaitMemory::new(A + 8, Width::W32, Compare::Equal, 1)),
        rt(),
        wait(WaitMemory::new(A + 8, Width::W32, Compare::Equal, 2)),
        wait(WaitMemory::new(A + 8, Width::W32, Compare::Equal, 3)),
    ]);
    let mut f = Frame::new();
    f.execute(Queue::GRAPHICS, &[l]);
    let g = Graph::build(&f, 7, &NothingKnown, true);
    let kinds: Vec<&str> = g
        .nodes()
        .iter()
        .map(|n| match n.kind {
            NodeKind::Segment { .. } => "seg",
            NodeKind::Label(_) => "label",
            NodeKind::WaitMemory { .. } => "wait",
            _ => "other",
        })
        .collect();
    // The label moves to the end of its segment; empty parts make no segment.
    assert_eq!(kinds, ["seg", "label", "wait", "seg", "wait", "wait"]);
    let ids: Vec<_> = g
        .segments()
        .map(|(_, id)| (id.submission, id.position, id.part))
        .collect();
    assert_eq!(ids, [(7, 0, 0), (7, 0, 1)]);
    // One queue: a chain.
    assert!(
        g.edges()
            .all(|(a, b, k)| k == EdgeKind::Queue && a.0 + 1 == b.0)
    );
}

#[test]
fn a_list_named_twice_gives_two_sets_of_segments() {
    let l = list(vec![
        rt(),
        wait(WaitMemory::new(A, Width::W32, Compare::Always, 0)),
        rt(),
    ]);
    let mut f = Frame::new();
    f.execute(Queue::GRAPHICS, &[l.clone(), l]);
    let g = Graph::build(&f, 0, &NothingKnown, true);
    let ids: Vec<_> = g.segments().map(|(_, id)| (id.position, id.part)).collect();
    assert_eq!(ids, [(0, 0), (0, 1), (1, 0), (1, 1)]);
}

#[test]
fn a_wait_met_by_a_label_of_another_queue_becomes_an_edge() {
    let mut f = Frame::new();
    // Compute is submitted first and waits for what graphics writes later.
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::GreaterEqual, 2)),
            rt(),
        ])],
    );
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![
            rt(),
            label(WriteLabel::set(A, Width::W32, 1)),
            rt(),
            label(WriteLabel::set(A, Width::W32, 2)),
        ])],
    );
    let g = Graph::build(&f, 0, &Zero, true);
    let WaitResolution::Edge(l) = resolution(&g)[0] else {
        panic!("{:?}", resolution(&g))
    };
    // The second write (value 2) meets it, not the first.
    assert_eq!(g.node(l).write().map(|x| x.value), Some(2));
    assert!(g.edges().any(|(a, _, k)| a == l && k == EdgeKind::Label));
}

#[test]
fn bit_set_and_clear_are_followed_write_by_write() {
    let bit = 0x4;
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![
            rt(),
            label(WriteLabel::with_op(A, Width::W32, LabelOp::Set, 0x3)),
            rt(),
            label(WriteLabel::with_op(A, Width::W32, LabelOp::SetBits, bit)),
            rt(),
            label(WriteLabel::with_op(A, Width::W32, LabelOp::ClearBits, bit)),
        ])],
    );
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::bits_set(A, Width::W32, bit)),
            rt(),
        ])],
    );
    f.execute(
        Queue::COPY,
        &[list(vec![
            wait(WaitMemory::bits_clear(A, Width::W32, 0x1)),
            rt(),
        ])],
    );
    let g = Graph::build(&f, 0, &Zero, true);
    let r = resolution(&g);
    let value_of = |w: WaitResolution| match w {
        WaitResolution::Edge(n) => g.node(n).write().map(|l| (l.op, l.value)),
        _ => None,
    };
    // Bit 2 is first set by the SetBits write.
    assert_eq!(value_of(r[0]), Some((LabelOp::SetBits, bit)));
    // Bit 0 is clear at the start (0): met before any write.
    assert_eq!(r[1], WaitResolution::Met { prior: None });
}

#[test]
fn masked_compare_uses_the_mask_on_memory_only() {
    let w = WaitMemory {
        mask: 0xF0,
        ..WaitMemory::new(A, Width::W32, Compare::Equal, 0x10)
    };
    assert!(w.holds_for(0x1F));
    assert!(!w.holds_for(0x2F));
    let w64 = WaitMemory::new(A, Width::W64, Compare::Greater, 1 << 40);
    assert!(w64.holds_for((1 << 40) + 1));
    // 32-bit waits see the low half only.
    let w32 = WaitMemory::new(A, Width::W32, Compare::Equal, 5);
    assert!(w32.holds_for((7 << 32) | 5));
    for (code, value, reference, holds) in [
        (1, 0, 0, false),
        (2, 1, 2, true),
        (4, 2, 2, true),
        (5, 2, 2, false),
        (6, 1, 2, true),
        (8, 9, 0, true),
    ] {
        assert_eq!(
            Compare::from_code(code).unwrap().holds(value, reference),
            holds,
            "code {code}"
        );
    }
    // Codes outside 1-8 are errors, never a wait taken as met.
    assert_eq!(Compare::from_code(9), Err(WaitError::BadCompare(9)));
    assert_eq!(Compare::from_code(0), Err(WaitError::BadCompare(0)));
    assert_eq!(
        WaitMemory::from_console(A, Width::W32, 0, 1, !0, WaitEngine::MicroEngine),
        Err(WaitError::BadCompare(0))
    );
    // The prefetch parser waits only for greater-or-equal.
    assert_eq!(
        WaitMemory::from_console(A, Width::W32, 3, 1, !0, WaitEngine::PrefetchParser),
        Err(WaitError::PrefetchCompare(Compare::Equal))
    );
    assert_eq!(
        WaitMemory::from_console(A + 4, Width::W64, 7, 1, 0xF, WaitEngine::MicroEngine),
        Err(WaitError::Misaligned(A + 4))
    );
    let w = WaitMemory::from_console(A, Width::W64, 7, 1, 0xF, WaitEngine::PrefetchParser).unwrap();
    assert_eq!(
        (w.mask, w.engine),
        (u64::MAX, WaitEngine::PrefetchParser),
        "64-bit waits have no mask"
    );
}

#[test]
fn waits_the_graph_cannot_follow_go_the_cpu_path() {
    let wait_on = || {
        list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 9)),
            rt(),
        ])
    };
    // Value before the frame unknown.
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![rt(), label(WriteLabel::set(A, Width::W32, 9))])],
    );
    f.execute(Queue::COMPUTE, &[wait_on()]);
    assert_eq!(
        resolution(&Graph::build(&f, 0, &NothingKnown, true)),
        [WaitResolution::Cpu(CpuReason::Unknown)]
    );

    // Two queues write it, in no order.
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![rt(), label(WriteLabel::set(A, Width::W32, 9))])],
    );
    f.execute(
        Queue::COPY,
        &[list(vec![rt(), label(WriteLabel::set(A, Width::W32, 3))])],
    );
    f.execute(Queue::COMPUTE, &[wait_on()]);
    assert_eq!(
        resolution(&Graph::build(&f, 0, &Zero, true)),
        [WaitResolution::Cpu(CpuReason::Unordered)]
    );

    // A timestamp.
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![
            rt(),
            label(WriteLabel::with_op(
                A,
                Width::W32,
                LabelOp::Timestamp(TimeSource::Gpu),
                0,
            )),
        ])],
    );
    f.execute(Queue::COMPUTE, &[wait_on()]);
    assert_eq!(
        resolution(&Graph::build(&f, 0, &Zero, true)),
        [WaitResolution::Cpu(CpuReason::Opaque)]
    );

    // A 64-bit write over the 32-bit value.
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![rt(), label(WriteLabel::set(A, Width::W64, 9))])],
    );
    f.execute(Queue::COMPUTE, &[wait_on()]);
    assert_eq!(
        resolution(&Graph::build(&f, 0, &Zero, true)),
        [WaitResolution::Cpu(CpuReason::Overlap)]
    );

    // Nothing writes 9.
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![rt(), label(WriteLabel::set(A, Width::W32, 8))])],
    );
    f.execute(Queue::COMPUTE, &[wait_on()]);
    assert_eq!(
        resolution(&Graph::build(&f, 0, &Zero, true)),
        [WaitResolution::Cpu(CpuReason::NotMet)]
    );
}

#[test]
fn a_write_after_the_wait_on_its_own_queue_cannot_meet_it() {
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 1)),
            rt(),
            label(WriteLabel::set(A, Width::W32, 1)),
        ])],
    );
    assert_eq!(
        resolution(&Graph::build(&f, 0, &Zero, true)),
        [WaitResolution::Cpu(CpuReason::NotMet)]
    );
}

#[test]
fn fence_waits_follow_the_first_signal_that_meets_them() {
    let f1 = FenceId(1);
    let mut f = Frame::new();
    f.wait_fence(Queue::COMPUTE, f1, 2);
    f.signal(Queue::GRAPHICS, f1, 1);
    f.signal(Queue::GRAPHICS, f1, 2);
    f.wait_fence(Queue::COPY, FenceId(9), 1);
    let g = Graph::build(&f, 0, &NothingKnown, true);
    let fence_edges: Vec<_> = g
        .edges()
        .filter(|e| e.2 == EdgeKind::Fence)
        .map(|e| (e.0.0, e.1.0))
        .collect();
    assert_eq!(fence_edges, [(2, 0)]);
    assert!(matches!(
        g.node(vcs_graph::NodeId(3)).kind,
        NodeKind::WaitFence { signal: None, .. }
    ));
}

#[test]
fn a_fence_with_an_address_is_a_label_too() {
    let mut f = Frame::new();
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W64, Compare::GreaterEqual, 5)),
            rt(),
        ])],
    );
    f.signal_at(Queue::GRAPHICS, FenceId(1), 5, A);
    let g = Graph::build(&f, 0, &Zero, true);
    assert!(matches!(resolution(&g)[0], WaitResolution::Edge(_)));
}

#[test]
fn with_label_fence_off_every_wait_goes_the_cpu_path_and_is_counted() {
    let mut f = Frame::new();
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 1)),
            rt(),
        ])],
    );
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 9)),
            rt(),
        ])],
    );
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![rt(), label(WriteLabel::set(A, Width::W32, 1))])],
    );
    let g = Graph::build(&f, 0, &Zero, false);
    assert_eq!(
        resolution(&g),
        [
            WaitResolution::Cpu(CpuReason::Evaluable),
            WaitResolution::Cpu(CpuReason::NotMet)
        ]
    );
    assert!(g.edges().all(|e| e.2 == EdgeKind::Queue));
    assert!(resolution(&g)[0].evaluable() && !resolution(&g)[1].evaluable());
}
