//! Frames run on the fake backend: order across queues, stitches, CPU-path
//! waits, presents, counters.

mod common;

use std::collections::HashSet;
use std::time::Duration;

use common::{check_card, check_order, label, list, runner, runner_cpu, runner_with, wait, work};
use vcs_graph::fake::{FakeBuffer, FakeTranslator, Op};
use vcs_graph::{
    Barrier, Compare, Frame, NodeKind, Placement, Plane, Queue, Rect, ResourceId, Scaling, State,
    Subresource, Target, WaitMemory, WaitResolution, Width, WriteLabel,
};

const A: u64 = 0x2000;
const DEPTH: Subresource = Subresource {
    resource: ResourceId(1),
    index: 0,
};

fn plane(resource: u32) -> Plane {
    Plane {
        sub: Subresource::new(resource, 0),
        source: Rect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        },
        placement: Placement::FULL,
        scaling: Scaling::Default,
        token: 1,
    }
}

/// Graphics writes depth, then a label; compute waits for the label and
/// reads depth. Compute is submitted first.
fn depth_then_lighting() -> Frame {
    let mut f = Frame::new();
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::GreaterEqual, 1)),
            work(&[(DEPTH, State::SHADER_RESOURCE)]),
        ])],
    );
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![
            work(&[(DEPTH, State::DEPTH_WRITE)]),
            label(WriteLabel::set(A, Width::W32, 1)),
        ])],
    );
    f
}

#[test]
fn order_across_queues_follows_the_label() {
    for seed in 1..20 {
        let (mut r, _) = runner(seed, 2, 500);
        r.declare(ResourceId(1), 1, State::COMMON);
        r.queues_mut().declare(ResourceId(1), 1, State::COMMON);
        let report = r.run_frame(&depth_then_lighting());
        check_order(&report);
        check_card(&r);
        assert_eq!(report.counters.waits_edge, 1);
        assert_eq!(report.counters.waits_cpu, 0);
        // Compute waits for graphics' progress on the card.
        assert!(r.queues().calls.iter().any(|(q, op)| *q == Queue::COMPUTE
            && matches!(op, Op::WaitProgress(on, _) if *on == Queue::GRAPHICS)));
    }
}

#[test]
fn stitches_change_state_across_queues() {
    let (mut r, _) = runner(3, 2, 500);
    r.declare(ResourceId(1), 1, State::COMMON);
    r.queues_mut().declare(ResourceId(1), 1, State::COMMON);
    let report = r.run_frame(&depth_then_lighting());
    check_card(&r);
    let stitches: Vec<(Queue, Vec<Barrier>)> = r
        .queues()
        .calls
        .iter()
        .filter_map(|(q, op)| match op {
            Op::Execute { stitch, .. } if !stitch.is_empty() => Some((*q, stitch.clone())),
            _ => None,
        })
        .collect();
    let b = |before, after| Barrier {
        target: Target::Sub(DEPTH),
        before,
        after,
    };
    assert_eq!(
        stitches,
        [
            (Queue::GRAPHICS, vec![b(State::COMMON, State::DEPTH_WRITE)]),
            (
                Queue::COMPUTE,
                vec![b(State::DEPTH_WRITE, State::SHADER_RESOURCE)]
            ),
        ]
    );
    assert_eq!(report.counters.stitches, 2);
    assert_eq!(r.tracker().state(DEPTH), State::SHADER_RESOURCE);
}

#[test]
fn stitches_across_segments_of_one_queue_and_whole_resources() {
    let tex = ResourceId(2);
    let s0 = Subresource {
        resource: tex,
        index: 0,
    };
    let s1 = Subresource {
        resource: tex,
        index: 1,
    };
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![
            work(&[(s0, State::RENDER_TARGET), (s1, State::RENDER_TARGET)]),
            // Inside the segment: s0 read after written.
            work(&[(s0, State::SHADER_RESOURCE)]),
            wait(WaitMemory::new(A, Width::W32, Compare::Always, 0)),
            work(&[(s0, State::UNORDERED_ACCESS), (s1, State::UNORDERED_ACCESS)]),
        ])],
    );
    let (mut r, _) = runner(5, 2, 500);
    r.declare(tex, 2, State::COMMON);
    r.queues_mut().declare(tex, 2, State::COMMON);
    let report = r.run_frame(&f);
    check_order(&report);
    check_card(&r);
    let stitches: Vec<Vec<Barrier>> = r
        .queues()
        .calls
        .iter()
        .filter_map(|(_, op)| match op {
            Op::Execute { stitch, .. } => Some(stitch.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        stitches[0],
        [Barrier {
            target: Target::Whole(tex),
            before: State::COMMON,
            after: State::RENDER_TARGET
        }]
    );
    // s0 and s1 come from different states: no whole-resource barrier.
    assert_eq!(
        stitches[1],
        [
            Barrier {
                target: Target::Sub(s0),
                before: State::SHADER_RESOURCE,
                after: State::UNORDERED_ACCESS
            },
            Barrier {
                target: Target::Sub(s1),
                before: State::RENDER_TARGET,
                after: State::UNORDERED_ACCESS
            },
        ]
    );
    assert_eq!(report.counters.internal_barriers, 1);
    assert_eq!(report.counters.segments, 2);
    // `Always` is met before anything.
    assert_eq!(report.counters.waits_met, 1);
}

#[test]
fn cpu_path_wait_holds_its_queue_until_the_value_lands() {
    // Graphics and copy both write A, in no order: the compute wait goes
    // the CPU path and is met when graphics' label lands.
    let mut f = Frame::new();
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 7)),
            work(&[(DEPTH, State::SHADER_RESOURCE)]),
        ])],
    );
    f.execute(
        Queue::COPY,
        &[list(vec![
            work(&[]),
            label(WriteLabel::set(A, Width::W32, 3)),
        ])],
    );
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![
            work(&[(DEPTH, State::DEPTH_WRITE)]),
            label(WriteLabel::set(A, Width::W32, 7)),
        ])],
    );
    for seed in 1..10 {
        let (mut r, memory) = runner(seed, 2, 2_000);
        r.declare(ResourceId(1), 1, State::COMMON);
        r.queues_mut().declare(ResourceId(1), 1, State::COMMON);
        let report = r.run_frame(&f);
        check_order(&report);
        check_card(&r);
        assert_eq!(report.counters.waits_cpu, 1);
        assert!(report.stuck.is_none());
        assert_eq!(memory.pending(), 0);
        // The lighting segment went after graphics' label was submitted.
        let pos = |pred: &dyn Fn(&NodeKind) -> bool| {
            report
                .order
                .iter()
                .position(|&n| pred(&report.graph.node(n).kind))
                .unwrap()
        };
        let lit = pos(
            &|k| matches!(k, NodeKind::Segment { id, .. } if id.submission == 0 && id.part == 1),
        );
        let lab = pos(&|k| matches!(k, NodeKind::Label(l) if l.value == 7));
        assert!(lab < lit);
    }
}

#[test]
fn a_wait_nothing_meets_stays_held_and_is_reported_never_let_go() {
    let mut f = Frame::new();
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 99)),
            work(&[(DEPTH, State::SHADER_RESOURCE)]),
        ])],
    );
    f.execute(Queue::GRAPHICS, &[list(vec![work(&[])])]);
    let (mut r, memory) = runner(1, 1, 20);
    memory.cpu_write(A, 1);
    let report = r.run_frame(&f);
    assert_eq!(report.counters.waits_cpu, 1);
    assert_eq!(report.counters.held_waits, 1);
    assert!(report.counters.watchdog_fires >= 1, "{:?}", report.counters);
    // Graphics went; compute stands at its wait, with what memory holds.
    let stuck = report.stuck.expect("reported stuck");
    assert_eq!(stuck.held.len(), 1);
    let h = &stuck.held[0];
    assert_eq!(h.queue, Queue::COMPUTE);
    assert_eq!(h.wait.map(|w| w.reference), Some(99));
    assert_eq!(h.value, Some(1));
    assert!(stuck.to_string().contains("memory 0x1"), "{stuck}");
    // The segment behind the wait never went: no data read before it is
    // ready.
    assert!(!r.queues().calls.iter().any(|(q, _)| *q == Queue::COMPUTE));
    // More time changes nothing.
    assert!(!r.pump(Duration::from_millis(30)));
    assert!(!r.queues().calls.iter().any(|(q, _)| *q == Queue::COMPUTE));
    // The CPU writes the value: the queue moves on.
    memory.cpu_write(A, 99);
    assert!(r.finish(Some(Duration::from_secs(5))));
    assert!(r.queues().calls.iter().any(|(q, _)| *q == Queue::COMPUTE));
    check_card(&r);
}

#[test]
fn a_cpu_write_meets_a_cpu_path_wait() {
    let mut f = Frame::new();
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::bits_set(A, Width::W32, 0x8)),
            work(&[]),
        ])],
    );
    let (mut r, memory) = runner(1, 1, 5_000);
    memory.cpu_write(A, 0x8 | 0x1);
    let report = r.run_frame(&f);
    assert_eq!(report.counters.waits_cpu, 1);
    assert!(report.stuck.is_none());
}

#[test]
fn labels_carry_over_to_the_next_frame() {
    let (mut r, _) = runner(2, 2, 500);
    let mut f1 = Frame::new();
    f1.execute(
        Queue::GRAPHICS,
        &[list(vec![
            work(&[]),
            label(WriteLabel::set(A, Width::W32, 4)),
        ])],
    );
    r.run_frame(&f1);
    let mut f2 = Frame::new();
    f2.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 4)),
            work(&[]),
        ])],
    );
    let report = r.run_frame(&f2);
    let WaitResolution::Met { prior: Some(m) } = (match report.graph.nodes()[0].kind {
        NodeKind::WaitMemory { resolution, .. } => resolution,
        _ => unreachable!(),
    }) else {
        panic!("expected met by the last frame's label")
    };
    assert_eq!(m.queue, Queue::GRAPHICS);
    // Compute waits for the label's point on graphics.
    assert!(r.queues().calls.iter().any(|(q, op)| *q == Queue::COMPUTE
        && matches!(op, Op::WaitProgress(on, _) if *on == Queue::GRAPHICS)));
    check_card(&r);
}

#[test]
fn present_composes_planes_back_to_front_after_their_writers() {
    let mut f = Frame::new();
    // A present is a queue operation: the title orders the overlay's
    // compute writer before it with a fence, as on the console.
    f.execute(
        Queue::COMPUTE,
        &[list(vec![work(&[(
            Subresource::new(11, 0),
            State::UNORDERED_ACCESS,
        )])])],
    );
    f.signal(Queue::COMPUTE, vcs_graph::FenceId(3), 1);
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![work(&[(
            Subresource::new(10, 0),
            State::RENDER_TARGET,
        )])])],
    );
    f.wait_fence(Queue::GRAPHICS, vcs_graph::FenceId(3), 1);
    f.present(Queue::GRAPHICS, &[plane(10), plane(11)]);
    for seed in 1..10 {
        let (mut r, _) = runner(seed, 3, 500);
        let report = r.run_frame(&f);
        check_order(&report);
        check_card(&r);
        let q = r.queues();
        assert_eq!(
            q.composed,
            [vec![Subresource::new(10, 0), Subresource::new(11, 0)]]
        );
        // The composition reads both planes; the overlay written on compute
        // is waited for.
        let ops: Vec<&Op> = q
            .calls
            .iter()
            .filter(|(qq, _)| *qq == Queue::GRAPHICS)
            .map(|(_, op)| op)
            .collect();
        let compose = ops
            .iter()
            .position(|op| {
                matches!(
                    op,
                    Op::Execute {
                        buffer: FakeBuffer::Compose { .. },
                        ..
                    }
                )
            })
            .unwrap();
        assert!(matches!(ops[compose + 1], Op::Present(p) if p.len() == 2));
        assert!(
            ops[..compose]
                .iter()
                .any(|op| matches!(op, Op::WaitProgress(on, _) if *on == Queue::COMPUTE))
        );
        let Op::Execute { stitch, .. } = ops[compose] else {
            unreachable!()
        };
        assert_eq!(stitch.len(), 2);
    }
}

#[test]
fn segments_are_translated_on_several_workers() {
    let translator = FakeTranslator {
        delay: Duration::from_millis(15),
        ..FakeTranslator::default()
    };
    let (mut r, _) = runner_with(translator, 1, 4, 500, false);
    let lists: Vec<_> = (0..12)
        .map(|i| {
            list(vec![work(&[(
                Subresource::new(100 + i, 0),
                State::RENDER_TARGET,
            )])])
        })
        .collect();
    let mut f = Frame::new();
    f.execute(Queue::GRAPHICS, &lists);
    let report = r.run_frame(&f);
    check_order(&report);
    let threads: HashSet<_> = r
        .translator()
        .log
        .lock()
        .unwrap()
        .iter()
        .map(|(_, t)| *t)
        .collect();
    assert!(threads.len() > 1, "one worker did everything");
    assert!(!threads.contains(&std::thread::current().id()));
    assert_eq!(report.counters.executes, 12);
    // While workers translate, the submitting thread sleeps rather than
    // spinning: most of its time is blocked.
    assert!(report.counters.submit_blocked_ns > report.counters.submit_busy_ns);
}

#[test]
fn counters_add_up() {
    let (mut r, _) = runner(9, 2, 500);
    let report = r.run_frame(&depth_then_lighting());
    let c = report.counters;
    assert_eq!(c.segments, 2);
    assert_eq!(c.labels, 1);
    assert_eq!(c.nodes, 4);
    assert_eq!(c.executes, 2);
    assert_eq!(c.host_waits, 1);
    assert_eq!(c.host_signals, 1);
    assert!(c.submit_busy_ns > 0);
}

#[test]
fn by_default_the_label_wait_goes_the_cpu_path_and_counts_as_evaluable() {
    for seed in 1..10 {
        let (mut r, memory) = runner_cpu(seed, 2, 2_000);
        r.declare(ResourceId(1), 1, State::COMMON);
        r.queues_mut().declare(ResourceId(1), 1, State::COMMON);
        let report = r.run_frame(&depth_then_lighting());
        check_order(&report);
        check_card(&r);
        let c = report.counters;
        assert_eq!(
            (c.waits_cpu, c.waits_evaluable, c.waits_edge, c.held_waits),
            (1, 1, 0, 0)
        );
        assert_eq!(memory.pending(), 0);
        // Lighting went after the depth label was submitted.
        let at = |pred: &dyn Fn(&NodeKind) -> bool| {
            report
                .order
                .iter()
                .position(|&n| pred(&report.graph.node(n).kind))
                .unwrap()
        };
        let lit = at(&|k| matches!(k, NodeKind::Segment { id, .. } if id.part == 1));
        let lab = at(&|k| matches!(k, NodeKind::Label(_)));
        assert!(lab < lit);
    }
}
