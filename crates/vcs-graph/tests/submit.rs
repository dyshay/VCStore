//! Calls taken a few at a time: lists executed before they are closed,
//! the title waiting on the CPU in the middle of a frame, calls the
//! console would refuse, DMA operations with no host path.

mod common;

use std::time::Duration;

use common::{check_card, label, list, runner_cpu, wait, work};
use vcs_graph::fake::{FakeBuffer, Op};
use vcs_graph::{
    CallError, Command, Compare, DmaKind, DmaOp, FenceId, Frame, NodeKind, OpenId, Placement,
    Plane, Queue, QueueKind, Rect, Scaling, Subresource, WaitMemory, Width, WriteLabel,
};

const A: u64 = 0x3000;

/// The submissions of the segments run on `queue`, in the order run.
fn segments_on(r: &common::FakeRunner, queue: Queue) -> Vec<u32> {
    r.queues()
        .calls
        .iter()
        .filter_map(|(q, op)| match op {
            Op::Execute {
                buffer: FakeBuffer::Segment { id, .. },
                ..
            } if *q == queue => Some(id.submission),
            _ => None,
        })
        .collect()
}

#[test]
fn an_open_list_runs_as_it_is_kicked_off_and_holds_the_work_behind_it() {
    for seed in 1..6 {
        let (mut r, memory) = runner_cpu(seed, 2, 2_000);
        let l = OpenId(1);
        let mut f = Frame::new();
        f.execute_open(Queue::GRAPHICS, l);
        // Queued behind the open list (submission 0).
        f.execute(Queue::GRAPHICS, &[list(vec![work(&[])])]);
        r.push(&f).unwrap();
        assert_eq!(r.open_lists(), [(l, Queue::GRAPHICS)]);
        assert!(
            segments_on(&r, Queue::GRAPHICS).is_empty(),
            "held behind the open list"
        );

        // A kickoff (submission 1): its segment and label go at once.
        let mut kick = Frame::new();
        kick.kickoff(
            l,
            list(vec![work(&[]), label(WriteLabel::set(A, Width::W32, 1))]),
        );
        r.push(&kick).unwrap();
        assert_eq!(segments_on(&r, Queue::GRAPHICS), [1]);
        assert_eq!(
            memory.value(A),
            1,
            "the kicked label landed before the close"
        );
        assert!(!r.idle());

        // Another kickoff with a wait the CPU meets later (submission 2).
        let mut kick = Frame::new();
        kick.kickoff(
            l,
            list(vec![
                wait(WaitMemory::new(A, Width::W32, Compare::Equal, 2)),
                work(&[]),
            ]),
        );
        r.push(&kick).unwrap();
        assert_eq!(segments_on(&r, Queue::GRAPHICS), [1]);

        // The close (submission 3): its commands wait behind the held
        // wait, and the work queued behind the list behind them.
        let mut closing = Frame::new();
        closing.close(l, list(vec![work(&[])]));
        r.push(&closing).unwrap();
        assert!(r.open_lists().is_empty());
        assert_eq!(segments_on(&r, Queue::GRAPHICS), [1]);
        memory.cpu_write(A, 2);
        assert!(r.finish(Some(Duration::from_secs(5))));
        assert_eq!(segments_on(&r, Queue::GRAPHICS), [1, 2, 3, 0]);
        check_card(&r);
    }
}

#[test]
fn a_list_opened_and_closed_in_one_push_runs_before_the_work_behind_it() {
    let (mut r, _) = runner_cpu(1, 2, 2_000);
    let l = OpenId(7);
    let mut f = Frame::new();
    f.execute_open(Queue::COMPUTE, l)
        .execute(Queue::COMPUTE, &[list(vec![work(&[])])])
        .kickoff(l, list(vec![work(&[])]))
        .close(l, list(vec![work(&[])]));
    let report = r.run_frame(&f);
    assert!(report.stuck.is_none() && report.refused.is_none());
    // Submissions: the execute 0, the kickoff 1, the close 2.
    assert_eq!(segments_on(&r, Queue::COMPUTE), [1, 2, 0]);
    common::check_order(&report);
}

#[test]
fn a_second_open_list_on_a_queue_waits_for_the_first() {
    let (mut r, _) = runner_cpu(2, 2, 2_000);
    let (l1, l2) = (OpenId(1), OpenId(2));
    let mut f = Frame::new();
    f.execute_open(Queue::GRAPHICS, l1)
        .execute_open(Queue::GRAPHICS, l2)
        .kickoff(l2, list(vec![work(&[])]));
    r.push(&f).unwrap();
    assert!(segments_on(&r, Queue::GRAPHICS).is_empty());
    let mut f = Frame::new();
    f.kickoff(l1, list(vec![work(&[])]));
    r.push(&f).unwrap();
    assert_eq!(segments_on(&r, Queue::GRAPHICS), [1]);
    let mut f = Frame::new();
    f.close(l1, list(vec![]));
    r.push(&f).unwrap();
    // l1 closed: l2's kicked segment goes; l2 still holds what follows.
    assert_eq!(segments_on(&r, Queue::GRAPHICS), [1, 0]);
    let mut f = Frame::new();
    f.execute(Queue::GRAPHICS, &[list(vec![work(&[])])])
        .close(l2, list(vec![work(&[])]));
    r.push(&f).unwrap();
    assert!(r.idle());
    // The close (4) goes before the execute pushed with it (3).
    assert_eq!(segments_on(&r, Queue::GRAPHICS), [1, 0, 4, 3]);
}

#[test]
fn a_push_returns_with_a_wait_held_so_the_cpu_can_wait_mid_frame() {
    let (mut r, memory) = runner_cpu(3, 2, 2_000);
    let mut f = Frame::new();
    f.execute(
        Queue::COMPUTE,
        &[list(vec![
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 5)),
            work(&[]),
        ])],
    )
    .execute(Queue::GRAPHICS, &[list(vec![work(&[])])])
    .signal(Queue::GRAPHICS, FenceId(9), 1);
    let id = r.push(&f).unwrap();
    // Push came back: graphics' work and fence are on the card, so a CPU
    // wait on that fence finishes; compute stands at its wait.
    assert!(
        r.queues()
            .ran
            .iter()
            .any(|(q, op)| *q == Queue::GRAPHICS && *op == Op::SignalFence(FenceId(9), 1, None))
    );
    assert!(segments_on(&r, Queue::COMPUTE).is_empty());
    assert!(!r.idle());
    // The title, having seen the fence, writes the value compute waits for.
    memory.cpu_write(A, 5);
    assert!(r.pump(Duration::from_secs(5)));
    assert_eq!(segments_on(&r, Queue::COMPUTE).len(), 1);
    let report = r.report(id);
    common::check_order(&report);
    check_card(&r);
}

#[test]
fn an_epoch_begins_at_each_push_and_at_each_cpu_wait_met() {
    let (mut r, memory) = runner_cpu(5, 2, 2_000);
    let mut f = Frame::new();
    f.execute(
        Queue::GRAPHICS,
        &[list(vec![
            work(&[]),
            wait(WaitMemory::new(A, Width::W32, Compare::Equal, 5)),
            work(&[]),
        ])],
    );
    r.push(&f).unwrap();
    // The push began one epoch, before anything of it was submitted; the work behind
    // the wait is held.
    assert_eq!(r.queues().epochs, [0]);
    assert_eq!(segments_on(&r, Queue::GRAPHICS).len(), 1);
    // The title writes the value: a new epoch before the work behind the wait.
    memory.cpu_write(A, 5);
    assert!(r.pump(Duration::from_secs(5)));
    let q = r.queues();
    assert_eq!(q.epochs.len(), 2);
    let second = q.epochs[1];
    let behind = q
        .calls
        .iter()
        .rposition(|(_, op)| matches!(op, Op::Execute { .. }))
        .unwrap();
    assert!(second <= behind, "the epoch began before the work behind the wait");
    assert!(
        q.calls[..second]
            .iter()
            .filter(|(_, op)| matches!(op, Op::Execute { .. }))
            .count()
            == 1,
        "and after the work before it"
    );
    // No push and no wait met: no epoch.
    assert!(r.pump(Duration::from_millis(10)));
    assert_eq!(r.queues().epochs.len(), 2);
    assert_eq!(r.take_counters().epochs, 2);
}

fn plane(token: u64) -> Plane {
    Plane {
        sub: Subresource::new(1, 0),
        source: Rect {
            left: 0,
            top: 0,
            right: 8,
            bottom: 8,
        },
        placement: Placement::FULL,
        scaling: Scaling::Default,
        token,
    }
}

#[test]
fn calls_the_console_refuses_are_refused_and_nothing_of_them_runs() {
    let (mut r, _) = runner_cpu(4, 1, 2_000);
    let second = Queue::new(QueueKind::Graphics, 1);
    let mut f = Frame::new();
    f.execute(Queue::COMPUTE, &[list(vec![work(&[])])])
        .execute(second, &[list(vec![work(&[])])]);
    assert_eq!(r.push(&f), Err(CallError::Queue(second)));
    assert!(
        r.queues().calls.is_empty(),
        "nothing of a refused push runs"
    );

    let mut f = Frame::new();
    f.present(Queue::GRAPHICS, &[plane(1), plane(1), plane(1)]);
    assert_eq!(r.push(&f), Err(CallError::Planes(3)));

    let mut f = Frame::new();
    f.execute_for(Queue::COMPUTE, &[list(vec![work(&[])])], 5);
    assert_eq!(r.push(&f), Err(CallError::Token(Queue::COMPUTE)));

    let mut f = Frame::new();
    f.kickoff(OpenId(3), list(vec![work(&[])]));
    assert_eq!(r.push(&f), Err(CallError::NotOpen(OpenId(3))));

    let mut f = Frame::new();
    f.execute_open(Queue::COPY, OpenId(4))
        .execute_open(Queue::COPY, OpenId(4));
    let report = r.run_frame(&f);
    assert_eq!(report.refused, Some(CallError::AlreadyOpen(OpenId(4))));
    assert_eq!(report.counters.refused_calls, 5);
    assert!(r.idle() && r.open_lists().is_empty());
}

#[test]
fn the_frame_token_stays_with_the_segments_of_its_lists() {
    let (mut r, _) = runner_cpu(5, 1, 2_000);
    let mut f = Frame::new();
    f.execute_for(Queue::GRAPHICS, &[list(vec![work(&[])])], 42)
        .execute(Queue::GRAPHICS, &[list(vec![work(&[])])])
        .present(Queue::GRAPHICS, &[plane(42)]);
    let report = r.run_frame(&f);
    let tokens: Vec<Option<u64>> = report
        .graph
        .segments()
        .map(|(n, _)| report.graph.token(n))
        .collect();
    assert_eq!(tokens, [Some(42), None]);
}

#[test]
fn dma_operations_with_no_host_path_are_reported() {
    let (mut r, _) = runner_cpu(6, 1, 2_000);
    let op = |kind| {
        Command::Dma(DmaOp {
            kind,
            src: 0x1000,
            dst: 0x2000,
            bytes: 64,
            value: 0,
        })
    };
    let mut f = Frame::new();
    f.execute(
        Queue::COPY,
        &[list(vec![
            op(DmaKind::Copy),
            op(DmaKind::Fill32),
            op(DmaKind::LzDecompress),
            op(DmaKind::JpegDecode),
        ])],
    );
    let report = r.run_frame(&f);
    assert_eq!(report.counters.unsupported_dma, 2);
    // Still handed to the translator, in its segment.
    assert!(matches!(
        report.graph.nodes()[0].kind,
        NodeKind::Segment { ref range, .. } if range.len() == 4
    ));
}
