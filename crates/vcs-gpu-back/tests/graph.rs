//! The graph's runner on this backend, on the CPU: `vcs-graph`'s fake memory, this
//! crate's fake host checking every barrier, every state a command uses, every list's
//! queue kind and every cross-queue race.

use std::sync::Arc;
use std::time::Duration;

use vcs_gpu_back::fake::{FakeBridge, FakeEncoder, FakeHost};
use vcs_gpu_back::{Backend, BackendConfig, BarrierModel, Host, Recorder, ResKind};
use vcs_graph::fake::FakeMemory;
use vcs_graph::{
    Access, Command, Compare, Config, FenceId, Frame, List, Placement, Plane, Queue, QueueKind,
    Rect, ResourceId, Runner, Scaling, State, Subresource, WaitMemory, Width, WriteLabel,
};

type FakeRunner =
    Runner<Recorder<FakeHost, FakeEncoder>, Backend<FakeHost, FakeBridge>, FakeMemory>;

struct World {
    runner: FakeRunner,
    host: Arc<FakeHost>,
    memory: Arc<FakeMemory>,
    bridge: Arc<FakeBridge>,
}

fn world(model: BarrierModel, batch: bool, stage: u64) -> World {
    world_on(FakeHost::new(model), batch, stage)
}

fn world_on(host: FakeHost, batch: bool, stage: u64) -> World {
    let host = Arc::new(host);
    let memory = Arc::new(FakeMemory::default());
    let mut bridge = FakeBridge::new(Arc::clone(&memory));
    bridge.stage = stage;
    let bridge = Arc::new(bridge);
    let backend = Backend::new(
        Arc::clone(&host),
        Arc::clone(&bridge),
        BackendConfig { batch, period: 2 },
    );
    let runner = Runner::new(
        Arc::new(Recorder::new(Arc::clone(&host), FakeEncoder)),
        backend,
        Arc::clone(&memory),
        Config {
            workers: 3,
            watchdog: Duration::from_secs(2),
            hang: Some(Duration::from_secs(10)),
            label_fence: false,
        },
    );
    World {
        runner,
        host,
        memory,
        bridge,
    }
}

impl World {
    fn declare(&mut self, r: u32, subs: u32, state: State, kind: ResKind) {
        self.runner.declare(ResourceId(r), subs, state);
        self.host.declare(ResourceId(r), subs, state, kind);
    }

    /// Runs `frames` times, then waits for everything to land; the frames that were
    /// left held (never, when the labels meet the waits).
    fn run(&mut self, frame: &Frame, frames: usize) -> u32 {
        let mut held = 0;
        for _ in 0..frames {
            let report = self.runner.run_frame(frame);
            held += u32::from(report.stuck.is_some());
            self.runner.queues_mut().flush_all();
        }
        let lander = self.runner.queues().lander();
        assert!(
            lander.wait_landed(lander.last(), Duration::from_secs(10)),
            "everything lands"
        );
        held
    }

    fn check(&self) {
        let errors = self.host.errors();
        assert!(errors.is_empty(), "{errors:#?}");
        assert!(self.host.idle(), "every queue ran all it was given");
        assert_eq!(self.runner.queues().counters().errors, 0);
    }
}

fn work(accesses: &[(Subresource, State)]) -> Command {
    Command::Work {
        words: vec![0],
        accesses: accesses.iter().map(|&(s, st)| Access::new(s, st)).collect(),
    }
}

fn read_mem(addr: u64, len: u32, accesses: &[(Subresource, State)]) -> Command {
    Command::Work {
        words: vec![1, addr as u32, (addr >> 32) as u32, len],
        accesses: accesses.iter().map(|&(s, st)| Access::new(s, st)).collect(),
    }
}

fn plane(sub: Subresource) -> Plane {
    Plane {
        sub,
        source: Rect {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        },
        placement: Placement::FULL,
        scaling: Scaling::Default,
        token: 0,
    }
}

const RT: Subresource = Subresource::new(1, 0);
const BUF: Subresource = Subresource::new(2, 0);
const OUT: Subresource = Subresource::new(3, 0);
const SHOWN: Subresource = Subresource::new(4, 0);
const FLAG: u64 = 0x1000;
const FENCE_AT: u64 = 0x2000;

/// Graphics draws a render target and writes a label; compute waits on the label, reads
/// the target and writes a buffer; the copy queue waits on compute's title fence and
/// copies the buffer; the copy queue's fence is placed in memory; graphics presents
/// another texture.
fn three_queues() -> Frame {
    let gfx: List = vec![
        work(&[(RT, State::RENDER_TARGET)]),
        Command::WriteLabel(WriteLabel::set(FLAG, Width::W32, 1)),
    ]
    .into();
    let compute: List = vec![
        Command::WaitMemory(WaitMemory::new(FLAG, Width::W32, Compare::Equal, 1)),
        read_mem(
            0x10_0000,
            256,
            &[(RT, State::SHADER_RESOURCE), (BUF, State::UNORDERED_ACCESS)],
        ),
        Command::WriteLabel(WriteLabel::set(FLAG, Width::W32, 0)),
    ]
    .into();
    let copy: List = vec![work(&[(BUF, State::COPY_SOURCE), (OUT, State::COPY_DEST)])].into();
    let mut frame = Frame::new();
    frame
        .execute(Queue::GRAPHICS, &[gfx])
        .execute(Queue::COMPUTE, &[compute])
        .signal(Queue::COMPUTE, FenceId(1), 1)
        .wait_fence(Queue::COPY, FenceId(1), 1)
        .execute(Queue::COPY, &[copy])
        .signal_at(Queue::COPY, FenceId(2), 9, FENCE_AT)
        .present(Queue::GRAPHICS, &[plane(SHOWN)]);
    frame
}

fn run_three_queues(model: BarrierModel, batch: bool) -> World {
    three_queues_in(world(model, batch, 64))
}

fn three_queues_in(mut w: World) -> World {
    w.declare(1, 1, State::RENDER_TARGET, ResKind::Texture);
    w.declare(2, 1, State::COMMON, ResKind::Buffer);
    w.declare(3, 1, State::COMMON, ResKind::Buffer);
    w.declare(4, 1, State::SHADER_RESOURCE, ResKind::Texture);
    let held = w.run(&three_queues(), 4);
    assert_eq!(held, 0, "the labels met the waits");
    w.check();
    assert_eq!(w.memory.value(FENCE_AT), 9, "the fence in memory landed");
    assert_eq!(w.memory.value(FLAG), 0, "the last label landed");
    w
}

#[test]
fn enhanced_barriers_lift_what_compute_cannot_do() {
    let w = run_three_queues(BarrierModel::Enhanced, false);
    let c = w.runner.queues().counters();
    // Each frame: render target -> shader read, which compute cannot name.
    assert_eq!(c.lifts, 4, "{c:?}");
    assert!(c.stitch_barriers > 0);
    assert_eq!(c.presents, 4);
    assert_eq!(
        c.stagings, 4,
        "one staging per frame, before the reading segment"
    );
    assert_eq!(w.host.uploaded(), 4 * 64);
}

/// A staging larger than the host's upload space streams through it: each full list
/// runs, the next one goes on where it stopped, and every byte is copied.
#[test]
fn a_staging_larger_than_the_upload_space_is_copied_in_several_calls() {
    let host = FakeHost::new(BarrierModel::Enhanced).with_upload_ring(24);
    let w = three_queues_in(world_on(host, false, 64));
    let c = w.runner.queues().counters();
    assert_eq!(c.stagings, 4);
    assert_eq!(c.upload_calls, 4 * 3, "64 bytes in lists of 24: three calls each");
    assert_eq!(w.host.uploaded(), 4 * 64, "every byte copied");
    assert_eq!(c.errors, 0);
}

#[test]
fn legacy_barriers_run_every_queue_on_direct_queues() {
    let w = run_three_queues(BarrierModel::Legacy, false);
    assert_eq!(w.runner.queues().counters().lifts, 0);
}

#[test]
fn batching_puts_segments_of_a_queue_in_one_call() {
    for model in [BarrierModel::Enhanced, BarrierModel::Legacy] {
        let w = run_three_queues(model, true);
        assert!(w.runner.queues().counters().executes > 0);
    }
}

#[test]
fn every_submission_reaches_mem_in_order_and_lands_in_order() {
    let w = run_three_queues(BarrierModel::Enhanced, false);
    let submitted = w.bridge.submitted.lock().unwrap();
    let seqs: Vec<u64> = submitted.iter().map(|s| s.0).collect();
    assert!(seqs.windows(2).all(|p| p[1] == p[0] + 1), "{seqs:?}");
    assert!(
        submitted.iter().any(|s| !s.1.reads.is_empty()),
        "the encoder's reads reach mem"
    );
    // Every submission passed once; each queue's in its order (queues pass apart).
    let mut landed = w.bridge.landed.lock().unwrap().clone();
    landed.sort_unstable();
    assert_eq!(landed, seqs);
    assert_eq!(w.runner.queues().lander().landed(), *seqs.last().unwrap());
}

/// Many segments on two compute queues and graphics sharing sub-resources in changing
/// states: no wrong "before", no wrong state at use, no race.
#[test]
fn shared_subresources_across_queues_stay_consistent() {
    let c1 = Queue::new(QueueKind::Compute, 1);
    let states = [
        State::SHADER_RESOURCE,
        State::UNORDERED_ACCESS,
        State::COPY_SOURCE,
        State::SHADER_RESOURCE.combine(State::COPY_SOURCE),
    ];
    for model in [BarrierModel::Enhanced, BarrierModel::Legacy] {
        for batch in [false, true] {
            let mut w = world(model, batch, 0);
            for r in 10..14 {
                w.declare(r, 2, State::COMMON, ResKind::Texture);
            }
            w.declare(20, 1, State::COMMON, ResKind::Buffer);
            let mut frame = Frame::new();
            for k in 0..24usize {
                let r = 10 + (k % 4) as u32;
                let sub = Subresource::new(r, (k / 4 % 2) as u32);
                let st = states[k % states.len()];
                let queue = [Queue::GRAPHICS, Queue::COMPUTE, c1][k % 3];
                let mut cmds = vec![work(&[
                    (sub, st),
                    (Subresource::new(20, 0), State::UNORDERED_ACCESS),
                ])];
                if queue == Queue::GRAPHICS && k % 2 == 0 {
                    cmds.push(work(&[(sub, State::RENDER_TARGET)]));
                }
                frame.execute(queue, &[cmds.into()]);
            }
            frame.present(Queue::GRAPHICS, &[plane(Subresource::new(10, 0))]);
            assert_eq!(w.run(&frame, 3), 0);
            w.check();
        }
    }
}

#[test]
fn pacing_counts_presents_and_frames_pass() {
    let w = run_three_queues(BarrierModel::Enhanced, false);
    let pacing = w.runner.queues().pacing();
    pacing.retire();
    assert_eq!(pacing.frames().presented(), 4);
    assert_eq!(pacing.in_flight(), 0, "every frame passed on the fake card");
    assert!(pacing.wait_slot(Duration::from_millis(10)).unwrap());
    let win = pacing.take_window();
    assert_eq!(win.attempts, 4);
}

/// The deadlock of landing in one order over all queues: compute stands at a title
/// fence the CPU signals only once it has seen graphics' label in memory. The label must
/// land when graphics passes it, while compute (submitted first) still waits.
#[test]
fn a_label_lands_while_an_earlier_queue_waits_for_the_cpu() {
    for batch in [false, true] {
        let mut w = world(BarrierModel::Enhanced, batch, 0);
        let gate = FenceId(5);
        let mut frame = Frame::new();
        frame
            .execute(Queue::COMPUTE, &[vec![work(&[])].into()])
            .wait_fence(Queue::COMPUTE, gate, 1)
            .execute(Queue::COMPUTE, &[vec![work(&[])].into()])
            .execute(
                Queue::GRAPHICS,
                &[vec![
                    work(&[]),
                    Command::WriteLabel(WriteLabel::set(FLAG, Width::W32, 1)),
                ]
                .into()],
            );
        let report = w.runner.run_frame(&frame);
        assert!(report.stuck.is_none(), "every node went to the host");
        w.runner.queues_mut().flush_all();
        // The title's thread: spin on the label, then signal the fence.
        let end = std::time::Instant::now() + Duration::from_secs(5);
        while w.memory.value(FLAG) != 1 {
            assert!(
                std::time::Instant::now() < end,
                "the label never landed: deadlock"
            );
            std::thread::yield_now();
        }
        assert!(!w.host.idle(), "compute still waits for the CPU");
        w.runner.queues_mut().cpu_signal(gate, 1);
        let lander = w.runner.queues().lander();
        assert!(lander.wait_landed(lander.last(), Duration::from_secs(5)));
        w.check();
    }
}

/// One upload stream: a queue standing at a title wait does not hold the copies its next
/// submission staged. They run at once on the upload queue (so another queue reading
/// the same bytes, fresh in `mem`, never runs before them), and each queue waits on the
/// card for its own.
#[test]
fn copies_run_on_one_upload_queue_while_their_queue_waits_for_the_title() {
    for batch in [false, true] {
        let mut w = world(BarrierModel::Enhanced, batch, 64);
        let gate = FenceId(5);
        let mut frame = Frame::new();
        frame
            .wait_fence(Queue::COMPUTE, gate, 1)
            .execute(Queue::COMPUTE, &[vec![read_mem(0x10_0000, 256, &[])].into()])
            .execute(Queue::GRAPHICS, &[vec![read_mem(0x10_0000, 256, &[])].into()]);
        let report = w.runner.run_frame(&frame);
        assert!(report.stuck.is_none(), "every node went to the host");
        w.runner.queues_mut().flush_all();
        assert_eq!(w.host.uploaded(), 2 * 64, "compute's copies are not behind its wait");
        assert!(!w.host.idle(), "compute still waits for the CPU");
        w.runner.queues_mut().cpu_signal(gate, 1);
        let lander = w.runner.queues().lander();
        assert!(lander.wait_landed(lander.last(), Duration::from_secs(5)));
        w.check();
        // The copies ran on a queue of their own, which both title queues waited for.
        let backend = w.runner.queues_mut();
        let gfx = backend.host_queue(Queue::GRAPHICS).unwrap();
        let compute = backend.host_queue(Queue::COMPUTE).unwrap();
        let ran = w.host.ran();
        let uploads: Vec<_> = ran
            .iter()
            .map(|(q, _)| *q)
            .filter(|&q| q != gfx && q != compute)
            .collect();
        assert!(!uploads.is_empty());
        assert!(uploads.iter().all(|&q| q == uploads[0]), "one upload queue: {ran:?}");
        let upload_fence = w.host.queue_fence(uploads[0]);
        for q in [gfx, compute] {
            assert!(
                ran.iter().any(|(x, op)| *x == q && op.starts_with(&format!("wait {upload_fence:?}"))),
                "{q:?} waits for its copies: {ran:?}"
            );
        }
    }
}

/// A submission that staged nothing still waits for the upload stream: `mem` holds bytes
/// fresh from the moment another submission staged them, so a later one on another queue
/// stages nothing for them, and must not run (nor copy out what it writes) before those
/// copies have. Without the wait, a copy that ran between its copies out showed as bytes
/// the card changed, and landed over what the title stored since.
#[test]
fn a_submission_that_staged_nothing_waits_for_the_copies_before_it() {
    for batch in [false, true] {
        let mut w = world(BarrierModel::Enhanced, batch, 64);
        let mut frame = Frame::new();
        // Compute's work is ordered after graphics' (a fence), so graphics has staged its
        // bytes when compute's submissions are made: without it the two queues race and
        // compute may have nothing to wait for yet.
        let after = FenceId(7);
        frame
            .execute(Queue::GRAPHICS, &[vec![read_mem(0x10_0000, 256, &[])].into()])
            .signal(Queue::GRAPHICS, after, 1)
            .wait_fence(Queue::COMPUTE, after, 1)
            .execute(Queue::COMPUTE, &[vec![work(&[])].into()])
            .execute(Queue::COMPUTE, &[vec![work(&[])].into()]);
        let report = w.runner.run_frame(&frame);
        assert!(report.stuck.is_none(), "every node went to the host");
        w.runner.queues_mut().flush_all();
        let lander = w.runner.queues().lander();
        assert!(lander.wait_landed(lander.last(), Duration::from_secs(5)));
        w.check();
        assert_eq!(w.host.uploaded(), 64, "graphics alone staged bytes");
        let backend = w.runner.queues_mut();
        let gfx = backend.host_queue(Queue::GRAPHICS).unwrap();
        let compute = backend.host_queue(Queue::COMPUTE).unwrap();
        let ran = w.host.ran();
        let upload = ran.iter().map(|(q, _)| *q).find(|&q| q != gfx && q != compute).expect("an upload queue");
        let wait = format!("wait {:?}", w.host.queue_fence(upload));
        let waits = ran.iter().filter(|(q, op)| *q == compute && op.starts_with(&wait)).count();
        assert_eq!(waits, 1, "compute waits once for copies it did not stage: {ran:?}");
        // Before any work of its own (waits on other fences may come first).
        let first = ran.iter().position(|(q, op)| *q == compute && !op.starts_with("wait")).unwrap();
        let upload_wait = ran.iter().position(|(q, op)| *q == compute && op.starts_with(&wait)).unwrap();
        assert!(upload_wait < first, "before anything else it runs: {ran:?}");
    }
}

#[test]
fn one_graphics_queue_and_compute_priorities_reach_the_host() {
    use vcs_graph::{QueueDesc, QueueError, QueuePriority};
    let mut w = world(BarrierModel::Enhanced, false, 0);
    let backend = w.runner.queues_mut();
    let second = Queue::new(QueueKind::Graphics, 1);
    assert_eq!(
        backend.declare_queue(QueueDesc::plain(second)),
        Err(QueueError::SecondGraphics)
    );
    assert!(
        backend.host_queue(second).is_err(),
        "never made on the host"
    );
    let fast = Queue::new(QueueKind::Compute, 1);
    backend
        .declare_queue(QueueDesc {
            queue: fast,
            pipe: 1,
            slot: 0,
            priority: QueuePriority::MEDIUM,
        })
        .unwrap();
    let fast = backend.host_queue(fast).unwrap();
    let plain = backend.host_queue(Queue::COMPUTE).unwrap();
    assert_eq!(
        w.host.queue_priority(fast),
        vcs_gpu_back::HostPriority::High
    );
    assert_eq!(
        w.host.queue_priority(plain),
        vcs_gpu_back::HostPriority::Normal
    );
    // The graph refuses calls on a second graphics queue too.
    let mut frame = Frame::new();
    frame.execute(second, &[vec![work(&[])].into()]);
    assert!(w.runner.run_frame(&frame).refused.is_some());
}

#[test]
fn late_labels_use_the_value_in_memory_and_the_hosts_clock_when_they_pass() {
    use vcs_graph::{LabelOp, TimeSource};
    let mut w = world(BarrierModel::Enhanced, false, 0);
    let stamp = FLAG + 8;
    // The CPU wrote the flags word after the list was recorded.
    w.memory.cpu_write(FLAG, 0b001);
    let list: List = vec![
        work(&[]),
        Command::WriteLabel(WriteLabel::with_op(
            FLAG,
            Width::W32,
            LabelOp::SetBits,
            0b100,
        )),
        Command::WriteLabel(WriteLabel::with_op(
            FLAG,
            Width::W32,
            LabelOp::ClearBits,
            0b001,
        )),
        Command::WriteLabel(WriteLabel::with_op(
            stamp,
            Width::W64,
            LabelOp::Timestamp(TimeSource::Gpu),
            0,
        )),
    ]
    .into();
    let mut frame = Frame::new();
    frame.execute(Queue::COMPUTE, &[list]);
    assert_eq!(w.run(&frame, 1), 0);
    w.check();
    assert_eq!(
        w.memory.value(FLAG),
        0b100,
        "set then clear on the value in memory"
    );
    assert!(w.memory.value(stamp) > 0, "a reading of the host's clock");
    assert_eq!(w.runner.queues().counters().late_labels, 3);
}

#[test]
fn dma_operations_with_no_host_path_are_reported_by_the_backend() {
    use vcs_graph::{DmaKind, DmaOp};
    let mut w = world(BarrierModel::Enhanced, false, 0);
    let op = Command::Dma(DmaOp {
        kind: DmaKind::LzDecompress,
        src: 0,
        dst: 0x100,
        bytes: 16,
        value: 0,
    });
    let mut frame = Frame::new();
    frame.execute(Queue::COPY, &[vec![op].into()]);
    let report = w.runner.run_frame(&frame);
    assert_eq!(report.counters.unsupported_dma, 1);
    w.runner.queues_mut().flush_all();
    assert_eq!(w.runner.queues().counters().unsupported_dma, 1);
}

fn write_mem(addr: u64, len: u32) -> Command {
    Command::Work {
        words: vec![2, addr as u32, (addr >> 32) as u32, len],
        accesses: Vec::new(),
    }
}

/// Title memory on the card has one state inside a list: a write is ordered before a
/// later access of the same bytes by a barrier, and only then.
#[test]
fn title_memory_writes_are_ordered_before_later_accesses_of_their_bytes() {
    for model in [BarrierModel::Enhanced, BarrierModel::Legacy] {
        let mut w = world(model, false, 0);
        let list: List = vec![
            write_mem(0x100, 0x100),
            // Overlaps the write: a barrier.
            read_mem(0x180, 4, &[]),
            // Nothing written since: none.
            read_mem(0x900, 4, &[]),
            write_mem(0x900, 4),
            // Other bytes: none.
            read_mem(0x2000, 4, &[]),
            // The write before: a barrier.
            write_mem(0x902, 2),
        ]
        .into();
        let mut frame = Frame::new();
        frame.execute(Queue::GRAPHICS, &[list]);
        assert_eq!(w.run(&frame, 1), 0);
        w.check();
        assert_eq!(w.runner.queues().counters().title_barriers, 2, "{model:?}");
    }
}
