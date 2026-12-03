//! Lists built by the front, run through `vcs-graph`'s runner on `vcs-gpu-back`'s fake
//! host (which checks every barrier, every state a command uses and every race between
//! queues), with the front's encoder: works recorded in order, and what they read, write
//! and write unnamed reaching `mem`.

use std::sync::Arc;
use std::time::Duration;

use vcs_gpu_back::fake::{FakeBridge, FakeHost};
use vcs_gpu_back::{Backend, BackendConfig, BarrierModel, Recorder, ResKind};
use vcs_gpu_front::fake::FakeCommands;
use vcs_gpu_front::stream::{self, Bind, Call, PipelineId, RootSigId, RootValue, TargetView};
use vcs_gpu_front::{FakeObjects, FrontEncoder, TableUsage, TableView, build};
use vcs_graph::fake::FakeMemory;
use vcs_graph::{Config, FenceId, Frame, Queue, ResourceId, Runner, State, Subresource};
use vcs_mem::Span;

type FrontRunner = Runner<
    Recorder<FakeHost, FrontEncoder<FakeCommands>>,
    Backend<FakeHost, FakeBridge>,
    FakeMemory,
>;

const RT: u32 = 1;
const OUT: u32 = 2;
const COPY: u32 = 3;
const FLAG: u64 = 0x1000;

fn span(start: u64, len: u64) -> Span {
    Span::new(start, start + len)
}

fn objects() -> FakeObjects {
    let o = FakeObjects::new();
    o.resource(RT, span(0x10_0000, 0x1_0000), ResKind::Texture, 1)
        .resource(OUT, span(0x20_0000, 0x1000), ResKind::Buffer, 1)
        .resource(COPY, span(0x30_0000, 0x1000), ResKind::Buffer, 1)
        .table(
            1,
            0xD000_0000,
            vec![TableView {
                usage: TableUsage::Srv,
                target: Some(Subresource::new(RT, 0)),
                span: Some(span(0x10_0000, 0x1_0000)),
                counter: None,
            }],
        );
    o
}

fn s(calls: &[Call]) -> Vec<u32> {
    let mut out = Vec::new();
    for c in calls {
        stream::put(&mut out, c);
    }
    out
}

/// Graphics clears and draws a target, then writes a label; compute waits for it, reads
/// the target through a table and writes a buffer through a root view; the copy queue
/// waits on compute's fence and copies the buffer.
fn frame(o: &FakeObjects) -> Frame {
    let view = TargetView {
        sub: Subresource::new(RT, 0),
        format: 28,
    };
    let gfx = build(
        &s(&[
            Call::ClearTarget {
                view,
                color: [0.0; 4],
            },
            Call::SetRootSignature {
                bind: Bind::Graphics,
                root: RootSigId(1),
            },
            Call::SetPipeline(PipelineId(1)),
            Call::SetTargets {
                colors: vec![view],
                depth: None,
            },
            Call::Draw {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            Call::WriteBottom {
                addr: FLAG,
                value: 1,
                wide: false,
                flush: 0,
                flags: 0,
            },
        ]),
        o,
    );
    let compute = build(
        &s(&[
            Call::Wait32 {
                addr: FLAG,
                compare: 3,
                reference: 1,
                mask: !0,
                flags: 0,
            },
            Call::SetRootSignature {
                bind: Bind::Compute,
                root: RootSigId(2),
            },
            Call::SetPipeline(PipelineId(2)),
            Call::SetRoot {
                bind: Bind::Compute,
                slot: 0,
                value: RootValue::Uav(0x20_0000),
            },
            Call::SetRoot {
                bind: Bind::Compute,
                slot: 1,
                value: RootValue::Table(0xD000_0000),
            },
            Call::Dispatch { x: 8, y: 1, z: 1 },
            Call::WriteBottom {
                addr: FLAG,
                value: 0,
                wide: false,
                flush: 0,
                flags: 0,
            },
        ]),
        o,
    );
    let copy = build(
        &s(&[Call::CopyBuffer {
            dst: ResourceId(COPY),
            dst_offset: 0,
            src: ResourceId(OUT),
            src_offset: 0,
            bytes: 0x100,
        }]),
        o,
    );
    for b in [&gfx, &compute, &copy] {
        assert_eq!(b.counters.unknown_calls + u32::from(b.counters.damaged), 0);
    }
    let mut f = Frame::new();
    f.execute(Queue::GRAPHICS, &[gfx.list])
        .execute(Queue::COMPUTE, &[compute.list])
        .signal(Queue::COMPUTE, FenceId(1), 1)
        .wait_fence(Queue::COPY, FenceId(1), 1)
        .execute(Queue::COPY, &[copy.list]);
    f
}

struct World {
    runner: FrontRunner,
    host: Arc<FakeHost>,
    bridge: Arc<FakeBridge>,
}

fn world(model: BarrierModel, commands: FakeCommands) -> World {
    let host = Arc::new(FakeHost::new(model));
    let memory = Arc::new(FakeMemory::default());
    let bridge = Arc::new(FakeBridge::new(Arc::clone(&memory)));
    let backend = Backend::new(Arc::clone(&host), Arc::clone(&bridge), BackendConfig::default());
    let mut runner = Runner::new(
        Arc::new(Recorder::new(Arc::clone(&host), FrontEncoder::new(commands))),
        backend,
        memory,
        Config {
            workers: 3,
            watchdog: Duration::from_secs(2),
            hang: Some(Duration::from_secs(20)),
            label_fence: false,
        },
    );
    for (r, kind) in [(RT, ResKind::Texture), (OUT, ResKind::Buffer), (COPY, ResKind::Buffer)] {
        runner.declare(ResourceId(r), 1, State::COMMON);
        host.declare(ResourceId(r), 1, State::COMMON, kind);
    }
    World {
        runner,
        host,
        bridge,
    }
}

fn run(w: &mut World, frames: usize) {
    let o = objects();
    let f = frame(&o);
    for _ in 0..frames {
        let report = w.runner.run_frame(&f);
        assert!(report.stuck.is_none(), "the label met the wait");
        assert_eq!(report.counters.held_waits, 0);
        w.runner.queues_mut().flush_all();
    }
    let lander = w.runner.queues().lander();
    assert!(lander.wait_landed(lander.last(), Duration::from_secs(10)));
    let errors = w.host.errors();
    assert!(errors.is_empty(), "{errors:#?}");
    assert!(w.host.idle());
    assert_eq!(w.runner.queues().counters().errors, 0);
}

#[test]
fn built_lists_run_on_every_queue_with_the_graph_s_transitions() {
    for model in [BarrierModel::Enhanced, BarrierModel::Legacy] {
        let mut w = world(model, FakeCommands::default());
        run(&mut w, 3);
        let enc = w.runner.translator().encoder();
        let c = enc.counters();
        assert_eq!((c.recorded, c.skipped, c.damaged), (12, 0, 0), "{model:?}");
        let ops = enc.commands().ops();
        let draws = ops.iter().filter(|o| matches!(o, Call::Draw { .. })).count();
        assert_eq!(draws, 3);
    }
}

#[test]
fn reads_writes_and_unnamed_writes_reach_mem() {
    let mut w = world(BarrierModel::Enhanced, FakeCommands::default());
    run(&mut w, 1);
    let submitted = w.bridge.submitted.lock().unwrap();
    let all = |f: fn(&vcs_gpu_back::MemUse) -> &Vec<Span>| -> Vec<Span> {
        submitted.iter().flat_map(|s| f(&s.1).clone()).collect()
    };
    let reads = all(|m| &m.reads);
    let writes = all(|m| &m.writes);
    let unnamed = all(|m| &m.unnamed);
    assert!(reads.contains(&span(0x10_0000, 0x1_0000)), "the target read through the table");
    assert!(
        !writes.contains(&span(0x10_0000, 0x1_0000)),
        "the texture target is drawn and cleared in its host copy, not in title memory"
    );
    assert!(writes.contains(&span(0x30_0000, 0x100)), "the copy's destination");
    assert_eq!(unnamed, vec![span(0x20_0000, 0x1000)], "the root read-write view, unnamed");
}

/// The buffers a work's descriptor tables show are read: they reach `mem` with its
/// submission, as the bytes its words name do.
#[test]
fn what_descriptor_tables_show_reaches_mem_as_reads() {
    let commands = FakeCommands {
        table_reads: Some(|w| if w.bind.is_some() { vec![Span::new(0x7000_0000, 0x7000_0100)] } else { Vec::new() }),
        ..FakeCommands::default()
    };
    let mut w = world(BarrierModel::Enhanced, commands);
    run(&mut w, 1);
    let submitted = w.bridge.submitted.lock().unwrap();
    assert!(
        submitted.iter().any(|s| s.1.reads.contains(&Span::new(0x7000_0000, 0x7000_0100))),
        "the table's buffer is read"
    );
}

/// What a work's programs write through its descriptor tables reaches `mem` as unnamed
/// writes (landed in full), read too (its bytes around the writes keep the title's).
#[test]
fn what_programs_write_through_tables_reaches_mem_as_unnamed_writes() {
    let commands = FakeCommands {
        table_writes: Some(|w| if w.bind.is_some() { vec![Span::new(0x7100_0000, 0x7100_0200)] } else { Vec::new() }),
        ..FakeCommands::default()
    };
    let mut w = world(BarrierModel::Enhanced, commands);
    run(&mut w, 1);
    let submitted = w.bridge.submitted.lock().unwrap();
    let s = Span::new(0x7100_0000, 0x7100_0200);
    assert!(submitted.iter().any(|x| x.1.unnamed.contains(&s) && x.1.reads.contains(&s)));
}

/// A program that reaches title memory by address (the structure builder) keeps on the
/// card what it writes through its root read-write views, but for its dispatches of a
/// structure's size, whose small buffer lands; another program's writes land.
#[test]
fn a_builders_root_writes_stay_on_the_card_but_its_size_outputs() {
    use vcs_gpu_front::encode::{KEPT_ON_CARD, is_size_output, landed_unnamed};
    let large = Span::new(0x100_0000, 0x100_0000 + KEPT_ON_CARD + 1);
    let small = Span::new(0x200_0000, 0x200_0000 + 8);
    let other = Span::new(0x300_0000, 0x300_0000 + (1 << 20));
    let roots = [large.start, small.start];
    assert_eq!(landed_unnamed(&[large, small, other], &roots, 0), vec![other], "a structure's build: none of its root writes");
    assert_eq!(landed_unnamed(&[large, small, other], &roots, KEPT_ON_CARD), vec![small, other], "a size output: the small buffer");
    assert_eq!(landed_unnamed(&[large], &[], 0), vec![large], "another program's land");
    // The size output: one group, the structure's address then 1..=3 as constants.
    assert!(is_size_output([1, 1, 1], &[&[0x1234_5000, 0x5, 1, 0]]));
    assert!(!is_size_output([4, 1, 1], &[&[0x1234_5000, 0x5, 1, 0]]), "more than one group");
    assert!(!is_size_output([1, 1, 1], &[&[0x1234_5000, 0x5, 7]]), "not what a size output stores");
    assert!(!is_size_output([1, 1, 1], &[&[0x1234_5000, 0x40, 1]]), "not a title address");
    // Through the encoder: the run's dispatch keeps its root read-write view on the card.
    let commands = FakeCommands {
        kept_on_card: Some(|w| {
            use vcs_gpu_front::fake::Kept;
            if w.bind.is_some() { Kept { by_address: true, roots: vec![0x20_0000], limit: 0 } } else { Kept::default() }
        }),
        ..FakeCommands::default()
    };
    let mut w = world(BarrierModel::Enhanced, commands);
    run(&mut w, 1);
    let submitted = w.bridge.submitted.lock().unwrap();
    assert!(submitted.iter().all(|s| !s.1.unnamed.contains(&span(0x20_0000, 0x1000))), "kept on the card");
}

/// Works that pick buffers from the whole view heap read every buffer view it holds:
/// declared once a segment, however many such works it has.
#[test]
fn the_whole_heaps_buffers_are_declared_once_a_segment() {
    use vcs_gpu_front::fake::HEAP_SPANS;
    let commands = FakeCommands { whole_heap: Some(|_| true), ..FakeCommands::default() };
    let mut w = world(BarrierModel::Enhanced, commands);
    run(&mut w, 1);
    let submitted = w.bridge.submitted.lock().unwrap();
    let with: Vec<_> = submitted.iter().filter(|s| s.1.reads.contains(&HEAP_SPANS[0])).collect();
    assert!(!with.is_empty(), "declared");
    for s in with {
        let n = s.1.reads.iter().filter(|r| **r == HEAP_SPANS[0]).count();
        assert_eq!(n, 1, "once a segment");
        assert!(s.1.reads.contains(&HEAP_SPANS[1]));
    }
}

#[test]
fn a_work_the_host_cannot_record_declares_its_reads_only() {
    let commands = FakeCommands {
        refuse: Some(|c| matches!(c, Call::Dispatch { .. })),
        ..FakeCommands::default()
    };
    let mut w = world(BarrierModel::Enhanced, commands);
    run(&mut w, 1);
    assert_eq!(w.runner.translator().encoder().counters().skipped, 1);
    let submitted = w.bridge.submitted.lock().unwrap();
    assert!(submitted.iter().all(|s| s.1.unnamed.is_empty()), "nothing written unnamed");
    assert!(
        submitted.iter().any(|s| s.1.reads.contains(&span(0x20_0000, 0x1000))),
        "its reads still staged"
    );
}
