//! Lists written as call streams (made here from the stream's layout, no captured data)
//! and built into the graph's commands: where the graph cuts them, what each work uses
//! and touches in title memory, labels, waits and console actions.

use vcs_gpu_back::ResKind;
use vcs_gpu_front::indirect::{Argument, Signature};
use vcs_gpu_front::stream::{
    self, Bind, Call, DepthView, IndexBuffer, PipelineId, RootSigId, RootValue, SignatureId,
    TargetView, VertexBuffer,
};
use vcs_gpu_front::{FakeObjects, TableUsage, TableView, Work, build, segment_footprint};
use vcs_graph::graph::NothingKnown;
use vcs_graph::{
    Access, Command, Compare, ConsoleActions, Frame, Graph, LabelOp, LabelTiming, NodeKind, Queue,
    State, Subresource, WaitMemory, Width, WriteLabel,
};
use vcs_mem::Span;

fn stream_of(calls: &[Call]) -> Vec<u32> {
    let mut s = Vec::new();
    for c in calls {
        stream::put(&mut s, c);
    }
    s
}

fn span(start: u64, len: u64) -> Span {
    Span::new(start, start + len)
}

/// A render target (2 sub-resources), a depth target, vertex and index buffers, a
/// constant buffer, a read-write buffer, a texture read through a table.
fn objects() -> FakeObjects {
    let o = FakeObjects::new();
    o.resource(1, span(0x10_0000, 0x1_0000), ResKind::Texture, 2)
        .resource(2, span(0x20_0000, 0x1_0000), ResKind::Texture, 1)
        .resource(3, span(0x30_0000, 0x1000), ResKind::Buffer, 1)
        .resource(4, span(0x31_0000, 0x1000), ResKind::Buffer, 1)
        .resource(5, span(0x40_0000, 0x10_0000), ResKind::Buffer, 1)
        .resource(6, span(0x60_0000, 0x2000), ResKind::Buffer, 1)
        .resource(7, span(0x70_0000, 0x4000), ResKind::Texture, 3)
        .metadata(1, span(0x18_0000, 0x400))
        .table(
            2,
            0xD000_0040,
            vec![
                TableView {
                    usage: TableUsage::Srv,
                    target: Some(Subresource::new(7, 1)),
                    span: Some(span(0x70_0000, 0x4000)),
                    counter: None,
                },
                TableView {
                    usage: TableUsage::Uav,
                    target: None,
                    span: Some(span(0x80_0000, 0x100)),
                    counter: Some(span(0x80_1000, 4)),
                },
            ],
        );
    o
}

fn rt(index: u32) -> TargetView {
    TargetView {
        sub: Subresource::new(1, index),
        format: 28,
    }
}

fn graphics_state() -> Vec<Call> {
    vec![
        Call::SetRootSignature {
            bind: Bind::Graphics,
            root: RootSigId(1),
        },
        Call::SetPipeline(PipelineId(1)),
        Call::SetRoot {
            bind: Bind::Graphics,
            slot: 0,
            value: RootValue::Cbv(0x40_0100),
        },
        Call::SetRoot {
            bind: Bind::Graphics,
            slot: 1,
            value: RootValue::Uav(0x60_1000),
        },
        Call::SetRoot {
            bind: Bind::Graphics,
            slot: 2,
            value: RootValue::Table(0xD000_0040),
        },
        Call::SetVertexBuffers {
            first: 0,
            views: vec![VertexBuffer {
                addr: 0x30_0000,
                bytes: 0x800,
                stride: 16,
            }],
        },
        Call::SetIndexBuffer(Some(IndexBuffer {
            addr: 0x31_0000,
            bytes: 0x600,
            format: 57,
        })),
        Call::SetTargets {
            colors: vec![rt(1)],
            depth: Some(DepthView {
                view: TargetView {
                    sub: Subresource::new(2, 0),
                    format: 0,
                },
                read_only: false,
            }),
        },
    ]
}

fn draw_indexed() -> Call {
    Call::DrawIndexed {
        indices: 36,
        instances: 1,
        first_index: 0,
        base_vertex: 0,
        first_instance: 0,
    }
}

fn works(list: &[Command]) -> Vec<(Work, Vec<Access>)> {
    list.iter()
        .filter_map(|c| match c {
            Command::Work { words, accesses } => Some((Work::read(words).expect("a work"), accesses.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn a_draw_uses_its_targets_inputs_and_views_and_names_what_it_writes() {
    let o = objects();
    let mut calls = graphics_state();
    calls.push(draw_indexed());
    let built = build(&stream_of(&calls), &o);
    assert_eq!(built.counters.works, 1);
    let (w, accesses) = &works(&built.list)[0];
    assert_eq!(w.op, draw_indexed());
    assert_eq!(w.bind, Some(Bind::Graphics));
    assert_eq!(w.state.pipeline, Some(PipelineId(1)));
    let has = |sub: Subresource, st: State| accesses.contains(&Access::new(sub, st));
    assert!(has(Subresource::new(1, 1), State::RENDER_TARGET));
    assert!(!has(Subresource::new(1, 0), State::RENDER_TARGET), "only the bound sub-resource");
    assert!(has(Subresource::new(2, 0), State::DEPTH_WRITE));
    assert!(has(Subresource::new(3, 0), State::SHADER_RESOURCE), "vertex buffer");
    assert!(has(Subresource::new(4, 0), State::SHADER_RESOURCE), "index buffer");
    assert!(has(Subresource::new(5, 0), State::SHADER_RESOURCE), "root constant buffer");
    assert!(has(Subresource::new(6, 0), State::UNORDERED_ACCESS), "root read-write view");
    assert!(has(Subresource::new(7, 1), State::SHADER_RESOURCE), "table entry");

    let m = &w.memory;
    assert!(m.reads.contains(&span(0x30_0000, 0x800)));
    assert!(m.reads.contains(&span(0x31_0000, 0x600)));
    assert!(m.reads.contains(&span(0x40_0100, 64 * 1024)), "a constant buffer reaches 64 KiB at most");
    assert!(m.reads.contains(&span(0x70_0000, 0x4000)));
    assert!(m.writes.is_empty(), "texture targets are drawn in their host copies: {:?}", m.writes);
    for t in [span(0x10_0000, 0x1_0000), span(0x20_0000, 0x1_0000), span(0x18_0000, 0x400)] {
        assert!(!m.reads.contains(&t), "a texture target's title bytes are not copied to the card");
    }
    assert_eq!(
        m.unnamed,
        vec![span(0x60_1000, 0x1000), span(0x80_0000, 0x100), span(0x80_1000, 4)],
        "views picked from a root argument or a table (to their resource's end) and a \
         view's append counter are unnamed"
    );
    assert_eq!(built.counters.unnamed_bytes, 0x1000 + 0x100 + 4);
}

#[test]
fn a_list_is_cut_at_its_waits_and_its_labels_follow_their_work() {
    let o = objects();
    let mut gfx = graphics_state();
    gfx.extend([
        draw_indexed(),
        Call::WriteBottom {
            addr: 0x1000,
            value: 0x1_0000_0001,
            wide: false,
            flush: 0x0080_0000,
            flags: 0,
        },
    ]);
    let compute = vec![
        Call::Wait32 {
            addr: 0x1000,
            compare: 3,
            reference: 1,
            mask: 0xFF,
            flags: 0,
        },
        Call::SetRootSignature {
            bind: Bind::Compute,
            root: RootSigId(2),
        },
        Call::SetPipeline(PipelineId(2)),
        Call::Dispatch { x: 4, y: 1, z: 1 },
        Call::Wait64 {
            addr: 0x1008,
            compare: 7,
            reference: 5,
            flags: 0,
        },
        Call::DispatchX { x: 1, y: 1, z: 1, flags: 1 },
    ];
    let g = build(&stream_of(&gfx), &o);
    let c = build(&stream_of(&compute), &o);
    let label = WriteLabel {
        addr: 0x1000,
        width: Width::W32,
        op: LabelOp::Set,
        value: 1,
        timing: LabelTiming::BottomOfPipe,
        sync: vcs_graph::SyncFlags::INVALIDATE,
    };
    assert!(matches!(g.list[0], Command::Work { .. }));
    assert_eq!(
        g.list[1],
        Command::Barrier {
            actions: ConsoleActions::CACHE_INVALIDATE
        },
        "the write's cache action comes before it"
    );
    assert_eq!(g.list[2], Command::WriteLabel(label), "a 32-bit write keeps the value's low half");
    assert_eq!(
        c.list[0],
        Command::WaitMemory(WaitMemory {
            addr: 0x1000,
            width: Width::W32,
            compare: Compare::Equal,
            reference: 1,
            mask: 0xFF,
            engine: vcs_graph::WaitEngine::MicroEngine,
        })
    );
    assert_eq!(
        c.list[2],
        Command::WaitMemory(WaitMemory::new(0x1008, Width::W64, Compare::GreaterEqual, 5))
    );
    // The second dispatch carries the compute state set before the wait.
    let ws = works(&c.list);
    assert_eq!(ws[1].0.state.pipeline, Some(PipelineId(2)));
    assert_eq!(ws[1].0.state.root_signature(Bind::Compute), Some(RootSigId(2)));

    let mut frame = Frame::new();
    frame
        .execute(Queue::GRAPHICS, std::slice::from_ref(&g.list))
        .execute(Queue::COMPUTE, std::slice::from_ref(&c.list));
    let graph = Graph::build(&frame, 0, &NothingKnown, false);
    assert_eq!(graph.segments().count(), 3, "one graphics segment, two compute parts");
    let labels = graph
        .nodes()
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Label(l) if l == label))
        .count();
    assert_eq!(labels, 1);
}

#[test]
fn clock_writes_name_their_clock_and_each_timing_is_kept() {
    let o = objects();
    let s = stream_of(&[
        Call::WriteBottom {
            addr: 0x2000,
            value: 0,
            wide: true,
            flush: 0,
            flags: stream::WRITE_GPU_TIMESTAMP,
        },
        Call::WriteTop {
            addr: 0x2008,
            value: 0,
            wide: true,
            flags: stream::TOP_SYSTEM_TIMESTAMP,
        },
        Call::WriteTop {
            addr: 0x2010,
            value: 3,
            wide: false,
            flags: 0,
        },
        Call::WriteEndOfStage {
            addr: 0x2014,
            value: 4,
            stage: 1,
        },
        Call::Flush { flags: 0x0000_0800 },
        Call::Flush { flags: 0x0002_0000 },
    ]);
    let b = build(&s, &o);
    let labels: Vec<WriteLabel> = b
        .list
        .iter()
        .filter_map(|c| match c {
            Command::WriteLabel(l) => Some(*l),
            _ => None,
        })
        .collect();
    assert_eq!(labels[0].op, LabelOp::Timestamp(vcs_graph::TimeSource::Gpu));
    assert_eq!(labels[0].width, Width::W64);
    assert_eq!(labels[1].op, LabelOp::Timestamp(vcs_graph::TimeSource::System));
    assert_eq!(labels[1].timing, LabelTiming::TopOfPipe);
    assert_eq!((labels[2].op, labels[2].value), (LabelOp::Set, 3));
    assert_eq!(labels[3].timing, LabelTiming::EndOfStage);
    assert_eq!(
        b.list.last(),
        Some(&Command::Barrier {
            actions: ConsoleActions::CACHE_FLUSH
        }),
        "a write-back is kept; a partial flush (execution order only) is not"
    );
    assert_eq!(b.counters.actions, 1);
    assert_eq!(b.counters.labels, 4);
}

#[test]
fn an_unknown_comparison_is_an_error_and_the_list_stops_on_a_wait_never_met() {
    let b = build(
        &stream_of(&[
            Call::Wait32 {
                addr: 0x1000,
                compare: 0,
                reference: 1,
                mask: !0,
                flags: 0,
            },
            Call::WriteTop {
                addr: 0x2010,
                value: 3,
                wide: false,
                flags: 0,
            },
        ]),
        &objects(),
    );
    assert_eq!(b.counters.bad_waits, 1);
    assert!(b.counters.damaged);
    assert_eq!(b.list.len(), 1, "nothing after the bad wait");
    assert!(matches!(b.list[0], Command::WaitMemory(w) if w.compare == Compare::Never));
}

#[test]
fn waits_carry_their_engine_and_a_prefetch_wait_must_be_greater_or_equal() {
    let wait = |compare, flags| Call::Wait64 {
        addr: 0x1000,
        compare,
        reference: 1,
        flags,
    };
    let b = build(
        &stream_of(&[
            wait(7, vcs_gpu_front::build::WAIT_ENGINE_PFP),
            wait(3, vcs_gpu_front::build::WAIT_ENGINE_CE),
            wait(3, 0),
        ]),
        &objects(),
    );
    let engines: Vec<_> = b
        .list
        .iter()
        .filter_map(|c| match c {
            Command::WaitMemory(w) => Some((w.engine, w.mask)),
            _ => None,
        })
        .collect();
    assert_eq!(
        engines,
        [
            (vcs_graph::WaitEngine::PrefetchParser, u64::MAX),
            (vcs_graph::WaitEngine::ConstantEngine, u64::MAX),
            (vcs_graph::WaitEngine::MicroEngine, u64::MAX),
        ]
    );
    let bad = build(&stream_of(&[wait(3, vcs_gpu_front::build::WAIT_ENGINE_PFP)]), &objects());
    assert_eq!(bad.counters.bad_waits, 1, "the prefetch parser waits for greater-or-equal only");
}

#[test]
fn copies_fills_and_clears_name_their_bytes() {
    let o = objects();
    let s = stream_of(&[
        Call::CopyBuffer {
            dst: vcs_graph::ResourceId(6),
            dst_offset: 0x10,
            src: vcs_graph::ResourceId(3),
            src_offset: 0x20,
            bytes: 0x40,
        },
        Call::CopyResource {
            dst: vcs_graph::ResourceId(7),
            src: vcs_graph::ResourceId(1),
        },
        Call::CopyMemory {
            dst: 0x60_0100,
            src: 0x9000_0000,
            bytes: 0x80,
        },
        Call::FillMemory {
            dst: 0x60_0200,
            bytes: 0x40,
            value: 7,
        },
        Call::ClearTarget {
            view: rt(0),
            color: [0.0; 4],
        },
    ]);
    let b = build(&s, &o);
    let ws = works(&b.list);
    assert_eq!(ws.len(), 5);
    assert_eq!(ws[0].0.memory.reads, vec![span(0x30_0020, 0x40)]);
    assert_eq!(ws[0].0.memory.writes, vec![span(0x60_0010, 0x40)]);
    assert_eq!(
        ws[0].1,
        vec![
            Access::new(Subresource::new(3, 0), State::COPY_SOURCE),
            Access::new(Subresource::new(6, 0), State::COPY_DEST)
        ]
    );
    assert_eq!(ws[1].1.len(), 2 + 3, "a whole-resource copy uses every sub-resource");
    assert_eq!(ws[1].0.memory.writes, vec![span(0x70_0000, 0x4000)]);
    assert_eq!(ws[2].0.memory.reads, vec![span(0x9000_0000, 0x80)]);
    assert_eq!(ws[2].0.memory.writes, vec![span(0x60_0100, 0x80)]);
    assert_eq!(
        ws[2].1,
        vec![Access::new(Subresource::new(6, 0), State::COPY_DEST)],
        "memory no resource holds has no access"
    );
    assert_eq!(ws[3].0.memory.writes, vec![span(0x60_0200, 0x40)]);
    assert_eq!(ws[4].1, vec![Access::new(Subresource::new(1, 0), State::RENDER_TARGET)]);
    assert!(ws[4].0.memory.is_empty(), "a texture target is cleared in its host copy");
    assert!(ws[..4].iter().all(|(w, _)| w.bind.is_none() && w.memory.unnamed.is_empty()));
    let all = segment_footprint(&b.list);
    assert_eq!(all.writes.len(), 4);
}

#[test]
fn indirect_execution_reads_its_records_and_count() {
    let o = objects();
    o.signature(
        1,
        Signature {
            stride: 24,
            args: vec![Argument::Cbv { root: 0 }, Argument::Dispatch],
        },
    )
    .signature(
        2,
        Signature {
            stride: 48,
            args: vec![Argument::PipelineState, Argument::Draw],
        },
    );
    let s = stream_of(&[
        Call::SetRootSignature {
            bind: Bind::Compute,
            root: RootSigId(3),
        },
        Call::ExecuteIndirect {
            signature: SignatureId(1),
            max: 4,
            args: 0x60_0000,
            count: Some(0x60_1F00),
        },
        Call::ExecuteIndirect {
            signature: SignatureId(2),
            max: 1,
            args: 0x60_0000,
            count: None,
        },
        Call::ExecuteIndirect {
            signature: SignatureId(9),
            max: 1,
            args: 0x60_0000,
            count: None,
        },
    ]);
    let b = build(&s, &o);
    let ws = works(&b.list);
    assert_eq!(ws[0].0.bind, Some(Bind::Compute));
    assert_eq!(
        ws[0].0.memory.reads,
        vec![span(0x60_0000, 3 * 24 + 20), span(0x60_1F00, 4)]
    );
    assert!(ws[0].1.contains(&Access::new(Subresource::new(6, 0), State::INDIRECT_ARGUMENT)));
    assert_eq!(ws[1].0.bind, Some(Bind::Graphics));
    assert_eq!(b.counters.refused_indirect, 2, "a pipeline-state argument, an unknown signature");
}

#[test]
fn a_damaged_stream_stops_where_it_is_damaged() {
    let mut s = stream_of(&[Call::Dispatch { x: 1, y: 1, z: 1 }]);
    s.push(u32::from(stream::op::DRAW) | (9 << 16));
    let b = build(&s, &objects());
    assert!(b.counters.damaged);
    assert_eq!(b.list.len(), 1);
}

/// Null root views (address 0, bound where a program does not use the slot) name no
/// memory: before, their guessed reach named `0..64 KiB`, which `mem` does not map, and
/// it refused the whole submission, labels with it.
#[test]
fn null_root_views_name_no_memory() {
    let o = objects();
    let mut calls = graphics_state();
    for (slot, value) in [(0, RootValue::Cbv(0)), (1, RootValue::Uav(0)), (3, RootValue::Srv(0))] {
        calls.push(Call::SetRoot { bind: Bind::Graphics, slot, value });
    }
    calls.push(draw_indexed());
    let built = build(&stream_of(&calls), &o);
    let (w, _) = &works(&built.list)[0];
    let m = &w.memory;
    let at_zero = |s: &Span| s.start < 0x1_0000;
    assert!(!m.reads.iter().any(at_zero), "{:?}", m.reads);
    assert!(!m.unnamed.iter().any(at_zero), "{:?}", m.unnamed);
    assert!(!m.writes.iter().any(at_zero), "{:?}", m.writes);
    assert_eq!(built.counters.null_root_views, 3);
    // The other inputs are named as before.
    assert!(m.reads.contains(&span(0x30_0000, 0x800)));
    assert!(m.reads.contains(&span(0x70_0000, 0x4000)));
}
