//! The synthetic frame: its title-memory layout and the console-style list calls of one
//! frame, shaped like the title's (counts from the reference profiles, no title data).
//!
//! A frame is `lists` command lists: graphics lists with the draws, compute lists with
//! the dispatches, spread over 2-4 compute queues. The title's calls are made in this
//! order: a few graphics lists, then one compute list, and so on. Each compute list
//! starts with a memory wait for a label the graphics list before it writes at its end,
//! and writes a label of its own at its end; from the third graphics batch on, each
//! graphics batch waits for the label of the compute list two batches back. The frame
//! ends with a fence signal whose value lives in title memory, which the title polls
//! before it records a frame `in_flight` frames later.
//!
//! Every draw and dispatch has its own 256-byte constants slice in a ring (the CPU writes
//! it just before recording the call: C→G hot), reads one of 64 descriptor tables (four
//! raw views each; a new table every 8 calls), and draws read one of 64 meshes (vertex
//! and index buffers in title memory); dispatches write one of 64 output blocks through a
//! root read-write view (an unnamed write). A few 256 KiB chunks are rewritten by the CPU
//! each frame and read through the first four tables (uploads).

use vcs_gpu_back::ResKind;
use vcs_gpu_front::stream::{
    self, Bind, Call, IndexBuffer, PipelineId, RootSigId, RootValue, Scissor, TargetView,
    VertexBuffer, Viewport,
};
use vcs_gpu_front::{FakeObjects, TableUsage, TableView};
use vcs_graph::{Queue, QueueKind, Subresource};
use vcs_mem::Span;

/// The render target's resource id.
pub const RT: u32 = 1;
/// The graphics and compute pipelines and root signatures.
pub const GFX: u32 = 1;
pub const COMPUTE: u32 = 2;
/// Root slots: graphics `CBV(b0)`, table; compute `CBV(b0)`, `UAV(u0)`, table.
pub const G_CBV: u32 = 0;
pub const G_TABLE: u32 = 1;
pub const C_CBV: u32 = 0;
pub const C_UAV: u32 = 1;
pub const C_TABLE: u32 = 2;
/// Descriptor tables, views per table, and the title's handle of table 0.
pub const TABLES: u32 = 64;
pub const VIEWS: u32 = 4;
pub const TABLE_HANDLE: u64 = 0xD000_0000;
/// Bytes one table view reaches.
pub const VIEW_BYTES: u64 = 256 << 10;
/// Meshes; each is 48 KiB of vertices (two floats each) and 16 KiB of 16-bit indices.
pub const MESHES: u64 = 64;
pub const MESH_BYTES: u64 = 64 << 10;
pub const VERTEX_BYTES: u64 = 48 << 10;
pub const INDICES: u32 = 8192;
/// Output blocks dispatches write.
pub const OUTS: u64 = 64;
pub const OUT_BYTES: u64 = 64 << 10;
/// Constants per call.
pub const SLICE: u64 = 256;
/// Chunks of the upload region (256 KiB each).
pub const STREAM_CHUNKS: u64 = 16;
/// `DXGI_FORMAT_R8G8B8A8_UNORM`, triangle lists.
pub const FORMAT: u32 = 28;
const TRIANGLES: u32 = 4;
/// Comparison code "greater or equal", and a write-back flush with the label.
const GREATER_EQUAL: u32 = 7;
const WRITEBACK: u32 = 0x0004_0000;

const fn up64k(n: u64) -> u64 {
    (n + 0xFFFF) & !0xFFFF
}

/// The workload's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub draws: u32,
    pub dispatches: u32,
    pub lists: u32,
    pub compute_queues: u32,
    /// 256 KiB chunks the CPU rewrites each frame.
    pub uploads: u32,
    pub width: u32,
    pub height: u32,
    /// Frames the title records ahead of the card.
    pub in_flight: u32,
}

impl Shape {
    /// The presets: `light` (~550 draws, as testers' scenes), `town` (~4,000),
    /// `outdoor` (~8,000 draws and ~1,000 dispatches, as the outdoor reference scene).
    #[must_use]
    pub fn preset(name: &str) -> Option<Self> {
        let (draws, dispatches, compute_queues) = match name {
            "light" => (550, 80, 2),
            "town" => (4000, 500, 3),
            "outdoor" => (8000, 1000, 4),
            _ => return None,
        };
        Some(Self {
            draws,
            dispatches,
            lists: 10,
            compute_queues,
            uploads: 4,
            width: 1920,
            height: 1080,
            in_flight: 2,
        })
    }

    /// Graphics and compute lists.
    #[must_use]
    pub fn split(&self) -> (u32, u32) {
        let lists = self.lists.max(3);
        let compute = (lists * 2 / 5).max(1);
        (lists - compute, compute)
    }

    /// Bytes of the render target in title memory.
    #[must_use]
    pub fn target_bytes(&self) -> u64 {
        up64k(u64::from(self.width) * u64::from(self.height) * 4)
    }

    /// Constants slices per frame, and frames the ring holds.
    #[must_use]
    pub fn ring_frames(&self) -> u64 {
        u64::from(self.in_flight) + 2
    }
}

/// Where each part of the frame lies in title memory (offsets from its base).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub base: u64,
    pub labels: Span,
    pub ring: Span,
    pub meshes: Span,
    pub textures: Span,
    pub stream: Span,
    pub outs: Span,
    pub target: Span,
}

impl Layout {
    /// The layout of `shape` at `base`.
    #[must_use]
    pub fn new(base: u64, shape: &Shape) -> Self {
        let mut at = base;
        let mut take = |len: u64| {
            let s = Span::new(at, at + up64k(len));
            at = s.end;
            s
        };
        let per_frame = u64::from(shape.draws + shape.dispatches) * SLICE;
        Self {
            base,
            labels: take(0x1_0000),
            ring: take(per_frame * shape.ring_frames()),
            meshes: take(MESHES * MESH_BYTES),
            textures: take(64 * VIEW_BYTES),
            stream: take(STREAM_CHUNKS * VIEW_BYTES),
            outs: take(OUTS * OUT_BYTES),
            target: take(shape.target_bytes()),
        }
    }

    /// Every byte of it.
    #[must_use]
    pub fn all(&self) -> Span {
        Span::new(self.base, self.target.end)
    }

    /// The label of list `i` (graphics lists first, then compute), 8 bytes apart.
    #[must_use]
    pub fn label(&self, i: u32) -> u64 {
        self.labels.start + 0x100 + 8 * u64::from(i)
    }

    /// The title fence's value (8 bytes).
    #[must_use]
    pub fn fence(&self) -> u64 {
        self.labels.start
    }

    /// The span table `t`'s view `v` reaches: the upload chunks for the first four tables,
    /// the texture region otherwise.
    #[must_use]
    pub fn view(&self, t: u32, v: u32) -> Span {
        let i = u64::from(t * VIEWS + v);
        let start = if t < 4 {
            self.stream.start + (i % STREAM_CHUNKS) * VIEW_BYTES
        } else {
            self.textures.start + (i % 64) * VIEW_BYTES
        };
        Span::new(start, start + VIEW_BYTES)
    }

    /// Constants slice `i` of frame `frame`.
    #[must_use]
    pub fn slice(&self, shape: &Shape, frame: u64, i: u32) -> u64 {
        let per_frame = u64::from(shape.draws + shape.dispatches);
        self.ring.start + ((frame % shape.ring_frames()) * per_frame + u64::from(i)) * SLICE
    }

    /// Upload chunk `u` of frame `frame`.
    #[must_use]
    pub fn upload(&self, shape: &Shape, frame: u64, u: u32) -> Span {
        let i = (frame * u64::from(shape.uploads) + u64::from(u)) % STREAM_CHUNKS;
        let start = self.stream.start + i * VIEW_BYTES;
        Span::new(start, start + VIEW_BYTES)
    }

    /// What the front knows of the title's objects: the render target and the tables.
    #[must_use]
    pub fn objects(&self) -> FakeObjects {
        let o = FakeObjects::new();
        o.resource(RT, self.target, ResKind::Texture, 1);
        for t in 0..TABLES {
            let views: Vec<TableView> = (0..VIEWS)
                .map(|v| TableView {
                    usage: TableUsage::Srv,
                    target: None,
                    span: Some(self.view(t, v)),
                    counter: None,
                })
                .collect();
            let handle = TABLE_HANDLE + u64::from(t) * 0x100;
            o.table(G_TABLE, handle, views.clone());
            o.table(C_TABLE, handle, views);
        }
        o
    }
}

/// One step of the title's frame, in call order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// `ExecuteCommandLists` on `queue` with these lists (indices into the frame's lists).
    Execute { queue: Queue, lists: Vec<usize> },
    /// The frame's fence signal (graphics queue, value in title memory).
    Signal,
}

/// A list of the frame: its queue, and what it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListPlan {
    pub queue: Queue,
    /// Draws (graphics) or dispatches (compute): the first index and the count.
    pub first: u32,
    pub count: u32,
    /// A wait at its start: the label index it waits for.
    pub waits: Option<u32>,
    /// It writes its own label at its end.
    pub labels: bool,
    /// The frame's first list (clears the target).
    pub clears: bool,
}

/// The frame's lists and the order the title executes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub lists: Vec<ListPlan>,
    pub steps: Vec<Step>,
}

fn spread(total: u32, parts: u32, i: u32) -> (u32, u32) {
    let base = total / parts;
    let extra = total % parts;
    let first = i * base + i.min(extra);
    (first, base + u32::from(i < extra))
}

impl Plan {
    /// The plan of `shape` (module documentation).
    #[must_use]
    pub fn new(shape: &Shape) -> Self {
        let (g, c) = shape.split();
        let queues = shape.compute_queues.clamp(1, 6);
        let mut lists = Vec::new();
        for i in 0..g {
            let (first, count) = spread(shape.draws, g, i);
            lists.push(ListPlan {
                queue: Queue::GRAPHICS,
                first,
                count,
                waits: None,
                labels: false,
                clears: i == 0,
            });
        }
        for i in 0..c {
            let (first, count) = spread(shape.dispatches, c, i);
            lists.push(ListPlan {
                queue: Queue::new(QueueKind::Compute, (i % queues) as u8),
                first,
                count,
                waits: None,
                labels: true,
                clears: false,
            });
        }
        // Graphics lists in `c` batches (the last batches may be empty), each followed by
        // a compute list.
        let mut steps = Vec::new();
        let mut next_g = 0u32;
        for b in 0..c {
            let (_, n) = spread(g, c, b);
            let batch: Vec<usize> = (next_g..next_g + n).map(|i| i as usize).collect();
            next_g += n;
            if let Some(&first) = batch.first()
                && b >= 2
            {
                // Waits for the compute list two batches back.
                lists[first].waits = Some(g + b - 2);
            }
            let producer = batch.last().copied().or_else(|| next_g.checked_sub(1).map(|i| i as usize));
            if let Some(p) = producer {
                lists[p].labels = true;
                lists[(g + b) as usize].waits = Some(p as u32);
            }
            if !batch.is_empty() {
                steps.push(Step::Execute {
                    queue: Queue::GRAPHICS,
                    lists: batch,
                });
            }
            let ci = (g + b) as usize;
            steps.push(Step::Execute {
                queue: lists[ci].queue,
                lists: vec![ci],
            });
        }
        if next_g < g {
            steps.push(Step::Execute {
                queue: Queue::GRAPHICS,
                lists: (next_g..g).map(|i| i as usize).collect(),
            });
        }
        steps.push(Step::Signal);
        Self { lists, steps }
    }

    /// Compute queues the plan uses.
    #[must_use]
    pub fn compute_queues(&self) -> Vec<Queue> {
        let mut q: Vec<Queue> = self
            .lists
            .iter()
            .map(|l| l.queue)
            .filter(|q| q.kind == QueueKind::Compute)
            .collect();
        q.sort();
        q.dedup();
        q
    }
}

/// The calls of list `i` of frame `frame` (labels carry the frame number), appended to
/// `stream` as the device layer's list methods append them. `constants` is called with
/// each call's constants slice, just before the call is recorded (the CPU's write).
pub fn record(
    stream: &mut Vec<u32>,
    shape: &Shape,
    layout: &Layout,
    plan: &Plan,
    i: usize,
    frame: u64,
    constants: &mut dyn FnMut(u64, u32),
) {
    let l = &plan.lists[i];
    let value = frame as u32;
    if let Some(w) = l.waits {
        stream::put(
            stream,
            &Call::Wait32 {
                addr: layout.label(w),
                compare: GREATER_EQUAL,
                reference: value,
                mask: !0,
                flags: 0,
            },
        );
    }
    if l.queue.kind == QueueKind::Graphics {
        graphics(stream, shape, layout, l, frame, constants);
    } else {
        compute(stream, shape, layout, l, frame, constants);
    }
    if l.labels {
        stream::put(
            stream,
            &Call::WriteBottom {
                addr: layout.label(i as u32),
                value: u64::from(value),
                wide: false,
                flush: WRITEBACK,
                flags: 0,
            },
        );
    }
}

fn table(t: u32) -> RootValue {
    RootValue::Table(TABLE_HANDLE + u64::from(t % TABLES) * 0x100)
}

#[allow(clippy::many_single_char_names)]
fn graphics(
    s: &mut Vec<u32>,
    shape: &Shape,
    layout: &Layout,
    l: &ListPlan,
    frame: u64,
    constants: &mut dyn FnMut(u64, u32),
) {
    let view = TargetView {
        sub: Subresource::new(RT, 0),
        format: FORMAT,
    };
    if l.clears {
        stream::put(
            s,
            &Call::ClearTarget {
                view,
                color: [0.0, 0.0, 0.0, 1.0],
            },
        );
    }
    let (w, h) = (shape.width, shape.height);
    for c in [
        Call::SetRootSignature {
            bind: Bind::Graphics,
            root: RootSigId(GFX),
        },
        Call::SetPipeline(PipelineId(GFX)),
        Call::SetTopology(TRIANGLES),
        Call::SetTargets {
            colors: vec![view],
            depth: None,
        },
        Call::SetViewports(vec![Viewport {
            x: 0.0,
            y: 0.0,
            width: w as f32,
            height: h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }]),
        Call::SetScissors(vec![Scissor {
            left: 0,
            top: 0,
            right: w as i32,
            bottom: h as i32,
        }]),
    ] {
        stream::put(s, &c);
    }
    let mut mesh = u64::MAX;
    for d in l.first..l.first + l.count {
        let slice = layout.slice(shape, frame, d);
        constants(slice, d);
        stream::put(
            s,
            &Call::SetRoot {
                bind: Bind::Graphics,
                slot: G_CBV,
                value: RootValue::Cbv(slice),
            },
        );
        if d % 8 == 0 || d == l.first {
            stream::put(
                s,
                &Call::SetRoot {
                    bind: Bind::Graphics,
                    slot: G_TABLE,
                    value: table(d / 8),
                },
            );
        }
        let m = u64::from(d.wrapping_mul(7) / 4) % MESHES;
        if m != mesh {
            mesh = m;
            let at = layout.meshes.start + m * MESH_BYTES;
            stream::put(
                s,
                &Call::SetVertexBuffers {
                    first: 0,
                    views: vec![VertexBuffer {
                        addr: at,
                        bytes: VERTEX_BYTES as u32,
                        stride: 8,
                    }],
                },
            );
            stream::put(
                s,
                &Call::SetIndexBuffer(Some(IndexBuffer {
                    addr: at + VERTEX_BYTES,
                    bytes: (MESH_BYTES - VERTEX_BYTES) as u32,
                    format: 57, // DXGI_FORMAT_R16_UINT
                })),
            );
        }
        // Whole triangles of one mesh: indices and vertices come in threes.
        let first_index = (d % (INDICES / 3 - 1)) * 3;
        if d % 4 == 3 {
            stream::put(
                s,
                &Call::Draw {
                    vertices: 3,
                    instances: 1,
                    first_vertex: (d % (VERTEX_BYTES as u32 / 24)) * 3,
                    first_instance: 0,
                },
            );
        } else {
            stream::put(
                s,
                &Call::DrawIndexed {
                    indices: 3,
                    instances: 1,
                    first_index,
                    base_vertex: 0,
                    first_instance: 0,
                },
            );
        }
    }
}

fn compute(
    s: &mut Vec<u32>,
    shape: &Shape,
    layout: &Layout,
    l: &ListPlan,
    frame: u64,
    constants: &mut dyn FnMut(u64, u32),
) {
    stream::put(
        s,
        &Call::SetRootSignature {
            bind: Bind::Compute,
            root: RootSigId(COMPUTE),
        },
    );
    stream::put(s, &Call::SetPipeline(PipelineId(COMPUTE)));
    for d in l.first..l.first + l.count {
        let i = shape.draws + d;
        let slice = layout.slice(shape, frame, i);
        constants(slice, i);
        stream::put(
            s,
            &Call::SetRoot {
                bind: Bind::Compute,
                slot: C_CBV,
                value: RootValue::Cbv(slice),
            },
        );
        stream::put(
            s,
            &Call::SetRoot {
                bind: Bind::Compute,
                slot: C_UAV,
                value: RootValue::Uav(layout.outs.start + u64::from(d) % OUTS * OUT_BYTES),
            },
        );
        if d % 8 == 0 || d == l.first {
            stream::put(
                s,
                &Call::SetRoot {
                    bind: Bind::Compute,
                    slot: C_TABLE,
                    value: table(d / 8 + 5),
                },
            );
        }
        stream::put(s, &Call::Dispatch { x: 4, y: 1, z: 1 });
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Command;

    use super::*;

    fn built(shape: &Shape) -> (Plan, Vec<vcs_gpu_front::Built>) {
        let layout = Layout::new(0x1000_0000, shape);
        let plan = Plan::new(shape);
        let objects = layout.objects();
        let lists = (0..plan.lists.len())
            .map(|i| {
                let mut s = Vec::new();
                record(&mut s, shape, &layout, &plan, i, 5, &mut |_, _| {});
                vcs_gpu_front::build(&s, &objects)
            })
            .collect();
        (plan, lists)
    }

    #[test]
    fn presets_hold_their_draws_and_dispatches_and_decode_whole() {
        for name in ["light", "town", "outdoor"] {
            let shape = Shape::preset(name).unwrap();
            let (plan, lists) = built(&shape);
            assert_eq!(plan.lists.len(), 10);
            let mut works = 0;
            for b in &lists {
                assert_eq!(b.counters.unknown_calls, 0, "{name}");
                assert!(!b.counters.damaged, "{name}");
                assert_eq!(b.counters.bad_waits, 0, "{name}");
                works += b.list.iter().filter(|c| matches!(c, Command::Work { .. })).count();
            }
            // Draws, dispatches and the one clear.
            assert_eq!(works as u32, shape.draws + shape.dispatches + 1, "{name}");
            let executed: usize = plan
                .steps
                .iter()
                .map(|s| match s {
                    Step::Execute { lists, .. } => lists.len(),
                    Step::Signal => 0,
                })
                .sum();
            assert_eq!(executed, 10, "{name}: every list executed once");
            assert_eq!(plan.compute_queues().len() as u32, shape.compute_queues.min(4));
        }
    }

    #[test]
    fn every_wait_is_met_by_a_label_executed_before_it() {
        let shape = Shape::preset("outdoor").unwrap();
        let (plan, _) = built(&shape);
        let mut executed = Vec::new();
        let mut waits = 0;
        for s in &plan.steps {
            if let Step::Execute { lists, .. } = s {
                for &i in lists {
                    if let Some(w) = plan.lists[i].waits {
                        waits += 1;
                        assert!(executed.contains(&(w as usize)), "list {i} waits for a later list");
                        assert!(plan.lists[w as usize].labels);
                    }
                    executed.push(i);
                }
            }
        }
        assert_eq!(waits, 6, "4 compute lists wait for graphics, 2 graphics batches for compute");
    }

    #[test]
    fn the_layout_does_not_overlap_and_the_ring_holds_the_frames_in_flight() {
        let shape = Shape::preset("outdoor").unwrap();
        let l = Layout::new(0x1000_0000, &shape);
        let parts = [l.labels, l.ring, l.meshes, l.textures, l.stream, l.outs, l.target];
        for w in parts.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }
        let last = l.slice(&shape, shape.ring_frames() - 1, shape.draws + shape.dispatches - 1);
        assert!(last + SLICE <= l.ring.end);
        assert_eq!(l.slice(&shape, shape.ring_frames(), 0), l.ring.start, "it wraps");
        assert!(l.view(3, 3).end <= l.stream.end && l.view(63, 3).end <= l.textures.end);
    }
}
