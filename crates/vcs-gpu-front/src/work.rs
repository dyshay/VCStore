//! One unit of work as the graph carries it (`vcs_graph::Command::Work`'s words): a draw,
//! a dispatch, an indirect execution, a copy or a clear, **with the whole state it runs
//! with** and the title memory it touches.
//!
//! A segment starts wherever a memory wait cut its list, and it is recorded on a worker
//! into a host list of its own, which starts with no state. So no work may lean on
//! state set by an earlier command: each carries the calls that set what it needs, as a
//! small call stream ([`crate::stream`]) behind a footprint block.

use std::collections::BTreeMap;

use vcs_mem::Span;

use crate::stream::{
    self, Bind, Call, DepthView, IndexBuffer, PipelineId, RootSigId, RootValue, Scissor,
    TargetView, VertexBuffer, Viewport,
};
use crate::words::{Put, Short, Take};

/// The title memory a work reads and writes.
///
/// `writes` are bytes the work names (a copy's destination, a render target's
/// resource); `unnamed` are ranges a shader may write at addresses it computes (a
/// read-write view picked from a root argument or a descriptor table): `mem`'s safety
/// rule makes those class S and lands them in full.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    pub reads: Vec<Span>,
    pub writes: Vec<Span>,
    pub unnamed: Vec<Span>,
}

impl Footprint {
    pub fn extend(&mut self, other: &Self) {
        self.reads.extend_from_slice(&other.reads);
        self.writes.extend_from_slice(&other.writes);
        self.unnamed.extend_from_slice(&other.unnamed);
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.reads.is_empty() && self.writes.is_empty() && self.unnamed.is_empty()
    }
}

/// The state a list has set so far.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub pipeline: Option<PipelineId>,
    /// Root signature and root arguments, graphics then compute.
    pub roots: [Option<RootSigId>; 2],
    pub args: [BTreeMap<u32, RootValue>; 2],
    pub topology: u32,
    pub index: Option<IndexBuffer>,
    pub vertex: BTreeMap<u32, VertexBuffer>,
    pub colors: Vec<TargetView>,
    pub depth: Option<DepthView>,
    pub viewports: Vec<Viewport>,
    pub scissors: Vec<Scissor>,
    pub stencil_ref: u32,
    pub blend: [f32; 4],
    /// Min and max of the depth bounds test; [0, 1] until the list sets them, as after a
    /// reset on the console and on the host.
    pub depth_bounds: [f32; 2],
    /// The sample mask the list set (`OMSetSampleMaskX`); `None` until it sets one, when
    /// every sample of the target is kept, as after a reset.
    pub sample_mask: Option<u32>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            pipeline: None,
            roots: [None, None],
            args: [BTreeMap::new(), BTreeMap::new()],
            topology: 0,
            index: None,
            vertex: BTreeMap::new(),
            colors: Vec::new(),
            depth: None,
            viewports: Vec::new(),
            scissors: Vec::new(),
            stencil_ref: 0,
            blend: [1.0; 4],
            depth_bounds: [0.0, 1.0],
            sample_mask: None,
        }
    }
}

const fn at(bind: Bind) -> usize {
    match bind {
        Bind::Graphics => 0,
        Bind::Compute => 1,
    }
}

impl State {
    /// Takes a state call; false if `call` sets no state.
    pub fn apply(&mut self, call: &Call) -> bool {
        match call {
            Call::SetPipeline(p) => self.pipeline = Some(*p),
            Call::SetRootSignature { bind, root } => {
                // A new root signature leaves no root argument set, as on the host.
                if self.roots[at(*bind)] != Some(*root) {
                    self.args[at(*bind)].clear();
                }
                self.roots[at(*bind)] = Some(*root);
            }
            Call::SetRoot { bind, slot, value } => {
                let args = &mut self.args[at(*bind)];
                match (args.get_mut(slot), value) {
                    // Constants set part by part add up.
                    (
                        Some(RootValue::Constants { offset, values }),
                        RootValue::Constants {
                            offset: o,
                            values: v,
                        },
                    ) => {
                        let start = (*offset).min(*o);
                        let end = (*offset as usize + values.len()).max(*o as usize + v.len());
                        let mut merged = vec![0; end - start as usize];
                        for (i, x) in values.iter().enumerate() {
                            merged[*offset as usize - start as usize + i] = *x;
                        }
                        for (i, x) in v.iter().enumerate() {
                            merged[*o as usize - start as usize + i] = *x;
                        }
                        *offset = start;
                        *values = merged;
                    }
                    _ => {
                        args.insert(*slot, value.clone());
                    }
                }
            }
            Call::SetTopology(t) => self.topology = *t,
            Call::SetIndexBuffer(ib) => self.index = *ib,
            Call::SetVertexBuffers { first, views } => {
                for (i, v) in views.iter().enumerate() {
                    self.vertex.insert(first + i as u32, *v);
                }
            }
            Call::SetTargets { colors, depth } => {
                self.colors.clone_from(colors);
                self.depth = *depth;
            }
            Call::SetViewports(v) => self.viewports.clone_from(v),
            Call::SetScissors(s) => self.scissors.clone_from(s),
            Call::SetStencilRef(r) => self.stencil_ref = *r,
            Call::SetBlendFactor(b) => self.blend = *b,
            Call::SetDepthBounds(b) => self.depth_bounds = *b,
            Call::SetSampleMask(m) => self.sample_mask = Some(*m),
            _ => return false,
        }
        true
    }

    /// The calls that set what a work of `bind` runs with.
    #[must_use]
    pub fn calls(&self, bind: Bind) -> Vec<Call> {
        let mut out = Vec::new();
        if let Some(root) = self.roots[at(bind)] {
            out.push(Call::SetRootSignature { bind, root });
        }
        if let Some(p) = self.pipeline {
            out.push(Call::SetPipeline(p));
        }
        for (slot, value) in &self.args[at(bind)] {
            out.push(Call::SetRoot {
                bind,
                slot: *slot,
                value: value.clone(),
            });
        }
        if bind == Bind::Graphics {
            out.push(Call::SetTopology(self.topology));
            out.push(Call::SetIndexBuffer(self.index));
            for (slot, v) in &self.vertex {
                out.push(Call::SetVertexBuffers {
                    first: *slot,
                    views: vec![*v],
                });
            }
            out.push(Call::SetTargets {
                colors: self.colors.clone(),
                depth: self.depth,
            });
            out.push(Call::SetViewports(self.viewports.clone()));
            out.push(Call::SetScissors(self.scissors.clone()));
            out.push(Call::SetStencilRef(self.stencil_ref));
            out.push(Call::SetBlendFactor(self.blend));
            out.push(Call::SetDepthBounds(self.depth_bounds));
            if let Some(mask) = self.sample_mask {
                out.push(Call::SetSampleMask(mask));
            }
        }
        out
    }

    #[must_use]
    pub fn root_signature(&self, bind: Bind) -> Option<RootSigId> {
        self.roots[at(bind)]
    }

    #[must_use]
    pub fn root_args(&self, bind: Bind) -> &BTreeMap<u32, RootValue> {
        &self.args[at(bind)]
    }
}

/// The code of the footprint block that starts a work's words.
const FOOTPRINT: u32 = 0xF00D;

/// A work, read back from its words.
#[derive(Clone, Debug, PartialEq)]
pub struct Work {
    /// Which root arguments and pipeline kind it runs with (none for copies and clears).
    pub bind: Option<Bind>,
    /// The state it runs with (only what its bind needs is set).
    pub state: State,
    /// The draw, dispatch, indirect execution, copy or clear.
    pub op: Call,
    pub memory: Footprint,
}

/// Why a work's words could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadWork {
    /// No footprint block first, or a short one.
    Footprint,
    /// The call stream after it is damaged.
    Stream,
    /// No work call at its end.
    NoWork,
}

fn put_spans(p: &mut Put, spans: &[Span]) {
    p.u32(spans.len() as u32);
    for s in spans {
        p.u64(s.start).u64(s.end);
    }
}

fn take_spans(t: &mut Take<'_>) -> Result<Vec<Span>, Short> {
    let n = t.count(4)?;
    (0..n)
        .map(|_| {
            let start = t.u64()?;
            let end = t.u64()?;
            if end < start {
                return Err(Short);
            }
            Ok(Span::new(start, end))
        })
        .collect()
}

/// Whether `call` is a work (not state, not synchronisation).
#[must_use]
pub const fn is_work(call: &Call) -> bool {
    matches!(
        call,
        Call::Draw { .. }
            | Call::DrawIndexed { .. }
            | Call::Dispatch { .. }
            | Call::DispatchX { .. }
            | Call::DispatchMesh { .. }
            | Call::DispatchMeshX { .. }
            | Call::ExecuteIndirect { .. }
            | Call::CopyBuffer { .. }
            | Call::CopyResource { .. }
            | Call::CopyTexture { .. }
            | Call::CopyMemory { .. }
            | Call::FillMemory { .. }
            | Call::ClearTarget { .. }
            | Call::ClearDepth { .. }
    )
}

impl Work {
    /// The words of a work: the footprint, then `state`'s calls for `bind` (none for
    /// copies and clears), then `op`.
    #[must_use]
    pub fn words(state: &State, bind: Option<Bind>, op: &Call, memory: &Footprint) -> Vec<u32> {
        let mut p = Put::default();
        p.u32(match bind {
            None => 0,
            Some(Bind::Graphics) => 1,
            Some(Bind::Compute) => 2,
        });
        put_spans(&mut p, &memory.reads);
        put_spans(&mut p, &memory.writes);
        put_spans(&mut p, &memory.unnamed);
        let mut out = Vec::with_capacity(p.len() + 64);
        out.push(FOOTPRINT);
        out.push(p.len() as u32);
        out.extend_from_slice(&p.0);
        if let Some(bind) = bind {
            for c in state.calls(bind) {
                stream::put(&mut out, &c);
            }
        }
        stream::put(&mut out, op);
        out
    }

    /// Reads a work back.
    pub fn read(words: &[u32]) -> Result<Self, BadWork> {
        let (bind, memory) = Self::head(words)?;
        let calls = stream::decode(&words[2 + words[1] as usize..]).map_err(|_| BadWork::Stream)?;
        let mut state = State::default();
        let mut op = None;
        for (_, c) in calls.calls {
            if !state.apply(&c) && is_work(&c) {
                op = Some(c);
            }
        }
        Ok(Self {
            bind,
            state,
            op: op.ok_or(BadWork::NoWork)?,
            memory,
        })
    }

    /// The call code of the work's operation (its last call), found by walking the call
    /// headers without decoding them; `None` for damaged words.
    #[must_use]
    pub fn op_code(words: &[u32]) -> Option<u16> {
        let mut at = 2 + *words.get(1)? as usize;
        let mut last = None;
        while at < words.len() {
            let header = words[at];
            last = Some((header & 0xFFFF) as u16);
            at += 1 + (header >> 16) as usize;
        }
        (at == words.len()).then_some(last).flatten()
    }

    /// The footprint alone, without reading the calls.
    pub fn footprint(words: &[u32]) -> Result<Footprint, BadWork> {
        Self::head(words).map(|(_, f)| f)
    }

    fn head(words: &[u32]) -> Result<(Option<Bind>, Footprint), BadWork> {
        let [code, len, ..] = *words else {
            return Err(BadWork::Footprint);
        };
        if code != FOOTPRINT {
            return Err(BadWork::Footprint);
        }
        let block = words.get(2..2 + len as usize).ok_or(BadWork::Footprint)?;
        let mut t = Take::new(block);
        let read = |t: &mut Take<'_>| -> Result<(Option<Bind>, Footprint), Short> {
            let bind = match t.u32()? {
                0 => None,
                1 => Some(Bind::Graphics),
                2 => Some(Bind::Compute),
                _ => return Err(Short),
            };
            Ok((
                bind,
                Footprint {
                    reads: take_spans(t)?,
                    writes: take_spans(t)?,
                    unnamed: take_spans(t)?,
                },
            ))
        };
        read(&mut t).map_err(|_| BadWork::Footprint)
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Subresource;

    use super::*;

    #[test]
    fn the_op_code_is_found_from_the_headers() {
        let op = Call::ExecuteIndirect { signature: crate::stream::SignatureId(3), max: 2, args: 0x100, count: None };
        let mut state = State::default();
        state.apply(&Call::SetPipeline(PipelineId(4)));
        let words = Work::words(&state, Some(Bind::Compute), &op, &Footprint::default());
        assert_eq!(Work::op_code(&words), Some(stream::op::EXECUTE_INDIRECT));
        let draw = Work::words(&state, None, &Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 }, &Footprint::default());
        assert_eq!(Work::op_code(&draw), Some(stream::op::DRAW));
        assert_eq!(Work::op_code(&words[..words.len() - 1]), None, "a cut call is damaged");
        assert_eq!(Work::op_code(&[]), None);
    }

    #[test]
    fn a_draw_carries_its_whole_state() {
        let mut s = State::default();
        let calls = [
            Call::SetRootSignature {
                bind: Bind::Graphics,
                root: RootSigId(1),
            },
            Call::SetPipeline(PipelineId(2)),
            Call::SetRoot {
                bind: Bind::Graphics,
                slot: 0,
                value: RootValue::Cbv(0x100),
            },
            Call::SetRoot {
                bind: Bind::Compute,
                slot: 0,
                value: RootValue::Uav(0x200),
            },
            Call::SetTopology(4),
            Call::SetTargets {
                colors: vec![TargetView {
                    sub: Subresource::new(1, 0),
                    format: 28,
                }],
                depth: None,
            },
        ];
        for c in &calls {
            assert!(s.apply(c));
        }
        let op = Call::Draw {
            vertices: 3,
            instances: 1,
            first_vertex: 0,
            first_instance: 0,
        };
        let memory = Footprint {
            reads: vec![Span::new(0x100, 0x200)],
            writes: vec![Span::new(0x1000, 0x2000)],
            unnamed: Vec::new(),
        };
        let words = Work::words(&s, Some(Bind::Graphics), &op, &memory);
        let w = Work::read(&words).expect("reads back");
        assert_eq!(w.op, op);
        assert_eq!(w.bind, Some(Bind::Graphics));
        assert_eq!(w.memory, memory);
        assert_eq!(Work::footprint(&words), Ok(memory));
        assert_eq!(w.state.pipeline, Some(PipelineId(2)));
        assert_eq!(w.state.root_signature(Bind::Graphics), Some(RootSigId(1)));
        assert_eq!(w.state.root_args(Bind::Graphics).get(&0), Some(&RootValue::Cbv(0x100)));
        assert!(w.state.root_args(Bind::Compute).is_empty(), "a draw does not carry compute's arguments");
        assert_eq!(w.state.colors, s.colors);
        assert_eq!(w.state.topology, 4);
    }

    /// The depth bounds are list state: [0, 1] until set, the last ones set after, and a
    /// draw carries them through its words; a dispatch does not.
    #[test]
    fn depth_bounds_are_list_state_a_draw_carries() {
        let mut s = State::default();
        assert_eq!(s.depth_bounds.map(f32::to_bits), [0.0f32, 1.0].map(f32::to_bits));
        assert!(s.calls(Bind::Graphics).contains(&Call::SetDepthBounds([0.0, 1.0])));
        assert!(s.apply(&Call::SetDepthBounds([0.25, 0.5])));
        assert!(s.apply(&Call::SetDepthBounds([0.125, 0.75])));
        assert_eq!(s.depth_bounds.map(f32::to_bits), [0.125f32, 0.75].map(f32::to_bits));
        let draw = Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 };
        let w = Work::read(&Work::words(&s, Some(Bind::Graphics), &draw, &Footprint::default())).expect("reads back");
        assert_eq!(w.state.depth_bounds.map(f32::to_bits), [0.125f32, 0.75].map(f32::to_bits));
        assert!(!s.calls(Bind::Compute).iter().any(|c| matches!(c, Call::SetDepthBounds(_))));
    }

    /// The sample mask is list state: unset until the list sets one (every sample kept),
    /// the last one set after, and a draw carries it through its words; a dispatch does
    /// not (the mask is graphics state).
    #[test]
    fn sample_mask_is_list_state_a_draw_carries() {
        let mut s = State::default();
        assert_eq!(s.sample_mask, None);
        assert!(!s.calls(Bind::Graphics).iter().any(|c| matches!(c, Call::SetSampleMask(_))));
        assert!(s.apply(&Call::SetSampleMask(0xffff_0000)));
        assert!(s.apply(&Call::SetSampleMask(0x1)));
        assert_eq!(s.sample_mask, Some(1));
        assert!(s.calls(Bind::Graphics).contains(&Call::SetSampleMask(1)));
        let draw = Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 };
        let w = Work::read(&Work::words(&s, Some(Bind::Graphics), &draw, &Footprint::default())).expect("reads back");
        assert_eq!(w.state.sample_mask, Some(1));
        assert!(!s.calls(Bind::Compute).iter().any(|c| matches!(c, Call::SetSampleMask(_))));
    }

    #[test]
    fn constants_set_in_parts_add_up_and_a_new_root_signature_clears_arguments() {
        let mut s = State::default();
        let c = |offset, values: Vec<u32>| Call::SetRoot {
            bind: Bind::Compute,
            slot: 1,
            value: RootValue::Constants { offset, values },
        };
        s.apply(&Call::SetRootSignature {
            bind: Bind::Compute,
            root: RootSigId(1),
        });
        s.apply(&c(2, vec![7, 8]));
        s.apply(&c(0, vec![5]));
        assert_eq!(
            s.root_args(Bind::Compute).get(&1),
            Some(&RootValue::Constants {
                offset: 0,
                values: vec![5, 0, 7, 8]
            })
        );
        s.apply(&Call::SetRootSignature {
            bind: Bind::Compute,
            root: RootSigId(1),
        });
        assert_eq!(s.root_args(Bind::Compute).len(), 1, "the same root signature keeps them");
        s.apply(&Call::SetRootSignature {
            bind: Bind::Compute,
            root: RootSigId(2),
        });
        assert!(s.root_args(Bind::Compute).is_empty());
    }

    #[test]
    fn damaged_words_are_refused() {
        assert_eq!(Work::read(&[]), Err(BadWork::Footprint));
        assert_eq!(Work::read(&[1, 0]), Err(BadWork::Footprint));
        let words = Work::words(&State::default(), None, &Call::SetTopology(1), &Footprint::default());
        assert_eq!(Work::read(&words), Err(BadWork::NoWork));
    }
}
