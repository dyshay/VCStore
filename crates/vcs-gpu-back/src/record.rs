//! Segments recorded into host command lists on the graph's workers.
//!
//! [`Recorder`] is `vcs_graph::Translator`: for each segment it opens a list for the host
//! queue kind the segment's title queue runs on, records the segment's internal
//! transitions before the commands they name, and hands each command to the
//! [`Encoder`] (`gpu-front` with the resource side: draws, dispatches, copies). It closes
//! the list and returns it with what the encoder said the segment does in title memory,
//! for `mem` at submission.

use std::sync::Arc;

use vcs_graph::{
    Access, Command, ConsoleActions, DmaOp, Plane, Queue, SegmentId, SegmentWork, State, Translator,
};

use crate::barrier::{BarrierModel, host_kind, legal, title_memory_between, translate};
use crate::host::{Host, HostError, HostKind};
use crate::mem_bridge::MemUse;

/// A segment's or a composition's list, recorded.
pub struct Recorded<L> {
    /// The list; `None` when the host refused to record it (`error` says why).
    pub list: Option<L>,
    /// The kind of queue it was recorded for.
    pub kind: HostKind,
    /// The segment, `None` for a composition.
    pub segment: Option<SegmentId>,
    /// What it does in title memory.
    pub memory: MemUse,
    /// Whether it uses a sub-resource for unordered access on entry.
    pub uav_entry: bool,
    /// Internal transitions its queue could not make (recorded anyway, and counted).
    pub illegal: u32,
    /// Barriers put between a work that wrote title memory and a later one that reads or
    /// writes those bytes ([`crate::barrier::title_memory_between`]).
    pub title_barriers: u32,
    /// DMA operations the encoder had no host path for: reported by the backend, not
    /// dropped silently.
    pub unsupported: Vec<DmaOp>,
    pub error: Option<HostError>,
}

/// One command handed to the encoder.
pub struct EncodeWork<'a> {
    pub segment: SegmentId,
    pub queue: Queue,
    /// Its index in the segment.
    pub index: usize,
    pub words: &'a [u32],
    pub accesses: &'a [Access],
}

/// One command of a segment as [`Encoder::begin`] sees it, before any is recorded.
pub enum Ahead<'a> {
    /// A work, as [`Encoder::encode`] will be handed it.
    Work(EncodeWork<'a>),
    /// A command that may write title memory the encoder does not see (a DMA operation,
    /// a label write).
    Opaque,
}

/// Turns the title's commands into host commands. Runs on the workers.
pub trait Encoder<H: Host>: Send + Sync + 'static {
    /// Whether [`Encoder::begin`] wants each segment's commands before they are
    /// recorded. Default: no (nothing is built for it).
    fn plans(&self) -> bool {
        false
    }
    /// The segment's commands, before the first is recorded into `rec` (only when
    /// [`Encoder::plans`]): to plan work that covers several of them. Default: nothing.
    fn begin(&self, _host: &H, _rec: &mut H::Recording, _ahead: &[Ahead<'_>]) {}
    /// Records one command, and adds to `memory` the title memory it reads and writes.
    fn encode(&self, host: &H, rec: &mut H::Recording, work: &EncodeWork<'_>, memory: &mut MemUse);
    /// Console barrier actions with no host barrier: some may
    /// need a pass. Default: nothing (they are counted by the graph).
    fn actions(&self, _host: &H, _rec: &mut H::Recording, _actions: ConsoleActions) {}
    /// What a command will read and write in title memory, known before it is recorded
    /// (its words carry its footprint), so the recorder can order it after an earlier
    /// write of the same bytes ([`crate::barrier::title_memory_between`]). `None`: not
    /// known, taken as touching everything written before it.
    fn footprint(&self, _work: &EncodeWork<'_>) -> Option<MemUse> {
        None
    }
    /// Records a DMA list's operation, and adds the title memory it reads and writes;
    /// whether the host had a path for it. Default: none (copies and fills come with the
    /// resource side; LZ, JPEG, error codes and raw packets have no path yet).
    fn dma(&self, _host: &H, _rec: &mut H::Recording, _op: &DmaOp, _memory: &mut MemUse) -> bool {
        false
    }
    /// Records the composition of `planes`, back to front, into the presenter's output.
    fn compose(
        &self,
        host: &H,
        rec: &mut H::Recording,
        queue: Queue,
        planes: &[Plane],
        memory: &mut MemUse,
    );
}

/// `vcs_graph::Translator` on a host.
pub struct Recorder<H, E> {
    host: Arc<H>,
    encoder: E,
    model: BarrierModel,
}

impl<H: Host, E: Encoder<H>> Recorder<H, E> {
    pub fn new(host: Arc<H>, encoder: E) -> Self {
        let model = host.model();
        Self {
            host,
            encoder,
            model,
        }
    }

    #[must_use]
    pub fn encoder(&self) -> &E {
        &self.encoder
    }

    fn failed(kind: HostKind, segment: Option<SegmentId>, e: HostError) -> Recorded<H::List> {
        Recorded {
            list: None,
            kind,
            segment,
            memory: MemUse::default(),
            uav_entry: false,
            illegal: 0,
            title_barriers: 0,
            unsupported: Vec::new(),
            error: Some(e),
        }
    }
}

impl<H: Host, E: Encoder<H>> Translator for Recorder<H, E> {
    type Buffer = Recorded<H::List>;

    fn translate(&self, work: &SegmentWork<'_>) -> Recorded<H::List> {
        let kind = host_kind(self.model, work.queue.kind);
        let mut rec = match self.host.open(kind) {
            Ok(r) => r,
            Err(e) => return Self::failed(kind, Some(work.id), e),
        };
        let mut memory = MemUse::default();
        let mut illegal = 0;
        let mut unsupported = Vec::new();
        let mut internal = work.states.internal.iter().peekable();
        let mut barriers = Vec::new();
        // Title memory written by earlier works of the segment and not ordered yet.
        let mut written: Vec<vcs_mem::Span> = Vec::new();
        let mut title_barriers = 0;
        if self.encoder.plans() {
            let ahead: Vec<Ahead<'_>> = work
                .commands
                .iter()
                .enumerate()
                .filter_map(|(index, command)| match command {
                    Command::Work { words, accesses } => Some(Ahead::Work(EncodeWork {
                        segment: work.id,
                        queue: work.queue,
                        index,
                        words,
                        accesses,
                    })),
                    Command::Dma(_) | Command::WriteLabel(_) => Some(Ahead::Opaque),
                    Command::Barrier { .. } | Command::WaitMemory(_) => None,
                })
                .collect();
            self.encoder.begin(&self.host, &mut rec, &ahead);
        }
        for (index, command) in work.commands.iter().enumerate() {
            barriers.clear();
            while let Some((_, b)) = internal.next_if(|(at, _)| *at <= index) {
                let resource = match b.target {
                    vcs_graph::Target::Sub(s) => s.resource,
                    vcs_graph::Target::Whole(r) => r,
                };
                let res = self.host.resource_kind(resource);
                if !legal(self.model, b.before, b.after, res, kind) {
                    illegal += 1;
                }
                barriers.push(translate(self.model, b, res, kind));
            }
            if !barriers.is_empty() {
                self.host.barriers(&mut rec, &barriers);
            }
            match command {
                Command::Work { words, accesses } => {
                    let w = EncodeWork {
                        segment: work.id,
                        queue: work.queue,
                        index,
                        words,
                        accesses,
                    };
                    if !written.is_empty() {
                        let touches = self
                            .encoder
                            .footprint(&w)
                            .is_none_or(|f| touches(&f, &written));
                        if touches {
                            if let Some(b) = title_memory_between(self.model, kind) {
                                self.host.barriers(&mut rec, &[b]);
                                title_barriers += 1;
                            }
                            written.clear();
                        }
                    }
                    let (w0, u0) = (memory.writes.len(), memory.unnamed.len());
                    self.encoder.encode(&self.host, &mut rec, &w, &mut memory);
                    written.extend_from_slice(&memory.writes[w0..]);
                    written.extend_from_slice(&memory.unnamed[u0..]);
                }
                Command::Barrier { actions } => {
                    self.encoder.actions(&self.host, &mut rec, *actions);
                }
                Command::Dma(op) => {
                    if !self.encoder.dma(&self.host, &mut rec, op, &mut memory) {
                        unsupported.push(*op);
                    }
                }
                Command::WaitMemory(_) | Command::WriteLabel(_) => {}
            }
        }
        if illegal > 0 {
            tracing::warn!(
                segment = ?work.id,
                illegal,
                "transitions inside a segment its host queue cannot make"
            );
        }
        let uav_entry = work
            .states
            .entry
            .iter()
            .any(|a| a.state == State::UNORDERED_ACCESS);
        match self.host.close(rec) {
            Ok(list) => Recorded {
                list: Some(list),
                kind,
                segment: Some(work.id),
                memory,
                uav_entry,
                illegal,
                title_barriers,
                unsupported,
                error: None,
            },
            Err(e) => Recorded {
                // The tables its works hold are still given their fence at submission.
                memory: MemUse {
                    tables: memory.tables,
                    ..MemUse::default()
                },
                ..Self::failed(kind, Some(work.id), e)
            },
        }
    }

    fn compose(&self, queue: Queue, planes: &[Plane]) -> Recorded<H::List> {
        let kind = host_kind(self.model, queue.kind);
        let mut rec = match self.host.open(kind) {
            Ok(r) => r,
            Err(e) => return Self::failed(kind, None, e),
        };
        let mut memory = MemUse::default();
        self.encoder
            .compose(&self.host, &mut rec, queue, planes, &mut memory);
        match self.host.close(rec) {
            Ok(list) => Recorded {
                list: Some(list),
                kind,
                segment: None,
                memory,
                uav_entry: false,
                illegal: 0,
                title_barriers: 0,
                unsupported: Vec::new(),
                error: None,
            },
            Err(e) => Self::failed(kind, None, e),
        }
    }
}

/// Whether a command that reads and writes `f` touches bytes in `written`.
fn touches(f: &MemUse, written: &[vcs_mem::Span]) -> bool {
    f.reads
        .iter()
        .chain(&f.writes)
        .chain(&f.unnamed)
        .any(|a| written.iter().any(|w| a.overlaps(*w)))
}
