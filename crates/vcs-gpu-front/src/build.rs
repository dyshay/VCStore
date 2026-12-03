//! A list's call stream into the work graph's commands.
//!
//! [`build`] reads one list's stream and gives `vcs_graph`'s commands, in order:
//!
//! - each draw, dispatch, indirect execution, copy or clear becomes a
//!   [`Command::Work`]: its words ([`crate::work`]: the state it runs with and its
//!   footprint in title memory) and the sub-resources it uses, in host terms, from
//!   which the graph derives every transition;
//! - each memory wait becomes a [`Command::WaitMemory`]: the graph cuts the list there,
//!   so a segment never holds one;
//! - each value write becomes a [`Command::WriteLabel`] with its width, its operation
//!   (a set, or a clock reading the graph cannot know) and its timing;
//! - cache flushes and invalidations, alone or with a bottom-of-pipe write, become
//!   [`Command::Barrier`] with their console actions (counted; the host's barriers come
//!   from the accesses);
//! - state calls only change the state the next works carry.
//!
//! Writes through read-write views picked from a root argument or a descriptor table
//! are **unnamed**: the shader computes the address. The footprint gives the range such
//! a write may reach (the view's resource from the view's address on), so `mem` can
//! make it class S and land it in full.

use vcs_gpu_back::ResKind;
use vcs_graph::{
    Access, Command, Compare, ConsoleActions, LabelOp, LabelTiming, List, ResourceId, State,
    Subresource, SyncFlags, TimeSource, WaitEngine, WaitMemory, Width, WriteLabel,
};
use vcs_mem::Span;

use crate::objects::{Objects, ResourceInfo, TableUsage};
use crate::stream::{self, Bind, Call, RootValue};
use crate::work::{self, Footprint, Work};

/// Bytes a constant buffer view reaches at most (the host's limit, and the console's).
pub const CBV_MAX: u64 = 64 * 1024;

/// Bytes a root view no resource holds reaches at most, as far as `mem` maps title
/// memory from its address: a view of that many bytes fits in the card's view buffer
/// its start falls in, wherever it starts (`vcs_gpu_back::card`).
pub const MAPPED_VIEW_MOST: u64 = 2 << 30;
#[cfg(windows)]
const _: () = assert!(MAPPED_VIEW_MOST <= vcs_gpu_back::card::VIEW_BYTES - vcs_gpu_back::card::VIEW_STEP);

/// Where a view at an address ends ([`view_end`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewEnd {
    /// The end of the title resource holding the address.
    Resource(u64),
    /// No resource holds it: the end of the title memory `mem` maps from the address
    /// without a gap, [`MAPPED_VIEW_MOST`] bytes at most.
    Mapped(u64),
}

impl ViewEnd {
    #[must_use]
    pub const fn end(self) -> u64 {
        match self {
            Self::Resource(e) | Self::Mapped(e) => e,
        }
    }
}

/// Where a view at `addr` ends: its resource's end, or, where the title points it into
/// memory of its own, the end of what `mem` maps from `addr` on. `None` if neither (a
/// resource is not known and `mem` maps nothing there). The front declares a work's root
/// views to this end, and the one-view tables of root views are bound by it, so the card
/// reads zeros, not stale bytes, past what `mem` was asked for.
pub fn view_end(objects: &(impl Objects + ?Sized), addr: u64) -> Option<ViewEnd> {
    if let Some((_, info)) = objects.resource_at(addr) {
        return Some(ViewEnd::Resource(info.span.end));
    }
    objects.mapped_run(addr, MAPPED_VIEW_MOST).filter(|r| !r.is_empty()).map(|r| ViewEnd::Mapped(r.end))
}

/// What one list's building found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub calls: u32,
    pub works: u32,
    pub waits: u32,
    pub labels: u32,
    /// Labels by timing (they add up to [`Counters::labels`]).
    pub labels_bottom: u32,
    pub labels_top: u32,
    pub labels_end_of_stage: u32,
    /// Labels with more work after them in their segment (before the list's next memory
    /// wait): the graph lands them at the segment's end ([`labels_inside`]).
    pub labels_inside: u32,
    /// Labels whose value is a reading of the GPU's clock, or of the system clock.
    pub clocks_gpu: u32,
    pub clocks_system: u32,
    /// Console barrier actions kept.
    pub actions: u32,
    /// Title resource barriers (their transitions come from the accesses).
    pub barriers: u32,
    /// Calls of a code this build does not know (skipped).
    pub unknown_calls: u32,
    /// Waits the console cannot run (a comparison code outside 1-8, a prefetch-parser
    /// wait that is not greater-or-equal, a misaligned address): an error; the list
    /// stops there on a wait that is never met ([`Counters::damaged`]).
    pub bad_waits: u32,
    /// Indirect executions whose signature is unknown or that the host cannot express.
    pub refused_indirect: u32,
    /// Views whose resource is not known and whose address `mem` does not map: their
    /// reach is a guess ([`CBV_MAX`] bytes).
    pub unknown_reach: u32,
    /// Views no resource holds, reaching as far as `mem` maps title memory from their
    /// address ([`MAPPED_VIEW_MOST`] at most).
    pub mapped_reach: u32,
    /// Bytes reached by unnamed writes.
    pub unnamed_bytes: u64,
    /// Root views at address 0 (a null view: the shader reads zeros and its writes go
    /// nowhere): they name no memory ([`null_root_views`]).
    pub null_root_views: u32,
    /// The stream was damaged: the commands stop where it was.
    pub damaged: bool,
}

/// Root views at address 0 the builds met, for the run's line ([`null_root_views`]).
static NULL_ROOT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Root views at address 0 met since the last call (they name no memory).
#[must_use]
pub fn null_root_views() -> u64 {
    NULL_ROOT_VIEWS.swap(0, std::sync::atomic::Ordering::Relaxed)
}

/// Labels of `list` followed by work in their segment: a later command before the next
/// memory wait (where the graph cuts the list) that is neither a label nor a barrier.
/// The graph lands a segment's labels after all its work, so these land later than the
/// console writes them (issue #175's census).
#[must_use]
pub fn labels_inside(list: &[Command]) -> u32 {
    let (mut inside, mut pending) = (0, 0);
    for c in list {
        match c {
            Command::WriteLabel(_) => pending += 1,
            Command::WaitMemory(_) => pending = 0,
            Command::Barrier { .. } => {}
            _ => {
                inside += pending;
                pending = 0;
            }
        }
    }
    inside
}

/// A list built from its stream.
#[derive(Clone, Debug)]
pub struct Built {
    pub list: List,
    pub counters: Counters,
}

/// Console flush bits that invalidate caches, and bits that write caches back (data and
/// metadata of the colour and depth blocks, the second-level texture cache). Partial
/// flushes and idles order execution: the host's barriers and fences do that.
const FLUSH_INVALIDATE: u32 = 0x0200_0000 | 0x0400_0000 | 0x0040_0000 | 0x0080_0000 | 0x0800_0000 | 0x2000_0000 | 0x1000 | 0x2000;
const FLUSH_WRITEBACK: u32 = 0x0004_0000 | 0x4 | 0x8 | 0x10 | 0x20 | 0x800;

/// The console actions of a flush word.
#[must_use]
pub const fn actions_of(flush: u32) -> ConsoleActions {
    let mut a = 0;
    if flush & FLUSH_INVALIDATE != 0 {
        a |= ConsoleActions::CACHE_INVALIDATE.0;
    }
    if flush & FLUSH_WRITEBACK != 0 {
        a |= ConsoleActions::CACHE_FLUSH.0;
    }
    ConsoleActions(a)
}

/// Wait flags: the engine that waits (the micro engine unless one is named).
pub const WAIT_ENGINE_PFP: u32 = 1;
pub const WAIT_ENGINE_CE: u32 = 2;

/// The engine a wait's flags name.
#[must_use]
pub const fn engine_of(flags: u32) -> WaitEngine {
    if flags & WAIT_ENGINE_PFP != 0 {
        WaitEngine::PrefetchParser
    } else if flags & WAIT_ENGINE_CE != 0 {
        WaitEngine::ConstantEngine
    } else {
        WaitEngine::MicroEngine
    }
}

/// The clock a 64-bit value write reads instead of its value, if its flags ask for one.
const fn clock_of(wide: bool, flags: u32, gpu: u32, system: u32) -> Option<TimeSource> {
    if !wide {
        None
    } else if flags & gpu != 0 {
        Some(TimeSource::Gpu)
    } else if flags & system != 0 {
        Some(TimeSource::System)
    } else {
        None
    }
}

/// The cache actions a flush word asks for, as the model carries them with a label.
#[must_use]
pub const fn sync_of(flush: u32) -> SyncFlags {
    let mut s = 0;
    if flush & FLUSH_INVALIDATE != 0 {
        s |= SyncFlags::INVALIDATE.0;
    }
    if flush & FLUSH_WRITEBACK != 0 {
        s |= SyncFlags::WRITEBACK.0;
    }
    SyncFlags(s)
}

/// The value writes, memory waits, copies and fills that name bytes `VCSTORE_TRACE_ADDR`
/// traces ([`vcs_mem::traced`]), logged as they are decoded.
fn trace_call(call: &Call) {
    use vcs_mem::traced::hits;
    let bytes_of = |wide: bool| if wide { 8 } else { 4 };
    match *call {
        Call::WriteBottom {
            addr,
            value,
            wide,
            flush,
            flags,
        } if hits(addr, bytes_of(wide)) => {
            let clock = clock_of(
                wide,
                flags,
                stream::WRITE_GPU_TIMESTAMP,
                stream::WRITE_SYSTEM_TIMESTAMP,
            );
            tracing::info!(
                addr = format_args!("{addr:#x}"),
                bytes = bytes_of(wide),
                value = format_args!("{value:#x}"),
                ?clock,
                flush = format_args!("{flush:#x}"),
                flags = format_args!("{flags:#x}"),
                "trace-addr decoded: a bottom-of-pipe value write"
            );
        }
        Call::WriteTop {
            addr,
            value,
            wide,
            flags,
        } if hits(addr, bytes_of(wide)) => {
            let clock = clock_of(
                wide,
                flags,
                stream::TOP_GPU_TIMESTAMP,
                stream::TOP_SYSTEM_TIMESTAMP,
            );
            tracing::info!(
                addr = format_args!("{addr:#x}"),
                bytes = bytes_of(wide),
                value = format_args!("{value:#x}"),
                ?clock,
                flags = format_args!("{flags:#x}"),
                "trace-addr decoded: a top-of-pipe value write"
            );
        }
        Call::WriteEndOfStage { addr, value, stage } if hits(addr, 4) => {
            tracing::info!(
                addr = format_args!("{addr:#x}"),
                value = format_args!("{value:#x}"),
                stage,
                "trace-addr decoded: an end-of-stage value write"
            );
        }
        Call::Wait32 {
            addr,
            compare,
            reference,
            mask,
            ..
        } if hits(addr, 4) => {
            tracing::info!(
                addr = format_args!("{addr:#x}"),
                compare,
                reference = format_args!("{reference:#x}"),
                mask = format_args!("{mask:#x}"),
                "trace-addr decoded: a 32-bit memory wait on it"
            );
        }
        Call::Wait64 {
            addr,
            compare,
            reference,
            ..
        } if hits(addr, 8) => {
            tracing::info!(
                addr = format_args!("{addr:#x}"),
                compare,
                reference = format_args!("{reference:#x}"),
                "trace-addr decoded: a 64-bit memory wait on it"
            );
        }
        Call::CopyMemory { dst, src, bytes } if hits(dst, bytes) || hits(src, bytes) => {
            tracing::info!(
                dst = format_args!("{dst:#x}"),
                src = format_args!("{src:#x}"),
                bytes,
                writes = hits(dst, bytes),
                "trace-addr decoded: a memory copy"
            );
        }
        Call::FillMemory { dst, bytes, value } if hits(dst, bytes) => {
            tracing::info!(
                dst = format_args!("{dst:#x}"),
                bytes,
                value = format_args!("{value:#x}"),
                "trace-addr decoded: a memory fill"
            );
        }
        _ => {}
    }
}

/// The corresponding stencil-plane sub-resource for a depth/stencil target, if the
/// resource has one. D3D12 numbers the stencil plane after the depth plane.
fn stencil_plane(sub: Subresource, info: &ResourceInfo) -> Option<Subresource> {
    if info.subresources <= info.plane_subresources || sub.index >= info.plane_subresources {
        return None;
    }
    let index = sub.index.checked_add(info.plane_subresources)?;
    (index < info.subresources).then_some(Subresource {
        resource: sub.resource,
        index,
    })
}

struct Builder<'a> {
    objects: &'a dyn Objects,
    /// A wait the console cannot run stopped the list.
    stopped: bool,
    state: work::State,
    out: Vec<Command>,
    counters: Counters,
}

/// Builds one list from its stream.
#[must_use]
pub fn build(stream: &[u32], objects: &dyn Objects) -> Built {
    let (decoded, damaged) = match stream::decode(stream) {
        Ok(d) => (d, false),
        Err((d, e)) => {
            tracing::warn!(at = e.at, code = e.code, "a damaged list stream: its commands stop there");
            (d, true)
        }
    };
    let mut b = Builder {
        objects,
        stopped: false,
        state: work::State::default(),
        out: Vec::with_capacity(decoded.calls.len() / 4 + 1),
        counters: Counters {
            unknown_calls: decoded.unknown,
            damaged,
            ..Counters::default()
        },
    };
    let traced = vcs_mem::traced::on();
    for (_, call) in &decoded.calls {
        if b.stopped {
            break;
        }
        b.counters.calls += 1;
        if traced {
            trace_call(call);
        }
        b.call(call);
    }
    b.counters.labels_inside = labels_inside(&b.out);
    crate::events::note_build(&b.counters);
    Built {
        list: b.out.into(),
        counters: b.counters,
    }
}

impl Builder<'_> {
    fn call(&mut self, call: &Call) {
        if self.state.apply(call) {
            return;
        }
        match *call {
            Call::Barrier { .. } => self.counters.barriers += 1,
            Call::Flush { flags } => self.actions(flags),
            Call::Wait32 {
                addr,
                compare,
                reference,
                mask,
                flags,
            } => self.wait(
                addr,
                Width::W32,
                compare,
                u64::from(reference),
                u64::from(mask),
                flags,
            ),
            Call::Wait64 {
                addr,
                compare,
                reference,
                flags,
            } => self.wait(addr, Width::W64, compare, reference, u64::MAX, flags),
            Call::WriteBottom {
                addr,
                value,
                wide,
                flush,
                flags,
            } => {
                self.actions(flush);
                let clock = clock_of(
                    wide,
                    flags,
                    stream::WRITE_GPU_TIMESTAMP,
                    stream::WRITE_SYSTEM_TIMESTAMP,
                );
                let label = self.label(addr, value, wide, clock, LabelTiming::BottomOfPipe);
                label.sync = sync_of(flush);
            }
            Call::WriteTop {
                addr,
                value,
                wide,
                flags,
            } => {
                let clock = clock_of(
                    wide,
                    flags,
                    stream::TOP_GPU_TIMESTAMP,
                    stream::TOP_SYSTEM_TIMESTAMP,
                );
                self.label(addr, value, wide, clock, LabelTiming::TopOfPipe);
            }
            Call::WriteEndOfStage { addr, value, .. } => {
                self.label(addr, u64::from(value), false, None, LabelTiming::EndOfStage);
            }
            _ => self.work(call),
        }
    }

    fn actions(&mut self, flush: u32) {
        let actions = actions_of(flush);
        if !actions.is_empty() {
            self.counters.actions += 1;
            self.out.push(Command::Barrier { actions });
        }
    }

    /// A memory wait as the title gave it. One the console could not run (a comparison
    /// code outside 1-8, a greater-or-equal-only engine asked for another comparison, a
    /// misaligned address) is an error, never a wait taken as met: the list stops there
    /// on a wait that is never met, so nothing after it runs (the console's front end
    /// would not go past it either), and the runner's watchdog reports what holds it.
    fn wait(&mut self, addr: u64, width: Width, code: u32, reference: u64, mask: u64, flags: u32) {
        self.counters.waits += 1;
        let engine = engine_of(flags);
        match WaitMemory::from_console(addr, width, code, reference, mask, engine) {
            Ok(wait) => self.out.push(Command::WaitMemory(wait)),
            Err(e) => {
                tracing::error!(addr, code, "a memory wait the console cannot run: {e}");
                self.counters.bad_waits += 1;
                self.counters.damaged = true;
                self.stopped = true;
                let never = WaitMemory::new(addr & !(width.bytes() - 1), width, Compare::Never, 0);
                self.out.push(Command::WaitMemory(never));
            }
        }
    }

    fn label(
        &mut self,
        addr: u64,
        value: u64,
        wide: bool,
        clock: Option<TimeSource>,
        timing: LabelTiming,
    ) -> &mut WriteLabel {
        self.counters.labels += 1;
        match timing {
            LabelTiming::BottomOfPipe => self.counters.labels_bottom += 1,
            LabelTiming::TopOfPipe => self.counters.labels_top += 1,
            LabelTiming::EndOfStage => self.counters.labels_end_of_stage += 1,
        }
        match clock {
            Some(TimeSource::Gpu) => self.counters.clocks_gpu += 1,
            Some(TimeSource::System) => self.counters.clocks_system += 1,
            None => {}
        }
        let width = if wide { Width::W64 } else { Width::W32 };
        self.out.push(Command::WriteLabel(WriteLabel {
            addr,
            width,
            op: clock.map_or(LabelOp::Set, LabelOp::Timestamp),
            value: width.cut(value),
            timing,
            sync: SyncFlags::NONE,
        }));
        match self.out.last_mut() {
            Some(Command::WriteLabel(l)) => l,
            _ => unreachable!("a label was just pushed"),
        }
    }

    fn work(&mut self, call: &Call) {
        if !work::is_work(call) {
            return;
        }
        let mut uses = Uses::default();
        let bind = self.uses(call, &mut uses);
        self.counters.works += 1;
        self.counters.unnamed_bytes += uses.memory.unnamed.iter().map(|s| s.len()).sum::<u64>();
        let words = Work::words(&self.state, bind, call, &uses.memory);
        self.out.push(Command::Work {
            words,
            accesses: uses.accesses,
        });
    }

    /// What `call` uses; the bind whose state it runs with.
    fn uses(&mut self, call: &Call, u: &mut Uses) -> Option<Bind> {
        let o = self.objects;
        match *call {
            Call::Draw { .. } => {
                self.graphics(u, false);
                Some(Bind::Graphics)
            }
            Call::DrawIndexed { .. } => {
                self.graphics(u, true);
                Some(Bind::Graphics)
            }
            Call::Dispatch { .. } | Call::DispatchX { .. } => {
                self.roots(Bind::Compute, u);
                Some(Bind::Compute)
            }
            // A mesh dispatch reads no vertex or index buffers.
            Call::DispatchMesh { .. } | Call::DispatchMeshX { .. } => {
                self.targets(u);
                self.roots(Bind::Graphics, u);
                Some(Bind::Graphics)
            }
            Call::ExecuteIndirect {
                signature,
                max,
                args,
                count,
            } => {
                let sig = o.signature(signature);
                let kind = sig.as_ref().and_then(crate::indirect::Signature::work);
                if sig.as_ref().is_none_or(|s| s.host().is_err()) {
                    self.counters.refused_indirect += 1;
                }
                if let Some(sig) = &sig {
                    u.memory.reads.extend(crate::indirect::reads(sig, max, args, count));
                }
                for a in std::iter::once(args).chain(count) {
                    if let Some((id, info)) = o.resource_at(a) {
                        u.whole(id, &info, State::INDIRECT_ARGUMENT);
                    }
                }
                match kind {
                    Some(crate::indirect::WorkKind::Dispatch) => {
                        self.roots(Bind::Compute, u);
                        Some(Bind::Compute)
                    }
                    Some(crate::indirect::WorkKind::Draw) => {
                        self.graphics(u, false);
                        Some(Bind::Graphics)
                    }
                    Some(crate::indirect::WorkKind::DrawIndexed) => {
                        self.graphics(u, true);
                        Some(Bind::Graphics)
                    }
                    // A mesh dispatch reads no vertex or index buffers.
                    Some(crate::indirect::WorkKind::DispatchMesh) => {
                        self.targets(u);
                        self.roots(Bind::Graphics, u);
                        Some(Bind::Graphics)
                    }
                    None => None,
                }
            }
            Call::CopyBuffer {
                dst,
                dst_offset,
                src,
                src_offset,
                bytes,
            } => {
                if let Some(info) = o.resource(src) {
                    u.read_at(info.span.start.saturating_add(src_offset), bytes);
                    u.access(Subresource { resource: src, index: 0 }, State::COPY_SOURCE);
                }
                if let Some(info) = o.resource(dst) {
                    u.write_at(info.span.start.saturating_add(dst_offset), bytes);
                    u.access(Subresource { resource: dst, index: 0 }, State::COPY_DEST);
                }
                None
            }
            Call::CopyResource { dst, src } => {
                if let Some(info) = o.resource(src) {
                    u.memory.reads.push(info.span);
                    u.whole(src, &info, State::COPY_SOURCE);
                }
                if let Some(info) = o.resource(dst) {
                    u.memory.writes.push(info.span);
                    u.whole(dst, &info, State::COPY_DEST);
                }
                None
            }
            Call::CopyTexture { dst, src, .. } => {
                // A subresource side is the host's copy of a texture; a placed side is
                // title memory (its buffer whole, as a copy of memory takes it).
                for (place, state) in [(src, State::COPY_SOURCE), (dst, State::COPY_DEST)] {
                    match place {
                        stream::CopyPlace::Sub(sub) => u.access(sub, state),
                        stream::CopyPlace::Placed(p) => {
                            if state == State::COPY_SOURCE {
                                u.read_at(p.address, p.bytes);
                            } else {
                                u.write_at(p.address, p.bytes);
                            }
                            if let Some((id, info)) = o.resource_at(p.address) {
                                u.whole(id, &info, state);
                            }
                        }
                    }
                }
                None
            }
            Call::CopyMemory { dst, src, bytes } => {
                u.read_at(src, bytes);
                u.write_at(dst, bytes);
                if let Some((id, info)) = o.resource_at(src) {
                    u.whole(id, &info, State::COPY_SOURCE);
                }
                if let Some((id, info)) = o.resource_at(dst) {
                    u.whole(id, &info, State::COPY_DEST);
                }
                None
            }
            Call::FillMemory { dst, bytes, .. } => {
                u.write_at(dst, bytes);
                if let Some((id, info)) = o.resource_at(dst) {
                    u.whole(id, &info, State::COPY_DEST);
                }
                None
            }
            Call::ClearTarget { view, .. } => {
                u.access(view.sub, State::RENDER_TARGET);
                if let Some(info) = o.resource(view.sub.resource) {
                    u.target(&info, false, true);
                }
                None
            }
            Call::ClearDepth { view, flags, .. } => {
                if flags & stream::CLEAR_DEPTH != 0 {
                    u.access(view.sub, State::DEPTH_WRITE);
                }
                if flags & stream::CLEAR_STENCIL != 0
                    && let Some(info) = o.resource(view.sub.resource)
                    && let Some(stencil) = stencil_plane(view.sub, &info)
                {
                    u.access(stencil, State::DEPTH_WRITE);
                }
                if let Some(info) = o.resource(view.sub.resource) {
                    u.target(&info, false, true);
                }
                None
            }
            _ => None,
        }
    }

    /// A draw's targets, input buffers and graphics root arguments.
    fn graphics(&mut self, u: &mut Uses, indexed: bool) {
        let o = self.objects;
        self.targets(u);
        let mut inputs: Vec<(u64, u64)> = self
            .state
            .vertex
            .values()
            .map(|v| (v.addr, u64::from(v.bytes)))
            .collect();
        if indexed && let Some(ib) = self.state.index {
            inputs.push((ib.addr, u64::from(ib.bytes)));
        }
        for (addr, bytes) in inputs {
            u.read_at(addr, bytes);
            if let Some((id, info)) = o.resource_at(addr) {
                u.whole(id, &info, State::SHADER_RESOURCE);
            }
        }
        self.roots(Bind::Graphics, u);
    }

    /// What the bound render and depth targets of a draw are.
    fn targets(&mut self, u: &mut Uses) {
        let o = self.objects;
        for c in &self.state.colors {
            u.access(c.sub, State::RENDER_TARGET);
            if let Some(info) = o.resource(c.sub.resource) {
                u.target(&info, true, true);
            }
        }
        if let Some(d) = self.state.depth {
            let state = if d.read_only {
                State::DEPTH_READ
            } else {
                State::DEPTH_WRITE
            };
            u.access(d.view.sub, state);
            if let Some(info) = o.resource(d.view.sub.resource) {
                // This host DSV may be read-only for depth only; its stencil plane remains
                // writable.
                if let Some(stencil) = stencil_plane(d.view.sub, &info) {
                    u.access(stencil, State::DEPTH_WRITE);
                }
                u.target(&info, true, !d.read_only);
            }
        }
    }

    /// What the root arguments of `bind` read and write.
    fn roots(&mut self, bind: Bind, u: &mut Uses) {
        let o = self.objects;
        let root = self.state.root_signature(bind);
        let args: Vec<(u32, RootValue)> = self
            .state
            .root_args(bind)
            .iter()
            .map(|(s, v)| (*s, v.clone()))
            .collect();
        for (slot, value) in &args {
            match *value {
                RootValue::Constants { .. } => {}
                RootValue::Cbv(a) | RootValue::Srv(a) | RootValue::Uav(a) if self.null_root(a) => {}
                RootValue::Cbv(a) => {
                    let reach = self.reach(a).min(CBV_MAX);
                    u.read_at(a, reach);
                    u.view_access(o, a, State::SHADER_RESOURCE);
                }
                RootValue::Srv(a) => {
                    let reach = self.reach(a);
                    u.read_at(a, reach);
                    u.view_access(o, a, State::SHADER_RESOURCE);
                }
                RootValue::Uav(a) => {
                    let reach = self.reach(a);
                    u.read_at(a, reach);
                    u.unnamed_at(a, reach);
                    u.view_access(o, a, State::UNORDERED_ACCESS);
                }
                RootValue::Table(handle) => {
                    for v in o.table(root, bind, *slot, handle) {
                        let state = match v.usage {
                            TableUsage::Cbv | TableUsage::Srv => State::SHADER_RESOURCE,
                            TableUsage::Uav => State::UNORDERED_ACCESS,
                        };
                        if let Some(s) = v.span {
                            u.memory.reads.push(s);
                            if v.usage == TableUsage::Uav {
                                u.memory.unnamed.push(s);
                            }
                        }
                        if v.usage == TableUsage::Uav
                            && let Some(c) = v.counter
                        {
                            // Append and consume counters change with the stores.
                            u.memory.reads.push(c);
                            u.memory.unnamed.push(c);
                        }
                        if let Some(sub) = v.target {
                            u.access(sub, state);
                        }
                    }
                }
            }
        }
    }

    /// A root view at `addr` names no memory when its address is 0 (a null view, which
    /// a title binds where a program does not use the slot): counted, here and for the
    /// run's line. Before, its guessed reach named `0..64 KiB`, which `mem` does not map,
    /// and `mem` refused the whole submission.
    fn null_root(&mut self, addr: u64) -> bool {
        if addr != 0 {
            return false;
        }
        self.counters.null_root_views += 1;
        NULL_ROOT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Bytes a view at `addr` may reach: [`view_end`]'s, else a guess.
    fn reach(&mut self, addr: u64) -> u64 {
        match view_end(self.objects, addr) {
            Some(ViewEnd::Resource(end)) => end - addr,
            Some(ViewEnd::Mapped(end)) => {
                self.counters.mapped_reach += 1;
                end - addr
            }
            None => {
                self.counters.unknown_reach += 1;
                CBV_MAX
            }
        }
    }
}

#[derive(Default)]
struct Uses {
    accesses: Vec<Access>,
    memory: Footprint,
}

impl Uses {
    fn access(&mut self, sub: Subresource, state: State) {
        self.accesses.push(Access::new(sub, state));
    }

    /// Every sub-resource of a resource.
    fn whole(&mut self, id: ResourceId, info: &ResourceInfo, state: State) {
        let n = match info.kind {
            ResKind::Buffer => 1,
            ResKind::Texture => info.subresources.max(1),
        };
        for index in 0..n {
            self.access(Subresource { resource: id, index }, state);
        }
    }

    /// A render or depth target the work uses (`read`: its pixels are read, as a draw
    /// blends or tests against them; `written`: written). A texture target is drawn in
    /// the host copy the back end keeps of it, not in title memory on the card: the work
    /// reads and writes none of its title bytes, so none is named (naming them copied a
    /// whole target to the card before every submission that drew to it, and copied it
    /// out before and after, for nothing to land). A buffer target names its pixels at
    /// the bytes the command names, its compression data (if any) at places it does not.
    fn target(&mut self, info: &ResourceInfo, read: bool, written: bool) {
        if info.kind == ResKind::Texture {
            return;
        }
        if read {
            self.memory.reads.push(info.span);
        }
        if written {
            self.memory.writes.push(info.span);
            if let Some(m) = info.metadata {
                self.memory.reads.push(m);
                self.memory.unnamed.push(m);
            }
        }
    }

    fn view_access(&mut self, o: &dyn Objects, addr: u64, state: State) {
        if let Some((id, info)) = o.resource_at(addr) {
            self.whole(id, &info, state);
        }
    }

    fn read_at(&mut self, addr: u64, bytes: u64) {
        if let Some(s) = Span::at(addr, bytes).filter(|s| !s.is_empty()) {
            self.memory.reads.push(s);
        }
    }

    fn write_at(&mut self, addr: u64, bytes: u64) {
        if let Some(s) = Span::at(addr, bytes).filter(|s| !s.is_empty()) {
            self.memory.writes.push(s);
        }
    }

    fn unnamed_at(&mut self, addr: u64, bytes: u64) {
        if let Some(s) = Span::at(addr, bytes).filter(|s| !s.is_empty()) {
            self.memory.unnamed.push(s);
        }
    }
}

/// What the commands of a segment read and write in title memory: the footprints of
/// its works, together.
#[must_use]
pub fn segment_footprint(commands: &[Command]) -> Footprint {
    let mut out = Footprint::default();
    for c in commands {
        if let Command::Work { words, .. } = c
            && let Ok(f) = Work::footprint(words)
        {
            out.extend(&f);
        }
    }
    out
}
