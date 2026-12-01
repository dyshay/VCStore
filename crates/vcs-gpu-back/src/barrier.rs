//! The host barriers the graph's states imply.
//!
//! The graph speaks of states (`vcs_graph::State`, a set of usages); D3D12 has two barrier
//! models. **Enhanced** barriers (layouts, accesses, syncs; `ID3D12GraphicsCommandList7`)
//! are used where the runtime has them, **legacy** transitions otherwise. The mapping from
//! a graph state to host terms never depends on the queue that makes the transition, so
//! the state the tracker remembers is the state the resource is in, whichever queue moved
//! it there.
//!
//! **Which barriers a queue can make.** A compute or copy queue cannot name every layout
//! (a render target's, a depth surface's), and legacy compute queues cannot name pixel
//! shader reads at all. So:
//!
//! - with legacy barriers every title queue runs on a host **direct** queue
//!   ([`host_kind`]): every transition is legal there, and the title's queues still run
//!   side by side as separate host queues;
//! - with enhanced barriers title compute and copy queues run on host compute and copy
//!   queues. NVIDIA: the RTX 4090 runs compute queues on its asynchronous compute engine,
//!   so the title's overlap of compute with graphics is kept. A stitch barrier the
//!   segment's queue cannot make is **lifted** ([`plan_stitch`]) to the direct queue,
//!   which makes it after the same waits; the segment's queue then waits for it. Copy and
//!   texture states: a texture read or written by copies is kept in the common layout,
//!   which copy queues can use.

use vcs_graph::{Barrier, QueueKind, ResourceId, State, Target};

use crate::host::{HostKind, ResKind};

/// Which barriers the device takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierModel {
    /// `ResourceBarrier` transitions.
    Legacy,
    /// `Barrier` groups: layouts, accesses, syncs.
    Enhanced,
}

/// Legacy resource states (the bits of `D3D12_RESOURCE_STATES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Legacy(pub u32);

impl Legacy {
    pub const COMMON: Self = Self(0);
    pub const VERTEX_AND_CONSTANT_BUFFER: Self = Self(0x1);
    pub const INDEX_BUFFER: Self = Self(0x2);
    pub const RENDER_TARGET: Self = Self(0x4);
    pub const UNORDERED_ACCESS: Self = Self(0x8);
    pub const DEPTH_WRITE: Self = Self(0x10);
    pub const DEPTH_READ: Self = Self(0x20);
    pub const NON_PIXEL_SHADER_RESOURCE: Self = Self(0x40);
    pub const PIXEL_SHADER_RESOURCE: Self = Self(0x80);
    pub const INDIRECT_ARGUMENT: Self = Self(0x200);
    pub const COPY_DEST: Self = Self(0x400);
    pub const COPY_SOURCE: Self = Self(0x800);

    /// The states a queue of `kind` may name.
    #[must_use]
    pub const fn allowed(kind: HostKind) -> u32 {
        match kind {
            HostKind::Direct => u32::MAX,
            HostKind::Compute => 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800,
            HostKind::Copy => 0x400 | 0x800,
        }
    }
}

/// Texture layouts of enhanced barriers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Also the layout of presentation.
    Common,
    GenericRead,
    RenderTarget,
    UnorderedAccess,
    DepthStencilWrite,
    DepthStencilRead,
    ShaderResource,
    CopySource,
    CopyDest,
}

impl Layout {
    /// Whether a queue of `kind` may name it.
    #[must_use]
    pub const fn allowed_on(self, kind: HostKind) -> bool {
        match kind {
            HostKind::Direct => true,
            HostKind::Compute => matches!(
                self,
                Self::Common
                    | Self::GenericRead
                    | Self::UnorderedAccess
                    | Self::ShaderResource
                    | Self::CopySource
                    | Self::CopyDest
            ),
            HostKind::Copy => matches!(self, Self::Common),
        }
    }
}

/// Accesses of enhanced barriers (the bits of `D3D12_BARRIER_ACCESS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Access(pub u32);

impl Access {
    /// Every access the layout allows.
    pub const COMMON: Self = Self(0);
    pub const VERTEX_BUFFER: Self = Self(0x1);
    pub const CONSTANT_BUFFER: Self = Self(0x2);
    pub const INDEX_BUFFER: Self = Self(0x4);
    pub const RENDER_TARGET: Self = Self(0x8);
    pub const UNORDERED_ACCESS: Self = Self(0x10);
    pub const DEPTH_STENCIL_WRITE: Self = Self(0x20);
    pub const DEPTH_STENCIL_READ: Self = Self(0x40);
    pub const SHADER_RESOURCE: Self = Self(0x80);
    pub const INDIRECT_ARGUMENT: Self = Self(0x200);
    pub const COPY_DEST: Self = Self(0x400);
    pub const COPY_SOURCE: Self = Self(0x800);
    pub const NO_ACCESS: Self = Self(0x8000_0000);

    const fn allowed(kind: HostKind) -> u32 {
        match kind {
            HostKind::Direct => u32::MAX,
            HostKind::Compute => 0x2 | 0x10 | 0x80 | 0x200 | 0x400 | 0x800,
            HostKind::Copy => 0x400 | 0x800,
        }
    }

    /// The accesses a queue of `kind` may name, from `self`.
    #[must_use]
    pub const fn on(self, kind: HostKind) -> Self {
        if self.0 == Self::NO_ACCESS.0 {
            return self;
        }
        Self(self.0 & Self::allowed(kind))
    }

    /// Whether a queue of `kind` may name all of it.
    #[must_use]
    pub const fn allowed_on(self, kind: HostKind) -> bool {
        self.0 == Self::NO_ACCESS.0 || self.0 & !Self::allowed(kind) == 0
    }
}

/// Synchronization scopes of enhanced barriers (the bits of `D3D12_BARRIER_SYNC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Sync(pub u32);

impl Sync {
    pub const NONE: Self = Self(0);
    pub const ALL: Self = Self(0x1);
    pub const DEPTH_STENCIL: Self = Self(0x20);
    pub const RENDER_TARGET: Self = Self(0x40);
    pub const COMPUTE_SHADING: Self = Self(0x80);
    pub const COPY: Self = Self(0x200);
    pub const EXECUTE_INDIRECT: Self = Self(0x800);
    pub const ALL_SHADING: Self = Self(0x1000);

    /// The scope as a queue of `kind` may name it: shading on a compute queue is compute
    /// shading; what the queue does not run is left out.
    #[must_use]
    pub const fn on(self, kind: HostKind) -> Self {
        match kind {
            HostKind::Direct => self,
            HostKind::Compute => {
                let shading = if self.0 & Self::ALL_SHADING.0 != 0 {
                    Self::COMPUTE_SHADING.0
                } else {
                    0
                };
                Self(
                    (self.0
                        & (Self::ALL.0
                            | Self::COMPUTE_SHADING.0
                            | Self::COPY.0
                            | Self::EXECUTE_INDIRECT.0))
                        | shading,
                )
            }
            HostKind::Copy => Self(self.0 & (Self::ALL.0 | Self::COPY.0)),
        }
    }
}

/// Which sub-resources a barrier covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sub {
    All,
    One(u32),
}

/// A barrier in host terms, ready to record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostBarrier {
    /// A legacy transition.
    Transition {
        resource: ResourceId,
        sub: Sub,
        before: Legacy,
        after: Legacy,
    },
    /// A legacy barrier between unordered accesses of every resource.
    Uav,
    /// An enhanced texture barrier.
    Texture {
        resource: ResourceId,
        sub: Sub,
        sync_before: Sync,
        sync_after: Sync,
        access_before: Access,
        access_after: Access,
        layout_before: Layout,
        layout_after: Layout,
    },
    /// An enhanced buffer barrier (buffers have no layout).
    Buffer {
        resource: ResourceId,
        sync_before: Sync,
        sync_after: Sync,
        access_before: Access,
        access_after: Access,
    },
    /// An enhanced barrier over every resource.
    Global {
        sync_before: Sync,
        sync_after: Sync,
        access_before: Access,
        access_after: Access,
    },
}

/// The host queue kind a title queue of `kind` runs on (see the module's notes).
#[must_use]
pub const fn host_kind(model: BarrierModel, kind: QueueKind) -> HostKind {
    match (model, kind) {
        (BarrierModel::Legacy, _) | (BarrierModel::Enhanced, QueueKind::Graphics) => {
            HostKind::Direct
        }
        (BarrierModel::Enhanced, QueueKind::Compute) => HostKind::Compute,
        (BarrierModel::Enhanced, QueueKind::Copy) => HostKind::Copy,
    }
}

const fn has(state: State, bit: State) -> bool {
    state.0 & bit.0 != 0
}

/// A graph state as legacy states.
#[must_use]
pub const fn legacy(state: State, kind: ResKind) -> Legacy {
    let mut out = 0;
    if has(state, State::RENDER_TARGET) {
        out |= Legacy::RENDER_TARGET.0;
    }
    if has(state, State::UNORDERED_ACCESS) {
        out |= Legacy::UNORDERED_ACCESS.0;
    }
    if has(state, State::DEPTH_WRITE) {
        out |= Legacy::DEPTH_WRITE.0;
    }
    if has(state, State::COPY_DEST) {
        out |= Legacy::COPY_DEST.0;
    }
    if has(state, State::DEPTH_READ) {
        out |= Legacy::DEPTH_READ.0;
    }
    if has(state, State::SHADER_RESOURCE) {
        out |= Legacy::NON_PIXEL_SHADER_RESOURCE.0 | Legacy::PIXEL_SHADER_RESOURCE.0;
        if matches!(kind, ResKind::Buffer) {
            // Console shaders read buffers as constants and vertex data too.
            out |= Legacy::VERTEX_AND_CONSTANT_BUFFER.0 | Legacy::INDEX_BUFFER.0;
        }
    }
    if has(state, State::COPY_SOURCE) {
        out |= Legacy::COPY_SOURCE.0;
    }
    if has(state, State::INDIRECT_ARGUMENT) {
        out |= Legacy::INDIRECT_ARGUMENT.0;
    }
    Legacy(out)
}

/// A graph state in enhanced terms, as a direct queue names it: the texture layout (for
/// buffers, ignored), the accesses and the sync scope.
#[must_use]
pub const fn enhanced(state: State, kind: ResKind) -> (Layout, Access, Sync) {
    let buffer = matches!(kind, ResKind::Buffer);
    if has(state, State::RENDER_TARGET) {
        return (
            Layout::RenderTarget,
            Access::RENDER_TARGET,
            Sync::RENDER_TARGET,
        );
    }
    if has(state, State::UNORDERED_ACCESS) {
        return (
            Layout::UnorderedAccess,
            Access::UNORDERED_ACCESS,
            Sync::ALL_SHADING,
        );
    }
    if has(state, State::DEPTH_WRITE) {
        return (
            Layout::DepthStencilWrite,
            Access::DEPTH_STENCIL_WRITE,
            Sync::DEPTH_STENCIL,
        );
    }
    if has(state, State::COPY_DEST) {
        // Common, not CopyDest: copy queues name only the common layout.
        return (Layout::Common, Access::COPY_DEST, Sync::COPY);
    }
    let reads = state.0
        & (State::DEPTH_READ.0
            | State::SHADER_RESOURCE.0
            | State::COPY_SOURCE.0
            | State::INDIRECT_ARGUMENT.0);
    if reads == 0 {
        // Common and present.
        return (Layout::Common, Access::COMMON, Sync::ALL);
    }
    let mut access = 0;
    let mut sync = 0;
    if has(state, State::DEPTH_READ) {
        access |= Access::DEPTH_STENCIL_READ.0;
        sync |= Sync::DEPTH_STENCIL.0;
    }
    if has(state, State::SHADER_RESOURCE) {
        access |= Access::SHADER_RESOURCE.0;
        if buffer {
            access |= Access::CONSTANT_BUFFER.0 | Access::VERTEX_BUFFER.0 | Access::INDEX_BUFFER.0;
        }
        sync |= Sync::ALL_SHADING.0;
    }
    if has(state, State::COPY_SOURCE) {
        access |= Access::COPY_SOURCE.0;
        sync |= Sync::COPY.0;
    }
    if has(state, State::INDIRECT_ARGUMENT) {
        access |= Access::INDIRECT_ARGUMENT.0;
        sync |= Sync::EXECUTE_INDIRECT.0;
    }
    let layout = if has(state, State::DEPTH_READ) {
        Layout::DepthStencilRead
    } else if reads == State::SHADER_RESOURCE.0 {
        Layout::ShaderResource
    } else if reads == State::COPY_SOURCE.0 {
        // Common, as for copy destinations.
        Layout::Common
    } else {
        Layout::GenericRead
    };
    (layout, Access(access), Sync(sync))
}

/// Whether a queue of `kind` can make the change from `before` to `after` of a resource of
/// `res`.
#[must_use]
pub fn legal(
    model: BarrierModel,
    before: State,
    after: State,
    res: ResKind,
    kind: HostKind,
) -> bool {
    match model {
        BarrierModel::Legacy => {
            let allowed = Legacy::allowed(kind);
            legacy(before, res).0 & !allowed == 0 && legacy(after, res).0 & !allowed == 0
        }
        // A buffer has no layout, and its accesses are narrowed to what the queue does
        // ([`translate`]): any queue can make its barrier.
        BarrierModel::Enhanced => match res {
            ResKind::Buffer => true,
            ResKind::Texture => {
                let (lb, _, _) = enhanced(before, res);
                let (la, aa, _) = enhanced(after, res);
                aa.allowed_on(kind) && lb.allowed_on(kind) && la.allowed_on(kind)
            }
        },
    }
}

fn sub_of(target: Target) -> (ResourceId, Sub) {
    match target {
        Target::Sub(s) => (s.resource, Sub::One(s.index)),
        Target::Whole(r) => (r, Sub::All),
    }
}

/// The before half of an enhanced barrier on a queue of `kind`: what that queue did with
/// the resource. Work of other queues is ordered by fences, so what the queue cannot name
/// is left out; with nothing left, the barrier waits for nothing.
fn before_half(access: Access, sync: Sync, kind: HostKind) -> (Access, Sync) {
    let sync = sync.on(kind);
    if sync == Sync::NONE {
        (Access::NO_ACCESS, Sync::NONE)
    } else {
        (access.on(kind), sync)
    }
}

/// `b` as a host barrier recorded on a queue of `kind`.
#[must_use]
pub fn translate(model: BarrierModel, b: &Barrier, res: ResKind, kind: HostKind) -> HostBarrier {
    let (resource, sub) = sub_of(b.target);
    match model {
        BarrierModel::Legacy => HostBarrier::Transition {
            resource,
            sub,
            before: legacy(b.before, res),
            after: legacy(b.after, res),
        },
        BarrierModel::Enhanced => {
            let (lb, ab, sb) = enhanced(b.before, res);
            let (la, aa, sa) = enhanced(b.after, res);
            let (access_before, sync_before) = before_half(ab, sb, kind);
            let (access_after, sync_after) = before_half(aa, sa, kind);
            match res {
                ResKind::Buffer => HostBarrier::Buffer {
                    resource,
                    sync_before,
                    sync_after,
                    access_before,
                    access_after,
                },
                ResKind::Texture => HostBarrier::Texture {
                    resource,
                    sub,
                    sync_before,
                    sync_after,
                    access_before,
                    access_after,
                    layout_before: lb,
                    layout_after: la,
                },
            }
        }
    }
}

/// `b` made by the direct queue for a segment of another queue: the direct queue waits
/// for what came before, changes the layout, and touches nothing after (the segment's
/// queue waits for it with a fence).
#[must_use]
pub fn translate_lifted(model: BarrierModel, b: &Barrier, res: ResKind) -> HostBarrier {
    match translate(model, b, res, HostKind::Direct) {
        HostBarrier::Texture {
            resource,
            sub,
            sync_before,
            access_before,
            layout_before,
            layout_after,
            ..
        } => HostBarrier::Texture {
            resource,
            sub,
            sync_before,
            sync_after: Sync::NONE,
            access_before,
            access_after: Access::NO_ACCESS,
            layout_before,
            layout_after,
        },
        other => other,
    }
}

/// A stitch list split by who makes it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stitch {
    /// Made by the segment's queue, before the segment.
    pub local: Vec<HostBarrier>,
    /// Made by the direct queue first (the segment's queue cannot).
    pub lifted: Vec<HostBarrier>,
}

/// The host barriers of a stitch list for a segment on a queue of `kind`.
pub fn plan_stitch(
    model: BarrierModel,
    stitch: &[Barrier],
    kind: HostKind,
    res_kind: impl Fn(ResourceId) -> ResKind,
) -> Stitch {
    let mut out = Stitch::default();
    for b in stitch {
        let (resource, _) = sub_of(b.target);
        let res = res_kind(resource);
        if legal(model, b.before, b.after, res, kind) {
            out.local.push(translate(model, b, res, kind));
        } else {
            out.lifted.push(translate_lifted(model, b, res));
        }
    }
    out
}

/// The barrier put between two segments run in one `ExecuteCommandLists` (batching on):
/// what one segment wrote with no state change (unordered accesses, copies) is finished
/// and visible before the next starts, as an `ExecuteCommandLists` boundary would make it.
#[must_use]
pub const fn between_segments(model: BarrierModel, kind: HostKind) -> HostBarrier {
    match model {
        BarrierModel::Legacy => HostBarrier::Uav,
        BarrierModel::Enhanced => HostBarrier::Global {
            sync_before: Sync::ALL.on(kind),
            sync_after: Sync::ALL.on(kind),
            access_before: Access(Access::UNORDERED_ACCESS.0 | Access::COPY_DEST.0).on(kind),
            access_after: Access(
                Access::UNORDERED_ACCESS.0
                    | Access::SHADER_RESOURCE.0
                    | Access::COPY_SOURCE.0
                    | Access::COPY_DEST.0
                    | Access::INDIRECT_ARGUMENT.0
                    | Access::CONSTANT_BUFFER.0,
            )
            .on(kind),
        },
    }
}

/// The barrier between two works of one list when the first wrote title memory on the
/// card and the second reads or writes those bytes.
///
/// **Title memory on the card has one state inside a list** (it is not a graph
/// resource, so no transition ever names it):
///
/// - In a direct or compute list it is reached only by shaders, at its GPU addresses:
///   constant-buffer and shader-resource reads, read-write (unordered) writes, and the
///   copy and fill passes, which are shaders too. No host copy names it there, so it is
///   never a copy source or destination and a read-write view in the same list. With
///   legacy barriers it starts each list in the common state (buffers decay at every
///   `ExecuteCommandLists`) and views at addresses carry no state; with enhanced
///   barriers buffers have no layout at all.
/// - Host copies into or out of it run only in lists of their own: `mem`'s uploads,
///   which the backend executes before the segment that needs them (the boundary makes
///   them visible), and copy-queue lists.
///
/// So the only thing to order inside a list is a write before a later access of the same
/// bytes, which is this barrier: legacy, a barrier between unordered accesses; enhanced,
/// a global barrier from read-write writes to every shader read. `None` on a copy list
/// with legacy barriers (nothing to name; host copies there are ordered by the list's
/// boundary).
#[must_use]
pub const fn title_memory_between(model: BarrierModel, kind: HostKind) -> Option<HostBarrier> {
    match (model, kind) {
        (BarrierModel::Legacy, HostKind::Copy) => None,
        (BarrierModel::Legacy, _) => Some(HostBarrier::Uav),
        (BarrierModel::Enhanced, HostKind::Copy) => Some(HostBarrier::Global {
            sync_before: Sync::COPY,
            sync_after: Sync::COPY,
            access_before: Access::COPY_DEST,
            access_after: Access(Access::COPY_SOURCE.0 | Access::COPY_DEST.0),
        }),
        (BarrierModel::Enhanced, _) => {
            // Every scope: the accesses after include index and vertex input and
            // indirect arguments, which shading scopes alone do not cover.
            Some(HostBarrier::Global {
                sync_before: Sync::ALL.on(kind),
                sync_after: Sync::ALL.on(kind),
                access_before: Access::UNORDERED_ACCESS,
                access_after: Access(
                    Access::UNORDERED_ACCESS.0
                        | Access::SHADER_RESOURCE.0
                        | Access::CONSTANT_BUFFER.0
                        | Access::INDIRECT_ARGUMENT.0
                        | Access::VERTEX_BUFFER.0
                        | Access::INDEX_BUFFER.0,
                )
                .on(kind),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Subresource;

    use super::*;

    fn bar(before: State, after: State) -> Barrier {
        Barrier {
            target: Target::Sub(Subresource::new(1, 0)),
            before,
            after,
        }
    }

    #[test]
    fn legacy_states_do_not_depend_on_the_queue() {
        let sr = legacy(State::SHADER_RESOURCE, ResKind::Texture);
        assert_eq!(sr, Legacy(0x40 | 0x80));
        let both = State::DEPTH_READ.combine(State::SHADER_RESOURCE);
        assert_eq!(legacy(both, ResKind::Texture), Legacy(0x20 | 0xC0));
        assert_eq!(legacy(State::PRESENT, ResKind::Texture), Legacy::COMMON);
        assert_eq!(
            legacy(State::SHADER_RESOURCE, ResKind::Buffer),
            Legacy(0x1 | 0x2 | 0x40 | 0x80)
        );
    }

    #[test]
    fn legacy_runs_every_title_queue_on_direct_queues() {
        for k in [QueueKind::Graphics, QueueKind::Compute, QueueKind::Copy] {
            assert_eq!(host_kind(BarrierModel::Legacy, k), HostKind::Direct);
        }
        assert_eq!(
            host_kind(BarrierModel::Enhanced, QueueKind::Compute),
            HostKind::Compute
        );
        // A pixel-shader read is not legal on a legacy compute queue.
        assert!(!legal(
            BarrierModel::Legacy,
            State::SHADER_RESOURCE,
            State::UNORDERED_ACCESS,
            ResKind::Texture,
            HostKind::Compute
        ));
    }

    #[test]
    fn enhanced_layouts() {
        let t = ResKind::Texture;
        assert_eq!(enhanced(State::RENDER_TARGET, t).0, Layout::RenderTarget);
        assert_eq!(
            enhanced(State::SHADER_RESOURCE, t).0,
            Layout::ShaderResource
        );
        assert_eq!(enhanced(State::COPY_SOURCE, t).0, Layout::Common);
        assert_eq!(enhanced(State::COPY_DEST, t).0, Layout::Common);
        let mixed = State::SHADER_RESOURCE.combine(State::COPY_SOURCE);
        assert_eq!(enhanced(mixed, t).0, Layout::GenericRead);
        let depth = State::DEPTH_READ.combine(State::SHADER_RESOURCE);
        let (l, a, s) = enhanced(depth, t);
        assert_eq!(l, Layout::DepthStencilRead);
        assert_eq!(a, Access(0x40 | 0x80));
        assert_eq!(s, Sync(0x20 | 0x1000));
    }

    #[test]
    fn enhanced_compute_queue_names_compute_scopes_only() {
        let b = translate(
            BarrierModel::Enhanced,
            &bar(State::UNORDERED_ACCESS, State::SHADER_RESOURCE),
            ResKind::Texture,
            HostKind::Compute,
        );
        let HostBarrier::Texture {
            sync_before,
            sync_after,
            layout_after,
            ..
        } = b
        else {
            panic!("{b:?}")
        };
        assert_eq!(
            (sync_before, sync_after),
            (Sync::COMPUTE_SHADING, Sync::COMPUTE_SHADING)
        );
        assert_eq!(layout_after, Layout::ShaderResource);
    }

    #[test]
    fn render_target_to_shader_read_is_lifted_off_a_compute_queue() {
        let stitch = [
            bar(State::RENDER_TARGET, State::SHADER_RESOURCE),
            Barrier {
                target: Target::Whole(ResourceId(2)),
                before: State::SHADER_RESOURCE,
                after: State::UNORDERED_ACCESS,
            },
        ];
        let s = plan_stitch(BarrierModel::Enhanced, &stitch, HostKind::Compute, |_| {
            ResKind::Texture
        });
        assert_eq!(s.local.len(), 1);
        assert_eq!(s.lifted.len(), 1);
        let HostBarrier::Texture {
            sync_after,
            access_after,
            layout_before,
            ..
        } = s.lifted[0]
        else {
            panic!()
        };
        assert_eq!(layout_before, Layout::RenderTarget);
        assert_eq!((sync_after, access_after), (Sync::NONE, Access::NO_ACCESS));
        // On the direct queue nothing is lifted.
        let d = plan_stitch(BarrierModel::Enhanced, &stitch, HostKind::Direct, |_| {
            ResKind::Texture
        });
        assert_eq!((d.local.len(), d.lifted.len()), (2, 0));
    }

    #[test]
    fn copy_queue_keeps_textures_in_the_common_layout() {
        let s = plan_stitch(
            BarrierModel::Enhanced,
            &[bar(State::COPY_SOURCE, State::COPY_DEST)],
            HostKind::Copy,
            |_| ResKind::Texture,
        );
        assert_eq!((s.local.len(), s.lifted.len()), (1, 0));
        // A shader-read texture must leave its layout first, on the direct queue.
        let s = plan_stitch(
            BarrierModel::Enhanced,
            &[bar(State::SHADER_RESOURCE, State::COPY_DEST)],
            HostKind::Copy,
            |_| ResKind::Texture,
        );
        assert_eq!((s.local.len(), s.lifted.len()), (0, 1));
        // Buffers have no layout: never lifted for a copy.
        let s = plan_stitch(
            BarrierModel::Enhanced,
            &[bar(State::UNORDERED_ACCESS, State::COPY_SOURCE)],
            HostKind::Copy,
            |_| ResKind::Buffer,
        );
        assert_eq!((s.local.len(), s.lifted.len()), (1, 0));
        let HostBarrier::Buffer {
            sync_before,
            access_before,
            ..
        } = s.local[0]
        else {
            panic!()
        };
        // The copy queue did not do the unordered accesses: a fence orders them.
        assert_eq!(
            (sync_before, access_before),
            (Sync::NONE, Access::NO_ACCESS)
        );
    }

    #[test]
    fn title_memory_barriers_order_writes_before_any_later_access() {
        use BarrierModel::{Enhanced, Legacy};
        assert_eq!(title_memory_between(Legacy, HostKind::Copy), None);
        assert_eq!(title_memory_between(Legacy, HostKind::Compute), Some(HostBarrier::Uav));
        let Some(HostBarrier::Global {
            access_before,
            access_after,
            sync_after,
            ..
        }) = title_memory_between(Enhanced, HostKind::Compute)
        else {
            panic!("a global barrier");
        };
        assert_eq!(access_before, Access::UNORDERED_ACCESS);
        assert!(access_after.allowed_on(HostKind::Compute), "{access_after:?}");
        assert_ne!(access_after.0 & Access::CONSTANT_BUFFER.0, 0);
        assert_eq!(sync_after, Sync::ALL);
    }
}
