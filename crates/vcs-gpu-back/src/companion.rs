//! Companions: the colour textures that stand for a depth buffer's planes when the title
//! writes them through unordered access (#187).
//!
//! The console lets one texture be a depth buffer and be written by compute programs
//! through unordered-access views; D3D12 takes a depth-stencil texture only without
//! unordered access. So a depth buffer the title asked for both is made a depth buffer,
//! and beside it, per plane that has a colour twin of its size, a colour texture made for
//! unordered access ([`crate::resources::companion_formats`]). Unordered-access views of
//! the plane name its companion (`vcs_desc::d3d12::companion`).
//!
//! **Which side is current.** The graph's states already say when the title switches a
//! depth buffer to and from unordered access: its barriers, placed in the order the card
//! runs the work, across queues. So the sides are synchronised exactly there and nowhere
//! else ([`plan`]):
//!
//! - into unordered access: the depth plane is copied into its companion;
//! - out of it: the companion is copied back into the depth plane.
//!
//! While the title has the buffer in unordered access the host keeps the depth texture
//! as a copy source (it is read by the copy in, written by the copy out, untouched in
//! between), and a companion rests in unordered access between those copies, so no state
//! of its own needs tracking across segments. Planes and depth formats share D3D12's copy
//! families with their companions (32-bit, 16-bit, 8-bit), so every copy is a plain
//! whole-subresource copy (depth buffers are copied whole, never in part).

use crate::barrier::{Access, HostBarrier, Layout, Legacy, Sub, Sync};

/// A depth buffer's companions as [`plan`] needs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub mips: u32,
    pub layers: u32,
    /// Planes of the depth buffer (2 with stencil).
    pub planes: u32,
    /// Whether plane 0 (depth) and plane 1 (stencil) have a companion.
    pub has: [bool; 2],
}

impl Shape {
    /// Sub-resources per plane.
    fn per_plane(&self) -> u32 {
        self.mips.max(1) * self.layers.max(1)
    }

    /// The planes a barrier on `sub` of the depth buffer covers that have a companion,
    /// each with the companion's sub-resource.
    fn covered(&self, sub: Sub) -> Vec<(u32, Sub)> {
        let n = self.per_plane();
        (0..self.planes.min(2))
            .filter(|&p| self.has[p as usize])
            .filter_map(|p| match sub {
                Sub::All => Some((p, Sub::All)),
                Sub::One(i) if i / n == p => Some((p, Sub::One(i % n))),
                Sub::One(_) => None,
            })
            .collect()
    }

    /// The copies between the depth buffer and plane `p`'s companion for a barrier on
    /// `sub` (companion sub-resource `csub`): `(depth sub-resource, companion one)`.
    fn copies(&self, p: u32, csub: Sub) -> Vec<(u32, u32)> {
        let n = self.per_plane();
        match csub {
            Sub::All => (0..n).map(|w| (w + p * n, w)).collect(),
            Sub::One(w) => vec![(w + p * n, w)],
        }
    }
}

/// Which texture a step names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The depth buffer (the barrier's own resource).
    Depth,
    /// The companion of plane 0 (depth) or 1 (stencil).
    Companion(u32),
}

/// One step of a synchronisation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// A barrier on one side (its `resource` is the depth buffer's number; the host puts
    /// the companion in its place for [`Side::Companion`]).
    Barrier(Side, HostBarrier),
    /// A whole-subresource copy between the depth buffer's sub-resource `depth` and plane
    /// `plane`'s companion's sub-resource `companion`, into the companion or out of it.
    Copy { plane: u32, depth: u32, companion: u32, into_companion: bool },
}

/// Which way a barrier moves a depth buffer with companions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// Neither from nor to unordered access: as it is.
    Other,
    /// Unordered access to unordered access: the companions' writes ordered.
    Within,
    /// Into unordered access.
    Enter,
    /// Out of it.
    Leave,
}

const fn way(before_uav: bool, after_uav: bool) -> Way {
    match (before_uav, after_uav) {
        (false, false) => Way::Other,
        (true, true) => Way::Within,
        (false, true) => Way::Enter,
        (true, false) => Way::Leave,
    }
}

/// The steps that stand for barrier `b` on a depth buffer of `shape`; `None`: `b` is
/// recorded as it is (it neither enters nor leaves unordered access, or it names no
/// texture). See the module's notes.
#[must_use]
pub fn plan(b: &HostBarrier, shape: &Shape) -> Option<Vec<Step>> {
    match *b {
        HostBarrier::Transition { resource, sub, before, after } => {
            let uav = |s: Legacy| s.0 & Legacy::UNORDERED_ACCESS.0 != 0;
            let w = way(uav(before), uav(after));
            if w == Way::Other {
                return None;
            }
            let t = |sub, before: Legacy, after: Legacy| HostBarrier::Transition { resource, sub, before, after };
            let covered = shape.covered(sub);
            let mut out = Vec::new();
            match w {
                Way::Other | Way::Within => {}
                Way::Enter => {
                    if before != Legacy::COPY_SOURCE {
                        out.push(Step::Barrier(Side::Depth, t(sub, before, Legacy::COPY_SOURCE)));
                    }
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, Legacy::UNORDERED_ACCESS, Legacy::COPY_DEST)));
                    }
                    copies(&mut out, shape, &covered, true);
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, Legacy::COPY_DEST, Legacy::UNORDERED_ACCESS)));
                    }
                }
                Way::Leave => {
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, Legacy::UNORDERED_ACCESS, Legacy::COPY_SOURCE)));
                    }
                    if covered.is_empty() {
                        if after != Legacy::COPY_SOURCE {
                            out.push(Step::Barrier(Side::Depth, t(sub, Legacy::COPY_SOURCE, after)));
                        }
                        return Some(out);
                    }
                    out.push(Step::Barrier(Side::Depth, t(sub, Legacy::COPY_SOURCE, Legacy::COPY_DEST)));
                    copies(&mut out, shape, &covered, false);
                    if after != Legacy::COPY_DEST {
                        out.push(Step::Barrier(Side::Depth, t(sub, Legacy::COPY_DEST, after)));
                    }
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, Legacy::COPY_SOURCE, Legacy::UNORDERED_ACCESS)));
                    }
                }
            }
            Some(out)
        }
        HostBarrier::Texture {
            resource,
            sub,
            sync_before,
            sync_after,
            access_before,
            access_after,
            layout_before,
            layout_after,
        } => {
            let w = way(layout_before == Layout::UnorderedAccess, layout_after == Layout::UnorderedAccess);
            if w == Way::Other {
                return None;
            }
            let t = |sub, before: (Sync, Access, Layout), after: (Sync, Access, Layout)| HostBarrier::Texture {
                resource,
                sub,
                sync_before: before.0,
                sync_after: after.0,
                access_before: before.1,
                access_after: after.1,
                layout_before: before.2,
                layout_after: after.2,
            };
            let from = (sync_before, access_before, layout_before);
            let to = (sync_after, access_after, layout_after);
            let copy_source = (Sync::COPY, Access::COPY_SOURCE, Layout::CopySource);
            let copy_dest = (Sync::COPY, Access::COPY_DEST, Layout::CopyDest);
            let resting = (Sync::ALL, Access::UNORDERED_ACCESS, Layout::UnorderedAccess);
            let covered = shape.covered(sub);
            let mut out = Vec::new();
            match w {
                Way::Other => {}
                // The companions' writes before, the companions' accesses after; the
                // depth buffer rests as a copy source.
                Way::Within => {
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, from, to)));
                    }
                }
                Way::Enter => {
                    out.push(Step::Barrier(Side::Depth, t(sub, from, copy_source)));
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, resting, copy_dest)));
                    }
                    copies(&mut out, shape, &covered, true);
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, copy_dest, to)));
                    }
                }
                Way::Leave => {
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, from, copy_source)));
                    }
                    if covered.is_empty() {
                        out.push(Step::Barrier(Side::Depth, t(sub, copy_source, to)));
                        return Some(out);
                    }
                    out.push(Step::Barrier(Side::Depth, t(sub, copy_source, copy_dest)));
                    copies(&mut out, shape, &covered, false);
                    out.push(Step::Barrier(Side::Depth, t(sub, copy_dest, to)));
                    for &(p, c) in &covered {
                        out.push(Step::Barrier(Side::Companion(p), t(c, copy_source, resting)));
                    }
                }
            }
            Some(out)
        }
        HostBarrier::Uav | HostBarrier::Buffer { .. } | HostBarrier::Global { .. } => None,
    }
}

fn copies(out: &mut Vec<Step>, shape: &Shape, covered: &[(u32, Sub)], into_companion: bool) {
    for &(p, c) in covered {
        for (depth, companion) in shape.copies(p, c) {
            out.push(Step::Copy { plane: p, depth, companion, into_companion });
        }
    }
}

/// What the companions did, for the run's line: depth buffers given companions, planes
/// left without one (a 24-bit depth plane), syncs into and out of unordered access by the
/// host queue kind they were recorded on (direct, compute, copy), and copies made. Then
/// the buffers whose last recorded sync moved them into unordered access (`inside`, now)
/// and those released so (`released_inside`): an entry with no leave is one of the two,
/// or still to leave.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompanionCounters {
    pub buffers: u64,
    pub planes_without: u64,
    pub enters: [u64; 3],
    pub leaves: [u64; 3],
    pub copies: u64,
    pub inside: u64,
    pub released_inside: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use vcs_graph::ResourceId;

    const R: ResourceId = ResourceId(7);

    fn shape(planes: u32, has: [bool; 2]) -> Shape {
        Shape { mips: 2, layers: 1, planes, has }
    }

    fn legacy(sub: Sub, before: Legacy, after: Legacy) -> HostBarrier {
        HostBarrier::Transition { resource: R, sub, before, after }
    }

    /// #187: the sides are synchronised only where the title's use switches sides; other
    /// barriers are left as they are.
    #[test]
    fn a_sync_only_where_the_use_switches_sides() {
        let s = shape(1, [true, false]);
        assert_eq!(plan(&legacy(Sub::All, Legacy::DEPTH_WRITE, Legacy::DEPTH_READ), &s), None);
        assert_eq!(plan(&legacy(Sub::All, Legacy::DEPTH_READ, Legacy::PIXEL_SHADER_RESOURCE), &s), None);
        assert_eq!(plan(&HostBarrier::Uav, &s), None);
        // Unordered access to unordered access: no copy, no depth transition.
        assert_eq!(plan(&legacy(Sub::All, Legacy::UNORDERED_ACCESS, Legacy::UNORDERED_ACCESS), &s), Some(vec![]));
    }

    /// Into unordered access: the depth plane goes to its companion, whose writes then
    /// stand for it; the depth buffer waits as a copy source.
    #[test]
    fn entering_unordered_access_copies_depth_into_the_companion() {
        let s = shape(1, [true, false]);
        let steps = plan(&legacy(Sub::One(1), Legacy::DEPTH_WRITE, Legacy::UNORDERED_ACCESS), &s).expect("planned");
        assert_eq!(
            steps,
            vec![
                Step::Barrier(Side::Depth, legacy(Sub::One(1), Legacy::DEPTH_WRITE, Legacy::COPY_SOURCE)),
                Step::Barrier(Side::Companion(0), legacy(Sub::One(1), Legacy::UNORDERED_ACCESS, Legacy::COPY_DEST)),
                Step::Copy { plane: 0, depth: 1, companion: 1, into_companion: true },
                Step::Barrier(Side::Companion(0), legacy(Sub::One(1), Legacy::COPY_DEST, Legacy::UNORDERED_ACCESS)),
            ]
        );
    }

    /// Out of unordered access: the companion goes back to the depth plane before the
    /// depth buffer takes the state the title asked for.
    #[test]
    fn leaving_unordered_access_copies_the_companion_back() {
        let s = shape(1, [true, false]);
        let steps = plan(&legacy(Sub::All, Legacy::UNORDERED_ACCESS, Legacy::DEPTH_READ), &s).expect("planned");
        assert_eq!(
            steps,
            vec![
                Step::Barrier(Side::Companion(0), legacy(Sub::All, Legacy::UNORDERED_ACCESS, Legacy::COPY_SOURCE)),
                Step::Barrier(Side::Depth, legacy(Sub::All, Legacy::COPY_SOURCE, Legacy::COPY_DEST)),
                Step::Copy { plane: 0, depth: 0, companion: 0, into_companion: false },
                Step::Copy { plane: 0, depth: 1, companion: 1, into_companion: false },
                Step::Barrier(Side::Depth, legacy(Sub::All, Legacy::COPY_DEST, Legacy::DEPTH_READ)),
                Step::Barrier(Side::Companion(0), legacy(Sub::All, Legacy::COPY_SOURCE, Legacy::UNORDERED_ACCESS)),
            ]
        );
    }

    /// The stencil plane's sub-resources follow the depth plane's (D3D12 numbers planes
    /// after every mip and layer of the one before); a plane without a companion is only
    /// moved, never copied.
    #[test]
    fn planes_map_to_their_own_companion() {
        let s = shape(2, [false, true]);
        // Sub-resource 3 is the stencil plane's mip 1.
        let steps = plan(&legacy(Sub::One(3), Legacy::DEPTH_WRITE, Legacy::UNORDERED_ACCESS), &s).expect("planned");
        assert!(steps.contains(&Step::Copy { plane: 1, depth: 3, companion: 1, into_companion: true }));
        assert!(steps.contains(&Step::Barrier(Side::Companion(1), legacy(Sub::One(1), Legacy::UNORDERED_ACCESS, Legacy::COPY_DEST))));
        // The depth plane has none: moved to the copy-source rest and back, no copy.
        let depth_only = plan(&legacy(Sub::One(0), Legacy::DEPTH_WRITE, Legacy::UNORDERED_ACCESS), &s).expect("planned");
        assert_eq!(depth_only, vec![Step::Barrier(Side::Depth, legacy(Sub::One(0), Legacy::DEPTH_WRITE, Legacy::COPY_SOURCE))]);
        let back = plan(&legacy(Sub::One(0), Legacy::UNORDERED_ACCESS, Legacy::DEPTH_WRITE), &s).expect("planned");
        assert_eq!(back, vec![Step::Barrier(Side::Depth, legacy(Sub::One(0), Legacy::COPY_SOURCE, Legacy::DEPTH_WRITE))]);
    }

    /// Enhanced barriers: the same steps, the depth buffer resting in the copy-source
    /// layout and the companions in the unordered-access one.
    #[test]
    fn enhanced_barriers_take_the_same_steps() {
        let s = shape(1, [true, false]);
        let enter = HostBarrier::Texture {
            resource: R,
            sub: Sub::One(0),
            sync_before: Sync::DEPTH_STENCIL,
            sync_after: Sync::ALL_SHADING,
            access_before: Access::DEPTH_STENCIL_WRITE,
            access_after: Access::UNORDERED_ACCESS,
            layout_before: Layout::DepthStencilWrite,
            layout_after: Layout::UnorderedAccess,
        };
        let steps = plan(&enter, &s).expect("planned");
        assert_eq!(steps.len(), 4);
        let Step::Barrier(Side::Depth, HostBarrier::Texture { layout_after, access_after, .. }) = steps[0] else {
            panic!("the depth buffer first: {:?}", steps[0]);
        };
        assert_eq!((layout_after, access_after), (Layout::CopySource, Access::COPY_SOURCE));
        assert_eq!(steps[2], Step::Copy { plane: 0, depth: 0, companion: 0, into_companion: true });
        let Step::Barrier(Side::Companion(0), HostBarrier::Texture { layout_after, sync_after, .. }) = steps[3] else {
            panic!("the companion last: {:?}", steps[3]);
        };
        assert_eq!((layout_after, sync_after), (Layout::UnorderedAccess, Sync::ALL_SHADING));

        let leave = HostBarrier::Texture {
            resource: R,
            sub: Sub::One(0),
            sync_before: Sync::ALL_SHADING,
            sync_after: Sync::DEPTH_STENCIL,
            access_before: Access::UNORDERED_ACCESS,
            access_after: Access::DEPTH_STENCIL_READ,
            layout_before: Layout::UnorderedAccess,
            layout_after: Layout::DepthStencilRead,
        };
        let steps = plan(&leave, &s).expect("planned");
        assert!(matches!(steps[0], Step::Barrier(Side::Companion(0), HostBarrier::Texture { layout_before: Layout::UnorderedAccess, layout_after: Layout::CopySource, .. })));
        assert_eq!(steps[2], Step::Copy { plane: 0, depth: 0, companion: 0, into_companion: false });
        assert!(matches!(steps[3], Step::Barrier(Side::Depth, HostBarrier::Texture { layout_before: Layout::CopyDest, layout_after: Layout::DepthStencilRead, .. })));
        assert!(matches!(steps[4], Step::Barrier(Side::Companion(0), HostBarrier::Texture { layout_after: Layout::UnorderedAccess, .. })));

        let within = HostBarrier::Texture {
            resource: R,
            sub: Sub::One(0),
            sync_before: Sync::ALL_SHADING,
            sync_after: Sync::ALL_SHADING,
            access_before: Access::UNORDERED_ACCESS,
            access_after: Access::UNORDERED_ACCESS,
            layout_before: Layout::UnorderedAccess,
            layout_after: Layout::UnorderedAccess,
        };
        let steps = plan(&within, &s).expect("planned");
        assert!(matches!(steps.as_slice(), [Step::Barrier(Side::Companion(0), _)]), "only the companion: {steps:?}");
    }
}
