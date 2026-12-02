//! What the device layer made, as `gpu-front` asks for it when it decodes a list
//! ([`vcs_gpu_front::Objects`]): resources and their place in title memory, command
//! signatures, and the render-target and depth views the title wrote with our calls.
//!
//! New code. Descriptor tables are not read yet (`vcs-desc` is not wired): a table names
//! no view, so a work only declares what its root arguments and targets name.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use vcs_gpu_back::ResKind;
use vcs_gpu_front::stream::{Bind, RootSigId, SignatureId, TargetView};
use vcs_gpu_front::{Objects, ResourceInfo, Signature, TableView};
use vcs_graph::ResourceId;
use vcs_mem::Span;

fn read<T>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(PoisonError::into_inner)
}

/// The layer's objects as numbers.
#[derive(Default)]
pub struct Registry {
    next: AtomicU32,
    resources: RwLock<HashMap<ResourceId, ResourceInfo>>,
    /// Resources by the start of their bytes: `(end, id)`.
    by_start: RwLock<BTreeMap<u64, Vec<(u64, ResourceId)>>>,
    signatures: RwLock<HashMap<SignatureId, Signature>>,
    /// Object addresses of signatures and root signatures, to their numbers.
    numbers: RwLock<HashMap<usize, u32>>,
    /// Render-target and depth views by the address of their descriptor.
    views: RwLock<HashMap<u64, TargetView>>,
    /// Every resource span ever added, by start (the furthest end), for the census of
    /// views made from memory: an address a released resource held.
    ever: RwLock<BTreeMap<u64, u64>>,
    /// Spans where a texture was added or removed since [`Registry::take_moved`] last
    /// ran, at most [`MOVED_KEPT`] (then [`Registry::moved_lost`] counts the rest).
    moved: RwLock<Vec<Span>>,
    moved_lost: std::sync::atomic::AtomicU64,
}

/// Spans [`Registry::take_moved`] keeps between two calls: a run that never asks (no
/// descriptor heaps) keeps no more.
pub const MOVED_KEPT: usize = 1 << 16;

impl Registry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next: AtomicU32::new(1),
            ..Self::default()
        }
    }

    fn number(&self) -> u32 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    /// A new resource at `span`: its number.
    pub fn add_resource(&self, span: Span, kind: ResKind, subresources: u32) -> ResourceId {
        let id = ResourceId(self.number());
        write(&self.resources).insert(
            id,
            ResourceInfo {
                span,
                kind,
                subresources: subresources.max(1),
                metadata: None,
            },
        );
        write(&self.by_start).entry(span.start).or_default().push((span.end, id));
        write(&self.ever).entry(span.start).and_modify(|e| *e = (*e).max(span.end)).or_insert(span.end);
        if kind == ResKind::Texture {
            self.moved(span);
        }
        id
    }

    /// A texture's span changed hands (added or removed).
    fn moved(&self, span: Span) {
        let mut m = write(&self.moved);
        if m.len() < MOVED_KEPT {
            m.push(span);
        } else {
            self.moved_lost.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The spans where a texture was added or removed since the last call: views naming
    /// them name another resource now (`vcs_desc::DescHeap::resource_moved`).
    pub fn take_moved(&self) -> Vec<Span> {
        std::mem::take(&mut *write(&self.moved))
    }

    /// Spans not kept because more than [`MOVED_KEPT`] came between two
    /// [`take_moved`](Self::take_moved) calls.
    pub fn moved_lost(&self) -> u64 {
        self.moved_lost.load(Ordering::Relaxed)
    }

    /// Whether a resource ever held `addr` (looking at the 64 spans that start nearest
    /// below it: a census, not an answer to act on).
    #[must_use]
    pub fn ever_held(&self, addr: u64) -> bool {
        read(&self.ever).range(..=addr).rev().take(64).any(|(_, &end)| addr < end)
    }

    /// The title released resource `id`.
    pub fn remove_resource(&self, id: ResourceId) {
        if let Some(info) = write(&self.resources).remove(&id) {
            if info.kind == ResKind::Texture {
                self.moved(info.span);
            }
            let mut by = write(&self.by_start);
            if let Some(v) = by.get_mut(&info.span.start) {
                v.retain(|&(_, i)| i != id);
                if v.is_empty() {
                    by.remove(&info.span.start);
                }
            }
        }
    }

    /// The number of the object at `address` (a signature, a root signature), made the
    /// first time it is asked.
    pub fn object_number(&self, address: usize) -> u32 {
        if let Some(&n) = read(&self.numbers).get(&address) {
            return n;
        }
        *write(&self.numbers).entry(address).or_insert_with(|| self.number())
    }

    /// The title released the object at `address` (a later object may take it).
    pub fn forget_object(&self, address: usize) {
        write(&self.numbers).remove(&address);
    }

    pub fn add_signature(&self, address: usize, signature: Signature) -> SignatureId {
        let id = SignatureId(self.object_number(address));
        write(&self.signatures).insert(id, signature);
        id
    }

    pub fn set_view(&self, handle: u64, view: Option<TargetView>) {
        match view {
            Some(v) => write(&self.views).insert(handle, v),
            None => write(&self.views).remove(&handle),
        };
    }

    #[must_use]
    pub fn view(&self, handle: u64) -> Option<TargetView> {
        read(&self.views).get(&handle).copied()
    }

    /// Descriptors copied: the views at `src` go to `dst` too, `step` bytes apart.
    pub fn copy_views(&self, dst: u64, src: u64, count: u64, step: u64) {
        let mut views = write(&self.views);
        for i in 0..count {
            let v = views.get(&(src + i * step)).copied();
            match v {
                Some(v) => views.insert(dst + i * step, v),
                None => views.remove(&(dst + i * step)),
            };
        }
    }
}

impl Objects for Registry {
    fn resource(&self, id: ResourceId) -> Option<ResourceInfo> {
        read(&self.resources).get(&id).copied()
    }

    fn resource_at(&self, addr: u64) -> Option<(ResourceId, ResourceInfo)> {
        let by = read(&self.by_start);
        // The resource starting last at or before `addr` that holds it.
        let (_, list) = by.range(..=addr).rev().find(|(_, v)| v.iter().any(|&(end, _)| addr < end))?;
        let &(_, id) = list.iter().find(|&&(end, _)| addr < end)?;
        drop(by);
        self.resource(id).map(|r| (id, r))
    }

    fn signature(&self, id: SignatureId) -> Option<Signature> {
        read(&self.signatures).get(&id).cloned()
    }

    fn table(&self, _: Option<RootSigId>, _: Bind, _: u32, _: u64) -> Vec<TableView> {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use vcs_graph::Subresource;

    use super::*;

    #[test]
    fn resources_are_found_by_address_and_go_when_released() {
        let r = Registry::new();
        let a = r.add_resource(Span::new(0x1000, 0x2000), ResKind::Buffer, 1);
        let b = r.add_resource(Span::new(0x1800, 0x1900), ResKind::Buffer, 1);
        assert_eq!(r.resource_at(0x1850).map(|x| x.0), Some(b));
        assert_eq!(r.resource_at(0x1f00).map(|x| x.0), Some(a));
        assert_eq!(r.resource_at(0x2000), None);
        r.remove_resource(b);
        assert_eq!(r.resource_at(0x1850).map(|x| x.0), Some(a));
        assert_ne!(r.object_number(8), r.object_number(16));
        assert_eq!(r.object_number(8), r.object_number(8));
    }

    #[test]
    fn copied_descriptors_carry_their_views() {
        let r = Registry::new();
        let v = TargetView {
            sub: Subresource::new(4, 0),
            format: 28,
        };
        r.set_view(0x100, Some(v));
        r.copy_views(0x500, 0x100, 2, 112);
        assert_eq!(r.view(0x500), Some(v));
        assert_eq!(r.view(0x500 + 112), None);
    }
}

#[cfg(test)]
mod moved_tests {
    use super::*;

    /// A texture added or removed is a span views must be made again for; buffers are
    /// not (their views are of the window buffer, whatever resource holds the bytes).
    #[test]
    fn textures_added_and_removed_are_taken_once() {
        let r = Registry::new();
        let t = r.add_resource(Span::new(0x1000, 0x2000), ResKind::Texture, 1);
        let _b = r.add_resource(Span::new(0x8000, 0x9000), ResKind::Buffer, 1);
        assert_eq!(r.take_moved(), [Span::new(0x1000, 0x2000)]);
        assert!(r.take_moved().is_empty(), "taken once");
        r.remove_resource(t);
        let again = r.add_resource(Span::new(0x1000, 0x2000), ResKind::Texture, 1);
        assert_ne!(again, t, "a texture placed again has another number");
        assert_eq!(r.take_moved(), [Span::new(0x1000, 0x2000), Span::new(0x1000, 0x2000)]);
    }

    #[test]
    fn spans_past_the_bound_are_counted_not_kept() {
        let r = Registry::new();
        for k in 0..=MOVED_KEPT as u64 {
            r.add_resource(Span::new(k * 0x1000, k * 0x1000 + 0x100), ResKind::Texture, 1);
        }
        assert_eq!(r.moved_lost(), 1);
        assert_eq!(r.take_moved().len(), MOVED_KEPT);
    }
}
