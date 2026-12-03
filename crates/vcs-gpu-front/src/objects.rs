//! What the front needs to know of the title's objects when it decodes a list: where
//! each resource lies in title memory, what a command signature holds, and what a
//! descriptor table names. The device layer answers ([`Objects`]); [`FakeObjects`] is
//! for tests.

use std::collections::{BTreeMap, HashMap};
use std::sync::RwLock;

use vcs_gpu_back::ResKind;
use vcs_graph::{ResourceId, Subresource};
use vcs_mem::Span;

use crate::indirect::Signature;
use crate::stream::{Bind, RootSigId, SignatureId};

/// A title resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceInfo {
    /// Its bytes in title memory (console memory is unified: this is also the address
    /// range the card's commands name).
    pub span: Span,
    pub kind: ResKind,
    /// D3D12 sub-resources in total, including every plane (1 for a buffer).
    pub subresources: u32,
    /// Mip/slice sub-resources in each plane; equal to `subresources` for a single-plane
    /// resource. Depth/stencil views use this as the stencil plane's sub-resource offset.
    pub plane_subresources: u32,
    /// The console's compression data of a render or depth target, when it has some
    /// (written with the target's pixels, at places the commands do not name).
    pub metadata: Option<Span>,
}

/// What a table entry is read or written as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TableUsage {
    Cbv,
    Srv,
    Uav,
}

/// One entry of a descriptor table: what it is used as, the sub-resource its view names
/// (when the device layer knows it), and the title memory it reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableView {
    pub usage: TableUsage,
    pub target: Option<Subresource>,
    pub span: Option<Span>,
    /// For a read-write view: the memory of its append or consume counter, if any.
    pub counter: Option<Span>,
}

/// The title's objects as the front sees them. Called on the workers.
pub trait Objects: Send + Sync + 'static {
    fn resource(&self, id: ResourceId) -> Option<ResourceInfo>;
    /// The resource whose bytes hold `addr`, if one does.
    fn resource_at(&self, addr: u64) -> Option<(ResourceId, ResourceInfo)>;
    fn signature(&self, id: SignatureId) -> Option<Signature>;
    /// The entries of the table bound at root `slot` with GPU handle `handle`, under root
    /// signature `root`, as the descriptor heap holds them now. Their use is what the
    /// root signature's ranges say.
    fn table(&self, root: Option<RootSigId>, bind: Bind, slot: u32, handle: u64) -> Vec<TableView>;
    /// The title memory `mem` maps without a gap from `addr` on, `most` bytes at most
    /// (empty where nothing is mapped): the reach of a view no resource holds, which the
    /// title points into memory of its own. `None` when nothing keeps an address space.
    fn mapped_run(&self, addr: u64, most: u64) -> Option<Span> {
        let _ = (addr, most);
        None
    }
}

/// Objects declared by a test.
#[derive(Default)]
pub struct FakeObjects {
    resources: RwLock<BTreeMap<ResourceId, ResourceInfo>>,
    signatures: RwLock<HashMap<SignatureId, Signature>>,
    tables: RwLock<HashMap<(u32, u64), Vec<TableView>>>,
    /// Title memory mapped outside any resource, if a test declares some.
    mapped: RwLock<Vec<Span>>,
}

impl FakeObjects {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resource(&self, id: u32, span: Span, kind: ResKind, subresources: u32) -> &Self {
        self.resource_with_planes(id, span, kind, subresources, subresources)
    }

    /// Declare a resource whose `plane_subresources` entries repeat for each plane.
    /// `subresources` is the total across all planes.
    pub fn resource_with_planes(
        &self,
        id: u32,
        span: Span,
        kind: ResKind,
        subresources: u32,
        plane_subresources: u32,
    ) -> &Self {
        write(&self.resources).insert(
            ResourceId(id),
            ResourceInfo {
                span,
                kind,
                subresources,
                plane_subresources,
                metadata: None,
            },
        );
        self
    }

    /// Compression data of resource `id` (declared before).
    pub fn metadata(&self, id: u32, span: Span) -> &Self {
        if let Some(r) = write(&self.resources).get_mut(&ResourceId(id)) {
            r.metadata = Some(span);
        }
        self
    }

    pub fn signature(&self, id: u32, signature: Signature) -> &Self {
        write(&self.signatures).insert(SignatureId(id), signature);
        self
    }

    /// The table at root `slot` with `handle` (whatever the bind and root signature).
    pub fn table(&self, slot: u32, handle: u64, views: Vec<TableView>) -> &Self {
        write(&self.tables).insert((slot, handle), views);
        self
    }

    /// Title memory mapped at `span`, holding no resource.
    pub fn mapped(&self, span: Span) -> &Self {
        write(&self.mapped).push(span);
        self
    }
}

fn read<T>(l: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn write<T>(l: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Objects for FakeObjects {
    fn resource(&self, id: ResourceId) -> Option<ResourceInfo> {
        read(&self.resources).get(&id).copied()
    }

    fn resource_at(&self, addr: u64) -> Option<(ResourceId, ResourceInfo)> {
        read(&self.resources)
            .iter()
            .find(|(_, r)| r.span.start <= addr && addr < r.span.end)
            .map(|(id, r)| (*id, *r))
    }

    fn signature(&self, id: SignatureId) -> Option<Signature> {
        read(&self.signatures).get(&id).cloned()
    }

    fn table(&self, _: Option<RootSigId>, _: Bind, slot: u32, handle: u64) -> Vec<TableView> {
        read(&self.tables)
            .get(&(slot, handle))
            .cloned()
            .unwrap_or_default()
    }

    fn mapped_run(&self, addr: u64, most: u64) -> Option<Span> {
        let mapped = read(&self.mapped);
        let limit = addr.saturating_add(most);
        let mut end = addr;
        while end < limit {
            let Some(s) = mapped.iter().find(|s| s.start <= end && end < s.end) else {
                break;
            };
            end = s.end;
        }
        Some(Span::new(addr, end.min(limit)))
    }
}
