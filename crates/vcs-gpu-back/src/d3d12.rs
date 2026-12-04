//! [`Host`] on a Direct3D 12 device, the flip-model [`SwapChain`], and `vcs-res`'s
//! `Submission` seam ([`ResSubmission`]).
//!
//! - **Queues**: one per title queue, of the kind [`crate::barrier::host_kind`] gives,
//!   each with a fence signalled after every `ExecuteCommandLists`.
//! - **Lists**: kept until their queue's fence passes, then reset and given out again by
//!   [`Host::open`] (on the workers, so the submitting thread resets nothing). Direct and
//!   compute lists start with the shader-visible view and sampler heaps `desc` fills
//!   bound ([`D3d12Host::set_view_heap`], [`D3d12Host::set_sampler_heap`]).
//! - **Barriers**: enhanced (`ID3D12GraphicsCommandList7::Barrier`) when
//!   `D3D12_OPTIONS12` says the runtime has them (the Agility SDK level the program
//!   ships), legacy `ResourceBarrier` otherwise.
//! - **Uploads** (on the backend's one upload queue): a staging's slices are copied into
//!   an upload ring ([`crate::ring`]) and from there into the card's copy of title memory, located by
//!   [`CardSpace`] (`mem`'s card side, [`crate::card`]; until it is installed, uploads
//!   are refused). The card side also maps title memory before a submission's uploads,
//!   and copies out what a submission writes before and after it, in lists of their own.
//! - **Timers** for the bench ([`timing`]): time inside `ExecuteCommandLists`, and GPU
//!   timestamps around each list once [`D3d12Host::time_lists`] asks for them.

use std::collections::HashMap;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use vcs_graph::{Plane, ResourceId, TimeSource};
use vcs_mem::{PhysSpan, Staging};
use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
// The D3D12 namespace is used by hundreds of names here.
#[allow(clippy::wildcard_imports)]
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING,
    DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
    DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIAdapter1, IDXGIFactory2, IDXGIFactory4, IDXGIFactory5,
    IDXGISwapChain3,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_DEVICE_REMOVED, DXGI_FEATURE_PRESENT_ALLOW_TEARING, DXGI_MWA_NO_ALT_ENTER,
    DXGI_MWA_NO_WINDOW_CHANGES,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

use crate::backend::Inbox;
use crate::barrier::{Access, BarrierModel, HostBarrier, Layout, Sub, Sync};
use crate::host::{
    Host, HostError, HostFenceId, HostKind, HostPriority, HostQueueId, LOST, ResKind,
};
use crate::mem_bridge::lock;
use crate::present::{PresentOutcome, Presenter};
use crate::ring::{Ring, RingFull};

fn failed(what: &'static str) -> impl Fn(windows::core::Error) -> HostError {
    move |e| {
        crate::removed::check(what, e.code().0);
        HostError::Failed(what, e.code().0)
    }
}

fn read<T>(l: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn write<T>(l: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(std::sync::PoisonError::into_inner)
}

const fn list_type(kind: HostKind) -> D3D12_COMMAND_LIST_TYPE {
    match kind {
        HostKind::Direct => D3D12_COMMAND_LIST_TYPE_DIRECT,
        HostKind::Compute => D3D12_COMMAND_LIST_TYPE_COMPUTE,
        HostKind::Copy => D3D12_COMMAND_LIST_TYPE_COPY,
    }
}

const fn kind_index(kind: HostKind) -> usize {
    match kind {
        HostKind::Direct => 0,
        HostKind::Compute => 1,
        HostKind::Copy => 2,
    }
}

/// Where `mem`'s card side keeps the card's copy of a physical range: a buffer and the
/// offset of the range's first byte in it. A range given to `locate` lies within one
/// buffer for [`contiguous`](Self::contiguous) bytes from its start.
///
/// The rest is what the card side does around a submission, each called by the host
/// where the backend asks for it ([`Host::card_map`], [`Host::card_before`],
/// [`Host::card_after`]); by default it does nothing.
pub trait CardSpace: Send + std::marker::Sync {
    fn locate(&self, phys: PhysSpan) -> Option<(ID3D12Resource, u64)>;
    /// Bytes from `phys`'s start that lie one after another where `locate` puts it.
    fn contiguous(&self, phys: PhysSpan) -> u64 {
        phys.span.len()
    }
    /// Makes the mapping changes since the last call before `queue` runs anything further.
    /// Unmappings and changes go after the work of every queue in `behind` (its fence and
    /// the value to wait for): a tile is never remapped under work still reading or
    /// writing it. `bounded`: some queue's value stops before a fence wait not met yet.
    fn map_on(&self, _queue: &ID3D12CommandQueue, _behind: &[(ID3D12Fence, u64)], _bounded: bool) {}
    /// Whether submission `seq` has writes to copy out.
    fn reads_back(&self, _seq: u64) -> bool {
        false
    }
    /// Records the copy of `seq`'s writes as they are before it.
    fn record_before(&self, _list: &ID3D12GraphicsCommandList, _seq: u64) {}
    /// Records the copy of `seq`'s writes after it.
    fn record_after(&self, _list: &ID3D12GraphicsCommandList, _seq: u64) {}
    /// The copies after `seqs` ran in a call that ends when `fence` reaches `value`.
    fn executed(&self, _seqs: &[u64], _fence: &ID3D12Fence, _value: u64) {}
}

impl<T: CardSpace + ?Sized> CardSpace for Arc<T> {
    fn locate(&self, phys: PhysSpan) -> Option<(ID3D12Resource, u64)> {
        (**self).locate(phys)
    }
    fn contiguous(&self, phys: PhysSpan) -> u64 {
        (**self).contiguous(phys)
    }
    fn map_on(&self, queue: &ID3D12CommandQueue, behind: &[(ID3D12Fence, u64)], bounded: bool) {
        (**self).map_on(queue, behind, bounded);
    }
    fn reads_back(&self, seq: u64) -> bool {
        (**self).reads_back(seq)
    }
    fn record_before(&self, list: &ID3D12GraphicsCommandList, seq: u64) {
        (**self).record_before(list, seq);
    }
    fn record_after(&self, list: &ID3D12GraphicsCommandList, seq: u64) {
        (**self).record_after(list, seq);
    }
    fn executed(&self, seqs: &[u64], fence: &ID3D12Fence, value: u64) {
        (**self).executed(seqs, fence, value);
    }
}

struct HostQ {
    queue: ID3D12CommandQueue,
    kind: HostKind,
    priority: HostPriority,
    fence_id: HostFenceId,
    fence: ID3D12Fence,
    /// The last value signalled; held while executing so values follow call order.
    value: Mutex<u64>,
    /// Fence waits sent to the queue and not met when last looked at: the fence, the
    /// value, and the queue's own value before the wait ([`D3d12Host::card_map`]).
    waits: Mutex<Vec<(ID3D12Fence, u64, u64)>>,
}

struct Retired {
    list: ID3D12GraphicsCommandList,
    alloc: ID3D12CommandAllocator,
    fence: ID3D12Fence,
    value: u64,
}

/// An open list.
pub struct D3d12Rec {
    pub list: ID3D12GraphicsCommandList,
    pub alloc: ID3D12CommandAllocator,
    pub kind: HostKind,
    /// Whether an encoder has bound its pair of shader-visible heaps (views and
    /// samplers) on this list; false when the list is opened.
    pub heaps_set: bool,
    /// What an encoder keeps for this list while it is recorded (its plan, its place in
    /// buffers of its own); `None` when the list is opened, dropped when it is closed.
    /// Objects the card reads must not live only here.
    pub own: Option<Box<dyn std::any::Any + Send>>,
    list7: Option<ID3D12GraphicsCommandList7>,
    regions: Vec<u64>,
    /// Its timestamps' first slot, when lists are timed.
    stamp: Option<u32>,
    /// Submissions whose writes this list copies out.
    card_seqs: Vec<u64>,
    /// Open until executed (`views::Lists`).
    ticket: Option<views::Ticket>,
}

/// A closed list.
pub struct D3d12List {
    pub list: ID3D12GraphicsCommandList,
    pub alloc: ID3D12CommandAllocator,
    pub kind: HostKind,
    regions: Vec<u64>,
    card_seqs: Vec<u64>,
    /// Open until executed (`views::Lists`).
    ticket: Option<views::Ticket>,
}

// SAFETY: a list is recorded by one thread at a time (it moves between threads, it is
// never shared); D3D12 allows a list and its allocator to be used from any thread.
unsafe impl Send for D3d12Rec {}
// SAFETY: as above.
unsafe impl Send for D3d12List {}

struct Upload {
    buffer: ID3D12Resource,
    mapped: *mut u8,
    ring: Ring,
}

/// Bytes of the upload ring. Probe #2 read 12.5 MB of constants a frame, 5 % of it
/// rewritten; 64 MiB holds several frames of that.
pub const UPLOAD_RING: u64 = 64 << 20;
/// Most bytes one copy from the ring takes (a quarter of the ring at most): a staged
/// range longer than that, as a render target is, goes in several copies, so a staging
/// of any size streams through the ring.
pub const UPLOAD_PIECE: u64 = 16 << 20;

use views::Marks;

/// [`Host`] on a D3D12 device.
pub struct D3d12Host {
    device: ID3D12Device,
    model: BarrierModel,
    queues: RwLock<Vec<Arc<HostQ>>>,
    fences: RwLock<Vec<ID3D12Fence>>,
    pools: [Mutex<Vec<Retired>>; 3],
    resources: RwLock<HashMap<ResourceId, (ID3D12Resource, ResKind)>>,
    view_heap: RwLock<Option<ID3D12DescriptorHeap>>,
    sampler_heap: RwLock<Option<ID3D12DescriptorHeap>>,
    /// The presenter's output, the texture compositions render into ([`SwapChain`]).
    output: RwLock<Option<ID3D12Resource>>,
    card: RwLock<Option<Box<dyn CardSpace>>>,
    upload: Mutex<Option<Upload>>,
    /// Bytes of the upload ring, when it is made.
    upload_bytes: u64,
    /// Host copies of title resources the title released, kept until every queue has
    /// passed the work executed before the release (work recorded on them may still run).
    released: Mutex<Vec<(ID3D12Resource, Marks)>>,
    timers: timing::Timers,
    /// The textures the card only reads, and the filling of their copies.
    read_only: fill::ReadOnly,
    /// Host textures for image views made from memory, by description, and when they
    /// are released ([`views`]).
    views: Mutex<views::ViewCopies>,
    /// Lists opened and not executed yet, which released view copies wait for.
    lists: views::Lists,
    /// View copies released, until the card is done with them.
    view_releases: Mutex<views::Releases<ID3D12Resource>>,
    /// What those are made for ([`ViewCensus`]).
    view_census: Mutex<ViewCensus>,
    /// Debug-layer message kinds reported so far ([`Self::debug_report`]).
    debug_seen: Mutex<std::collections::HashSet<i32>>,
    /// Barriers dropped: the host knows no resource of that number.
    unknown_barriers: std::sync::atomic::AtomicU64,
    /// Why ([`unknown::Unknown`]).
    unknown: Mutex<unknown::Unknown>,
    /// The companions of depth buffers the title writes through unordered access, by
    /// title resource ([`crate::companion`]).
    companions: RwLock<HashMap<ResourceId, companions::Companions>>,
    /// What they did.
    companion_counters: Mutex<crate::companion::CompanionCounters>,
}

/// An image view's texture: address, dimension, width, height, layers, mips, format,
/// layout.
type ViewTextureKey = views::Key;

/// Where the address of an image view made from memory lies, for [`ViewCensus`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewAddress {
    /// Inside a resource the title has now.
    LiveResource,
    /// Inside one it released.
    ReleasedResource,
    /// In no resource the title ever made.
    NeverResource,
}

/// The census of the host textures made for image views from memory: how many and how
/// many bytes by where their address lies; addresses with more than one (and which part
/// of the description differs from the last one made there); and how many live ones were
/// asked for by a view made lately. Made counts since the start: what is live and what was
/// released is the view copies' line ([`views::ViewCounters`]).
#[derive(Default)]
struct ViewCensus {
    made: [u64; 3],
    bytes: [u64; 3],
    /// The last description made at each address and how many were, and the addresses
    /// with more than one.
    last: HashMap<u64, (ViewTextureKey, u32)>,
    shared_addresses: u64,
    /// Counts of the part that differs from the address's last description: dimension,
    /// width, height, layers, mips, format, layout.
    differs: [u64; 7],
    /// When each was last asked for (a view of it made).
    asked: HashMap<ResourceId, Instant>,
}

impl ViewCensus {
    fn made(&mut self, id: ResourceId, key: ViewTextureKey, at: ViewAddress, bytes: u64) {
        let k = at as usize;
        self.made[k] += 1;
        self.bytes[k] += bytes;
        let (last, n) = self.last.entry(key.0).or_insert((key, 0));
        *n += 1;
        let old = std::mem::replace(last, key);
        if *n == 2 {
            self.shared_addresses += 1;
        }
        if *n >= 2 {
            let fields = [old.1 != key.1, old.2 != key.2, old.3 != key.3, old.4 != key.4, old.5 != key.5, old.6 != key.6, old.7 != key.7];
            for (n, d) in self.differs.iter_mut().zip(fields) {
                *n += u64::from(d);
            }
        }
        self.asked.insert(id, Instant::now());
    }

    fn line(&self, within: Duration) -> String {
        let lately = self.asked.values().filter(|t| t.elapsed() <= within).count();
        format!(
            "view copies made {:?} (live, released, never a resource), bytes {:?} MiB, addresses with more than one {}, differing in [dimension, width, height, layers, mips, format, layout] {:?}, asked for in the last {} s {} of {}",
            self.made,
            self.bytes.map(|b| b >> 20),
            self.shared_addresses,
            self.differs,
            within.as_secs(),
            lately,
            self.asked.len()
        )
    }
}

pub use views::VIEW_TEXTURES;

// SAFETY: D3D12 devices, queues, fences and resources are free-threaded; the lists
// kept in the pools are only touched under their mutex; the upload ring's mapped
// pointer is only written under its mutex, to regions no queue is reading.
unsafe impl Send for D3d12Host {}
// SAFETY: as above.
unsafe impl std::marker::Sync for D3d12Host {}

/// The clock the title is given for its queues: the performance counter. The device
/// layer reports its frequency as the queues' timestamp frequency, and its reading as
/// both halves of a clock calibration (GPU and CPU together), so a GPU clock value is a
/// reading of it, and so is a system clock value.
///
/// Before, a GPU clock label landed the host card's own timestamp: another frequency
/// and another origin than the ones the title was told, so every GPU time the title
/// measured from such values was off by a scale factor and an offset (#175).
#[must_use]
pub fn clock_reading(_source: TimeSource) -> u64 {
    let mut n = 0i64;
    // SAFETY: an out-pointer to a local; the call cannot fail on any supported Windows.
    let _ = unsafe { windows::Win32::System::Performance::QueryPerformanceCounter(&raw mut n) };
    n.cast_unsigned()
}

/// Whether the runtime and driver take enhanced barriers.
#[must_use]
pub fn enhanced_barriers(device: &ID3D12Device) -> bool {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: a feature structure of its size; an older runtime returns an error.
    let known = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS12,
            (&raw mut o).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
        )
    };
    known.is_ok() && o.EnhancedBarriersSupported.as_bool()
}

impl D3d12Host {
    /// A host on `device`. `force_legacy` takes legacy barriers even where enhanced ones
    /// exist (to test the fallback on a card that has both).
    pub fn new(device: &ID3D12Device, force_legacy: bool) -> Result<Self, HostError> {
        let model = if !force_legacy && enhanced_barriers(device) {
            BarrierModel::Enhanced
        } else {
            BarrierModel::Legacy
        };
        Ok(Self {
            device: device.clone(),
            model,
            queues: RwLock::new(Vec::new()),
            fences: RwLock::new(Vec::new()),
            pools: [
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
            ],
            resources: RwLock::new(HashMap::new()),
            view_heap: RwLock::new(None),
            sampler_heap: RwLock::new(None),
            output: RwLock::new(None),
            card: RwLock::new(None),
            upload: Mutex::new(None),
            upload_bytes: UPLOAD_RING,
            released: Mutex::new(Vec::new()),
            timers: timing::Timers::default(),
            read_only: fill::ReadOnly::default(),
            views: Mutex::new(views::ViewCopies::default()),
            lists: views::Lists::default(),
            view_releases: Mutex::new(views::Releases::default()),
            view_census: Mutex::new(ViewCensus::default()),
            debug_seen: Mutex::new(std::collections::HashSet::new()),
            unknown_barriers: std::sync::atomic::AtomicU64::new(0),
            unknown: Mutex::new(unknown::Unknown::default()),
            companions: RwLock::new(HashMap::new()),
            companion_counters: Mutex::new(crate::companion::CompanionCounters::default()),
        })
    }

    /// The host with an upload ring of `bytes` instead of [`UPLOAD_RING`] (tests: a
    /// staging larger than the ring).
    #[must_use]
    pub const fn with_upload_ring(mut self, bytes: u64) -> Self {
        self.upload_bytes = bytes;
        self
    }

    #[must_use]
    pub fn device(&self) -> &ID3D12Device {
        &self.device
    }

    /// The D3D12 queue behind a host queue (for a swap chain).
    #[must_use]
    pub fn raw_queue(&self, queue: HostQueueId) -> ID3D12CommandQueue {
        read(&self.queues)[queue.0 as usize].queue.clone()
    }

    /// The D3D12 fence behind a host fence.
    #[must_use]
    pub fn raw_fence(&self, fence: HostFenceId) -> ID3D12Fence {
        read(&self.fences)[fence.0 as usize].clone()
    }

    /// A title resource's host resource, for barriers. With enhanced barriers, a
    /// texture made by the legacy calls must be in the common state when first given to
    /// the graph (declared `State::COMMON`): D3D12 only lets such textures move between
    /// the two barrier models through the common layout.
    pub fn register(&self, id: ResourceId, resource: &ID3D12Resource, kind: ResKind) {
        write(&self.resources).insert(id, (resource.clone(), kind));
    }

    pub fn unregister(&self, id: ResourceId) {
        write(&self.resources).remove(&id);
    }

    /// The shader-visible view heap (`vcs_desc::d3d12::D3d12Host::heap`), bound on every
    /// direct and compute list opened from now on.
    pub fn set_view_heap(&self, heap: Option<ID3D12DescriptorHeap>) {
        *write(&self.view_heap) = heap;
    }

    /// The shader-visible view heap lists are opened with, if one is set.
    #[must_use]
    pub fn view_heap(&self) -> Option<ID3D12DescriptorHeap> {
        read(&self.view_heap).clone()
    }

    /// The shader-visible sampler heap holding the title's samplers
    /// (`vcs_desc::d3d12::D3d12Host::sampler_heap`), bound with the view heap on every
    /// direct and compute list opened from now on.
    pub fn set_sampler_heap(&self, heap: Option<ID3D12DescriptorHeap>) {
        *write(&self.sampler_heap) = heap;
    }

    /// The shader-visible sampler heap lists are opened with, if one is set.
    #[must_use]
    pub fn sampler_heap(&self) -> Option<ID3D12DescriptorHeap> {
        read(&self.sampler_heap).clone()
    }

    /// The texture compositions render into (the swap chain's output, left in the
    /// render-target state between calls), set by the chain when it is made.
    pub fn set_output(&self, output: Option<ID3D12Resource>) {
        *write(&self.output) = output;
    }

    /// The texture compositions render into, if a presenter set one.
    #[must_use]
    pub fn output(&self) -> Option<ID3D12Resource> {
        read(&self.output).clone()
    }

    /// The host copy of title texture `id` for a view: the one made at its creation (a
    /// texture the card writes), or, for a texture the card only reads, one made now and
    /// filled from title memory before the next submission ([`fill`]).
    pub fn read_only_copy(&self, id: ResourceId) -> Option<ID3D12Resource> {
        if let Some(r) = self.resource(id) {
            return Some(r);
        }
        let desc = self.read_only.to_make(id)?;
        // Made writable where the format allows (a shader may write it through a view the
        // title made for that: `written_on_card`), else as the title made it.
        // Never in a stand-in ([`vcs_desc::formats::stand_in`]): its fills copy the title's
        // bytes as they are.
        let format = crate::resources::host_format(desc.format);
        let made = if typed_uav(&self.device, format) && vcs_desc::d3d12::target_stand_in(&self.device, format) == format {
            let writable = crate::resources::TitleResourceDesc { flags: desc.flags | 0x4, ..desc };
            title_texture(&self.device, &writable).or_else(|_| title_texture(&self.device, &desc))
        } else {
            title_texture(&self.device, &desc)
        };
        match made {
            Ok(r) => {
                self.register(id, &r, ResKind::Texture);
                self.read_only.made(id);
                Some(r)
            }
            Err(e) => {
                tracing::warn!(%e, id = id.0, "no host copy of a texture the card only reads");
                self.read_only.forget(id);
                None
            }
        }
    }

    /// A host texture for an image view the title made from memory, with no resource:
    /// one per description (address, size, format, layout), made on first ask and filled
    /// as the read-only textures' copies are, under a number of the host's own.
    /// A new description over another texture's bytes releases that one's copy at the
    /// next [`views_tick`](Self::views_tick) ([`views`]).
    pub fn view_texture(&self, desc: crate::resources::TitleResourceDesc, at: ViewAddress) -> Option<(ResourceId, ID3D12Resource)> {
        let key = view_key(&desc);
        let bytes = fill::title_bytes(&desc).unwrap_or(0);
        let asked = {
            let mut v = lock(&self.views);
            let asked = v.ask(key, bytes, Instant::now());
            if let views::Asked::New(id) = asked {
                self.read_only.told(id, desc);
            }
            asked
        };
        let id = asked.id();
        let mut census = lock(&self.view_census);
        if matches!(asked, views::Asked::New(_)) {
            census.made(id, key, at, bytes);
        } else {
            census.asked.insert(id, Instant::now());
        }
        drop(census);
        Some((id, self.read_only_copy(id)?))
    }

    /// Whether the view of `desc` has a live host copy (a direct slot naming it is made
    /// again, not null, after a release at its address).
    #[must_use]
    pub fn view_live(&self, desc: &crate::resources::TitleResourceDesc) -> bool {
        lock(&self.views).live(&view_key(desc))
    }

    /// The generation of views at `address` from copies released there (0: none was),
    /// to mix into the view's generation ([`views::ViewCopies::generation`]).
    #[must_use]
    pub fn view_generation(&self, address: u64) -> u32 {
        lock(&self.views).generation(address)
    }

    /// Tables for draws named the image views at `addresses`: their copies are in use
    /// (idle ones are checked again before the next submission).
    pub fn views_named(&self, addresses: &[u64]) {
        if addresses.is_empty() {
            return;
        }
        let named = {
            let mut v = lock(&self.views);
            v.named(addresses, Instant::now());
            v.ids_at(addresses)
        };
        self.read_only.named(&named);
    }

    /// `mem`'s record of the title spans written, for the fills' worker
    /// (`VCSTORE_FILL_WRITTEN`, [`fill::Written`]).
    pub fn set_fill_written(&self, written: Arc<fill::Written>) {
        self.read_only.set_written(written);
    }

    /// `mem`'s record of the title spans written, for the fills' checks before a
    /// submission ([`fill::WrittenSpans`]).
    pub fn set_refill_written(&self, written: Arc<fill::WrittenSpans>) {
        self.read_only.set_refill_written(written);
    }

    /// The card's local memory budget and use: the view copies' cap
    /// (`VCSTORE_VIEW_LRU`, [`views`]).
    pub fn card_budget(&self, budget: u64, usage: u64) {
        lock(&self.views).set_budget(budget, usage);
    }

    /// The view copies' turn, on the submitting thread between two submissions
    /// ([`views`]): copies under textures the title made over `moved` (`texture_at`: a
    /// title texture holds the address now), unmapped (`unmapped`, asked of a few copies
    /// at a time), superseded by another texture and named by no direct slot (`referenced`),
    /// idle and, with the LRU, over
    /// the cap. The released ones' addresses get another generation, their copies stop
    /// being filled, and their host textures wait for the open lists and the queues.
    /// Returns the released copies' addresses: the caller makes the direct slots naming
    /// them null (`vcs_desc::DescHeap::views_gone`) before the next submission.
    pub fn views_tick(
        &self,
        moved: &[(u64, u64)],
        texture_at: &dyn Fn(u64) -> bool,
        referenced: &dyn Fn(u64) -> bool,
        unmapped: &mut views::Unmapped<'_>,
    ) -> Vec<u64> {
        let now = Instant::now();
        // Lists opened from here on make their tables with the new generations.
        let opened = self.lists.now();
        let gone = {
            let mut v = lock(&self.views);
            if !moved.is_empty() {
                v.title_textures(moved, texture_at);
            }
            if v.sweep_due(now) {
                v.settle(referenced);
                // Idle copies only feed the LRU: they are still checked and filled again
                // (a copy a shader reads by indexing the heap is never named by a table).
                v.sweep(now, unmapped);
                v.over_cap(referenced);
            }
            v.take_doomed(now)
        };
        let mut starts = Vec::with_capacity(gone.len());
        if !gone.is_empty() {
            let mut census = lock(&self.view_census);
            let mut releases = lock(&self.view_releases);
            for (id, _, start) in gone {
                self.read_only.retire(id);
                census.asked.remove(&id);
                if let Some((r, _)) = write(&self.resources).remove(&id) {
                    releases.release(r, opened);
                }
                starts.push(start);
            }
            starts.sort_unstable();
            starts.dedup();
        }
        lock(&self.view_releases).pump(self.lists.oldest(), &|| self.marks(), &|f| self.completed(f));
        starts
    }

    /// The spans the view copies' next sweep would ask `unmapped` of, if one is due now
    /// ([`views::ViewCopies::sweep_spans`]): asked of `mem` with the check's other
    /// questions, under one hold of its lock.
    #[must_use]
    pub fn views_sweep_spans(&self) -> Option<Vec<(u64, u64)>> {
        lock(&self.views).sweep_spans(Instant::now())
    }

    /// The view copies in one line, for the run's 5-second line.
    #[must_use]
    pub fn views_line(&self) -> String {
        let c = lock(&self.views).counters();
        let (lists, fences) = lock(&self.view_releases).held();
        format!(
            "view copies live {} ({} MiB), released [another texture, unmapped, a title texture, LRU] {:?} (cap {} MiB), revived {}, superseded kept (a direct slot names them) {}, idle {}, woken {}, released waiting for lists {} for fences {}",
            c.live,
            c.live_bytes >> 20,
            c.released,
            c.cap >> 20,
            c.revived,
            c.superseded_kept,
            c.idle,
            c.woken,
            lists,
            fences
        )
    }

    /// A barrier names a resource the host does not know: dropped, counted by why
    /// ([`unknown`]; the first of each why said as a warning, but a buffer's, which is
    /// expected; the rest at debug).
    fn unknown_barrier(&self, resource: ResourceId) {
        self.unknown_barriers.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let read_only = self.read_only.to_make(resource).is_some();
        let (why, say) = lock(&self.unknown).note(resource, read_only);
        if say {
            tracing::warn!(?resource, why, "a barrier on a resource the host does not know, dropped (the first of its why; counted in the desc line)");
        } else {
            tracing::debug!(?resource, why, "a barrier on a resource the host does not know");
        }
    }

    /// Barriers dropped since the start: the host knew no resource of their number.
    #[must_use]
    pub fn unknown_barriers(&self) -> u64 {
        self.unknown_barriers.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Those barriers by why ([`unknown`]).
    #[must_use]
    pub fn unknown_barrier_whys(&self) -> Vec<(&'static str, u64)> {
        lock(&self.unknown).counts()
    }

    /// Where each queue stands now (the value each last signalled).
    fn marks(&self) -> Marks {
        read(&self.queues).iter().map(|q| (q.fence_id, *lock(&q.value))).collect()
    }

    /// The census of view copies ([`ViewCensus`]), for the run's line; "lately" is the
    /// last `within`.
    #[must_use]
    pub fn view_census(&self, within: Duration) -> String {
        lock(&self.view_census).line(within)
    }

    /// A copy of an image view was not made: `mem` maps nothing at its address (counted
    /// with the fills).
    pub fn view_unmapped(&self) {
        self.read_only.view_unmapped();
    }

    /// Title texture `id` is written on the card through a view (a shader writes it): its
    /// copy, if it is one the host fills from title memory, is not filled again (title
    /// memory does not see the card's writes).
    pub fn written_on_card(&self, id: ResourceId) {
        self.read_only.written_on_card(id);
    }

    /// For a copy into subresource `sub` of title texture `id` at texel `at`, of
    /// `elements` elements read from `rows`: when `id` is a texture the card only reads,
    /// the landing of those elements in its title memory ([`texcopy::landing`]), or why
    /// there is none. `None` for any other texture.
    #[must_use]
    pub fn landing(&self, id: ResourceId, sub: u32, at: [u32; 3], elements: [u32; 3], rows: texcopy::Rows) -> Option<Result<texcopy::Landing, &'static str>> {
        Some(self.read_only.layout_of(id)?.and_then(|(address, t)| texcopy::landing(address, &t, sub, at, elements, rows)))
    }

    /// The other textures the card only reads whose title bytes `span` reaches.
    #[must_use]
    pub fn read_only_overlapping(&self, id: ResourceId, span: vcs_mem::Span) -> Vec<u32> {
        self.read_only.overlapping(id, span)
    }

    /// A texture-region copy landed mip `mip` of title texture `id` in title memory (for
    /// the fills' check of what changed: [`fill::ReadOnly::landed`]).
    pub fn landed(&self, id: ResourceId, mip: u32) {
        self.read_only.landed(id, mip);
    }

    /// Title resource `id`'s host copy in one line, for draw markers: its description on
    /// the host (dimension, size, layers, mips, format) and, for a texture the card only
    /// reads, the state of its fills ([`fill::ReadOnly::describe`]). `none` when there is
    /// no host copy yet.
    #[must_use]
    pub fn copy_state(&self, id: ResourceId) -> String {
        let made = self.resource(id).map_or_else(
            || "no host copy".to_owned(),
            |r| {
                // SAFETY: a live resource of ours.
                let d = unsafe { r.GetDesc() };
                format!(
                    "host dim {} {}x{}x{} mips {} format {}",
                    d.Dimension.0, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0
                )
            },
        );
        match self.read_only.describe(id) {
            Some(f) => format!("{made}; {f}"),
            None => made,
        }
    }

    /// What the fills of the read-only textures' copies did.
    #[must_use]
    pub fn fill_counters(&self) -> fill::FillCounters {
        self.read_only.counters()
    }

    /// The read-only textures' copies not filled, by reason: how many, and the first's
    /// description.
    #[must_use]
    pub fn fill_reasons(&self) -> Vec<(&'static str, u64, String)> {
        self.read_only.reasons()
    }

    /// `mem`'s card side, for uploads.
    pub fn set_card_space(&self, card: Box<dyn CardSpace>) {
        *write(&self.card) = Some(card);
    }

    /// The host resource registered for a title resource (encoders record commands on it).
    #[must_use]
    pub fn resource(&self, id: ResourceId) -> Option<ID3D12Resource> {
        read(&self.resources).get(&id).map(|(r, _)| r.clone())
    }

    fn fence(&self, id: HostFenceId) -> Option<ID3D12Fence> {
        read(&self.fences).get(id.0 as usize).cloned()
    }

    fn add_fence(&self, fence: ID3D12Fence) -> HostFenceId {
        let mut f = write(&self.fences);
        f.push(fence);
        HostFenceId(f.len() as u32 - 1)
    }

    fn queue(&self, id: HostQueueId) -> Arc<HostQ> {
        Arc::clone(&read(&self.queues)[id.0 as usize])
    }

    /// The last submission of `queue` the card has finished (its fence's value).
    #[must_use]
    pub fn queue_completed(&self, queue: HostQueueId) -> u64 {
        // SAFETY: a fence of ours.
        unsafe { self.queue(queue).fence.GetCompletedValue() }
    }

    fn bind_heap(&self, kind: HostKind, list: &ID3D12GraphicsCommandList) {
        if kind == HostKind::Copy {
            return;
        }
        if let Some(heap) = read(&self.view_heap).as_ref() {
            let samplers = read(&self.sampler_heap).clone();
            // SAFETY: an open list of ours and live heaps.
            unsafe {
                match samplers {
                    Some(s) => list.SetDescriptorHeaps(&[Some(heap.clone()), Some(s)]),
                    None => list.SetDescriptorHeaps(&[Some(heap.clone())]),
                }
            }
        }
    }

    fn upload_ring(&self) -> Result<std::sync::MutexGuard<'_, Option<Upload>>, HostError> {
        let mut u = lock(&self.upload);
        if u.is_none() {
            let buffer = buffer(&self.device, self.upload_bytes, D3D12_HEAP_TYPE_UPLOAD)?;
            let mut mapped = std::ptr::null_mut();
            let none = D3D12_RANGE { Begin: 0, End: 0 };
            // SAFETY: an upload buffer of ours, mapped once for its life.
            unsafe { buffer.Map(0, Some(&raw const none), Some(&raw mut mapped)) }
                .map_err(failed("Map(upload ring)"))?;
            *u = Some(Upload {
                buffer,
                mapped: mapped.cast(),
                ring: Ring::new(self.upload_bytes),
            });
        }
        Ok(u)
    }

    fn record_barriers(&self, rec: &D3d12Rec, items: &[(HostBarrier, Option<ID3D12Resource>)]) {
        if items.is_empty() {
            return;
        }
        match (&rec.list7, self.model) {
            (Some(l7), BarrierModel::Enhanced) => self.enhanced_barriers(l7, items),
            (None, BarrierModel::Enhanced) => {
                tracing::error!("an enhanced host whose list has no Barrier: barriers dropped");
            }
            (_, BarrierModel::Legacy) => self.legacy_barriers(&rec.list, items),
        }
    }

    /// What the companions of depth buffers written through unordered access did
    /// ([`crate::companion`]), for the run's line.
    #[must_use]
    pub fn companion_counters(&self) -> crate::companion::CompanionCounters {
        let mut c = *lock(&self.companion_counters);
        c.inside = read(&self.companions).values().filter(|c| c.inside).count() as u64;
        c
    }

    /// The host resource a barrier names: `over` (a companion) when given, else the title
    /// resource's copy.
    fn barrier_resource(&self, resource: ResourceId, over: Option<&ID3D12Resource>) -> Option<ID3D12Resource> {
        over.cloned().or_else(|| self.resource(resource))
    }

    fn legacy_barriers(&self, list: &ID3D12GraphicsCommandList, barriers: &[(HostBarrier, Option<ID3D12Resource>)]) {
        let mut out = Vec::with_capacity(barriers.len());
        let mut held = Vec::new();
        for (b, over) in barriers {
            match *b {
                HostBarrier::Transition {
                    resource,
                    sub,
                    before,
                    after,
                } => {
                    let Some(res) = self.barrier_resource(resource, over.as_ref()) else {
                        self.unknown_barrier(resource);
                        continue;
                    };
                    out.push(D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                // SAFETY: a borrowed pointer, kept alive by `held`.
                                pResource: unsafe { std::mem::transmute_copy(&res) },
                                Subresource: subresource(sub),
                                StateBefore: D3D12_RESOURCE_STATES(before.0 as i32),
                                StateAfter: D3D12_RESOURCE_STATES(after.0 as i32),
                            }),
                        },
                    });
                    held.push(res);
                }
                HostBarrier::Uav => out.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: ManuallyDrop::new(None),
                        }),
                    },
                }),
                _ => tracing::error!(?b, "an enhanced barrier on a legacy host"),
            }
        }
        if !out.is_empty() {
            // SAFETY: an open list; every resource named is held in `held` for the call.
            unsafe { list.ResourceBarrier(&out) };
        }
        drop(held);
    }

    fn enhanced_barriers(&self, list7: &ID3D12GraphicsCommandList7, barriers: &[(HostBarrier, Option<ID3D12Resource>)]) {
        let mut textures = Vec::new();
        let mut buffers = Vec::new();
        let mut globals = Vec::new();
        let mut held = Vec::new();
        for (b, over) in barriers {
            match *b {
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
                    let Some(res) = self.barrier_resource(resource, over.as_ref()) else {
                        self.unknown_barrier(resource);
                        continue;
                    };
                    let (first, mips) = match sub {
                        Sub::All => (u32::MAX, 0),
                        Sub::One(i) => (i, 0),
                    };
                    textures.push(D3D12_TEXTURE_BARRIER {
                        SyncBefore: sync(sync_before),
                        SyncAfter: sync(sync_after),
                        AccessBefore: access(access_before),
                        AccessAfter: access(access_after),
                        LayoutBefore: layout(layout_before),
                        LayoutAfter: layout(layout_after),
                        // SAFETY: a borrowed pointer, kept alive by `held`.
                        pResource: unsafe { std::mem::transmute_copy(&res) },
                        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                            IndexOrFirstMipLevel: first,
                            NumMipLevels: mips,
                            ..Default::default()
                        },
                        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
                    });
                    held.push(res);
                }
                HostBarrier::Buffer {
                    resource,
                    sync_before,
                    sync_after,
                    access_before,
                    access_after,
                } => {
                    let Some(res) = self.resource(resource) else {
                        self.unknown_barrier(resource);
                        continue;
                    };
                    buffers.push(D3D12_BUFFER_BARRIER {
                        SyncBefore: sync(sync_before),
                        SyncAfter: sync(sync_after),
                        AccessBefore: access(access_before),
                        AccessAfter: access(access_after),
                        // SAFETY: a borrowed pointer, kept alive by `held`.
                        pResource: unsafe { std::mem::transmute_copy(&res) },
                        Offset: 0,
                        Size: u64::MAX,
                    });
                    held.push(res);
                }
                HostBarrier::Global {
                    sync_before,
                    sync_after,
                    access_before,
                    access_after,
                } => globals.push(D3D12_GLOBAL_BARRIER {
                    SyncBefore: sync(sync_before),
                    SyncAfter: sync(sync_after),
                    AccessBefore: access(access_before),
                    AccessAfter: access(access_after),
                }),
                _ => tracing::error!(?b, "a legacy barrier on an enhanced host"),
            }
        }
        let mut groups = Vec::new();
        if !globals.is_empty() {
            groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: globals.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: globals.as_ptr(),
                },
            });
        }
        if !buffers.is_empty() {
            groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: buffers.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: buffers.as_ptr(),
                },
            });
        }
        if !textures.is_empty() {
            groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_TEXTURE,
                NumBarriers: textures.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pTextureBarriers: textures.as_ptr(),
                },
            });
        }
        if !groups.is_empty() {
            // SAFETY: an open list; the arrays and resources outlive the call.
            unsafe { list7.Barrier(&groups) };
        }
        drop(held);
    }

    /// The debug layer's error and corruption messages since the last call, taken off its
    /// queue (which is cleared): each kind of message not seen before in the run with its
    /// text, and how many of each kind came. Empty without the debug layer.
    pub fn debug_report(&self) -> (Vec<String>, Vec<(i32, u64)>) {
        let Ok(queue) = self.device.cast::<ID3D12InfoQueue>() else {
            return (Vec::new(), Vec::new());
        };
        let mut seen = lock(&self.debug_seen);
        let mut new = Vec::new();
        let mut counts: Vec<(i32, u64)> = Vec::new();
        // SAFETY: the message queue of our device; each message is read into a buffer of
        // the size the first call gives; cleared once read.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                if queue.GetMessage(i, None, &raw mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buf = vec![0u64; len.div_ceil(8)];
                let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(msg), &raw mut len).is_err() {
                    continue;
                }
                let m = &*msg;
                if m.Severity != D3D12_MESSAGE_SEVERITY_ERROR && m.Severity != D3D12_MESSAGE_SEVERITY_CORRUPTION {
                    continue;
                }
                let id = m.ID.0;
                match counts.iter_mut().find(|c| c.0 == id) {
                    Some(c) => c.1 += 1,
                    None => counts.push((id, 1)),
                }
                if seen.insert(id) {
                    new.push(format!("{id}: {}", windows::core::PCSTR(m.pDescription).to_string().unwrap_or_default()));
                }
            }
            queue.ClearStoredMessages();
        }
        (new, counts)
    }

    /// The device's debug messages of error severity, if its debug layer is on.
    #[must_use]
    pub fn debug_errors(&self) -> Vec<String> {
        let Ok(queue) = self.device.cast::<ID3D12InfoQueue>() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        // SAFETY: the message queue of our device; each message is read into a buffer of
        // the size the first call gives.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut len = 0usize;
                if queue.GetMessage(i, None, &raw mut len).is_err() || len == 0 {
                    continue;
                }
                let mut buf = vec![0u64; len.div_ceil(8)];
                let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(msg), &raw mut len).is_err() {
                    continue;
                }
                let m = &*msg;
                if m.Severity == D3D12_MESSAGE_SEVERITY_ERROR
                    || m.Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION
                {
                    out.push(
                        windows::core::PCSTR(m.pDescription)
                            .to_string()
                            .unwrap_or_default(),
                    );
                }
            }
        }
        out
    }
}

fn subresource(sub: Sub) -> u32 {
    match sub {
        Sub::All => D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        Sub::One(i) => i,
    }
}

const fn sync(s: Sync) -> D3D12_BARRIER_SYNC {
    D3D12_BARRIER_SYNC(s.0 as i32)
}

const fn access(a: Access) -> D3D12_BARRIER_ACCESS {
    D3D12_BARRIER_ACCESS(a.0 as i32)
}

const fn layout(l: Layout) -> D3D12_BARRIER_LAYOUT {
    match l {
        Layout::Common => D3D12_BARRIER_LAYOUT_COMMON,
        Layout::GenericRead => D3D12_BARRIER_LAYOUT_GENERIC_READ,
        Layout::RenderTarget => D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        Layout::UnorderedAccess => D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        Layout::DepthStencilWrite => D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        Layout::DepthStencilRead => D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ,
        Layout::ShaderResource => D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        Layout::CopySource => D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        Layout::CopyDest => D3D12_BARRIER_LAYOUT_COPY_DEST,
    }
}

/// A committed buffer of `bytes` on a heap of `heap`.
pub fn buffer(
    device: &ID3D12Device,
    bytes: u64,
    heap: D3D12_HEAP_TYPE,
) -> Result<ID3D12Resource, HostError> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        // Buffers on the card are title memory, which shaders write.
        Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let state = if heap == D3D12_HEAP_TYPE_UPLOAD {
        D3D12_RESOURCE_STATE_GENERIC_READ
    } else if heap == D3D12_HEAP_TYPE_READBACK {
        D3D12_RESOURCE_STATE_COPY_DEST
    } else {
        D3D12_RESOURCE_STATE_COMMON
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain resource creation.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut out,
        )
    }
    .map_err(failed("CreateCommittedResource(buffer)"))?;
    out.ok_or(HostError::Failed("CreateCommittedResource(buffer)", 0))
}

impl Host for D3d12Host {
    type Recording = D3d12Rec;
    type List = D3d12List;

    fn model(&self) -> BarrierModel {
        self.model
    }

    fn create_queue(
        &self,
        kind: HostKind,
        priority: HostPriority,
    ) -> Result<HostQueueId, HostError> {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: list_type(kind),
            Priority: match priority {
                HostPriority::Normal => D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                HostPriority::High => D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
            },
            ..Default::default()
        };
        // SAFETY: plain object creation.
        let (queue, fence) = unsafe {
            let queue: ID3D12CommandQueue = self
                .device
                .CreateCommandQueue(&raw const desc)
                .map_err(failed("CreateCommandQueue"))?;
            let fence: ID3D12Fence = self
                .device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(failed("CreateFence"))?;
            (queue, fence)
        };
        let fence_id = self.add_fence(fence.clone());
        let mut q = write(&self.queues);
        q.push(Arc::new(HostQ {
            queue,
            kind,
            priority,
            fence_id,
            fence,
            value: Mutex::new(0),
            waits: Mutex::new(Vec::new()),
        }));
        Ok(HostQueueId(q.len() as u16 - 1))
    }

    fn queue_kind(&self, queue: HostQueueId) -> HostKind {
        self.queue(queue).kind
    }

    fn queue_priority(&self, queue: HostQueueId) -> HostPriority {
        self.queue(queue).priority
    }

    fn clock(&self, source: TimeSource) -> u64 {
        clock_reading(source)
    }

    fn queue_fence(&self, queue: HostQueueId) -> HostFenceId {
        self.queue(queue).fence_id
    }

    fn create_fence(&self, initial: u64) -> Result<HostFenceId, HostError> {
        // SAFETY: plain object creation.
        let fence: ID3D12Fence = unsafe { self.device.CreateFence(initial, D3D12_FENCE_FLAG_NONE) }
            .map_err(failed("CreateFence"))?;
        Ok(self.add_fence(fence))
    }

    fn open(&self, kind: HostKind) -> Result<D3d12Rec, HostError> {
        let reused = {
            let mut pool = lock(&self.pools[kind_index(kind)]);
            // SAFETY: reading a fence of ours.
            let at = pool
                .iter()
                .position(|r| unsafe { r.fence.GetCompletedValue() } >= r.value);
            at.map(|i| pool.swap_remove(i))
        };
        let (list, alloc) = match reused {
            Some(r) => {
                // SAFETY: the list's run has finished (its fence passed), so its
                // allocator and the list may be reset.
                unsafe {
                    r.alloc
                        .Reset()
                        .map_err(failed("ID3D12CommandAllocator::Reset"))?;
                    r.list
                        .Reset(&r.alloc, None::<&ID3D12PipelineState>)
                        .map_err(failed("ID3D12GraphicsCommandList::Reset"))?;
                }
                (r.list, r.alloc)
            }
            None => {
                // SAFETY: plain object creation; the list starts open.
                unsafe {
                    let alloc: ID3D12CommandAllocator = self
                        .device
                        .CreateCommandAllocator(list_type(kind))
                        .map_err(failed("CreateCommandAllocator"))?;
                    let list: ID3D12GraphicsCommandList = self
                        .device
                        .CreateCommandList(0, list_type(kind), &alloc, None::<&ID3D12PipelineState>)
                        .map_err(failed("CreateCommandList"))?;
                    (list, alloc)
                }
            }
        };
        self.bind_heap(kind, &list);
        let stamp = self.timers.begin(&list, kind);
        let list7 = match self.model {
            BarrierModel::Enhanced => list.cast::<ID3D12GraphicsCommandList7>().ok(),
            BarrierModel::Legacy => None,
        };
        Ok(D3d12Rec {
            list,
            alloc,
            kind,
            heaps_set: false,
            own: None,
            list7,
            regions: Vec::new(),
            stamp,
            card_seqs: Vec::new(),
            ticket: Some(self.lists.open()),
        })
    }

    fn barriers(&self, rec: &mut D3d12Rec, barriers: &[HostBarrier]) {
        let with_companions = !read(&self.companions).is_empty();
        if !with_companions {
            let items: Vec<(HostBarrier, Option<ID3D12Resource>)> = barriers.iter().map(|b| (*b, None)).collect();
            self.record_barriers(rec, &items);
            return;
        }
        // A depth buffer with companions entering or leaving unordered access: its steps
        // ([`crate::companion::plan`]) in place of its barrier, in order with the others.
        let mut items: Vec<(HostBarrier, Option<ID3D12Resource>)> = Vec::with_capacity(barriers.len());
        for b in barriers {
            let resource = match *b {
                HostBarrier::Transition { resource, .. } | HostBarrier::Texture { resource, .. } => Some(resource),
                _ => None,
            };
            let found = resource.and_then(|r| read(&self.companions).get(&r).map(|c| (r, c.shape, c.planes.clone())));
            let Some((resource, shape, planes)) = found else {
                items.push((*b, None));
                continue;
            };
            let Some(steps) = crate::companion::plan(b, &shape) else {
                items.push((*b, None));
                continue;
            };
            let Some(depth) = self.resource(resource) else {
                self.unknown_barrier(resource);
                continue;
            };
            let mut copied = false;
            for step in steps {
                match step {
                    crate::companion::Step::Barrier(crate::companion::Side::Depth, hb) => items.push((hb, None)),
                    crate::companion::Step::Barrier(crate::companion::Side::Companion(p), hb) => {
                        if let Some(c) = &planes[p as usize] {
                            items.push((hb, Some(c.clone())));
                        }
                    }
                    crate::companion::Step::Copy { plane, depth: dsub, companion, into_companion } => {
                        let Some(c) = &planes[plane as usize] else { continue };
                        self.record_barriers(rec, &items);
                        items.clear();
                        companions::copy(&rec.list, &depth, dsub, c, companion, into_companion);
                        lock(&self.companion_counters).copies += 1;
                        copied = true;
                    }
                }
            }
            if copied {
                let into = matches!(
                    *b,
                    HostBarrier::Transition { after, .. } if after.0 & crate::barrier::Legacy::UNORDERED_ACCESS.0 != 0
                ) || matches!(*b, HostBarrier::Texture { layout_after: Layout::UnorderedAccess, .. });
                let k = rec.kind as usize;
                {
                    let mut counters = lock(&self.companion_counters);
                    if into {
                        counters.enters[k] += 1;
                    } else {
                        counters.leaves[k] += 1;
                    }
                }
                if let Some(c) = write(&self.companions).get_mut(&resource) {
                    c.inside = into;
                }
            }
        }
        self.record_barriers(rec, &items);
    }

    fn upload(&self, rec: &mut D3d12Rec, staging: &Arc<Staging>, from: u64) -> Result<Option<u64>, HostError> {
        let card = read(&self.card);
        let card = card.as_ref().ok_or(HostError::Unsupported(
            "uploads before mem's card space is installed",
        ))?;
        let mut guard = self.upload_ring()?;
        let piece_max = guard.as_ref().map_or(UPLOAD_PIECE, |u| u.ring.size() / 4).min(UPLOAD_PIECE);
        if let Some(up) = guard.as_mut() {
            up.ring.free(|f| self.completed(f));
        }
        for (at, to, bytes) in staged_from(staging, from)
            .flat_map(|(at, to, bytes)| pieces(&**card, to, bytes, piece_max).map(move |(p, b)| (at + (p.span.start - to.span.start), p, b)))
        {
            let (dst, offset) = card.locate(to).ok_or(HostError::Unsupported(
                "a staged range the card space does not hold",
            ))?;
            let up = guard.as_mut().expect("made above");
            let region = loop {
                match up.ring.alloc(bytes.len() as u64, 16) {
                    Ok(r) => break r,
                    Err(RingFull::WaitFor(f, v)) => {
                        // The oldest copies are still being read: wait for them (a stall
                        // of the submitting thread).
                        let fence = self.fence(f).ok_or(HostError::Unsupported("fence"))?;
                        wait_fence(&fence, v, Duration::from_secs(5))?;
                        up.ring.free(|f| self.completed(f));
                    }
                    // The ring is full of this list's own copies: the caller runs them
                    // and goes on from here in a new list.
                    Err(RingFull::Untagged) if !rec.regions.is_empty() => return Ok(Some(at)),
                    Err(RingFull::Untagged) => {
                        return Err(HostError::Unsupported(
                            "the upload ring is held by copies of a list not run",
                        ));
                    }
                    Err(RingFull::TooLarge) => {
                        return Err(HostError::Unsupported("a staged piece larger than the upload ring"));
                    }
                }
            };
            // SAFETY: the region is ours until its fence passes; the mapping is the
            // ring's buffer, as long as the ring.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    up.mapped.add(region.offset as usize),
                    bytes.len(),
                );
                rec.list.CopyBufferRegion(
                    &dst,
                    offset,
                    &up.buffer,
                    region.offset,
                    bytes.len() as u64,
                );
            }
            rec.regions.push(region.id);
        }
        Ok(None)
    }

    fn before_segment(&self, queue: HostQueueId) {
        self.read_only.fill(self, queue);
    }

    fn presented(&self) {
        self.read_only.presented();
    }

    fn card_map(&self, queue: HostQueueId) {
        if let Some(card) = read(&self.card).as_ref() {
            // Every queue's work so far, this one's included: the card's own queue
            // remaps tiles, and D3D12 refuses a remap of tiles another queue's work in
            // flight still uses (debug layer error 1047). A queue with a fence wait not
            // met yet counts only up to that wait: its signal may be sent later, behind
            // the wait for these mappings (a title fence signalled on another queue, or
            // by the CPU), and waiting past it could hang every queue.
            let mut bounded = false;
            let behind: Vec<(ID3D12Fence, u64)> = read(&self.queues)
                .iter()
                .filter_map(|q| {
                    let value = *lock(&q.value);
                    let mut waits = lock(&q.waits);
                    unmet(&mut waits);
                    let upto = waits.iter().map(|&(_, _, at)| at).min().unwrap_or(value);
                    bounded |= upto < value;
                    (upto > 0).then(|| (q.fence.clone(), upto))
                })
                .collect();
            card.map_on(&self.queue(queue).queue, &behind, bounded);
        }
    }

    fn card_reads_back(&self, seq: u64) -> bool {
        read(&self.card).as_ref().is_some_and(|c| c.reads_back(seq))
    }

    fn card_before(&self, rec: &mut D3d12Rec, seq: u64) {
        if let Some(card) = read(&self.card).as_ref() {
            card.record_before(&rec.list, seq);
        }
    }

    fn card_after(&self, rec: &mut D3d12Rec, seq: u64) {
        if let Some(card) = read(&self.card).as_ref() {
            card.record_after(&rec.list, seq);
            rec.card_seqs.push(seq);
        }
    }

    fn close(&self, rec: D3d12Rec) -> Result<D3d12List, HostError> {
        self.timers.end(&rec.list, rec.kind, rec.stamp);
        // SAFETY: an open list of ours.
        unsafe { rec.list.Close() }.map_err(failed("ID3D12GraphicsCommandList::Close"))?;
        Ok(D3d12List {
            list: rec.list,
            alloc: rec.alloc,
            kind: rec.kind,
            regions: rec.regions,
            card_seqs: rec.card_seqs,
            ticket: rec.ticket,
        })
    }

    fn execute(&self, queue: HostQueueId, lists: Vec<D3d12List>) -> Result<u64, HostError> {
        let q = self.queue(queue);
        let raw: Vec<Option<ID3D12CommandList>> = lists
            .iter()
            .map(|l| l.list.cast::<ID3D12CommandList>().ok())
            .collect();
        let value = {
            let mut v = lock(&q.value);
            *v += 1;
            let since = std::time::Instant::now();
            // SAFETY: closed lists of ours, then a signal of the queue's fence.
            unsafe {
                q.queue.ExecuteCommandLists(&raw);
                q.queue.Signal(&q.fence, *v).map_err(failed("Signal"))?;
            }
            self.timers.executed(since);
            *v
        };
        let seqs: Vec<u64> = lists.iter().flat_map(|l| l.card_seqs.iter().copied()).collect();
        if !seqs.is_empty()
            && let Some(card) = read(&self.card).as_ref()
        {
            card.executed(&seqs, &q.fence, value);
        }
        if lists.iter().any(|l| !l.regions.is_empty())
            && let Some(up) = lock(&self.upload).as_mut()
        {
            for l in &lists {
                for &id in &l.regions {
                    up.ring.tag(id, (q.fence_id, value));
                }
            }
        }
        let mut pool = lock(&self.pools[kind_index(q.kind)]);
        for l in lists {
            pool.push(Retired {
                list: l.list,
                alloc: l.alloc,
                fence: q.fence.clone(),
                value,
            });
            // Executed, its fence value signalled: no longer open (`views::Lists`).
            drop(l.ticket);
        }
        Ok(value)
    }

    fn executed(&self, queue: HostQueueId) -> u64 {
        *lock(&self.queue(queue).value)
    }

    fn signal(&self, queue: HostQueueId, fence: HostFenceId, value: u64) -> Result<(), HostError> {
        let q = self.queue(queue);
        let f = self.fence(fence).ok_or(HostError::Unsupported("fence"))?;
        // SAFETY: a queue and a fence of ours.
        unsafe { q.queue.Signal(&f, value) }.map_err(failed("Signal"))
    }

    fn wait(&self, queue: HostQueueId, fence: HostFenceId, value: u64) -> Result<(), HostError> {
        let q = self.queue(queue);
        let f = self.fence(fence).ok_or(HostError::Unsupported("fence"))?;
        // Kept while not met: the card's remaps do not wait past it ([`Self::card_map`]).
        // SAFETY: a fence of ours.
        if unsafe { f.GetCompletedValue() } < value {
            let at = *lock(&q.value);
            let mut waits = lock(&q.waits);
            unmet(&mut waits);
            waits.push((f.clone(), value, at));
        }
        // SAFETY: a queue and a fence of ours.
        unsafe { q.queue.Wait(&f, value) }.map_err(failed("Wait"))
    }

    fn signal_cpu(&self, fence: HostFenceId, value: u64) -> Result<(), HostError> {
        let f = self.fence(fence).ok_or(HostError::Unsupported("fence"))?;
        // SAFETY: a fence of ours.
        unsafe { f.Signal(value) }.map_err(failed("ID3D12Fence::Signal"))
    }

    fn completed(&self, fence: HostFenceId) -> u64 {
        // SAFETY: a fence of ours.
        self.fence(fence)
            .map_or(0, |f| unsafe { f.GetCompletedValue() })
    }

    fn wait_cpu(
        &self,
        targets: &[(HostFenceId, u64)],
        timeout: Duration,
    ) -> Result<bool, HostError> {
        let mut fences = Vec::with_capacity(targets.len());
        let mut values = Vec::with_capacity(targets.len());
        for &(f, v) in targets {
            let c = self.completed(f);
            if c == LOST {
                crate::removed::check("a fence's completed value (wait)", DXGI_ERROR_DEVICE_REMOVED.0);
                return Err(HostError::Lost);
            }
            if c >= v {
                return Ok(true);
            }
            fences.push(self.fence(f));
            values.push(v);
        }
        if fences.is_empty() {
            return Ok(true);
        }
        let device1: ID3D12Device1 = self.device.cast().map_err(failed("ID3D12Device1"))?;
        // SAFETY: an event of our own for this wait, closed before returning; the fences
        // and values outlive the call.
        unsafe {
            let event = CreateEventW(None, false, false, None).map_err(failed("CreateEventW"))?;
            let set = device1.SetEventOnMultipleFenceCompletion(
                fences.as_ptr(),
                values.as_ptr(),
                fences.len() as u32,
                D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY,
                event,
            );
            let r = WaitForSingleObject(
                event,
                timeout.as_millis().min(u128::from(u32::MAX - 1)) as u32,
            );
            let _ = CloseHandle(event);
            set.map_err(failed("SetEventOnMultipleFenceCompletion"))?;
            Ok(r == WAIT_OBJECT_0)
        }
    }

    fn resource_kind(&self, resource: ResourceId) -> ResKind {
        read(&self.resources)
            .get(&resource)
            .map_or(ResKind::Texture, |(_, k)| *k)
    }
}

/// A staging's slices from byte `from` (counted in title bytes over its slices, in
/// order): each with the position of its first byte.
fn staged_from(staging: &Staging, from: u64) -> impl Iterator<Item = (u64, PhysSpan, &[u8])> + '_ {
    let mut pos = 0u64;
    staging.slices().filter_map(move |(to, bytes)| {
        let start = pos;
        pos += to.span.len();
        if pos <= from {
            return None;
        }
        let skip = from.saturating_sub(start);
        let to = PhysSpan::new(to.backing, vcs_mem::Span::new(to.span.start + skip, to.span.end));
        let bytes = bytes.get(skip as usize..).unwrap_or_default();
        Some((start + skip, to, bytes))
    })
}

/// A staged slice cut where the card space's buffer stops being contiguous, and into
/// copies of at most `most` bytes.
fn pieces<'a>(
    card: &'a dyn CardSpace,
    to: PhysSpan,
    bytes: &'a [u8],
    most: u64,
) -> impl Iterator<Item = (PhysSpan, &'a [u8])> + 'a {
    let mut done = 0u64;
    std::iter::from_fn(move || {
        let len = to.span.len();
        if done >= len {
            return None;
        }
        let start = to.span.start + done;
        let rest = PhysSpan::new(to.backing, vcs_mem::Span::new(start, to.span.end));
        let n = card.contiguous(rest).clamp(1, len - done).min(most.max(1));
        let piece = PhysSpan::new(to.backing, vcs_mem::Span::new(start, start + n));
        // A staging of a side that keeps versions carries no bytes.
        let b = bytes.get(done as usize..(done + n) as usize).unwrap_or_default();
        done += n;
        Some((piece, b))
    })
}

/// Waits on the CPU for `fence` to reach `value`.
/// Keeps the fence waits of a queue not met yet.
fn unmet(waits: &mut Vec<(ID3D12Fence, u64, u64)>) {
    // SAFETY: fences of ours.
    waits.retain(|(f, value, _)| unsafe { f.GetCompletedValue() } < *value);
}

pub(crate) fn wait_fence(fence: &ID3D12Fence, value: u64, timeout: Duration) -> Result<bool, HostError> {
    // SAFETY: an event of our own for this wait, closed before returning.
    unsafe {
        let c = fence.GetCompletedValue();
        if c == LOST {
            crate::removed::check("a fence's completed value (wait)", DXGI_ERROR_DEVICE_REMOVED.0);
            return Err(HostError::Lost);
        }
        if c >= value {
            return Ok(true);
        }
        let event = CreateEventW(None, false, false, None).map_err(failed("CreateEventW"))?;
        let set = fence.SetEventOnCompletion(value, event);
        let r = WaitForSingleObject(
            event,
            timeout.as_millis().min(u128::from(u32::MAX - 1)) as u32,
        );
        let _ = CloseHandle(event);
        set.map_err(failed("SetEventOnCompletion"))?;
        Ok(r == WAIT_OBJECT_0)
    }
}

/// A flip-model swap chain with a waitable object, presenting the composed output.
///
/// The composition renders into [`output`](Self::output) and leaves it as a render
/// target; [`Presenter::present`] copies it into the current back buffer on the
/// presenting queue and presents. NVIDIA: a 1080p-to-4K copy is well under a tenth of a
/// millisecond on the RTX 4090, and it frees the composition from knowing which back
/// buffer the chain will be at.
pub struct SwapChain {
    chain: IDXGISwapChain3,
    output: ID3D12Resource,
    waitable: HANDLE,
    tearing: bool,
    /// The flags the chain was made with (`ResizeBuffers` takes them again).
    flags: u32,
    /// A fence of ours to wait for the queue before a resize, and its last value.
    idle: Option<(HostFenceId, u64)>,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    capture: Option<Box<dyn CaptureSink>>,
}

/// A presented image copied into a read-back buffer: ready once `queue` has finished
/// submission `value` ([`D3d12Host::queue_completed`]). Rows are `pitch` bytes apart,
/// RGBA 8 bits a channel.
pub struct Readback {
    pub buffer: ID3D12Resource,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub queue: HostQueueId,
    pub value: u64,
}

// SAFETY: a read-back buffer, mapped by one thread once the card is done with it.
unsafe impl Send for Readback {}

impl Readback {
    /// The image, rows packed and opaque, once the card has finished; `None` if the
    /// buffer does not map.
    #[must_use]
    pub fn rgba(&self) -> Option<Vec<u8>> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours whose copy has finished.
        unsafe { self.buffer.Map(0, None, Some(&raw mut p)) }.ok()?;
        let len = self.pitch as usize * self.height as usize;
        // SAFETY: the mapped buffer holds `len` bytes.
        let data = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), len) };
        let rows = crate::capture::pack_rows(data, self.width, self.height, self.pitch as usize);
        // SAFETY: mapped above.
        unsafe { self.buffer.Unmap(0, None) };
        rows
    }
}

/// Which presented frames are captured, and where they go.
pub trait CaptureSink: Send {
    /// Whether the frame being presented now is captured.
    fn wanted(&mut self) -> bool;
    /// A capture, recorded and submitted (not finished on the card yet).
    fn taken(&mut self, readback: Readback);
}

// SAFETY: DXGI swap chains are used from the submitting thread only; the waitable object
// is a plain handle.
unsafe impl Send for SwapChain {}

impl SwapChain {
    /// Buffers in the chain.
    pub const BUFFERS: u32 = 3;

    /// A chain on `hwnd` presenting on `queue`, and its output texture. `hwnd` may be a
    /// window of another thread (the title's): the chain's buffers keep `width` x
    /// `height` whatever the window's size, and are stretched to it, until
    /// [`resize`](Self::resize).
    pub fn new(
        host: &D3d12Host,
        queue: HostQueueId,
        hwnd: HWND,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Result<Self, HostError> {
        // SAFETY: plain object creation for the caller's window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
                .map_err(failed("CreateDXGIFactory2"))?;
            let tearing = factory.cast::<IDXGIFactory5>().is_ok_and(|f5| {
                let mut allow = windows::core::BOOL(0);
                f5.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    (&raw mut allow).cast(),
                    size_of_val(&allow) as u32,
                )
                .is_ok()
                    && allow.as_bool()
            });
            let mut flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0;
            if tearing {
                flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0;
            }
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: Self::BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: DXGI_SWAP_CHAIN_FLAG(flags).0 as u32,
                ..Default::default()
            };
            let chain = factory
                .CreateSwapChainForHwnd(&host.raw_queue(queue), hwnd, &raw const desc, None, None)
                .map_err(failed("CreateSwapChainForHwnd"))?
                .cast::<IDXGISwapChain3>()
                .map_err(failed("IDXGISwapChain3"))?;
            // The window is the title's, run by its thread: DXGI's own Alt+Enter (exclusive
            // full screen) and its watch of the window's messages are not taken. Alt+Enter
            // is the window procedure's borderless switch; a resized window is stretched to.
            if let Err(e) = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES) {
                tracing::warn!(%e, "MakeWindowAssociation: DXGI keeps its Alt+Enter on the window");
            }
            chain
                .SetMaximumFrameLatency(crate::pacing::MAX_AHEAD as u32)
                .map_err(failed("SetMaximumFrameLatency"))?;
            let waitable = chain.GetFrameLatencyWaitableObject();
            let output = texture(
                host.device(),
                width,
                height,
                format,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )?;
            // Compositions render into it from now on.
            host.set_output(Some(output.clone()));
            Ok(Self {
                chain,
                output,
                waitable,
                tearing,
                flags: desc.Flags,
                idle: None,
                width,
                height,
                format,
                capture: None,
            })
        }
    }

    /// The texture the composition renders into (left in the render-target state).
    #[must_use]
    pub fn output(&self) -> &ID3D12Resource {
        &self.output
    }

    /// The size of the chain's buffers (and of its output).
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Makes the chain's buffers and its output `width` x `height`, once `queue` has
    /// run everything up to now (a back buffer or the output still in use by the card
    /// cannot be let go). Compositions render into the new output from now on.
    pub fn resize(&mut self, host: &D3d12Host, queue: HostQueueId, width: u32, height: u32) -> Result<(), HostError> {
        if (width, height) == (self.width, self.height) {
            return Ok(());
        }
        let (fence, value) = match self.idle {
            Some((f, v)) => (f, v + 1),
            None => (host.create_fence(0)?, 1),
        };
        self.idle = Some((fence, value));
        host.signal(queue, fence, value)?;
        if !host.wait_cpu(&[(fence, value)], Duration::from_secs(10))? {
            return Err(HostError::Failed("the presenting queue did not go idle", 0));
        }
        // SAFETY: the card is done with the chain's buffers, and none is held here.
        unsafe {
            self.chain
                .ResizeBuffers(0, width, height, DXGI_FORMAT_UNKNOWN, DXGI_SWAP_CHAIN_FLAG(self.flags.cast_signed()))
                .map_err(failed("ResizeBuffers"))?;
        }
        let output = texture(host.device(), width, height, self.format, D3D12_RESOURCE_STATE_RENDER_TARGET)?;
        host.set_output(Some(output.clone()));
        self.output = output;
        (self.width, self.height) = (width, height);
        Ok(())
    }

    /// Lets the chain go once its queue has run everything up to and after its last
    /// present. Releasing a chain whose presents are still queued ends the process on
    /// the 4090 and on WARP alike, so a chain is closed this way, not dropped.
    pub fn close(self, host: &D3d12Host, queue: HostQueueId) -> Result<(), HostError> {
        if host.output().is_some_and(|o| o == self.output) {
            host.set_output(None);
        }
        let idle = host.create_fence(0)?;
        host.signal(queue, idle, 1)?;
        if !host.wait_cpu(&[(idle, 1)], Duration::from_secs(10))? {
            return Err(HostError::Failed("the presenting queue did not go idle", 0));
        }
        drop(self);
        Ok(())
    }

    /// Frames to capture (`None`: none).
    pub fn set_capture(&mut self, sink: Option<Box<dyn CaptureSink>>) {
        self.capture = sink;
    }

    /// Takes the frames-to-capture sink back (for the chain made after this one).
    pub fn take_capture(&mut self) -> Option<Box<dyn CaptureSink>> {
        self.capture.take()
    }

    /// Records a copy of the output (in the copy-source state) into a new read-back
    /// buffer; the buffer and its row pitch.
    fn record_readback(&self, host: &D3d12Host, list: &ID3D12GraphicsCommandList) -> Option<(ID3D12Resource, u32)> {
        let pitch = (self.width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
        let buffer = buffer(host.device(), u64::from(pitch) * u64::from(self.height), D3D12_HEAP_TYPE_READBACK).ok()?;
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer; the buffer outlives the list's execution.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: self.format,
                        Width: self.width,
                        Height: self.height,
                        Depth: 1,
                        RowPitch: pitch,
                    },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above, for the output.
            pResource: unsafe { std::mem::transmute_copy(&self.output) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list of ours; both locations are alive.
        unsafe { list.CopyTextureRegion(&raw const dst, 0, 0, 0, &raw const src, None) };
        Some((buffer, pitch))
    }

    /// Copies the output into a read-back buffer now, on `queue`, outside a present
    /// (the capture at the end of a run).
    pub fn capture_now(&self, host: &D3d12Host, queue: HostQueueId) -> Option<Readback> {
        let rec = host.open(HostKind::Direct).ok()?;
        // SAFETY: our output, recorded into a list of ours on the chain's queue.
        unsafe {
            rec.list.ResourceBarrier(&[transition(&self.output, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        let taken = self.record_readback(host, &rec.list);
        // SAFETY: as above.
        unsafe {
            rec.list.ResourceBarrier(&[transition(&self.output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        }
        let list = host.close(rec).ok()?;
        let value = host.execute(queue, vec![list]).ok()?;
        let (buffer, pitch) = taken?;
        Some(Readback {
            buffer,
            width: self.width,
            height: self.height,
            pitch,
            queue,
            value,
        })
    }

    /// Signalled when the chain can take another frame: what the HLE's frame event
    /// waits on.
    #[must_use]
    pub fn waitable(&self) -> HANDLE {
        self.waitable
    }
}

/// The host goes only once its queues have run what they were given: D3D12 refuses a
/// queue, list, allocator or buffer released while the card still uses it ("final-released
/// while still in use", and the device may be removed). Every queue's last signalled value
/// is waited for, the upload queue's included; the ring, the lists and their allocators,
/// the card space and the resources are released after, as fields.
impl Drop for D3d12Host {
    fn drop(&mut self) {
        let queues: Vec<Arc<HostQ>> = read(&self.queues).clone();
        for q in queues {
            let value = *lock(&q.value);
            if value == 0 {
                continue;
            }
            match wait_fence(&q.fence, value, Duration::from_secs(10)) {
                Ok(true) | Err(HostError::Lost) => {}
                Ok(false) => tracing::error!(?q.kind, value, "a queue's work did not finish within 10 s of the host's end"),
                Err(e) => tracing::error!(error = %e, "waiting for a queue at the host's end"),
            }
        }
    }
}

impl Drop for SwapChain {
    fn drop(&mut self) {
        // SAFETY: the chain's own waitable object, closed once.
        unsafe {
            let _ = CloseHandle(self.waitable);
        }
    }
}

/// Whether D3D12 takes a render-target or depth view in `format` of `resource` (its
/// format, a fully typed member of its family, or a format it was made castable to), and
/// of mip `mip` and layer `slice`: a view it refuses removes the device under the debug
/// layer, so it is checked before it is made.
///
/// # Errors
/// The reason it does not.
/// `depth`: a depth-stencil view (else a render-target view). The format must be typed
/// (callers type a typeless one: [`vcs_desc::formats::typed`], [`vcs_desc::formats::depth_typed`])
/// and one the card draws to for that use.
pub fn target_view_ok(resource: &ID3D12Resource, format: DXGI_FORMAT, mip: u32, slice: u32, depth: bool) -> Result<(), &'static str> {
    let r = vcs_desc::d3d12::facts(resource);
    let f = format.0 as u32;
    if vcs_desc::formats::typeless(f) {
        return Err("a target view in a typeless format");
    }
    vcs_desc::check::format(&r, f).map_err(|e| e.0)?;
    if mip >= r.mips.max(1) {
        return Err("a target view's mip past its texture's");
    }
    if slice >= r.depth_or_array.max(1) {
        return Err("a target view's layer past its texture's");
    }
    let device = device_of(resource).ok_or("a target view of a resource with no device")?;
    let need = if depth { vcs_desc::check::support::DEPTH_STENCIL } else { vcs_desc::check::support::RENDER_TARGET };
    if vcs_desc::d3d12::format_support(&device, f) & need == 0 {
        let why = if depth { "a depth view in a format the card takes no depth in" } else { "a render target in a format the card does not draw to" };
        note_target_refused(why, f);
        return Err(why);
    }
    Ok(())
}

/// Target views refused for their format, by reason and format: how many.
static TARGET_REFUSED: Mutex<Vec<(&'static str, u32, u64)>> = Mutex::new(Vec::new());

fn note_target_refused(why: &'static str, format: u32) {
    let mut t = lock(&TARGET_REFUSED);
    match t.iter_mut().find(|e| e.0 == why && e.1 == format) {
        Some(e) => e.2 += 1,
        None => t.push((why, format, 1)),
    }
}

/// Render-target and depth views refused so far because the card does not draw to their
/// format, by reason and format (#189's census: which formats need a stand-in).
#[must_use]
pub fn target_refusals() -> Vec<(&'static str, u32, u64)> {
    lock(&TARGET_REFUSED).clone()
}

/// The device `resource` was made on.
fn device_of(resource: &ID3D12Resource) -> Option<ID3D12Device> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a query of a live resource of ours into a local.
    unsafe { resource.GetDevice(&raw mut device) }.ok()?;
    device
}

/// The format a target view in `format` is made in: a typeless format's typed member
/// (the colour one for a render target, the depth one for a depth view, `depth`).
#[must_use]
pub fn target_format(format: DXGI_FORMAT, depth: bool) -> DXGI_FORMAT {
    let f = format.0 as u32;
    DXGI_FORMAT((if depth { vcs_desc::formats::depth_typed(f) } else { vcs_desc::formats::typed(f) }) as i32)
}

/// The format a shader-resource view of mip `mip`, layer `slice` of `resource` reads in,
/// if D3D12 takes such a view (the composition samples title planes this way): the
/// resource's own format, typed when it is typeless, one the card reads, the mip and
/// layer within the resource's, and a resource that allows reads.
///
/// # Errors
/// The reason it does not.
pub fn plane_view_format(resource: &ID3D12Resource, mip: u32, slice: u32) -> Result<DXGI_FORMAT, &'static str> {
    let r = vcs_desc::d3d12::facts(resource);
    let f = vcs_desc::formats::typed(r.format);
    if vcs_desc::formats::typeless(f) {
        return Err("a plane in a typeless format with no typed member to read");
    }
    if r.flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 as u32 != 0 {
        return Err("a plane whose host copy denies reads");
    }
    if mip >= r.mips.max(1) || slice >= r.depth_or_array.max(1) {
        return Err("a plane's mip or layer past its texture's");
    }
    let device = device_of(resource).ok_or("a plane with no device")?;
    if vcs_desc::d3d12::format_support(&device, f) & vcs_desc::check::support::SHADER_LOAD == 0 {
        return Err("a plane in a format the card does not read");
    }
    Ok(DXGI_FORMAT(f as i32))
}

/// Whether `CopyResource(dst, src)` is one D3D12 takes (it returns nothing; a copy it
/// refuses can remove the device): both buffers of the same size, or textures of the same
/// dimension, size, layers, mips and samples in formats of one family (or of one size,
/// both castable colour formats).
///
/// # Errors
/// The reason it is not.
pub fn copy_ok(dst: &D3D12_RESOURCE_DESC, src: &D3D12_RESOURCE_DESC) -> Result<(), &'static str> {
    use vcs_desc::formats::{castable_bits, family};
    if dst.Dimension != src.Dimension {
        return Err("a whole-resource copy between resources of different kinds");
    }
    if dst.Width != src.Width || dst.Height != src.Height || dst.DepthOrArraySize != src.DepthOrArraySize {
        return Err("a whole-resource copy between resources of different sizes");
    }
    if dst.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return Ok(());
    }
    if dst.MipLevels != src.MipLevels || dst.SampleDesc.Count != src.SampleDesc.Count {
        return Err("a whole-resource copy between textures of different mips or samples");
    }
    let (d, s) = (dst.Format.0 as u32, src.Format.0 as u32);
    if family(d) == family(s) || castable_bits(d) != 0 && castable_bits(d) == castable_bits(s) {
        Ok(())
    } else if vcs_desc::formats::stands_in(d, s) || vcs_desc::formats::stands_in(s, d) {
        Err("a whole-resource copy between a stood-in target and its own format")
    } else {
        Err("a whole-resource copy between texture formats D3D12 does not copy between")
    }
}

/// Whether `CopyBufferRegion(dst, dst_offset, src, src_offset, bytes)` is one D3D12
/// takes: two buffers, both ranges inside them.
///
/// # Errors
/// The reason it is not.
pub fn buffer_copy_ok(dst: &D3D12_RESOURCE_DESC, dst_offset: u64, src: &D3D12_RESOURCE_DESC, src_offset: u64, bytes: u64) -> Result<(), &'static str> {
    if dst.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || src.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        return Err("a buffer copy of a texture");
    }
    let inside = |off: u64, d: &D3D12_RESOURCE_DESC| off.checked_add(bytes).is_some_and(|end| end <= d.Width);
    if !inside(dst_offset, dst) || !inside(src_offset, src) {
        return Err("a buffer copy past its buffer");
    }
    Ok(())
}

/// One side of a texture-region copy as D3D12 sees it: a host texture's subresource, or
/// a footprint placed at an offset of a buffer.
#[derive(Clone, Copy)]
pub enum CopySide<'a> {
    Texture(&'a D3D12_RESOURCE_DESC, u32),
    Placed(u64, &'a D3D12_SUBRESOURCE_FOOTPRINT),
}

/// The texel width and height of a format's element: 4 for block-compressed formats.
const fn block(format: u32) -> u32 {
    if matches!(format, 70..=84 | 94..=99) { 4 } else { 1 }
}

/// The bytes of a block-compressed format's block (`None` for other formats).
const fn block_bytes(format: u32) -> Option<u32> {
    match format {
        70..=72 | 79..=81 => Some(8),
        73..=78 | 82..=84 | 94..=99 => Some(16),
        _ => None,
    }
}

/// Whether a copy between textures of these formats reinterprets blocks of a
/// block-compressed one as texels of an uncompressed one of the block's size (64-bit:
/// four 16-bit or two 32-bit channels; 128-bit: four 32-bit channels), as D3D12 copies
/// them (a card compressing textures writes its blocks so).
fn reinterprets(a: u32, b: u32) -> bool {
    use vcs_desc::formats::family;
    let texel_bytes = |f: u32| match family(f) {
        1 => Some(16),
        9 | 15 => Some(8),
        _ => None,
    };
    match (block_bytes(a), block_bytes(b)) {
        (Some(n), None) => texel_bytes(b) == Some(n),
        (None, Some(n)) => texel_bytes(a) == Some(n),
        _ => false,
    }
}

impl CopySide<'_> {
    /// Its format and its size in texels (the subresource's mip level for a texture).
    fn extent(&self) -> Result<(u32, [u32; 3]), &'static str> {
        match *self {
            Self::Texture(d, index) => {
                if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || d.Dimension == D3D12_RESOURCE_DIMENSION_UNKNOWN {
                    return Err("a texture-region copy naming a buffer by subresource");
                }
                let mips = u32::from(d.MipLevels.max(1));
                let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
                let layers = if three_d { 1 } else { u32::from(d.DepthOrArraySize.max(1)) };
                // Depth with stencil copies one plane at a time, and the host keeps the
                // depth plane alone: a second plane is past the host's subresources.
                if index >= mips * layers {
                    return Err("a texture-region copy of a subresource past the host's copy");
                }
                let mip = index % mips;
                let w = u32::try_from((d.Width >> mip).max(1)).map_err(|_| "a texture wider than D3D12 copies")?;
                let h = (d.Height >> mip).max(1);
                let z = if three_d { (u32::from(d.DepthOrArraySize) >> mip).max(1) } else { 1 };
                Ok((d.Format.0 as u32, [w, h, z]))
            }
            Self::Placed(offset, f) => {
                if !offset.is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) {
                    return Err("a texture-region copy placed off the PC's 512-byte placement");
                }
                if f.RowPitch == 0 || !f.RowPitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) {
                    return Err("a texture-region copy whose row pitch is not a multiple of 256 bytes");
                }
                Ok((f.Format.0 as u32, [f.Width, f.Height, f.Depth]))
            }
        }
    }
}

/// The reason [`texture_copy_ok`] gives a copy between formats D3D12 does not copy
/// between (made through a buffer where their elements have one size: [`texcopy::through`]).
pub const COPY_FORMATS: &str = "a texture-region copy between formats D3D12 does not copy between";

/// Whether `CopyTextureRegion(dst, at, src, area)` is one D3D12 takes: a texture on at
/// least one side, formats of one family (or one size, castable, between textures), the
/// region inside both sides, on whole blocks of a block-compressed format.
///
/// # Errors
/// Why D3D12 would refuse it.
pub fn texture_copy_ok(dst: CopySide<'_>, at: [u32; 3], src: CopySide<'_>, area: Option<&D3D12_BOX>) -> Result<(), &'static str> {
    use vcs_desc::formats::{castable_bits, family};
    if matches!((dst, src), (CopySide::Placed(..), CopySide::Placed(..))) {
        return Err("a texture-region copy between two placed footprints");
    }
    let (df, dsize) = dst.extent()?;
    let (sf, ssize) = src.extent()?;
    let both_textures = matches!((dst, src), (CopySide::Texture(..), CopySide::Texture(..)));
    let castable = both_textures && castable_bits(df) != 0 && castable_bits(df) == castable_bits(sf);
    let reinterpreted = both_textures && reinterprets(df, sf);
    if family(df) != family(sf) && !castable && !reinterpreted {
        return Err(if vcs_desc::formats::stands_in(df, sf) || vcs_desc::formats::stands_in(sf, df) {
            // A conversion pass would do it; none is made until a run shows one matters
            // (not through a buffer: the stand-in holds other bytes than its own format).
            "a texture-region copy between a stood-in target and its own format"
        } else {
            COPY_FORMATS
        });
    }
    let (lo, hi) = match area {
        Some(b) => ([b.left, b.top, b.front], [b.right, b.bottom, b.back]),
        None => ([0; 3], ssize),
    };
    // A reinterpreting copy moves one block per texel: its region, in the source's
    // units, is that many texels or blocks on the other side.
    let scale = |len: u32, i: usize| -> Option<u32> {
        if !reinterpreted || i == 2 {
            Some(len)
        } else if block(df) > 1 {
            len.checked_mul(block(df))
        } else {
            Some(len.div_ceil(block(sf)))
        }
    };
    let bw = if reinterpreted { 1 } else { block(sf).max(block(df)) };
    for i in 0..3 {
        if lo[i] >= hi[i] {
            return Err("a texture-region copy of an empty region");
        }
        if hi[i] > ssize[i] {
            return Err("a texture-region copy from past its source");
        }
        let len = scale(hi[i] - lo[i], i).ok_or("a texture-region copy to past its destination")?;
        // A region ending at the edge of a compressed destination's mip may cover only
        // part of its last block.
        let room = if reinterpreted && block(df) > 1 { dsize[i].next_multiple_of(block(df)) } else { dsize[i] };
        if at[i].checked_add(len).is_none_or(|end| end > room) {
            return Err("a texture-region copy to past its destination");
        }
        // Whole blocks in width and height: a region may end at the edge of its mip.
        let edge = |v: u32, size: u32| v.is_multiple_of(bw) || v == size;
        if i < 2 && bw > 1 && !(lo[i].is_multiple_of(bw) && at[i].is_multiple_of(bw) && edge(hi[i], ssize[i])) {
            return Err("a texture-region copy of part of a compressed block");
        }
    }
    Ok(())
}

/// The device's casting interface, if it makes resources castable to formats outside
/// their family (`RelaxedFormatCastingSupported`, with enhanced barriers: such resources
/// are made in the common layout, which both barrier models take).
fn castable_device(device: &ID3D12Device) -> Option<ID3D12Device10> {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: a feature structure of its size.
    let ok = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut o).cast(), size_of_val(&o) as u32) }.is_ok();
    (ok && o.RelaxedFormatCastingSupported.as_bool() && o.EnhancedBarriersSupported.as_bool()).then(|| device.cast().ok()).flatten()
}

/// The host format of the copy of title texture `d`: its [`crate::resources::host_format`],
/// or, for a texture the card writes (a render target, an unordered-access texture) in a
/// format the card does not both draw to and write through unordered access, the wider
/// format that stands in for it (#189; `vcs_desc::formats::stand_in`). Views, target views
/// and pipelines name the same stand-in.
fn texture_format(device: &ID3D12Device, d: &crate::resources::TitleResourceDesc) -> u32 {
    let format = crate::resources::host_format(d.format);
    if d.host_made() && d.flags & 0x2 == 0 {
        vcs_desc::d3d12::target_stand_in(device, format)
    } else {
        format
    }
}

/// The host's copy of a title texture the card writes, in the common state (the graph
/// declares title resources common; an enhanced host takes legacy-made resources only
/// from there).
pub fn title_texture(
    device: &ID3D12Device,
    d: &crate::resources::TitleResourceDesc,
) -> Result<ID3D12Resource, HostError> {
    let dimension = match d.dimension {
        2 => D3D12_RESOURCE_DIMENSION_TEXTURE1D,
        3 => D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        4 => D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        _ => return Err(HostError::Unsupported("a title resource that is not a texture")),
    };
    // Checked here, never left to the driver (`TitleResourceDesc::host_limits`).
    d.host_limits().map_err(HostError::Unsupported)?;
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut desc = D3D12_RESOURCE_DESC {
        Dimension: dimension,
        Width: d.width,
        Height: d.height.max(1),
        DepthOrArraySize: d.depth_or_array_size.max(1),
        MipLevels: d.mip_levels,
        Format: DXGI_FORMAT(texture_format(device, d) as i32),
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: d.sample_count.max(1),
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        ..Default::default()
    };
    // Unordered access the title did not ask for is tried only where the card takes the
    // format for it, so a render target of another format is not first refused.
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
    let tries: Vec<u32> = d
        .host_flag_tries()
        .into_iter()
        .filter(|f| f & uav == 0 || d.asks_unordered_access() || typed_uav(device, desc.Format.0 as u32))
        .collect();
    let mut refused = None;
    // The console views a texture in any format of its size; the host, where it can, is
    // told so at creation (otherwise views stay within the format's family).
    let castable: Vec<DXGI_FORMAT> = match castable_device(device) {
        Some(_) => vcs_desc::formats::castable_formats(desc.Format.0 as u32).into_iter().map(|f| DXGI_FORMAT(f as i32)).collect(),
        None => Vec::new(),
    };
    for (i, &flags) in tries.iter().enumerate() {
        desc.Flags = D3D12_RESOURCE_FLAGS(flags as i32);
        let mut out: Option<ID3D12Resource> = None;
        let made = match castable_device(device).filter(|_| !castable.is_empty()) {
            Some(d10) => {
                let desc1 = D3D12_RESOURCE_DESC1 {
                    Dimension: desc.Dimension,
                    Alignment: desc.Alignment,
                    Width: desc.Width,
                    Height: desc.Height,
                    DepthOrArraySize: desc.DepthOrArraySize,
                    MipLevels: desc.MipLevels,
                    Format: desc.Format,
                    SampleDesc: desc.SampleDesc,
                    Layout: desc.Layout,
                    Flags: desc.Flags,
                    ..Default::default()
                };
                // SAFETY: plain resource creation; the castable list outlives the call.
                let r = unsafe {
                    d10.CreateCommittedResource3(
                        &raw const props,
                        D3D12_HEAP_FLAG_NONE,
                        &raw const desc1,
                        D3D12_BARRIER_LAYOUT_COMMON,
                        None,
                        None::<&ID3D12ProtectedResourceSession>,
                        Some(&castable),
                        &raw mut out,
                    )
                };
                if let (Ok(()), Some(res)) = (&r, &out) {
                    let flag = 1u8;
                    let guid = vcs_desc::d3d12::CASTABLE;
                    // SAFETY: one byte of private data on a resource of ours.
                    let _ = unsafe { res.SetPrivateData(&raw const guid, 1, Some((&raw const flag).cast())) };
                }
                r
            }
            // SAFETY: plain resource creation.
            None => unsafe {
                device.CreateCommittedResource(
                    &raw const props,
                    D3D12_HEAP_FLAG_NONE,
                    &raw const desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &raw mut out,
                )
            },
        };
        match (made, out) {
            (Ok(()), Some(r)) => {
                if i > 0 && (tries[0] & !flags & d.flags) != 0 {
                    // Work that uses it the way the host refused finds no such use and
                    // is skipped (its views check the copy's flags).
                    tracing::warn!(format = d.format, wanted = tries[0], made = flags, "a title texture's host copy without a use the host refused for its format");
                }
                return Ok(r);
            }
            (Err(e), _) => refused = Some(e),
            (Ok(()), None) => {}
        }
    }
    Err(refused.map_or(HostError::Failed("CreateCommittedResource(title texture)", 0), |e| {
        failed("CreateCommittedResource(title texture)")(e)
    }))
}

impl crate::resources::TitleResources for D3d12Host {
    fn created(
        &self,
        id: ResourceId,
        desc: &crate::resources::TitleResourceDesc,
    ) -> Result<(), HostError> {
        if !desc.host_made() {
            if (2..=4).contains(&desc.dimension) {
                self.read_only.told(id, *desc);
            } else {
                lock(&self.unknown).buffer(id);
            }
            return Ok(());
        }
        let r = title_texture(&self.device, desc).inspect_err(|_| lock(&self.unknown).refused(id))?;
        self.register(id, &r, ResKind::Texture);
        if let Some(c) = companions::make(&self.device, self.model, &r, desc, &mut lock(&self.companion_counters)) {
            write(&self.companions).insert(id, c);
        }
        Ok(())
    }

    fn companion_planes(&self, id: ResourceId) -> [bool; 2] {
        read(&self.companions).get(&id).map_or([false; 2], |c| c.shape.has)
    }

    fn released(&self, id: ResourceId) {
        // Its companions live as long as its copy (the copy holds them).
        if write(&self.companions).remove(&id).is_some_and(|c| c.inside) {
            lock(&self.companion_counters).released_inside += 1;
        }
        lock(&self.unknown).released(id);
        self.read_only.forget(id);
        let Some((r, _)) = write(&self.resources).remove(&id) else {
            return;
        };
        let marks = self.marks();
        let mut kept = lock(&self.released);
        kept.retain(|(_, marks)| marks.iter().any(|&(f, v)| self.completed(f) < v));
        kept.push((r, marks));
    }
}

/// The key of a view copy's description.
const fn view_key(d: &crate::resources::TitleResourceDesc) -> ViewTextureKey {
    (d.address, d.dimension, d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format, d.layout)
}

/// Whether the card writes `format` through typed read-write views.
fn typed_uav(device: &ID3D12Device, format: u32) -> bool {
    let mut f = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: DXGI_FORMAT(format as i32), ..Default::default() };
    // SAFETY: a feature structure of its size.
    let ok = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, (&raw mut f).cast(), size_of_val(&f) as u32) }.is_ok();
    ok && f.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
}

/// A render-target texture, made in `state`. A texture the graph tracks on an enhanced
/// host must start in the common state: D3D12 lets legacy-made resources take enhanced
/// barriers only from the common state or layout.
pub fn texture(
    device: &ID3D12Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, HostError> {
    let props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain resource creation.
    unsafe {
        device.CreateCommittedResource(
            &raw const props,
            D3D12_HEAP_FLAG_NONE,
            &raw const desc,
            state,
            None,
            &raw mut out,
        )
    }
    .map_err(failed("CreateCommittedResource(texture)"))?;
    out.ok_or(HostError::Failed("CreateCommittedResource(texture)", 0))
}

fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the caller keeps the resource alive.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn lost(hr: i32) -> bool {
    crate::removed::check("Present", hr);
    crate::removed::lost(hr)
}

impl Presenter<D3d12Host> for SwapChain {
    fn present(
        &mut self,
        host: &D3d12Host,
        queue: HostQueueId,
        _planes: &[Plane],
    ) -> PresentOutcome {
        // SAFETY: the chain's buffers and our output, recorded into a list of ours that
        // runs on the chain's queue before the present.
        unsafe {
            let index = self.chain.GetCurrentBackBufferIndex();
            let Ok(back) = self.chain.GetBuffer::<ID3D12Resource>(index) else {
                return PresentOutcome::Skipped;
            };
            let Ok(rec) = host.open(HostKind::Direct) else {
                return PresentOutcome::Skipped;
            };
            // Legacy transitions on both models: these two resources are the
            // presenter's own, never in the graph's states.
            rec.list.ResourceBarrier(&[
                transition(
                    &self.output,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                ),
                transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
            ]);
            rec.list.CopyResource(&back, &self.output);
            // The image shown, read back from our own output on the same list (never
            // the desktop or another window).
            let wanted = self.capture.as_mut().is_some_and(|c| c.wanted());
            let taken = if wanted { self.record_readback(host, &rec.list) } else { None };
            rec.list.ResourceBarrier(&[
                transition(
                    &self.output,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                ),
                transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ),
            ]);
            let Ok(list) = host.close(rec) else {
                return PresentOutcome::Skipped;
            };
            let Ok(value) = host.execute(queue, vec![list]) else {
                return PresentOutcome::Skipped;
            };
            if let (Some((buffer, pitch)), Some(sink)) = (taken, self.capture.as_mut()) {
                sink.taken(Readback {
                    buffer,
                    width: self.width,
                    height: self.height,
                    pitch,
                    queue,
                    value,
                });
            }
            let flags = if self.tearing {
                DXGI_PRESENT_ALLOW_TEARING
            } else {
                DXGI_PRESENT(0)
            };
            let first = self.chain.Present(0, flags).0;
            if lost(first) {
                return PresentOutcome::Lost(first);
            }
            let retry =
                (first < 0 && self.tearing).then(|| self.chain.Present(0, DXGI_PRESENT(0)).0);
            if let Some(hr) = retry
                && lost(hr)
            {
                return PresentOutcome::Lost(hr);
            }
            PresentOutcome::Shown { first, retry }
        }
    }
}

/// `vcs-res`'s `Submission` seam: the resource side's lists run on the graphics queue,
/// put in order by the submitting thread before its next segment there (the
/// backend's [`Inbox`]).
pub struct ResSubmission {
    host: Arc<D3d12Host>,
    inbox: Arc<Inbox<D3d12List>>,
    last: Mutex<u64>,
}

impl ResSubmission {
    pub fn new(host: Arc<D3d12Host>, inbox: Arc<Inbox<D3d12List>>) -> Self {
        Self {
            host,
            inbox,
            last: Mutex::new(0),
        }
    }
}

impl vcs_res::seam::Submission for ResSubmission {
    fn new_list(&self) -> windows::core::Result<vcs_res::seam::HostList> {
        let rec = self.host.open(HostKind::Direct).map_err(|e| {
            windows::core::Error::new(windows::Win32::Foundation::E_FAIL, e.to_string())
        })?;
        Ok(vcs_res::seam::HostList {
            list: rec.list,
            allocator: rec.alloc,
        })
    }

    fn execute(&self, lists: &[&vcs_res::seam::HostList]) {
        let closed = lists.iter().map(|l| {
            l.close();
            D3d12List {
                list: l.list.clone(),
                alloc: l.allocator.clone(),
                kind: HostKind::Direct,
                regions: Vec::new(),
                card_seqs: Vec::new(),
                // The resource side's lists name no view copy.
                ticket: None,
            }
        });
        let ticket = self.inbox.push(closed.collect::<Vec<_>>());
        *lock(&self.last) = ticket;
    }

    fn settle(&self) {
        let ticket = *lock(&self.last);
        if ticket == 0 {
            return;
        }
        // The submitting thread runs the inbox before its next graphics segment and at
        // each frame's end; a settle while no frame runs waits that long at most.
        match self.inbox.wait_run(ticket, Duration::from_secs(5)) {
            Some(Some((f, v))) => {
                let fence = self.host.raw_fence(f);
                if let Err(e) = wait_fence(&fence, v, Duration::from_secs(10)) {
                    tracing::error!(error = %e, "settle: the resource side's lists did not finish");
                }
            }
            Some(None) => {}
            None => tracing::warn!("settle: no frame ran the resource side's lists within 5 s"),
        }
    }
}

/// A device on the default adapter, or WARP; with the debug layer when `debug` (if the
/// system has it).
pub fn create_device(warp: bool, debug: bool) -> Result<ID3D12Device, HostError> {
    // Before the device: removal data is kept only for devices made after this.
    crate::removed::enable_dred();
    // SAFETY: plain object creation.
    let device = unsafe {
        if debug {
            let mut d: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&raw mut d).is_ok()
                && let Some(d) = d
            {
                d.EnableDebugLayer();
            }
        }
        let mut device: Option<ID3D12Device> = None;
        if warp {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
                .map_err(failed("CreateDXGIFactory2"))?;
            let adapter: IDXGIAdapter1 = factory
                .EnumWarpAdapter()
                .map_err(failed("EnumWarpAdapter"))?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &raw mut device)
        } else {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &raw mut device)
        }
        .map_err(failed("D3D12CreateDevice"))?;
        device.ok_or(HostError::Failed("D3D12CreateDevice", 0))?
    };
    crate::removed::watch(&device);
    Ok(device)
}

#[cfg(test)]
mod companion_tests;
mod companions;
pub mod fill;
pub mod texcopy;
#[cfg(test)]
mod tests;
mod timing;
mod unknown;
pub mod views;

pub use timing::ListTime;
