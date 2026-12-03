//! `vcs-desc` in a run: the title's view heaps on the host's shader-visible heap.
//!
//! - **Heaps**: the device layer tells of each shader-visible view heap the title makes
//!   and releases (`vcs_device::heap::ViewHeaps`); the largest is the one translated
//!   shaders index directly (its slots take the host heap's direct region, at their own
//!   index), so a descriptor table's user-data value is its byte offset in that heap
//!   ([`DescRun::table_offset`], asked by the encoder).
//! - **Views**: `vcs-desc`'s `ViewMaker` over the card side
//!   (`vcs_gpu_back::card::CardResolve`): an address in the title's window is a view of
//!   the window buffer, a texture is a view of the host's copy of it (found by address in
//!   the device layer's registry, then in the back end's resources; a texture the card
//!   only reads gets its copy when a view first names it, filled from title memory).
//! - **At each submission with work** (on the submitting thread, before `mem` is told of
//!   it; a label alone is not checked, and with `VCSTORE_DESC_EPOCH=1` only the first of
//!   each epoch is, `crate::desc_gate`): the slots the title wrote
//!   since the last check are read (write-watch over the heap's pages; a heap the system
//!   does not watch, below), decoded, and the direct ones placed ([`DescBridge`]).
//! - **A heap the system does not watch** (one placed in memory of physical pages, as
//!   the title's 32-bit window is: such views cannot be write-watched): `mem` says which
//!   of its parts were written since the last check (`Mem::interpreted_written`). `mem`'s
//!   classes learn writes there for their own copies to the card, with read-only guards
//!   on every view of the heap's 64 KiB blocks and the one fault handler, so `desc` reads
//!   only the blocks written since. A block is guarded again before it is given, so a
//!   write racing the read faults and is given at the next check; a change of mapping
//!   `mem` sees under the heap counts as a write. With a `mem` that keeps no such
//!   bookkeeping ("always copy", `--mem-oracle`), or while `mem` does not map all of the
//!   heap, the heap is read whole at every check.
//!
//! - **Tables outside the direct region** (the title's heap has more slots than the host's
//!   heap mirrors in place): when the encoder records a work that binds one, its entries
//!   are read from title memory (as they are at recording, which is after the title's
//!   own submission of the work), checked and made into host views as the direct ones
//!   are, in a run of the host heap's ring (`vcs_desc::DescHeap::table_held`); the work
//!   binds the table at the run's offset. As many entries as the programs' ranges say
//!   (`vcs_gpu_front::binding::TableAsk`), else [`TABLE_CAP`] (counted: "capped"). The
//!   run is held until the list's submission is known: the segment carries the hold
//!   (`MemUse::tables`), [`DescBridge`] gives it the submission's fence, and the lander's
//!   landed prefix frees it ([`DescRun::retire`]). A table with the same entries made
//!   recently is bound again instead.
//! - **One-view tables for root views** (a root read-only or read-write view the host
//!   binds as a table, whose size bounds the shader's accesses): a raw view of the title
//!   resource holding the address, from it (or from the 16 bytes below, for a biased
//!   one) to the resource's end, in a run of the same ring ([`DescRun::root_table`]).
//!
//! - **Samplers** (`vcs_desc::SamplerHeap`): the device layer tells of each
//!   shader-visible sampler heap too; the largest is the one shaders index directly (its
//!   first slots take the host sampler heap's direct region at their own index). At each
//!   submission the sampler slots written since the last check are read and the direct
//!   ones made into host samplers from their words (`vcs_desc::views::host_sampler`:
//!   filters, address modes, anisotropy, comparison, LOD range and bias, border colour;
//!   what D3D12 has no equivalent for is made the nearest way and logged once). A sampler
//!   table's user-data value is its byte offset in the host sampler heap (16 bytes a
//!   slot): in place in the direct region, else a table of the host's cache made from
//!   the entries as read at recording, found again by content, held until its list's
//!   submission has passed ([`DescRun::table_offset`]). Every slot holds the default
//!   sampler until the title's words take it.
//!
//! **Not yet:** descriptor tables bound by pipelines with no translation's binding (every
//! title pipeline is translated).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use vcs_desc::d3d12::{D3d12Host as DescHost, ViewMaker};
use vcs_desc::samplers::SAMPLER_SLOT_BYTES;
use vcs_desc::{DescHeap, HeapId, HeldTable, HostHeaps, Layout, SamplerHeap, SamplerLayout, TitleHeap, TitleSamplerHeap};
use vcs_gpu_back::card::{CardResolve, CardShared, Images, Textures};
use vcs_gpu_back::d3d12::D3d12Host;
use vcs_gpu_back::{MemBridge, MemUse, ResKind};
use vcs_gpu_front::binding::TableAsk;
use vcs_gpu_front::{Objects, Skip};
use vcs_graph::{TimeSource, WriteLabel};
use vcs_mem::{Backing, Guards, PhysSpan, SharedMem, Span, Staging, TitleMemory};
use windows::Win32::Graphics::Direct3D12::{D3D12_GPU_DESCRIPTOR_HANDLE, ID3D12DescriptorHeap, ID3D12Device};

use crate::desc_gate::{CheckGate, label_only};
use crate::desc_time::{CheckTimes, Split, TimedHost, TimedMem};

/// Staging views (made once per content, copied into the visible heap).
const STAGING: u32 = 1 << 18;

/// Entries a table outside the direct region is made with when its programs' ranges do
/// not say how many they read (a range not declared, or unbounded).
pub const TABLE_CAP: u32 = 64;

/// Entries a sampler table outside the direct region is made with when its programs'
/// ranges do not say how many they read.
pub const SAMPLER_TABLE_CAP: u32 = 16;

/// Marks a hold of a sampler table among the holds a list carries (`MemUse::tables`),
/// which are otherwise runs of the view heap's ring.
const SAMPLER_HOLD: u64 = 1 << 63;

/// Entries of a table in place shown in a draw marker, at most.
const MARKED_ENTRIES: u32 = 16;

/// A table entry in a draw marker (`VCSTORE_DRAW_MARKERS`): what its words decode to,
/// the title resource that holds its address (`none`: no resource does) and that
/// resource's host copy.
fn describe_entry(w: &[u32; 8], host: &D3d12Host) -> String {
    let held = |address: u64| {
        vcs_device::layer().registry.resource_at(address).map_or_else(
            || "none".to_owned(),
            |(r, info)| format!("{r:?} {:?} {:#x}+{:#x} ({})", info.kind, info.span.start, info.span.end - info.span.start, host.copy_state(r)),
        )
    };
    match vcs_desc::decode_view(*w) {
        Ok(vcs_desc::View::Null) => "null".to_owned(),
        Ok(vcs_desc::View::Buffer(b)) => format!(
            "buffer {:#x} {} bytes stride {} format {} oob {} in {}",
            b.address,
            b.bytes(),
            b.stride,
            b.format,
            b.oob_select,
            held(b.address)
        ),
        Ok(vcs_desc::View::Image(i)) => format!(
            "image {:#x} {:?} {}x{}x{} format {} mips {}-{} tiling {} in {}",
            i.address,
            i.dim,
            i.width,
            i.height,
            i.depth,
            i.format,
            i.base_level,
            i.last_level,
            i.tiling,
            held(i.address)
        ),
        Err(e) => format!("invalid {e:?}"),
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the title told of its heaps since the last check.
enum Told {
    Made(u64, u32),
    Gone(u64),
    SamplersMade(u64, u32),
    SamplersGone(u64),
}

/// `vcs-desc`'s `Interpreted` over the process's own pages: written ranges from the
/// system's write-watch, or from `mem`'s bookkeeping where the system watches none;
/// reads that fail instead of faulting.
#[derive(Default)]
struct WatchedHeaps {
    guards: vcs_mem::win::WinGuards,
    /// `mem`, asked of the heaps the system does not watch.
    mem: Option<Arc<SharedMem>>,
    /// Heaps whose pages the system watches.
    by_os: HashSet<u64>,
    /// Heaps it does not, with whether `mem` last said their writes (false: read whole).
    unwatched: HashMap<u64, Option<bool>>,
}

impl WatchedHeaps {
    /// The heap at `base` is gone.
    fn forget(&mut self, base: u64) {
        self.by_os.remove(&base);
        self.unwatched.remove(&base);
    }

    /// The parts of the unwatched heap `span` to read: those `mem` says were written, or
    /// all of it when it cannot say.
    fn unwatched_written(&mut self, span: Span) -> Vec<Span> {
        let told = self.mem.as_ref().and_then(|m| m.with(|m| m.interpreted_written(span)));
        let said = told.is_some();
        let last = self.unwatched.insert(span.start, Some(said)).flatten();
        if last != Some(said) {
            let (bytes, base) = (span.len(), format_args!("{:#x}", span.start));
            if said {
                tracing::info!(bytes, %base, "a descriptor heap the system does not watch: only the blocks mem saw written since the last check are read");
            } else {
                tracing::warn!(bytes, %base, "a descriptor heap the system does not watch, whose writes mem cannot say (no class bookkeeping, or not all of it mapped): read whole at every submission");
            }
        }
        told.unwrap_or_else(|| vec![span])
    }
}

impl vcs_desc::Interpreted for WatchedHeaps {
    fn written(&mut self, within: std::ops::Range<u64>) -> Vec<std::ops::Range<u64>> {
        let span = Span::new(within.start, within.end);
        if !self.by_os.contains(&within.start) && !self.unwatched.contains_key(&within.start) {
            if self.guards.start_watch(span) {
                self.by_os.insert(within.start);
            } else {
                self.unwatched.insert(within.start, None);
            }
        }
        if self.unwatched.contains_key(&within.start) {
            return self.unwatched_written(span).into_iter().map(|s| s.start..s.end).collect();
        }
        self.guards.take_written(span).into_iter().map(|s| s.start..s.end).collect()
    }

    fn read(&mut self, at: u64, out: &mut [u8]) -> bool {
        let none = PhysSpan::new(Backing::Pages, Span::new(0, 0));
        vcs_mem::win::ProcessTitle.read(at, none, out).is_ok()
    }
}

/// Table entries programs write through, encoded since the last check
/// ([`verify_later`]), and what came of comparing them: same, past the direct region
/// (not compared), differing, unreadable.
static VERIFY: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static VERIFIED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// Differing entries logged over a run.
const VERIFY_LINES: u64 = 2000;
/// Entries kept between two checks.
const VERIFY_KEPT: usize = 1 << 16;

/// `VCSTORE_TRACE_ADDR`: the table entry at title address `at`, which a program being
/// encoded writes through, is compared after the next check with what that check
/// placed for its slot ([`Descs::verify_written_entries`]).
pub fn verify_later(at: u64) {
    let mut v = lock(&VERIFY);
    if v.len() < VERIFY_KEPT {
        v.push(at);
    }
}

/// Written-through table entries verified so far: (same as placed, past the direct
/// region, differing, unreadable).
#[must_use]
pub fn verified() -> [u64; 4] {
    std::array::from_fn(|i| VERIFIED[i].load(std::sync::atomic::Ordering::Relaxed))
}

struct Inner {
    heap: DescHeap,
    host: DescHost<ViewMaker<CardResolve>>,
    title: WatchedHeaps,
    /// Registered heaps by base: their id and slots.
    heaps: HashMap<u64, (HeapId, u32)>,
    direct: Option<u64>,
    checks: u64,
    busy: Duration,
    /// Where the checks' time went ([`crate::desc_time`]).
    times: CheckTimes,
    tables: TableCounters,
    /// The title's samplers on the host's sampler heap.
    samplers: SamplerHeap,
    /// Registered sampler heaps by base: their id and slots.
    sampler_heaps: HashMap<u64, (HeapId, u32)>,
    sampler_direct: Option<u64>,
    sampler_tables: SamplerTableCounters,
}

/// The encoder's sampler tables, for the line.
#[derive(Default)]
struct SamplerTableCounters {
    /// Tables bound in place, in the direct region.
    in_place: u64,
    /// Tables bound from the cache.
    cached: u64,
    /// Of them, made with [`SAMPLER_TABLE_CAP`] entries.
    capped: u64,
    /// Asks refused: the cache was full of tables in use.
    full: u64,
}

/// The encoder's tables outside the direct region and one-view tables, for the line.
#[derive(Default)]
struct TableCounters {
    /// Tables bound from the ring.
    ring: u64,
    /// Of them, made with [`TABLE_CAP`] entries (their programs' ranges did not say).
    capped: u64,
    /// Entries asked for past the title heap's end (left out).
    past_end: u64,
    /// One-view tables bound.
    one_view: u64,
    /// Asks refused: the ring was full; the table lies in no view heap of the title's.
    full: u64,
    outside: u64,
}

// SAFETY: D3D12 objects are free-threaded; the state is used under its mutex only.
unsafe impl Send for Inner {}

/// `vcs-desc` in the run (module documentation).
pub struct DescRun {
    inner: Mutex<Inner>,
    told: Mutex<Vec<Told>>,
    /// The direct heap: its base, the slots that lie in the direct region, and all its
    /// slots.
    direct: RwLock<Option<(u64, u32, u32)>>,
    /// The title's sampler heaps: base, slots, and whether it is the direct one.
    sampler_heaps: RwLock<Vec<(u64, u32, bool)>>,
    layout: Layout,
    sampler_layout: SamplerLayout,
    visible: ID3D12DescriptorHeap,
    sampler_visible: ID3D12DescriptorHeap,
    /// The back end's host: its fills of the read-only textures' copies, for the line.
    host: Arc<D3d12Host>,
    /// Direct slots of textures found written through by a shader ([`Self::writable`]).
    written_slots: std::sync::atomic::AtomicU64,
    /// Which submissions are checked ([`crate::desc_gate`]).
    gate: CheckGate,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for DescRun {}
// SAFETY: as above.
unsafe impl Sync for DescRun {}

impl DescRun {
    /// The host heaps laid out as `heaps`, views made in the card's window buffer and in
    /// the copies of the title's textures `host` keeps. `mem` is asked which parts of the
    /// heaps the system does not watch were written (module documentation).
    ///
    /// # Errors
    /// If the heaps cannot be made.
    pub fn new(
        device: &ID3D12Device,
        heaps: HostHeaps,
        card: Arc<CardShared>,
        host: Arc<D3d12Host>,
        mem: Arc<SharedMem>,
    ) -> Result<Arc<Self>, String> {
        let kept = Arc::clone(&host);
        let textures: Arc<Textures> = Arc::new(move |address: u64| {
            let (id, info) = vcs_device::layer().registry.resource_at(address)?;
            if info.kind != ResKind::Texture {
                return None;
            }
            // A texture the card only reads gets its copy now, filled before the next
            // submission (`vcs_gpu_back::d3d12::fill`).
            let r = host.read_only_copy(id)?;
            // SAFETY: a resource of ours.
            let format = unsafe { r.GetDesc() }.Format.0 as u32;
            Some((
                r,
                vcs_desc::views::HostResource {
                    address: info.span.start,
                    bytes: info.span.len(),
                    texture: Some(format),
                },
            ))
        });
        // An image view the title made from memory, with no texture resource: a host
        // texture of the view's own description, filled as the read-only ones are.
        let made = Arc::clone(&kept);
        let maps = Arc::clone(&mem);
        let images: Arc<Images> = Arc::new(move |view: &vcs_desc::ImageView| {
            let desc = vcs_gpu_back::d3d12::fill::desc_of_view(view)?;
            // A view of bytes `mem` does not map (a stale or unused slot's words) gets no
            // copy, counted: its slot reads null. Its bytes could never be read, and each
            // such copy was tried again and again.
            let bytes = vcs_gpu_back::d3d12::fill::title_bytes(&desc).unwrap_or(1).max(1);
            if let Some(span) = Span::at(desc.address, bytes)
                && maps.with(|m| m.maps(span)) == Some(false)
            {
                made.view_unmapped();
                return None;
            }
            let registry = &vcs_device::layer().registry;
            let at = if registry.resource_at(desc.address).is_some() {
                vcs_gpu_back::d3d12::ViewAddress::LiveResource
            } else if registry.ever_held(desc.address) {
                vcs_gpu_back::d3d12::ViewAddress::ReleasedResource
            } else {
                vcs_gpu_back::d3d12::ViewAddress::NeverResource
            };
            let (_, r) = made.view_texture(desc, at)?;
            // SAFETY: a resource of ours.
            let format = unsafe { r.GetDesc() }.Format.0 as u32;
            Some((r, vcs_desc::views::HostResource { address: view.address, bytes: 0, texture: Some(format) }))
        });
        // A view's generation is the number of the title resource holding its address:
        // a texture placed where a released one was has another number, so the view
        // cache never answers a view of the new one with the old one's host view (whose
        // host copy is released once the card is done with it). Mixed with the
        // generation of the host's copies released at that address (0 where none was:
        // `vcs_gpu_back::d3d12::views`), for the same reason.
        let released = Arc::clone(&kept);
        // What `mem` saw written, for the fills' worker (`VCSTORE_FILL_WRITTEN`): each span
        // may have been written since the worker last asked, or `mem` cannot say.
        if vcs_gpu_back::d3d12::fill::written_on() {
            let m = Arc::clone(&mem);
            kept.set_fill_written(Arc::new(move |spans: &[(u64, u64)]| {
                m.with(|m| {
                    spans
                        .iter()
                        .map(|&(s, e)| m.written_for(vcs_mem::Watcher::Fill, Span::new(s, e)).is_none_or(|w| !w.is_empty()))
                        .collect()
                })
            }));
        }
        let generations: Arc<vcs_gpu_back::card::Generations> = Arc::new(move |address: u64| {
            vcs_device::layer().registry.resource_at(address).map_or(0, |(id, _)| id.0) ^ released.view_generation(address)
        });
        let resolve = CardResolve { card, textures: Some(textures), images: Some(images), generations: Some(generations) };
        let layout = heaps.views;
        let mut dhost =
            DescHost::new(device, layout.views(), STAGING, ViewMaker { resolve }).map_err(|e| format!("the host's view heaps: {e}"))?;
        let heap = DescHeap::new(layout, &mut dhost);
        let samplers = SamplerHeap::new(heaps.samplers, &mut dhost);
        let visible = dhost.heap().clone();
        let sampler_visible = dhost.sampler_heap().clone();
        tracing::info!(views = layout.views(), direct = layout.direct(), staging = STAGING, "desc: the title's view heaps on the host");
        Ok(Arc::new(Self {
            inner: Mutex::new(Inner {
                heap,
                host: dhost,
                title: WatchedHeaps {
                    guards: vcs_mem::win::WinGuards::new(),
                    mem: Some(mem),
                    ..WatchedHeaps::default()
                },
                heaps: HashMap::new(),
                direct: None,
                checks: 0,
                busy: Duration::ZERO,
                times: CheckTimes::default(),
                tables: TableCounters::default(),
                samplers,
                sampler_heaps: HashMap::new(),
                sampler_direct: None,
                sampler_tables: SamplerTableCounters::default(),
            }),
            told: Mutex::new(Vec::new()),
            direct: RwLock::new(None),
            sampler_heaps: RwLock::new(Vec::new()),
            layout,
            sampler_layout: heaps.samplers,
            visible,
            sampler_visible,
            host: kept,
            written_slots: std::sync::atomic::AtomicU64::new(0),
            gate: CheckGate::default(),
        }))
    }

    /// The shader-visible view heap lists are opened with.
    #[must_use]
    pub fn heap(&self) -> ID3D12DescriptorHeap {
        self.visible.clone()
    }

    /// The shader-visible sampler heap lists are opened with.
    #[must_use]
    pub fn sampler_heap(&self) -> ID3D12DescriptorHeap {
        self.sampler_visible.clone()
    }

    /// The buffer views the direct region holds, as (address, bytes), with the version
    /// of that list (`vcs_desc::DescHeap::direct_buffers`).
    #[must_use]
    pub fn direct_buffers(&self) -> (u64, Vec<(u64, u64)>) {
        let inner = lock(&self.inner);
        let (v, list) = inner.heap.direct_buffers();
        (v, list.collect())
    }

    /// The version of [`DescRun::direct_buffers`]' list.
    #[must_use]
    pub fn direct_buffers_version(&self) -> u64 {
        lock(&self.inner).heap.direct_buffers().0
    }

    /// The slots of that heap kept for the host's own views (`vcs_desc::Layout::own`).
    #[must_use]
    pub fn own_slots(&self) -> std::ops::Range<u32> {
        self.layout.own()
    }

    /// The byte offset, in the host's view heap, of descriptor table `handle` read and
    /// written as `ask` says: in the title's order when it lies in the direct region
    /// (and, if its length is known, ends there), else a table made in the ring, whose
    /// hold is pushed to `held` (module documentation).
    ///
    /// # Errors
    /// If there is no direct heap yet, the table lies in no view heap of the title's, or
    /// the ring has no room.
    pub fn table_offset(&self, handle: u64, ask: &TableAsk, held: &mut Vec<u64>) -> Result<u32, Skip> {
        const SLOT: u64 = vcs_desc::heap::VIEW_SLOT_BYTES;
        let sampler_heap = self
            .sampler_heaps
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|(base, slots, _)| (*base..*base + u64::from(*slots) * SAMPLER_SLOT_BYTES).contains(&handle))
            .copied();
        if let Some(heap) = sampler_heap {
            return self.sampler_table(heap, handle, ask, held);
        }
        let Some((base, direct, all)) = *self.direct.read().unwrap_or_else(PoisonError::into_inner) else {
            return Err(Skip::Missing("the title's view heap on the host (none made yet)"));
        };
        let Some(first) = handle.checked_sub(base).map(|b| b / SLOT).filter(|&i| i < u64::from(all)) else {
            lock(&self.inner).tables.outside += 1;
            return Err(Skip::Missing("a descriptor table in no shader-visible view heap of the title's"));
        };
        if !(handle - base).is_multiple_of(SLOT) {
            return Err(Skip::Unsupported("a descriptor table not at a slot's start"));
        }
        let first = first as u32;
        if first < direct && (!ask.exact || first + ask.entries <= direct) {
            // In place (a table whose length is not known is taken to end in the
            // direct region, as the title's heap is laid out).
            if vcs_gpu_front::marker::on() {
                // What the entries hold now, in the work's draw marker (the host slots
                // hold what the last check placed).
                let n = ask.entries.clamp(1, MARKED_ENTRIES).min(all - first);
                let mut raw = vec![0u8; n as usize * SLOT as usize];
                let none = PhysSpan::new(Backing::Pages, Span::new(0, 0));
                if vcs_mem::win::ProcessTitle.read(handle, none, &mut raw).is_ok() {
                    let words: Vec<[u32; 8]> = raw.as_chunks::<32>().0.iter().map(vcs_desc::decode::view_words).collect();
                    self.mark_entries(&words);
                }
            }
            return Ok(first * SLOT as u32);
        }
        let wanted = if ask.exact { ask.entries.max(1) } else { ask.entries.max(TABLE_CAP) };
        let n = wanted.min(all - first);
        let mut raw = vec![0u8; n as usize * SLOT as usize];
        let none = PhysSpan::new(Backing::Pages, Span::new(0, 0));
        if vcs_mem::win::ProcessTitle.read(handle, none, &mut raw).is_err() {
            return Err(Skip::Missing("a descriptor table outside the direct region that title memory does not hold"));
        }
        let words: Vec<[u32; 8]> = raw.as_chunks::<32>().0.iter().map(vcs_desc::decode::view_words).collect();
        // The entries as read, in the work's draw marker (`VCSTORE_DRAW_MARKERS`).
        self.mark_entries(&words);
        // Textures written through an entry: written on the card from now on, as the
        // direct region's (`writable`).
        for &k in &ask.written {
            if let Some(Ok(vcs_desc::View::Image(v))) = words.get(k as usize).map(|w| vcs_desc::decode_view(*w))
                && let Some((r, _)) = vcs_device::layer().registry.resource_at(v.address)
            {
                self.host.written_on_card(r);
            }
        }
        // The image views a draw's table names: their host copies are in use
        // (`vcs_gpu_back::d3d12::views`, idle copies only).
        let named: Vec<u64> = if vcs_gpu_back::d3d12::views::idle_on() || vcs_gpu_back::d3d12::fill::hash_cap().is_some() {
            words
                .iter()
                .filter_map(|w| match vcs_desc::decode_view(*w) {
                    Ok(vcs_desc::View::Image(v)) => Some(v.address),
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut guard = lock(&self.inner);
        let inner = &mut *guard;
        inner.tables.past_end += u64::from(wanted - n);
        let bound = match inner.heap.table_held(&words, &ask.written, &mut inner.host) {
            Ok((run, slot, _)) => {
                held.push(run.0);
                inner.tables.ring += 1;
                inner.tables.capped += u64::from(!ask.exact && ask.entries < TABLE_CAP);
                Ok(slot * SLOT as u32)
            }
            Err(e) => Err(Self::ring_error(&mut inner.tables, e)),
        };
        drop(guard);
        if bound.is_ok() {
            self.host.views_named(&named);
        }
        bound
    }

    /// The byte offset, in the host's sampler heap, of the sampler table `handle` in the
    /// title's sampler heap `(base, slots, direct)`, read as `ask` says (module
    /// documentation); a table made in the cache is held through `held`.
    fn sampler_table(&self, (base, slots, direct): (u64, u32, bool), handle: u64, ask: &TableAsk, held: &mut Vec<u64>) -> Result<u32, Skip> {
        const SLOT: u64 = SAMPLER_SLOT_BYTES;
        if !(handle - base).is_multiple_of(SLOT) {
            return Err(Skip::Unsupported("a sampler table not at a slot's start"));
        }
        let first = ((handle - base) / SLOT) as u32;
        let in_direct = self.sampler_layout.direct().min(slots);
        if direct && first < in_direct && (!ask.exact || first + ask.entries <= in_direct) {
            lock(&self.inner).sampler_tables.in_place += 1;
            return Ok(first * SLOT as u32);
        }
        let wanted = if ask.exact { ask.entries.max(1) } else { ask.entries.max(SAMPLER_TABLE_CAP) };
        let n = wanted.min(slots - first);
        let mut raw = vec![0u8; n as usize * SLOT as usize];
        let none = PhysSpan::new(Backing::Pages, Span::new(0, 0));
        if vcs_mem::win::ProcessTitle.read(handle, none, &mut raw).is_err() {
            return Err(Skip::Missing("a sampler table outside the direct region that title memory does not hold"));
        }
        let words: Vec<[u32; 4]> = raw
            .as_chunks::<16>()
            .0
            .iter()
            .map(|b| std::array::from_fn(|k| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]])))
            .collect();
        let mut guard = lock(&self.inner);
        let inner = &mut *guard;
        match inner.samplers.table_held(&words, &mut inner.host) {
            Ok((HeldTable(id), slot)) => {
                held.push(SAMPLER_HOLD | u64::from(id));
                inner.sampler_tables.cached += 1;
                inner.sampler_tables.capped += u64::from(!ask.exact && ask.entries < SAMPLER_TABLE_CAP);
                Ok(slot * SLOT as u32)
            }
            Err(vcs_desc::SamplerError::RanOut { .. }) => {
                inner.sampler_tables.full += 1;
                Err(Skip::Missing("room in the host sampler heap's cache for a table (the oldest still in use)"))
            }
            Err(_) => Err(Skip::Unsupported("a sampler table longer than the host sampler heap's cache")),
        }
    }

    /// Each of `words`, a table's entries, in the work's draw marker
    /// (`VCSTORE_DRAW_MARKERS`): what it decodes to, the title resource holding it, and
    /// that resource's host copy ([`D3d12Host::copy_state`]).
    fn mark_entries(&self, words: &[[u32; 8]]) {
        vcs_gpu_front::marker::add(|t| {
            use std::fmt::Write as _;
            for (k, w) in words.iter().enumerate() {
                let _ = write!(t, " [{k}: {}]", describe_entry(w, &self.host));
            }
        });
    }

    fn ring_error(counters: &mut TableCounters, e: vcs_desc::DescError) -> Skip {
        if let vcs_desc::DescError::TableTooLarge(_) = e {
            return Skip::Unsupported("a descriptor table longer than the host heap's ring");
        }
        counters.full += 1;
        Skip::Missing("room in the host heap's ring for a table (the oldest still in use)")
    }

    /// A one-view table of the title's buffer at `address` (module documentation), as a
    /// read-write view if `uav`, from the 16 bytes below `address` if `biased`; its hold
    /// is pushed to `held`.
    ///
    /// # Errors
    /// If no title resource holds `address`, an unbiased view does not start on 16 bytes
    /// (a raw view's rule), or the ring has no room.
    pub fn root_table(&self, uav: bool, address: u64, biased: bool, held: &mut Vec<u64>) -> Result<D3D12_GPU_DESCRIPTOR_HANDLE, Skip> {
        let at = if biased { address & !15 } else { address };
        if !at.is_multiple_of(16) {
            return Err(Skip::Unsupported("a one-view table for a root view not on 16 bytes"));
        }
        let Some((_, info)) = vcs_device::layer().registry.resource_at(address) else {
            return Err(Skip::Missing("a title resource holding a root view's address"));
        };
        let bytes = info.span.end.saturating_sub(at).min(u64::from(u32::MAX) & !15) as u32;
        let view = vcs_desc::View::Buffer(vcs_desc::BufferView {
            address: at,
            stride: 0,
            records: bytes,
            swizzle: vcs_desc::Sel::XYZW,
            format: 0,
            index_stride: 0,
            add_tid: false,
            swizzle_enable: 0,
            oob_select: 3,
        });
        let usage = if uav { vcs_desc::Usage::UavRaw } else { vcs_desc::Usage::SrvRaw };
        let mut guard = lock(&self.inner);
        let inner = &mut *guard;
        match inner.heap.one_view(view, usage, &mut inner.host) {
            Ok((run, slot, _)) => {
                held.push(run.0);
                inner.tables.one_view += 1;
                Ok(inner.host.gpu(slot))
            }
            Err(e) => Err(Self::ring_error(&mut inner.tables, e)),
        }
    }

    /// The submission of `seq` goes to the card, carrying the tables its works hold
    /// (`MemUse::tables`): they live until it has passed.
    pub fn submitted(&self, seq: u64, tables: &[u64]) {
        if tables.is_empty() {
            return;
        }
        let (samplers, runs): (Vec<u64>, Vec<u64>) = tables.iter().partition(|&&r| r & SAMPLER_HOLD != 0);
        let runs: Vec<vcs_desc::RunId> = runs.into_iter().map(vcs_desc::RunId).collect();
        let samplers: Vec<HeldTable> = samplers.into_iter().map(|r| HeldTable((r & !SAMPLER_HOLD) as u32)).collect();
        let mut inner = lock(&self.inner);
        inner.heap.submitted(&runs, vcs_desc::Fence(seq));
        inner.samplers.submitted(&samplers, vcs_desc::Fence(seq));
    }

    /// A submission goes to the card: the title's heaps are checked.
    pub fn check(&self) {
        let told = std::mem::take(&mut *lock(&self.told));
        let mut guard = lock(&self.inner);
        let inner = &mut *guard;
        let start = Instant::now();
        let mut changed = false;
        let mut samplers_changed = false;
        for t in told {
            match t {
                Told::Made(base, slots) => {
                    let id = inner.heap.register(TitleHeap { base, slots });
                    inner.heaps.insert(base, (id, slots));
                    changed = true;
                }
                Told::Gone(base) => {
                    if let Some((id, _)) = inner.heaps.remove(&base) {
                        inner.heap.unregister(id);
                        inner.title.forget(base);
                        changed = true;
                    }
                }
                Told::SamplersMade(base, slots) => {
                    let id = inner.samplers.register(TitleSamplerHeap { base, slots });
                    inner.sampler_heaps.insert(base, (id, slots));
                    samplers_changed = true;
                }
                Told::SamplersGone(base) => {
                    if let Some((id, _)) = inner.sampler_heaps.remove(&base) {
                        inner.samplers.unregister(id);
                        inner.title.forget(base);
                        samplers_changed = true;
                    }
                }
            }
        }
        if samplers_changed {
            // The largest sampler heap is the one translated shaders index.
            let direct = inner.sampler_heaps.iter().max_by_key(|(b, (_, n))| (*n, std::cmp::Reverse(**b))).map(|(b, (id, n))| (*b, *id, *n));
            inner.samplers.set_direct(direct.map(|d| d.1));
            if direct.map(|d| d.0) != inner.sampler_direct {
                inner.sampler_direct = direct.map(|d| d.0);
                tracing::info!(base = ?direct.map(|d| format_args!("{:#x}", d.0).to_string()), slots = ?direct.map(|d| d.2), "desc: the title's sampler heap the shaders index");
            }
            *self.sampler_heaps.write().unwrap_or_else(PoisonError::into_inner) =
                inner.sampler_heaps.iter().map(|(&b, &(_, n))| (b, n, Some(b) == inner.sampler_direct)).collect();
        }
        if changed {
            // The largest heap is the one translated shaders index.
            let direct = inner.heaps.iter().max_by_key(|(b, (_, n))| (*n, std::cmp::Reverse(**b))).map(|(b, (id, n))| (*b, *id, *n));
            inner.heap.set_direct(direct.map(|d| d.1));
            if direct.map(|d| d.0) != inner.direct {
                inner.direct = direct.map(|d| d.0);
                tracing::info!(base = ?direct.map(|d| format_args!("{:#x}", d.0).to_string()), slots = ?direct.map(|d| d.2), "desc: the title's view heap the shaders index");
            }
            *self.direct.write().unwrap_or_else(PoisonError::into_inner) =
                direct.map(|(b, _, n)| (b, n.min(self.layout.direct()), n));
        }
        // Textures added or removed since the last check: direct slots naming their bytes
        // are made again, with the new generation (`DescHeap::resource_moved`).
        let marking = Instant::now();
        let registry = &vcs_device::layer().registry;
        let moved: Vec<(u64, u64)> = registry.take_moved().into_iter().map(|s| (s.start, s.end)).collect();
        for &(start, end) in &moved {
            inner.heap.resource_moved(start..end);
        }
        // The host's copies for image views with no resource: those found dead are
        // released, and the direct slots naming them made null (or made again where
        // their view still has a host resource) before this submission's check
        // (`vcs_gpu_back::d3d12::views`).
        let texture_at = |a: u64| registry.resource_at(a).is_some_and(|(_, info)| info.kind == ResKind::Texture);
        let mem = inner.title.mem.clone();
        let mut unmapped = |spans: &[(u64, u64)]| -> Vec<bool> {
            mem.as_ref().map_or_else(
                || vec![false; spans.len()],
                |m| m.with(|m| spans.iter().map(|&(s, e)| m.maps(Span::new(s, e)) == Some(false)).collect()),
            )
        };
        let gone = {
            let heap = &inner.heap;
            self.host.views_tick(&moved, &texture_at, &|a| heap.names_address(a), &mut unmapped)
        };
        if !gone.is_empty() {
            let host = &self.host;
            let mut live = |v: &vcs_desc::View| match v {
                vcs_desc::View::Image(i) => {
                    texture_at(i.address) || vcs_gpu_back::d3d12::fill::desc_of_view(i).is_some_and(|d| host.view_live(&d))
                }
                _ => true,
            };
            inner.heap.views_gone(&gone, &mut live, &mut inner.host);
        }
        let moved = marking.elapsed();
        inner.checks += 1;
        inner.heap.begin_frame(inner.checks);
        let split = Split::default();
        inner.heap.check_at_submission(
            &mut TimedMem { mem: &mut inner.title, split: &split },
            &mut TimedHost { host: &mut inner.host, split: &split },
        );
        inner.samplers.check_at_submission(&mut inner.title, &mut inner.host);
        self.verify_written_entries(inner);
        let took = start.elapsed();
        inner.busy += took;
        inner.times.add(&split, moved, took);
        for v in vcs_desc::census::take_new() {
            tracing::info!("desc: view census (VCSTORE_VIEW_CENSUS): {v}");
        }
        for r in vcs_desc::d3d12::new_refusals() {
            tracing::warn!("desc: a host view D3D12 would refuse is not made (its slot reads null; the first of its reason): {r}");
        }
        for a in vcs_desc::d3d12::new_sampler_approximations() {
            tracing::warn!("desc: a title sampler the host can only approximate (the first time): {a}");
        }
        for f in vcs_desc::d3d12::new_linearised() {
            tracing::warn!("desc: an unordered-access view in an sRGB format, which D3D12 refuses, is made in its linear twin (stores write unencoded values; the first of its format): {f}");
        }
    }

    /// An epoch begins (`vcs_graph::Queues::epoch`): the next submission with work checks
    /// ([`crate::desc_gate`]).
    pub fn epoch(&self) {
        self.gate.epoch();
    }

    /// Every submission up to `seq` has passed (the lander's landed prefix): ring tables
    /// they used are free.
    pub fn retire(&self, seq: u64) {
        let mut inner = lock(&self.inner);
        inner.heap.retire(vcs_desc::Fence(seq));
        inner.samplers.retire(vcs_desc::Fence(seq));
    }

    /// `VCSTORE_TRACE_ADDR`: after a check, each table entry a program writes through that
    /// was encoded since the last one ([`verify_later`]) is read from title memory again
    /// and compared with the words the check holds for its slot (what the host's slot was
    /// placed from). They differ only if the check did not read a slot the title had
    /// written (`mem` did not tell it of the write), or the title wrote the entry after
    /// the work that uses it was recorded. Entries past the direct region are host tables
    /// made from title memory when the work is recorded: counted, not compared.
    fn verify_written_entries(&self, inner: &Inner) {
        use std::sync::atomic::Ordering::Relaxed;
        use vcs_mem::TitleMemory;
        let asked = std::mem::take(&mut *lock(&VERIFY));
        if asked.is_empty() {
            return;
        }
        let Some((base, direct, _)) = *self.direct.read().unwrap_or_else(PoisonError::into_inner) else { return };
        let Some(id) = inner.direct.and_then(|b| inner.heaps.get(&b)).map(|&(id, _)| id) else { return };
        let none = vcs_mem::PhysSpan::new(vcs_mem::Backing::Pages, vcs_mem::Span::new(0, 0));
        for at in asked {
            let slot = at.checked_sub(base).map(|b| b / vcs_desc::heap::VIEW_SLOT_BYTES);
            let Some(slot) = slot.filter(|&i| i < u64::from(direct)) else {
                VERIFIED[1].fetch_add(1, Relaxed);
                continue;
            };
            let mut raw = [0u8; 32];
            let placed = inner.heap.slot_words(id, slot as u32);
            if vcs_mem::win::ProcessTitle.read(at, none, &mut raw).is_err() || placed.is_none() {
                VERIFIED[3].fetch_add(1, Relaxed);
                continue;
            }
            let (title, placed) = (vcs_desc::decode::view_words(&raw), placed.unwrap_or_default());
            if title == placed {
                VERIFIED[0].fetch_add(1, Relaxed);
                continue;
            }
            if VERIFIED[2].fetch_add(1, Relaxed) < VERIFY_LINES {
                tracing::warn!(
                    entry = format_args!("{at:#x}"),
                    slot,
                    check = inner.checks,
                    title = format_args!("{title:08x?}"),
                    placed = format_args!("{placed:08x?}"),
                    title_view = ?vcs_desc::decode_view(title),
                    placed_view = ?vcs_desc::decode_view(placed),
                    "desc verify: a table entry a program writes through differs from what the last check placed for its slot"
                );
            }
        }
    }

    /// The direct heap's slot at title address `at` is written through by a shader: it is
    /// made a read-write view from the next check on, and the texture it names, if the
    /// host fills a copy of it from title memory, is written on the card from now on (no
    /// longer filled again from title memory, which does not see the writes).
    pub fn writable(&self, at: u64) {
        let Some((base, slots, _)) = *self.direct.read().unwrap_or_else(PoisonError::into_inner) else { return };
        let Some(i) = at.checked_sub(base).map(|b| b / vcs_desc::heap::VIEW_SLOT_BYTES) else { return };
        if i >= u64::from(slots) {
            return;
        }
        let mut inner = lock(&self.inner);
        if !inner.heap.writable(i as u32) {
            return;
        }
        // Made read-write at the next check: the work being recorded may be submitted
        // after its epoch's check ([`crate::desc_gate`]).
        self.gate.again();
        let words = inner.direct.and_then(|b| inner.heaps.get(&b)).and_then(|&(id, _)| inner.heap.slot_words(id, i as u32));
        drop(inner);
        match words.map(vcs_desc::decode_view) {
            Some(Ok(vcs_desc::View::Image(v))) => {
                if let Some((r, _)) = vcs_device::layer().registry.resource_at(v.address) {
                    self.host.written_on_card(r);
                    // Counted in the line; one event each at debug (thousands while a world
                    // loads, each a synchronous log write on the submitting thread).
                    self.written_slots.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    tracing::debug!(slot = i, resource = r.0, width = v.width, height = v.height, format = v.format, "desc: a slot a shader writes through: a read-write view of its texture's copy, which the card writes from now on");
                }
            }
            Some(Ok(vcs_desc::View::Buffer(b))) => {
                // Said for the first 64: what a program writes as bytes (its title memory
                // lands after the work, as unnamed writes).
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
                    let holder = vcs_device::layer().registry.resource_at(b.address).map(|(r, info)| (r.0, format!("{:?}", info.kind)));
                    tracing::info!(slot = i, address = format_args!("{:#x}", b.address), bytes = b.bytes(), ?holder, "desc: a buffer slot a shader writes through: a raw read-write view");
                }
            }
            _ => {}
        }
    }

    /// The card's local memory budget and use, in bytes (the 5-second line): the cap on
    /// the host's view copies (`VCSTORE_VIEW_LRU`).
    pub fn card_budget(&self, budget: u64, usage: u64) {
        self.host.card_budget(budget, usage);
    }

    /// The debug layer's new kinds of error since the last call (with their text) and the
    /// count of each kind ([`D3d12Host::debug_report`]).
    pub fn debug_report(&self) -> (Vec<String>, Vec<(i32, u64)>) {
        self.host.debug_report()
    }

    /// For the 5-second line.
    pub fn line(&self) -> String {
        let inner = lock(&self.inner);
        let c = inner.heap.counters();
        let t = &inner.tables;
        format!(
            "{}; heaps {}, checks {}, busy {} ms, slots read {}, changed {}, invalid {}, direct views {}, nulls {}, no view {}, beyond direct {}, gone {}, texture slots written through {}, barriers on unknown resources {} {:?}, refused {:?}, not made {:?}; ring: tables {} (made {}, reused {}, capped {}, entries past the heap {}), one-view {} (made {}, reused {}), slots used {} of {}, wraps {}, full {} (held {}), outside the heaps {}; read-only textures {:?}, not filled {:?}; check time: {}; {}; {}",
            self.gate.take_line(),
            inner.heaps.len(),
            c.checks,
            inner.busy.as_millis(),
            c.slots_read,
            c.slots_changed,
            c.invalid,
            c.direct_views,
            c.direct_nulls,
            c.no_view,
            c.beyond_direct,
            c.gone,
            self.written_slots.load(std::sync::atomic::Ordering::Relaxed),
            self.host.unknown_barriers(),
            self.host.unknown_barrier_whys(),
            vcs_desc::d3d12::refusals(),
            vcs_desc::d3d12::unmade(),
            t.ring,
            c.held_made,
            c.held_reused,
            t.capped,
            t.past_end,
            t.one_view,
            c.one_view_made,
            c.one_view_reused,
            inner.heap.ring_used(),
            inner.heap.ring_capacity(),
            inner.heap.ring_wraps(),
            t.full,
            c.ring_held,
            t.outside,
            self.host.fill_counters(),
            self.host.fill_reasons(),
            inner.times.line(),
            self.host.view_census(Duration::from_secs(10)),
            self.host.views_line()
        ) + &Self::sampler_line(&inner)
    }

    /// The samplers' part of the line.
    fn sampler_line(inner: &Inner) -> String {
        let c = inner.samplers.counters();
        let t = &inner.sampler_tables;
        format!(
            "; samplers: heaps {}, slots read {}, changed {}, invalid {}, unreadable {}, direct made {}, beyond direct {}, refused {}; tables in place {}, cached {} (made {}, found {}, capped {}), evicted {}, full {}, cache used {} of {}",
            inner.sampler_heaps.len(),
            c.slots_read,
            c.slots_changed,
            c.invalid,
            c.unreadable,
            c.direct_made,
            c.beyond_direct,
            c.refused,
            t.in_place,
            t.cached,
            c.tables_made,
            c.tables_found,
            t.capped,
            c.tables_evicted,
            t.full,
            inner.samplers.cache_used(),
            inner.samplers.layout().cache().len(),
        )
    }
}

impl vcs_device::heap::ViewHeaps for DescRun {
    fn made(&self, base: u64, slots: u32) {
        lock(&self.told).push(Told::Made(base, slots));
        self.gate.again();
    }
    fn gone(&self, base: u64) {
        lock(&self.told).push(Told::Gone(base));
        self.gate.again();
    }
    fn samplers_made(&self, base: u64, slots: u32) {
        lock(&self.told).push(Told::SamplersMade(base, slots));
    }
    fn samplers_gone(&self, base: u64) {
        lock(&self.told).push(Told::SamplersGone(base));
    }
}

/// The back end's bridge to `mem`, with `desc`'s check before each submission that has
/// work (a label alone is not checked: [`crate::desc_gate`]).
pub struct DescBridge<B> {
    pub inner: B,
    pub desc: Option<Arc<DescRun>>,
}

impl<B: MemBridge> MemBridge for DescBridge<B> {
    fn submit(&self, seq: u64, memory: &MemUse, labels: &[WriteLabel]) -> Vec<Arc<Staging>> {
        if let Some(d) = &self.desc {
            if d.gate.should_check(label_only(memory, labels)) {
                d.check();
            }
            d.submitted(seq, &memory.tables);
        }
        self.inner.submit(seq, memory, labels)
    }

    fn passed(&self, seq: u64, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64) {
        self.inner.passed(seq, labels, clock);
    }
}

/// The heap's table of strides (`vcs_desc::strides`) as the card's upload takes it.
impl vcs_gpu_back::tables::StrideSource for DescRun {
    fn take_strides(&self) -> Vec<(u32, Vec<u32>)> {
        let mut inner = lock(&self.inner);
        let strides = inner.heap.strides_mut();
        if strides.changed() { strides.take() } else { Vec::new() }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use vcs_desc::Interpreted;
    use vcs_mem::{Attrs, ClassMem, Config, FakeCard, GpuAccess, Protection, UseHint};
    use windows::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, PAGE_READWRITE};

    use super::*;

    const BLOCK: u64 = vcs_mem::PAGE_64K;
    const BLOCKS: u64 = 16;
    const BYTES: u64 = BLOCKS * BLOCK;
    /// The blocks the racing writer writes.
    const WRITTEN: [u64; 3] = [2, 5, 11];

    /// Pages of a section mapped in this process, as the title's physical pages are:
    /// memory the system does not write-watch. 64 KiB aligned, as the title's heaps are.
    fn section_pages() -> u64 {
        // SAFETY: a page-file-backed section of ours, mapped whole (views start on 64 KiB).
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE, 0, BYTES as u32, None).expect("section");
            MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, BYTES as usize).Value as u64
        }
    }

    #[test]
    fn a_heap_the_system_does_not_watch_is_read_whole_without_mem() {
        let base = section_pages();
        let mut heaps = WatchedHeaps { guards: vcs_mem::win::WinGuards::new(), ..WatchedHeaps::default() };
        for _ in 0..2 {
            assert_eq!(heaps.written(base..base + BYTES), vec![base..base + BYTES]);
        }
    }

    /// The run's `mem` (classes, Windows guards, the one fault handler) over a heap in
    /// section pages, written by another thread in scattered slots of three blocks while
    /// checks run: after the first check only those blocks are given, and once the writer
    /// stops, one more check leaves what `desc` read equal to the heap (no write racing a
    /// check was lost).
    #[test]
    fn writes_racing_the_checks_are_given_and_only_their_blocks_are_read() {
        let base = section_pages();
        let heap = Span::new(base, base + BYTES);
        let mem = SharedMem::new(Box::new(ClassMem::new(
            vcs_mem::win::ProcessTitle,
            FakeCard::default(),
            vcs_mem::win::WinGuards::new(),
            Config::default(),
        )));
        assert!(vcs_mem::win::set_sink(Arc::clone(&mem)), "the only test that sets the sink");
        mem.with(|m| {
            m.reserve(heap).unwrap();
            let pages: Vec<u64> = (900..900 + BLOCKS).collect();
            m.map_pages(heap.start, &pages, Protection::READ_WRITE).unwrap();
            m.set_attrs(heap, Attrs { gpu: GpuAccess::Read, hint: UseHint::Descriptors, ..Attrs::default() }).unwrap();
        });
        let mut heaps = WatchedHeaps { guards: vcs_mem::win::WinGuards::new(), mem: Some(Arc::clone(&mem)), ..WatchedHeaps::default() };
        let all = heap.start..heap.end;
        let mut kept = vec![0u8; BYTES as usize];
        let check = |heaps: &mut WatchedHeaps, kept: &mut [u8]| -> Vec<std::ops::Range<u64>> {
            let given = heaps.written(all.clone());
            for g in &given {
                let at = (g.start - base) as usize;
                assert!(heaps.read(g.start, &mut kept[at..at + (g.end - g.start) as usize]));
            }
            given
        };
        assert_eq!(check(&mut heaps, &mut kept), vec![all.clone()], "the first check reads it whole");
        assert!(check(&mut heaps, &mut kept).is_empty(), "nothing written since");

        let stop = Arc::new(AtomicBool::new(false));
        let writes = Arc::new(AtomicU64::new(0));
        let writer = {
            let (stop, writes) = (Arc::clone(&stop), Arc::clone(&writes));
            std::thread::spawn(move || {
                let mut x = 0x2545_f491_4f6c_dd1d_u64;
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) || n < 10_000 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let block = WRITTEN[(x % 3) as usize];
                    let slot = (x >> 8) % (BLOCK / 32);
                    n += 1;
                    // SAFETY: a slot of the section's view, mapped for the test's life;
                    // a guard's fault is answered by `vcs-mem`'s handler.
                    unsafe { ((base + block * BLOCK + slot * 32) as *mut u64).write_volatile(n) };
                }
                writes.store(n, Ordering::Relaxed);
            })
        };
        let _ = vcs_mem::win::handler::take_fault_counts();
        let (mut checks, mut given) = (0, 0);
        let deadline = Instant::now() + Duration::from_secs(20);
        while !writer.is_finished() && Instant::now() < deadline {
            let parts = check(&mut heaps, &mut kept);
            given += usize::from(!parts.is_empty());
            for g in parts {
                let (first, last) = ((g.start - base) / BLOCK, (g.end - base).div_ceil(BLOCK));
                assert!((first..last).all(|b| WRITTEN.contains(&b)), "only the blocks written: {:#x}..{:#x}", g.start - base, g.end - base);
            }
            checks += 1;
            // Enough checks that found writes racing them.
            if given >= 50 {
                stop.store(true, Ordering::Relaxed);
            }
        }
        stop.store(true, Ordering::Relaxed);
        writer.join().unwrap();
        assert!(writes.load(Ordering::Relaxed) >= 10_000);
        assert!(given >= 50, "checks ran while the writer wrote: {given} of {checks} found writes");
        assert!(vcs_mem::win::handler::take_fault_counts()[1] > 0, "the writes faulted on mem's guards");
        check(&mut heaps, &mut kept);
        // SAFETY: the section's view, no writer left.
        let now = unsafe { std::slice::from_raw_parts(base as *const u8, BYTES as usize) };
        assert!(kept == now, "a write racing a check was lost");
        assert!(check(&mut heaps, &mut kept).is_empty(), "nothing written since");
    }
}
