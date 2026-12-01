//! `vcs-desc` in a run: the title's view heaps on the host's shader-visible heap.
//!
//! - **Heaps**: the device layer tells of each shader-visible view heap the title makes
//!   and releases (`vcs_device::heap::ViewHeaps`); the largest is the one translated
//!   shaders index directly (its slots take the host heap's direct region, at their own
//!   index), so a descriptor table's user-data value is its byte offset in that heap
//!   ([`DescRun::table_offset`], asked by the encoder).
//! - **Views**: `vcs-desc`'s `ViewMaker` over the card side
//!   (`vcs_gpu_back::card::CardResolve`): an address in the title's window is a view of
//!   the window buffer, a texture the host made a copy of is a view of that copy (found
//!   by address in the device layer's registry, then in the back end's resources).
//! - **At each submission** (on the submitting thread, before `mem` is told of it): the
//!   slots the title wrote since the last check are read (write-watch over the heap's
//!   pages; a heap the system does not watch is read whole), decoded, and the direct ones
//!   placed ([`DescBridge`]).
//!
//! **Not yet:** the title's samplers (the encoder binds a sampler heap of its own), and
//! descriptor tables bound by pipelines with no translation's binding (every title
//! pipeline is translated).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use vcs_desc::d3d12::{D3d12Host as DescHost, ViewMaker};
use vcs_desc::{DescHeap, HeapId, Layout, TitleHeap};
use vcs_gpu_back::card::{CardResolve, CardShared, Textures};
use vcs_gpu_back::d3d12::D3d12Host;
use vcs_gpu_back::{MemBridge, MemUse, ResKind};
use vcs_gpu_front::{Objects, Skip};
use vcs_graph::{TimeSource, WriteLabel};
use vcs_mem::{Backing, Guards, PhysSpan, Span, Staging, TitleMemory};
use windows::Win32::Graphics::Direct3D12::{ID3D12DescriptorHeap, ID3D12Device};

/// Staging views (made once per content, copied into the visible heap).
const STAGING: u32 = 1 << 18;

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the title told of its heaps since the last check.
enum Told {
    Made(u64, u32),
    Gone(u64),
}

/// `vcs-desc`'s `Interpreted` over the process's own pages: written ranges from the
/// system's write-watch, reads that fail instead of faulting.
#[derive(Default)]
struct WatchedHeaps {
    guards: vcs_mem::win::WinGuards,
    /// Heaps whose pages the system watches.
    by_os: HashSet<u64>,
    /// Heaps it does not: read whole at every check.
    unwatched: HashSet<u64>,
}

impl vcs_desc::Interpreted for WatchedHeaps {
    fn written(&mut self, within: std::ops::Range<u64>) -> Vec<std::ops::Range<u64>> {
        let span = Span::new(within.start, within.end);
        if !self.by_os.contains(&within.start) && !self.unwatched.contains(&within.start) {
            if self.guards.start_watch(span) {
                self.by_os.insert(within.start);
            } else {
                tracing::warn!(slots = span.len() / 32, "a view heap the system does not watch: read whole at every submission");
                self.unwatched.insert(within.start);
            }
        }
        if self.unwatched.contains(&within.start) {
            return vec![within];
        }
        self.guards.take_written(span).into_iter().map(|s| s.start..s.end).collect()
    }

    fn read(&mut self, at: u64, out: &mut [u8]) -> bool {
        let none = PhysSpan::new(Backing::Pages, Span::new(0, 0));
        vcs_mem::win::ProcessTitle.read(at, none, out).is_ok()
    }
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
}

// SAFETY: D3D12 objects are free-threaded; the state is used under its mutex only.
unsafe impl Send for Inner {}

/// `vcs-desc` in the run (module documentation).
pub struct DescRun {
    inner: Mutex<Inner>,
    told: Mutex<Vec<Told>>,
    /// The direct heap: its base and the slots that lie in the direct region.
    direct: RwLock<Option<(u64, u32)>>,
    layout: Layout,
    visible: ID3D12DescriptorHeap,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for DescRun {}
// SAFETY: as above.
unsafe impl Sync for DescRun {}

impl DescRun {
    /// The host heaps laid out as `layout`, views made in the card's window buffer and in
    /// the copies of the title's textures `host` keeps.
    ///
    /// # Errors
    /// If the heaps cannot be made.
    pub fn new(device: &ID3D12Device, layout: Layout, card: Arc<CardShared>, host: Arc<D3d12Host>) -> Result<Arc<Self>, String> {
        let textures: Arc<Textures> = Arc::new(move |address: u64| {
            let (id, info) = vcs_device::layer().registry.resource_at(address)?;
            if info.kind != ResKind::Texture {
                return None;
            }
            let r = host.resource(id)?;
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
        let resolve = CardResolve { card, textures: Some(textures) };
        let mut dhost =
            DescHost::new(device, layout.views(), STAGING, ViewMaker { resolve }).map_err(|e| format!("the host's view heaps: {e}"))?;
        let heap = DescHeap::new(layout, &mut dhost);
        let visible = dhost.heap().clone();
        tracing::info!(views = layout.views(), direct = layout.direct(), staging = STAGING, "desc: the title's view heaps on the host");
        Ok(Arc::new(Self {
            inner: Mutex::new(Inner {
                heap,
                host: dhost,
                title: WatchedHeaps {
                    guards: vcs_mem::win::WinGuards::new(),
                    ..WatchedHeaps::default()
                },
                heaps: HashMap::new(),
                direct: None,
                checks: 0,
                busy: Duration::ZERO,
            }),
            told: Mutex::new(Vec::new()),
            direct: RwLock::new(None),
            layout,
            visible,
        }))
    }

    /// The shader-visible view heap lists are opened with.
    #[must_use]
    pub fn heap(&self) -> ID3D12DescriptorHeap {
        self.visible.clone()
    }

    /// The byte offset of descriptor table `handle` in the direct heap, in the title's
    /// order (its slots are at their own index on the host).
    ///
    /// # Errors
    /// If the table is not in the direct heap's part that lies in the direct region.
    pub fn table_offset(&self, handle: u64) -> Result<u32, Skip> {
        let Some((base, slots)) = *self.direct.read().unwrap_or_else(PoisonError::into_inner) else {
            return Err(Skip::Missing("the title's view heap on the host (none made yet)"));
        };
        let end = base + u64::from(slots) * vcs_desc::heap::VIEW_SLOT_BYTES;
        if (base..end).contains(&handle) {
            u32::try_from(handle - base).map_err(|_| Skip::Unsupported("a descriptor table past 4 GiB of its heap"))
        } else {
            Err(Skip::Missing("a descriptor table outside the direct region of the title's view heap"))
        }
    }

    /// A submission goes to the card: the title's heaps are checked.
    pub fn check(&self) {
        let told = std::mem::take(&mut *lock(&self.told));
        let mut guard = lock(&self.inner);
        let inner = &mut *guard;
        let start = Instant::now();
        let mut changed = false;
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
                        inner.title.by_os.remove(&base);
                        inner.title.unwatched.remove(&base);
                        changed = true;
                    }
                }
            }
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
                direct.map(|(b, _, n)| (b, n.min(self.layout.direct())));
        }
        inner.checks += 1;
        inner.heap.begin_frame(inner.checks);
        inner.heap.check_at_submission(&mut inner.title, &mut inner.host);
        inner.busy += start.elapsed();
    }

    /// Every submission up to `seq` has passed (the lander's landed prefix): ring tables
    /// they used are free.
    pub fn retire(&self, seq: u64) {
        lock(&self.inner).heap.retire(vcs_desc::Fence(seq));
    }

    /// For the 5-second line.
    pub fn line(&self) -> String {
        let inner = lock(&self.inner);
        let c = inner.heap.counters();
        format!(
            "heaps {}, checks {}, busy {} ms, slots read {}, changed {}, invalid {}, direct views {}, nulls {}, no view {}, beyond direct {}",
            inner.heaps.len(),
            c.checks,
            inner.busy.as_millis(),
            c.slots_read,
            c.slots_changed,
            c.invalid,
            c.direct_views,
            c.direct_nulls,
            c.no_view,
            c.beyond_direct
        )
    }
}

impl vcs_device::heap::ViewHeaps for DescRun {
    fn made(&self, base: u64, slots: u32) {
        lock(&self.told).push(Told::Made(base, slots));
    }
    fn gone(&self, base: u64) {
        lock(&self.told).push(Told::Gone(base));
    }
}

/// The back end's bridge to `mem`, with `desc`'s check before each submission.
pub struct DescBridge<B> {
    pub inner: B,
    pub desc: Option<Arc<DescRun>>,
}

impl<B: MemBridge> MemBridge for DescBridge<B> {
    fn submit(&self, seq: u64, memory: &MemUse, labels: &[WriteLabel]) -> Vec<Arc<Staging>> {
        if let Some(d) = &self.desc {
            d.check();
        }
        self.inner.submit(seq, memory, labels)
    }

    fn passed(&self, seq: u64, labels: &[WriteLabel], clock: &dyn Fn(TimeSource) -> u64) {
        self.inner.passed(seq, labels, clock);
    }
}
