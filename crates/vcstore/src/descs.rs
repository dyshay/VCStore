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
//! - **At each submission** (on the submitting thread, before `mem` is told of it): the
//!   slots the title wrote since the last check are read (write-watch over the heap's
//!   pages; a heap the system does not watch is read whole), decoded, and the direct ones
//!   placed ([`DescBridge`]).
//! - **A heap the system does not watch** (one placed in memory of physical pages, as
//!   the title's 32-bit window is: such views cannot be write-watched) is read whole at
//!   every check. `VCSTORE_DESC_GUARDS=1` (a path being measured: off by default, and
//!   only with `mem` in "always copy", whose guards it shares the fault handler with)
//!   guards its pages read-only instead: a write opens its page (`vcs-mem`'s fault
//!   handler), and a check reads only the pages opened since the last one, guarding them
//!   again first (a write after that faults again and is seen at the next check). Pages
//!   the guard could not take (not mapped then) are read at every check and guarded
//!   again. Not yet: a page the title maps again under the heap loses its guard unseen.
//!
//! **Not yet:** the title's samplers (the encoder binds a sampler heap of its own), and
//! descriptor tables bound by pipelines with no translation's binding (every title
//! pipeline is translated).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use vcs_desc::d3d12::{D3d12Host as DescHost, ViewMaker};
use vcs_desc::{DescHeap, HeapId, Layout, TitleHeap};
use vcs_gpu_back::card::{CardResolve, CardShared, Images, Textures};
use vcs_gpu_back::d3d12::D3d12Host;
use vcs_gpu_back::{MemBridge, MemUse, ResKind};
use vcs_gpu_front::{Objects, Skip};
use vcs_graph::{TimeSource, WriteLabel};
use vcs_mem::{Backing, Guard, Guards, PhysSpan, Span, Staging, TitleMemory};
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
    /// Heaps it does not watch, guarded read-only instead (`VCSTORE_DESC_GUARDS`).
    guarded: HashSet<u64>,
    /// Guard the heaps the system does not watch.
    guard_unwatched: bool,
}

/// `VCSTORE_DESC_GUARDS=1`: guard the view heaps the system does not watch instead of
/// reading them whole at every check (module documentation). A path being measured: off
/// by default.
#[must_use]
pub fn guards_asked() -> bool {
    std::env::var_os("VCSTORE_DESC_GUARDS").is_some_and(|v| v == "1")
}

impl WatchedHeaps {
    /// The pages of `span` written since they were guarded (open now), and those the
    /// guard does not hold (never taken): both are read, after being guarded again.
    fn opened(&mut self, span: Span) -> Vec<Span> {
        use vcs_mem::win::table::{self, Entry};
        const PAGE: u64 = vcs_mem::guard::OS_PAGE;
        let mut out: Vec<Span> = Vec::new();
        let mut page = span.start & !(PAGE - 1);
        while page < span.end {
            if matches!(table::get(page), Entry::Open(_) | Entry::Free) {
                let s = Span::new(page.max(span.start), (page + PAGE).min(span.end));
                match out.last_mut() {
                    Some(last) if last.end == s.start => last.end = s.end,
                    _ => out.push(s),
                }
            }
            page += PAGE;
        }
        for s in &out {
            self.guards.set_guard(*s, Guard::ReadOnly);
        }
        out
    }

    /// The heap at `base`, of `span`, is gone: its guard is lifted.
    fn forget(&mut self, base: u64, span: Span) {
        self.by_os.remove(&base);
        self.unwatched.remove(&base);
        if self.guarded.remove(&base) {
            self.guards.set_guard(span, Guard::Open);
        }
    }
}

impl vcs_desc::Interpreted for WatchedHeaps {
    fn written(&mut self, within: std::ops::Range<u64>) -> Vec<std::ops::Range<u64>> {
        let span = Span::new(within.start, within.end);
        if !self.by_os.contains(&within.start) && !self.unwatched.contains(&within.start) && !self.guarded.contains(&within.start) {
            if self.guards.start_watch(span) {
                self.by_os.insert(within.start);
            } else if self.guard_unwatched {
                tracing::info!(slots = span.len() / 32, "a view heap the system does not watch: guarded, its written pages read (VCSTORE_DESC_GUARDS=1)");
                self.guards.set_guard(span, Guard::ReadOnly);
                self.guarded.insert(within.start);
                // Read whole this once (what was written before the guard).
                return vec![within];
            } else {
                tracing::warn!(slots = span.len() / 32, "a view heap the system does not watch: read whole at every submission (VCSTORE_DESC_GUARDS=0)");
                self.unwatched.insert(within.start);
            }
        }
        if self.unwatched.contains(&within.start) {
            return vec![within];
        }
        if self.guarded.contains(&within.start) {
            return self.opened(span).into_iter().map(|s| s.start..s.end).collect();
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
    /// The back end's host: its fills of the read-only textures' copies, for the line.
    host: Arc<D3d12Host>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for DescRun {}
// SAFETY: as above.
unsafe impl Sync for DescRun {}

impl DescRun {
    /// The host heaps laid out as `layout`, views made in the card's window buffer and in
    /// the copies of the title's textures `host` keeps. `guard_unwatched`: guard the
    /// title's heaps the system does not watch ([`guards_asked`]).
    ///
    /// # Errors
    /// If the heaps cannot be made.
    pub fn new(
        device: &ID3D12Device,
        layout: Layout,
        card: Arc<CardShared>,
        host: Arc<D3d12Host>,
        guard_unwatched: bool,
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
        let images: Arc<Images> = Arc::new(move |view: &vcs_desc::ImageView| {
            let desc = vcs_gpu_back::d3d12::fill::desc_of_view(view)?;
            let (_, r) = made.view_texture(desc)?;
            // SAFETY: a resource of ours.
            let format = unsafe { r.GetDesc() }.Format.0 as u32;
            Some((r, vcs_desc::views::HostResource { address: view.address, bytes: 0, texture: Some(format) }))
        });
        let resolve = CardResolve { card, textures: Some(textures), images: Some(images) };
        let mut dhost =
            DescHost::new(device, layout.views(), STAGING, ViewMaker { resolve }).map_err(|e| format!("the host's view heaps: {e}"))?;
        let mut heap = DescHeap::new(layout, &mut dhost);
        let raw = vcs_desc::heap::direct_raw_asked();
        heap.set_direct_raw(raw);
        tracing::info!(on = raw, "desc: the direct region's buffer slots as raw views (VCSTORE_DIRECT_RAW)");
        let visible = dhost.heap().clone();
        tracing::info!(views = layout.views(), direct = layout.direct(), staging = STAGING, "desc: the title's view heaps on the host");
        Ok(Arc::new(Self {
            inner: Mutex::new(Inner {
                heap,
                host: dhost,
                title: WatchedHeaps {
                    guards: vcs_mem::win::WinGuards::new(),
                    guard_unwatched,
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
            host: kept,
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
                    if let Some((id, slots)) = inner.heaps.remove(&base) {
                        inner.heap.unregister(id);
                        let span = Span::new(base, base + u64::from(slots) * vcs_desc::heap::VIEW_SLOT_BYTES);
                        inner.title.forget(base, span);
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
        for r in vcs_desc::d3d12::new_refusals() {
            tracing::warn!("desc: a host view D3D12 would refuse is not made (its slot reads null; the first of its reason): {r}");
        }
    }

    /// Every submission up to `seq` has passed (the lander's landed prefix): ring tables
    /// they used are free.
    pub fn retire(&self, seq: u64) {
        lock(&self.inner).heap.retire(vcs_desc::Fence(seq));
    }

    /// The `n` slots of the direct heap from descriptor table `handle`, as the last check
    /// read them: each decoded, with the title resource holding its address (kind, number)
    /// and whether the host has a copy of it. For a log line, once.
    pub fn describe_table(&self, handle: u64, n: u32) -> Vec<String> {
        let Some((base, _)) = *self.direct.read().unwrap_or_else(PoisonError::into_inner) else {
            return vec!["no direct heap".to_owned()];
        };
        let inner = lock(&self.inner);
        let Some(&(id, slots)) = inner.heaps.get(&base) else {
            return vec!["the direct heap is not registered".to_owned()];
        };
        let Some(first) = handle.checked_sub(base).map(|b| b / vcs_desc::heap::VIEW_SLOT_BYTES) else {
            return vec![format!("a table below the heap: {handle:#x}")];
        };
        (0..u64::from(n))
            .map(|k| first + k)
            .take_while(|&i| i < u64::from(slots))
            .map(|i| {
                let Some(words) = inner.heap.slot_words(id, i as u32) else {
                    return format!("slot {i}: not read");
                };
                let view = vcs_desc::decode_view(words);
                let address = match &view {
                    Ok(vcs_desc::View::Image(v)) => Some(v.address),
                    Ok(vcs_desc::View::Buffer(b)) => Some(b.address),
                    _ => None,
                };
                let holder = address.and_then(|a| vcs_device::layer().registry.resource_at(a)).map(|(r, info)| {
                    (r.0, format!("{:?}", info.kind), info.span.start == address.unwrap_or(0), self.host.resource(r).is_some())
                });
                format!("slot {i}: {view:?}; title resource (number, kind, at its start, host copy): {holder:?}")
            })
            .collect()
    }

    /// The direct heap's slot at title address `at` is written through by a shader: it is
    /// made a read-write view from the next check on, and the texture it names, if the
    /// host fills a copy of it from title memory, is written on the card from now on (no
    /// longer filled again from title memory, which does not see the writes).
    pub fn writable(&self, at: u64) {
        let Some((base, slots)) = *self.direct.read().unwrap_or_else(PoisonError::into_inner) else { return };
        let Some(i) = at.checked_sub(base).map(|b| b / vcs_desc::heap::VIEW_SLOT_BYTES) else { return };
        if i >= u64::from(slots) {
            return;
        }
        let mut inner = lock(&self.inner);
        if !inner.heap.writable(i as u32) {
            return;
        }
        let words = inner.direct.and_then(|b| inner.heaps.get(&b)).and_then(|&(id, _)| inner.heap.slot_words(id, i as u32));
        drop(inner);
        match words.map(vcs_desc::decode_view) {
            Some(Ok(vcs_desc::View::Image(v))) => {
                if let Some((r, _)) = vcs_device::layer().registry.resource_at(v.address) {
                    self.host.written_on_card(r);
                    tracing::info!(slot = i, resource = r.0, width = v.width, height = v.height, format = v.format, "desc: a slot a shader writes through: a read-write view of its texture's copy, which the card writes from now on");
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

    /// The buffers the first `n` slots of the direct heap from table `handle` name: (what,
    /// title address, bytes), for a read-back.
    pub fn table_bytes(&self, handle: u64, n: u32) -> Vec<(String, u64, u64)> {
        let Some((base, _)) = *self.direct.read().unwrap_or_else(PoisonError::into_inner) else {
            return Vec::new();
        };
        let inner = lock(&self.inner);
        let Some(&(id, slots)) = inner.heaps.get(&base) else { return Vec::new() };
        let Some(first) = handle.checked_sub(base).map(|b| b / vcs_desc::heap::VIEW_SLOT_BYTES) else {
            return Vec::new();
        };
        (first..(first + u64::from(n)).min(u64::from(slots)))
            .filter_map(|i| {
                let words = inner.heap.slot_words(id, i as u32)?;
                match vcs_desc::decode_view(words) {
                    Ok(vcs_desc::View::Buffer(b)) => Some((
                        format!("table slot {} (buffer: stride {}, records {}, format {})", i - first, b.stride, b.records, b.format),
                        b.address,
                        b.bytes(),
                    )),
                    _ => None,
                }
            })
            .collect()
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
        format!(
            "heaps {}, checks {}, busy {} ms, slots read {}, changed {}, invalid {}, direct views {}, nulls {}, no view {}, beyond direct {}, refused {:?}, not made {:?}; read-only textures {:?}, not filled {:?}",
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
            vcs_desc::d3d12::refusals(),
            vcs_desc::d3d12::unmade(),
            self.host.fill_counters(),
            self.host.fill_reasons()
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

#[cfg(test)]
mod tests {
    use vcs_desc::Interpreted;
    use windows::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile};

    use super::*;

    const BYTES: u64 = 16 * 4096;

    /// Pages of a section mapped in this process, as the title's physical pages are:
    /// memory the system does not write-watch.
    fn section_pages() -> u64 {
        // SAFETY: a page-file-backed section of ours, mapped whole.
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, None, PAGE_READWRITE, 0, BYTES as u32, None).expect("section");
            MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, BYTES as usize).Value as u64
        }
    }

    fn write(at: u64, byte: u8) {
        // SAFETY: a byte of our own view; a guard's fault is answered by `vcs-mem`'s
        // handler.
        unsafe { (at as *mut u8).write_volatile(byte) };
    }

    #[test]
    fn a_heap_the_system_does_not_watch_is_read_whole_without_the_guards() {
        let base = section_pages();
        let mut heaps = WatchedHeaps { guards: vcs_mem::win::WinGuards::new(), ..WatchedHeaps::default() };
        for _ in 0..2 {
            assert_eq!(heaps.written(base..base + BYTES), vec![base..base + BYTES]);
        }
    }

    #[test]
    fn a_guarded_heap_gives_only_the_pages_written_since_the_last_check() {
        let base = section_pages();
        let mut heaps = WatchedHeaps { guards: vcs_mem::win::WinGuards::new(), guard_unwatched: true, ..WatchedHeaps::default() };
        let all = base..base + BYTES;
        assert_eq!(heaps.written(all.clone()), vec![all.clone()], "the first check reads it whole");
        assert!(heaps.written(all.clone()).is_empty(), "nothing written since");
        write(base + 3 * 4096 + 8, 1);
        write(base + 4 * 4096, 2);
        write(base + 9 * 4096 + 100, 3);
        assert_eq!(heaps.written(all.clone()), vec![base + 3 * 4096..base + 5 * 4096, base + 9 * 4096..base + 10 * 4096]);
        assert!(heaps.written(all.clone()).is_empty(), "guarded again");
        write(base + 3 * 4096, 4);
        assert_eq!(heaps.written(all.clone()), vec![base + 3 * 4096..base + 4 * 4096], "a write after the check is seen at the next");
        let mut b = [0u8; 1];
        assert!(heaps.read(base + 9 * 4096 + 100, &mut b));
        assert_eq!(b, [3]);
        heaps.forget(base, Span::new(base, base + BYTES));
        write(base, 5);
        // SAFETY: our own view, no longer guarded.
        unsafe { UnmapViewOfFile(windows::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut _ }) }.expect("unmap");
    }
}
