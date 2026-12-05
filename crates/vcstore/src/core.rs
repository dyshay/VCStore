// The title's manifest, storage and drives below follow VIctory (GPL-3.0),
// apps/victory/src/run.rs at 3126bff1, adapted for VCStore; the rest is new.
//! `vcstore run`: every part wired together, in the order a title needs them.
//!
//! 1. **The run's frame**: crash log, the console model, the title's manifest, storage
//!    and drives (`G:` the package, `T:` temporary files).
//! 2. **`mem`** ([`memory`]): `ClassMem` with the Windows guards on the title's own
//!    pages, or "always copy" (the oracle, `--mem-oracle`, a diagnostic). Its card is the
//!    device's (`vcs_gpu_back::card`: the title's graphics window mirrored in one
//!    reserved buffer, tiles mapped as submissions reach them), made with the device
//!    first thing. It sits behind the shared front, installed in the HLE's seam and as the
//!    fault handler's sink, and shared with the back end's bridge.
//! 3. **The title**, prepared, mapped and bound ([`crate::title`]).
//! 4. **The device and the back end** ([`Gpu`]): a Direct3D 12 device, `gpu-back`'s
//!    host, back end, lander and pacing, and the flip-model swap chain, made on the
//!    title's own window at the first present after the title has made it
//!    ([`crate::window`]): the run's only window.
//!    `vcs-desc` ([`crate::descs`]) puts the title's view heaps on the host's
//!    shader-visible heap, checked before each submission; lists are opened with it.
//! 5. **`gpu-front`** ([`crate::plug`]), then the seams that need it: the HLE's GPU side,
//!    the resource side's seams (descriptor heaps probed on the device, the frame clock,
//!    the console device) and its host device (host pipelines made on it, its own lists
//!    run on the graphics queue).
//! 6. **The frame thread**: takes each frame `gpu-front` hands over and runs it through
//!    the work graph's runner (workers translate, one thread submits).
//! 7. **The title's main thread**, waited for. Closing the title's window ends the title
//!    the console way (the HLE suspends it, logs the run's summaries and ends the
//!    process). When the title ends by itself, the frame thread stops and the swap chain
//!    is closed once its queue is idle (`SwapChain::close`).

use windows::Win32::Graphics::Dxgi::{DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3};
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows::Win32::System::Threading::GetCurrentProcess;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use vcs_gpu_back::backend::{Backend, BackendConfig};
use vcs_gpu_back::card::{CardShared, D3d12Card};
use vcs_gpu_back::d3d12::{CaptureSink, D3d12Host, SwapChain};
use vcs_gpu_back::mem_bridge::Taken;
use vcs_gpu_back::{FrameClockHandle, HostQueueId, MemOver, PresentOutcome, Presenter, Recorder, Tap};
use vcs_device::StreamFront;
use vcs_graph::{Front, Plane, Queue, Runner};
use vcs_mem::{AlwaysCopy, CardMemory, ClassMem, FakeCard, SharedHandle, SharedMem, Span};
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

use crate::cli::Run;
use crate::descs::{DescBridge, DescRun};
use crate::plug::{self, FrontContext};
use crate::runfolder::RunFolder;
use crate::title;
use crate::waits::{self, CpuWaits};
use crate::window::Screen;

/// The card's side of `mem` with no device (`--no-gpu`, or a card that cannot mirror the
/// title's window): the card's copy kept in RAM. With no device no submission is made.
type RamCard = FakeCard;

/// The title addresses mirrored on the card: from the lowest start of the title's 32-bit
/// graphics window (1 GiB) to the reach of the HLE's by-address directory (256 GiB),
/// below which it places all title memory. Reserved only: tiles are mapped as used.
const TITLE_WINDOW: Span = Span::new(1 << 30, 256 << 30);

/// `VCSTORE_MEM_CHECK_EVERY=N` (a diagnostic, off by default): every N submissions the
/// classes compare the bytes a submission reads and they did not stage (held fresh on the
/// card) with the card's copy, read back, and log the first that differ with their class
/// and block (`vcs_mem::Config::check_every`). Slow: for finding a missed write.
fn mem_config() -> vcs_mem::Config {
    let check_every = std::env::var("VCSTORE_MEM_CHECK_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if check_every > 0 {
        tracing::info!(check_every, "mem: the card's copy checked against the title's every N submissions (VCSTORE_MEM_CHECK_EVERY)");
    }
    // `VCSTORE_MEM_SKIP_UNCACHED_COMPARE=1` (off by default, #139): a landing does not read
    // the title's bytes back to compare through a write-combined or uncached view
    // (`vcs_mem::Config::compare_uncached`).
    let skip_uncached = std::env::var("VCSTORE_MEM_SKIP_UNCACHED_COMPARE").is_ok_and(|v| v == "1");
    if skip_uncached {
        tracing::info!("mem: no read-back to compare through write-combined or uncached views (VCSTORE_MEM_SKIP_UNCACHED_COMPARE)");
    }
    let memo = span_memo();
    if memo.blocks {
        tracing::info!("mem: steady blocks are not looked at again (VCSTORE_SPAN_MEMO)");
    }
    if memo.spans {
        tracing::info!("mem: views shown and ranges found mapped are kept until their mapping changes (VCSTORE_SPAN_MEMO)");
    }
    // One memory synchronisation per epoch: the back end tells `mem` of each epoch
    // (`vcs_mem::Config::epoch_sync`, off in `mem` alone, where no caller tells them).
    vcs_mem::Config {
        check_every,
        compare_uncached: !skip_uncached,
        epoch_sync: true,
        block_stamps: memo.blocks,
        span_memo: memo.spans,
        ..vcs_mem::Config::default()
    }
}

/// The parts of `VCSTORE_SPAN_MEMO` turned on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SpanMemo {
    blocks: bool,
    spans: bool,
}

/// `VCSTORE_SPAN_MEMO` (off by default; measuring): memory that did not change costs
/// nothing at a submission. `1` or `all` turns every part on. `blocks`: a steady block
/// (cold, guarded, no write, fault, landing or class change since its last look) is not
/// looked at again (`vcs_mem::Config::block_stamps`). `spans`: a view the card was told
/// of is not told again, and a range the bridge found mapped and not held is not asked
/// about again, until a change of mapping (or a lock, for held) over it
/// (`vcs_mem::Config::span_memo`, `MemOver::with_span_memo`).
fn span_memo() -> SpanMemo {
    span_memo_of(std::env::var("VCSTORE_SPAN_MEMO").ok().as_deref())
}

fn span_memo_of(v: Option<&str>) -> SpanMemo {
    match v.map(str::trim) {
        Some("1" | "all") => SpanMemo { blocks: true, spans: true },
        Some("blocks") => SpanMemo { blocks: true, spans: false },
        Some("spans") => SpanMemo { blocks: false, spans: true },
        _ => SpanMemo::default(),
    }
}

/// `mem` behind its shared front, and the stagings it hands the back end. On the device's
/// card (`card`), the back end's copies are the card's uploads; in RAM, the card takes
/// them itself.
fn memory(card: Option<&Arc<CardShared>>, oracle: bool) -> (Arc<SharedMem>, Taken, &'static str) {
    let inner: Box<dyn CardMemory + Send> = match card {
        Some(c) => Box::new(D3d12Card(Arc::clone(c))),
        None => Box::new(RamCard::default()),
    };
    let (tap, taken) = Tap::new(inner, card.is_none());
    let title = vcs_mem::win::ProcessTitle;
    let (mem, what): (Box<dyn vcs_mem::Mem + Send>, _) = if oracle {
        (Box::new(AlwaysCopy::new(title, tap)), "always copy (the oracle, --mem-oracle)")
    } else {
        (
            Box::new(ClassMem::new(title, tap, vcs_mem::win::WinGuards::new(), mem_config())),
            "classes, Windows guards and write-watch",
        )
    };
    (SharedMem::new(mem), taken, what)
}

/// The swap chain on the title's window, and what the next one made is given.
struct Presenting {
    screen: Screen<SwapChain>,
    /// The frames to capture, until a chain takes them.
    sink: Option<Box<dyn CaptureSink>>,
    /// The chain's buffers: `--size`, or `None`: the window's client size, capped at
    /// the title's plane's ([`chain_size`]).
    size: Option<(u32, u32)>,
}

/// A size a chain can be made at (D3D12's texture limit), from any width and height.
fn usable(w: u64, h: u64) -> Option<(u32, u32)> {
    let ok = |n: u64| (64..=16384).contains(&n);
    (ok(w) && ok(h)).then_some((w as u32, h as u32))
}

/// The size of the swap chain's buffers: the one asked for (`--size`), else the
/// window's client size, capped at the title's plane's in each dimension (a 1080p
/// window gets a 1080p chain, which DXGI shows without scaling, instead of a 4K one
/// scaled down at every present; a window larger than the plane gets the plane's size,
/// never more than the title draws). Without a window size, the plane's; without
/// either, 1920x1080.
fn chain_size(asked: Option<(u32, u32)>, plane: Option<(u64, u32)>, client: Option<(u32, u32)>) -> (u32, u32) {
    let plane = plane.and_then(|(w, h)| usable(w, u64::from(h)));
    let client = client.and_then(|(w, h)| usable(u64::from(w), u64::from(h)));
    asked
        .or(match (client, plane) {
            (Some(c), Some(p)) => Some((c.0.min(p.0), c.1.min(p.1))),
            (c, p) => c.or(p),
        })
        .unwrap_or((1920, 1080))
}

/// The client size of window `hwnd` (`None`: no window, or minimised to nothing).
fn client_size(hwnd: isize) -> Option<(u32, u32)> {
    let mut rect = windows::Win32::Foundation::RECT::default();
    // SAFETY: a query of a window; a window gone since fails it.
    unsafe { windows::Win32::UI::WindowsAndMessaging::GetClientRect(HWND(hwnd as *mut _), &raw mut rect) }.ok()?;
    let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
    Some((u32::try_from(w).ok()?, u32::try_from(h).ok()?))
}

/// The presenter, shared so the chain can be closed (not dropped) at the end.
struct SharedChain(Arc<Mutex<Presenting>>);

impl Presenter<D3d12Host> for SharedChain {
    fn present(&mut self, host: &D3d12Host, queue: HostQueueId, planes: &[Plane]) -> PresentOutcome {
        let mut p = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Presenting { screen, sink, size } = &mut *p;
        let window = vcs_hle::modules::lifecycle::title_window();
        if let Some(mut old) = screen.moved(window) {
            *sink = old.take_capture();
            if let Err(e) = old.close(host, queue) {
                tracing::error!("closing the swap chain of the title's previous window: {e}");
            }
        }
        let plane = planes.first().and_then(|p| host.resource(p.sub.resource)).map(|r| {
            // SAFETY: a resource of the host's.
            let d = unsafe { r.GetDesc() };
            (d.Width, d.Height)
        });
        let wanted = |hwnd: isize| chain_size(*size, plane, client_size(hwnd));
        let made = screen.chain(window, |hwnd| {
            let (w, h) = wanted(hwnd);
            let mut chain = SwapChain::new(host, queue, HWND(hwnd as *mut _), w, h, DXGI_FORMAT_R8G8B8A8_UNORM)?;
            chain.set_capture(sink.take());
            Ok::<_, vcs_gpu_back::HostError>(chain)
        });
        let Some(chain) = made else { return PresentOutcome::Skipped };
        let shown = chain.present(host, queue, planes);
        // The window was resized (or the plane changed): the chain follows from the
        // next frame on, this one having been composed at the old size. `--size` stays,
        // and a minimised window (no client area) keeps the chain as it is.
        if let (None, Some(hwnd), PresentOutcome::Shown { .. }) = (*size, window, &shown)
            && client_size(hwnd).is_some_and(|(w, h)| usable(u64::from(w), u64::from(h)).is_some())
        {
            let (w, h) = wanted(hwnd);
            if (w, h) != chain.size() {
                match chain.resize(host, queue, w, h) {
                    Ok(()) => tracing::info!(width = w, height = h, "swap chain resized to the window"),
                    Err(e) => tracing::warn!(%e, width = w, height = h, "swap chain not resized: kept at its size"),
                }
            }
        }
        shown
    }
}

/// The view limit, probed on the device (`vcs-res`'s `Descriptors` seam).
struct DescProbe(ID3D12Device);

/// The host's heaps over the probed view limit (`None`: no layout fits).
fn host_heaps(device: &ID3D12Device) -> Option<vcs_desc::HostHeaps> {
    let limit = vcs_desc::d3d12::probe_view_limit(device);
    match vcs_desc::HostHeaps::over(limit) {
        Ok(heaps) => {
            tracing::info!(views = limit.views, "view heap probed");
            Some(heaps)
        }
        Err(e) => {
            tracing::error!(?e, views = limit.views, "no descriptor layout over the probed view limit");
            None
        }
    }
}

// SAFETY: D3D12 devices are free-threaded.
unsafe impl Send for DescProbe {}
// SAFETY: as above.
unsafe impl Sync for DescProbe {}

impl vcs_res::seam::Descriptors for DescProbe {
    fn probe_view_limit(&self) -> Option<vcs_desc::HostHeaps> {
        host_heaps(&self.0)
    }
}

type Bridge = DescBridge<MemOver<SharedHandle>>;

/// The device, the back end and the window.
struct Gpu {
    host: Arc<D3d12Host>,
    device: ID3D12Device,
    card: Option<Arc<CardShared>>,
    desc: Option<Arc<DescRun>>,
    backend: Option<Backend<D3d12Host, Bridge>>,
    queue: HostQueueId,
    chain: Arc<Mutex<Presenting>>,
    waits: Arc<CpuWaits>,
    captures: Mutex<Option<crate::capture::Captures>>,
}

impl Gpu {
    fn start(
        run: &Run,
        device: ID3D12Device,
        card: Option<Arc<CardShared>>,
        mem: &Arc<SharedMem>,
        taken: Taken,
        folder: &RunFolder,
    ) -> Result<Self> {
        let host = Arc::new(D3d12Host::new(&device, false).map_err(|e| anyhow::anyhow!("{e}"))?);
        tracing::info!(model = ?vcs_gpu_back::Host::model(&*host), warp = run.warp, "device");
        if let Some(c) = &card {
            host.set_card_space(Box::new(Arc::clone(c)));
        }
        // The title's view heaps on the host's (they need the card side for buffer views).
        let desc = card.as_ref().zip(host_heaps(&device)).and_then(|(c, heaps)| {
            DescRun::new(&device, heaps, Arc::clone(c), Arc::clone(&host), Arc::clone(mem))
                .inspect_err(|e| tracing::error!(%e, "no host view heap: descriptor tables are skipped"))
                .ok()
        });
        // The directory of title memory by address, its copies' views in the heap's own
        // slots (`vcs_gpu_back::directory`).
        if let (Some(c), Some(d)) = (&card, &desc) {
            match c.attach_directory(&d.heap(), d.own_slots()) {
                Ok(b) => tracing::info!(base = b.base, "title memory by address: a directory of the card's copies"),
                Err(e) => tracing::error!(%e, "no directory of title memory by address: works that need it are skipped"),
            }
            // The heap's table of strides, its changes taken from `desc` at each mapping.
            if let Err(e) = c.attach_strides(Arc::clone(d) as Arc<dyn vcs_gpu_back::tables::StrideSource>) {
                tracing::error!(%e, "no table of strides: works that need it are skipped");
            }
        }
        if let Some(d) = &desc {
            host.set_view_heap(Some(d.heap()));
            host.set_sampler_heap(Some(d.sampler_heap()));
            vcs_device::heap::set_view_heaps(Some(Arc::clone(d) as Arc<dyn vcs_device::heap::ViewHeaps>));
        }
        let bridge = Arc::new(DescBridge {
            inner: MemOver::new(mem.handle(), taken).with_epoch_sync(true).with_span_memo(span_memo().spans),
            desc: desc.clone(),
        });
        let mut backend = Backend::new(Arc::clone(&host), bridge, BackendConfig::default());
        if let Some(d) = &desc {
            let landed = Arc::clone(d);
            backend.lander().on_landed(move |upto| landed.retire(upto));
            let epochs = Arc::clone(d);
            backend.on_epoch(move || epochs.epoch());
        }
        let queue = backend
            .host_queue(Queue::GRAPHICS)
            .map_err(|e| anyhow::anyhow!("the graphics queue: {e}"))?;
        // The chain is made on the title's window at the first present after it exists.
        let (captures, sink) = match crate::capture::Captures::start(Arc::clone(&host), folder.path()) {
            Ok((c, sink)) => (Some(c), Some(sink)),
            Err(e) => {
                tracing::warn!(%e, "no frame captures");
                (None, None)
            }
        };
        let chain = Arc::new(Mutex::new(Presenting {
            screen: Screen::default(),
            sink,
            size: run.size,
        }));
        backend.set_presenter(Box::new(SharedChain(Arc::clone(&chain))));
        let waits = CpuWaits::spawn(waits::title_reader());
        let w = Arc::clone(&waits);
        backend.lander().on_landed(move |_| w.poke());
        Ok(Self {
            host,
            device,
            card,
            desc,
            backend: Some(backend),
            queue,
            chain,
            waits,
            captures: Mutex::new(captures),
        })
    }

    fn context(&self, mem: &Arc<SharedMem>) -> Option<FrontContext> {
        let backend = self.backend.as_ref()?;
        Some(FrontContext {
            host: Arc::clone(&self.host),
            inbox: Arc::clone(backend.inbox()),
            pacing: Arc::clone(backend.pacing()),
            mem: Arc::clone(mem),
            card: self.card.clone(),
            desc: self.desc.clone(),
        })
    }

    /// Closes the swap chain once its queue is idle.
    fn close(&self) {
        let chain = self.chain.lock().unwrap_or_else(PoisonError::into_inner).screen.close();
        // The last image, captured before the chain goes.
        if let Some(c) = self.captures.lock().unwrap_or_else(PoisonError::into_inner).take() {
            let last = chain.as_ref().filter(|_| c.room()).and_then(|ch| ch.capture_now(&self.host, self.queue));
            let written = c.finish(last);
            tracing::info!(written, "frame captures");
        }
        if let Some(chain) = chain
            && let Err(e) = chain.close(&self.host, self.queue)
        {
            tracing::error!("closing the swap chain: {e}");
        }
    }
}

/// The frame thread: frames from the front through the runner.
struct FrameThread {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

/// The card's memory and the process's page faults, for the 5-second line.
#[derive(Default)]
struct MachineLine {
    /// The process's page faults at the last line.
    faults: Option<u32>,
}

impl MachineLine {
    /// Says the line; the card's local budget and use, in bytes, when known.
    fn line(&mut self, adapter: Option<&IDXGIAdapter3>) -> Option<(u64, u64)> {
        let mib = |b: u64| b >> 20;
        let query = |group| {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: a plain query into a structure of ours.
            adapter.and_then(|a| unsafe { a.QueryVideoMemoryInfo(0, group, &raw mut info) }.ok()).map(|()| info)
        };
        let local = query(DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
        let system = query(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
        let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
        // SAFETY: a plain query of our own process into a structure of its size.
        let faults = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &raw mut counters, counters.cb) }.ok().map(|()| counters.PageFaultCount);
        let new_faults = faults.zip(self.faults).map(|(now, then)| now.wrapping_sub(then));
        self.faults = faults;
        tracing::info!(
            card_budget_mib = local.map(|i| mib(i.Budget)),
            card_used_mib = local.map(|i| mib(i.CurrentUsage)),
            system_budget_mib = system.map(|i| mib(i.Budget)),
            system_used_mib = system.map(|i| mib(i.CurrentUsage)),
            page_faults = new_faults,
            working_set_mib = mib(counters.WorkingSetSize as u64),
            "memory: the card's (local, and system memory it uses) and the process's page faults in the last 5 s"
        );
        local.map(|i| (i.Budget, i.CurrentUsage))
    }
}

impl FrameThread {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        front: Arc<StreamFront>,
        mut runner: Runner<Recorder<D3d12Host, plug::AnyEncoder>, Backend<D3d12Host, Bridge>, CpuWaits>,
        mem: Arc<SharedMem>,
        waits: Arc<CpuWaits>,
        encoded: Option<Arc<vcs_gpu_front::EncodeStats>>,
        card: Option<Arc<CardShared>>,
        desc: Option<Arc<DescRun>>,
        adapter: Option<IDXGIAdapter3>,
    ) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let s = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("vcstore-frames".into())
            .spawn(move || {
                let mut said = Instant::now();
                let census_every = census_every();
                let mut census_said = Instant::now();
                let mut census_before = vcs_mem::census::Census::default();
                let mut events_said = vcs_gpu_front::events::Census::default();
                let mut pushes = 0u64;
                let mut machine = MachineLine::default();
                while !s.load(Ordering::Acquire) {
                    if let Some(frame) = front.next_frame(Duration::from_millis(2)) {
                        for q in front.take_queues() {
                            if let Err(e) = runner.queues_mut().declare_queue(q) {
                                tracing::error!(%e, ?q, "queue refused by the back end");
                            }
                        }
                        for d in front.take_declared() {
                            runner.declare(d.resource, d.subresources, d.state);
                        }
                        // Calls are taken a few at a time: the title may wait on the CPU
                        // for work it submitted earlier in the same frame.
                        if runner.push(&frame).is_ok() {
                            pushes += 1;
                        }
                    }
                    runner.pump(Duration::from_millis(1));
                    runner.queues_mut().flush_all();
                    if said.elapsed() >= Duration::from_secs(5) {
                        said = Instant::now();
                        let held = (!runner.idle()).then(|| runner.stuck());
                        tracing::info!(
                            pushes,
                            front = ?front.counters(),
                            back = ?runner.queues().counters(),
                            graph = ?runner.take_counters(),
                            held = ?held,
                            mem = ?mem.counters(),
                            waits = ?waits.counters(),
                            "every 5 s"
                        );
                        // What the card ran of the title's works, and why the rest did not
                        // run, by kind and reason.
                        if let Some(e) = &encoded {
                            tracing::info!("encoded: {e}");
                        }
                        // The title's command signatures: made on the host, or refused by
                        // reason (whole run).
                        let sigs = vcs_gpu_front::indirect::signature_counts();
                        if !sigs.is_empty() {
                            tracing::info!("{sigs}");
                        }
                        let [taken, left, retires_leaving, landings_carrying] = vcs_mem::classed::census();
                        if taken > 0 {
                            tracing::info!(
                                taken_over_mib = taken >> 20,
                                left_to_later_mib = left >> 20,
                                retires_leaving,
                                landings_carrying,
                                "landing census: write bytes a later submission took over from one in flight, and bytes left to a later one at retire (whole run)"
                            );
                        }
                        let [own_under_later, not_twice, not_kept] = vcs_mem::classed::landing_fixes();
                        if own_under_later + not_twice + not_kept > 0 {
                            tracing::info!(
                                own_under_later_bytes = own_under_later,
                                not_landed_twice_bytes = not_twice,
                                landings_not_kept = not_kept,
                                "landings: bytes landed at their own retire under a later write, and bytes left out because an earlier landing had brought them (whole run)"
                            );
                        }
                        // How the card writes the works' words do not name were declared
                        // (written table views, programs storing by address).
                        if let Some(writes) = encoded.as_ref().map(|e| e.take_writes()).filter(|w| !w.is_empty()) {
                            tracing::info!("card writes in the last 5 s: {writes}");
                        }
                        let [gpu_barred, not_compared] = vcs_mem::classed::gpu_protection_clips();
                        if gpu_barred + not_compared > 0 {
                            tracing::info!(
                                gpu_barred_bytes = gpu_barred,
                                landings_not_compared = not_compared,
                                "GPU page protection: card-write bytes left out where the title maps them read-only or not GPU-visible, and landings not read back to compare through write-combined or uncached views (whole run)"
                            );
                        }
                        let clamps = vcs_gpu_front::indirect::clamps();
                        if clamps.passes > 0 {
                            tracing::info!("{clamps}");
                        }
                        // GPU events mem does not model yet (#175): page remaps on a
                        // queue, labels inside a segment, top-of-pipe and clock writes.
                        // Whole run, said when it changed.
                        let events = vcs_gpu_front::events::census();
                        if events != events_said {
                            tracing::info!("gpu events (whole run): {events}");
                            events_said = events;
                        }
                        let null_root_views = vcs_gpu_front::build::null_root_views();
                        if null_root_views > 0 {
                            tracing::info!(null_root_views, "root views at address 0 in the last 5 s: no memory named");
                        }
                        let null_view_addresses = vcs_gpu_front::binding::null_view_addresses();
                        if null_view_addresses > 0 {
                            tracing::info!(null_view_addresses, "view addresses of table entries with no buffer view in the last 5 s: 0 given");
                        }
                        // The card's memory (local and system, budget and use) and the
                        // process's page faults: what memory pressure the run is under.
                        let local = machine.line(adapter.as_ref());
                        if let (Some(d), Some((budget, usage))) = (&desc, local) {
                            d.card_budget(budget, usage);
                        }
                        // What guards cost the OS: calls, pages, questions about a page's
                        // protection (each a page-table walk of its region) and pages noted
                        // from an answer.
                        // The longest hold of mem's lock in the last 5 s, and where.
                        let (held, longest, at) = vcs_mem::shared::holds::take();
                        tracing::info!(held_ms = held.as_millis(), longest_ms = longest.as_millis(), at = ?at.map(|l| format!("{}:{}", l.file(), l.line())), "mem's lock in the last 5 s");
                        // Who held it and who waited (the 8 places that held it longest),
                        // the same for the back end's bridge over `mem`, and the parts of
                        // the two large holds (submit, retire).
                        {
                            use vcs_mem::shared::holds::{BRIDGE, CORE, Site, Split};
                            let top = |sites: Vec<Site>| {
                                sites.iter().take(8).map(ToString::to_string).collect::<Vec<_>>().join("; ")
                            };
                            tracing::info!(
                                core = %top(CORE.take()),
                                bridge = %top(BRIDGE.take()),
                                parts = %Split::take(),
                                "mem's lock ledger in the last 5 s"
                            );
                        }
                        // Memory synchronisations by kind (with work, labels alone), their
                        // time, and the 64 KiB blocks they looked at.
                        tracing::info!("{}", vcs_mem::sync_count::take().line(true));
                        // The same work by why it was needed: blocks looked at by reason,
                        // spans resolved, shown and cut by whether they changed since,
                        // and the changes of mapping that drop the memos.
                        tracing::info!("{}", vcs_mem::unchanged_count::take().line());
                        // Per host queue: from a submission's fence seen passed to its
                        // labels and fence given to the title, and the passed submissions
                        // waiting when each retire began.
                        tracing::info!(queues = %vcs_gpu_back::lander::take_latency(), "landing latency in the last 5 s");
                        // Retires land by 64 KiB piece: pieces landed whole, and those that
                        // went by runs, by why.
                        let [whole, lately, on_card, shared, stays, unshown, card_side] = vcs_mem::classed::take_land_pieces();
                        tracing::info!(whole, lately, on_card, shared, stays, unshown, card = card_side, "pieces landed whole in the last 5 s, and those that went by runs, by why");
                        // The class census (`VCSTORE_MEM_CENSUS`): taken under mem's lock,
                        // so its time shows in the next lock line.
                        if census_every.is_some_and(|every| census_said.elapsed() >= every) {
                            census_said = Instant::now();
                            let started = Instant::now();
                            if let Some(c) = mem.with(|m| m.census()) {
                                tracing::info!(took_ms = started.elapsed().as_millis(), "mem census: {}", c.line(&census_before));
                                census_before = c;
                            }
                        }
                        // Landings (card bytes into title memory, under mem's lock): runs,
                        // pages and bytes written, the system calls they took, and their
                        // time (#152: runs are written with plain stores).
                        let landed = vcs_mem::landing::take();
                        if landed.lands > 0 {
                            tracing::info!(
                                lands = landed.lands,
                                runs = landed.runs,
                                pages = landed.pages,
                                bytes = landed.bytes,
                                syscalls = landed.syscalls(),
                                os_writes = landed.os_writes,
                                protects = landed.protects,
                                os_questions = landed.slow_queries,
                                plain_runs = landed.plain_runs,
                                window_runs = landed.window_runs,
                                land_ms = landed.ns / 1_000_000,
                                "landing in the last 5 s"
                            );
                        }
                        // What mem staged for the card, what it kept from being staged again
                        // (a card write makes stale only what the card changed), and what goes stale with no look at
                        // what was written (#140).
                        let [staged, kept_fresh, stale_whole, stale_copied, stale_unwatched, kept_checked, kept_differing] = vcs_mem::classed::take_stage_counts();
                        tracing::info!(
                            staged_mib = staged >> 20,
                            kept_fresh_mib = kept_fresh >> 20,
                            stale_whole_mib = stale_whole >> 20,
                            stale_copied_mib = stale_copied >> 20,
                            stale_unwatched_mib = stale_unwatched >> 20,
                            kept_checked_mib = kept_checked >> 20,
                            kept_differing_bytes = kept_differing,
                            "staging in the last 5 s: bytes staged; bytes of retired card writes kept fresh (the card did not change them); card writes made stale whole (changes not known, or an earlier write still in flight); blocks made stale at a use unasked (copied at every use; neither watched nor guarded); with VCSTORE_MEM_CHECK_EVERY, kept bytes compared with the card at their retire and those that differed"
                        );
                        // How finely what is staged is cut: stale parts, the reads of title
                        // memory they took, and the bytes those reads brought.
                        let [parts, title_reads, read_bytes, pieces, gap_bytes] = vcs_mem::classed::take_copy_in_counts();
                        if parts > 0 {
                            tracing::info!(
                                parts,
                                title_reads,
                                read_kib = read_bytes >> 10,
                                pieces,
                                gap_kib = gap_bytes >> 10,
                                "copies to the card in the last 5 s: stale parts staged, reads of title memory, bytes read; pieces staged (one copy on the card each) and fresh bytes staged between parts joined in one piece"
                            );
                        }
                        let g = vcs_mem::win::guard_stats::take();
                        // And mem's write-watch questions, with the 64 KiB blocks they
                        // covered (one question per run of blocks where it can).
                        let [watch_queries, watch_blocks] = vcs_mem::classed::take_watch_counts();
                        tracing::info!(calls = g.calls, pages = g.pages, queries = g.queries, query_ms = g.query_ms, query_longest_us = g.query_longest_us, region_mib = g.region_mib, region_largest_mib = g.region_largest_mib, seeded_pages = g.seeded_pages, watch_queries, watch_blocks, "guards in the last 5 s");
                        // The title's DirectStorage reads: enqueued, finished, still pending,
                        // and the time inflating and unpacking took (#77).
                        let d = vcs_hle::modules::dstorage::summary();
                        if d != vcs_hle::modules::dstorage::Summary::default() {
                            tracing::info!(enqueued = d.enqueued, completed = d.completed, failed = d.failed, pending = d.pending, dropped = d.dropped, mib = d.bytes >> 20, decodes = d.decodes, decode_ms = d.decode_ms, decode_longest_us = d.decode_longest_us, "dstorage in the last 5 s");
                        }
                        // Card memory behind title memory (tiles mapped for pages in use).
                        // A diagnostic of the programs that reach title memory by address
                        // (what they read and store there is named by no submission):
                        // where their root views and root constants point, and the pages
                        // they reached that the card has no copy of (read from the card
                        // only when such works ran; the notes are never cleared).
                        if let Some(noted) = vcs_gpu_front::byaddr::take() {
                            tracing::info!("programs reaching title memory by address in the last 5 s: {noted}");
                            if let Some(pages) = card.as_ref().and_then(|c| c.fault_notes()) {
                                let mut by_gib: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
                                for p in &pages {
                                    // 16,384 pages of 64 KiB a GiB.
                                    *by_gib.entry(p >> 14).or_default() += 1;
                                }
                                tracing::info!(
                                    pages = pages.len(),
                                    by_gib_of_title_addresses = ?by_gib,
                                    "pages reached by address with no copy on the card (fault notes, whole run; a note is kept until another page takes its place)"
                                );
                            }
                        }
                        if let Some(c) = &card {
                            let n = c.counters();
                            // Writes into title memory (landings) that went page by page,
                            // their pages and their questions to the OS: each is slow.
                            let [slow_writes, slow_pages, slow_queries] = vcs_mem::win::take_write_counts();
                            // Ranges cut out of submissions where mem maps nothing.
                            let (cut_ranges, cut_bytes, cut_after_refusal) = vcs_gpu_back::mem_bridge::take_cuts();
                            // Ranges cut out of submissions because the HLE held them
                            // while it remapped them.
                            let held = vcs_gpu_back::mem_bridge::take_held_cuts();
                            // Staging and landing buffers taken from those kept, and new.
                            let (buffers_reused, buffers_fresh) = vcs_mem::card::buffer_counts();
                            tracing::info!(
                                mapped_mib = n.mapped >> 20,
                                read_back_mib = n.read_back >> 20,
                                compared_mib = n.compared >> 20,
                                pieces_hashed = n.pieces_hashed,
                                pieces_changed = n.pieces_changed,
                                pieces_read_mib = n.pieces_read >> 20,
                                pieces_ms = n.pieces_ns / 1_000_000,
                                outside = n.outside,
                                misaligned = n.misaligned,
                                remapped = n.remapped,
                                late = n.late,
                                unlanded_mib = n.unlanded >> 20,
                                remaps_waited = n.remaps_waited,
                                remaps_bounded = n.remaps_bounded,
                                slow_writes,
                                slow_pages,
                                slow_queries,
                                cut_ranges,
                                cut_bytes,
                                cut_after_refusal,
                                held_cut_ranges = held.ranges,
                                held_cut_bytes = held.bytes,
                                held_labels_left_out = held.labels,
                                held_most_us = held.most_held_us,
                                buffers_reused,
                                buffers_fresh,
                                "card: title memory mapped"
                            );
                        }
                        if let Some(d) = &desc {
                            tracing::info!("desc: {}", d.line());
                        }
                        // The exceptions the crash handler saw (an instruction this CPU lacks
                        // traps on each use): by place, most first.
                        let (exceptions, full) = vcs_loader::take_exceptions();
                        if !exceptions.is_empty() {
                            let line: Vec<String> = exceptions
                                .iter()
                                .take(8)
                                .map(|(code, _, at, bytes, rax, n)| format!("{n} x {code:#x} at {at} (bytes {bytes:08x}, rax {rax:#x})"))
                                .collect();
                            // Places rewritten so they stop trapping, and the ones left trapping, by reason.
                            let sites = vcs_loader::patched_sites();
                            tracing::info!(places = exceptions.len(), table_full = full, sites = %sites, "exceptions in the last 5 s: {}", line.join("; "));
                        }
                        // Where the title's main thread is (`VCSTORE_SAMPLE=1`), and the
                        // access violations the fault handler saw.
                        if let Some((samples, modules, pieces, waits)) = vcs_hle::sample::take() {
                            tracing::info!(samples, ?modules, ?pieces, "the title's main thread, sampled (module hits; most-hit 64 KiB pieces: module, offset, hits)");
                            if let Some((calls, messages)) = vcs_hle::sample::messages::take() {
                                tracing::info!(?calls, ?messages, "the title's message calls (name, calls, total ms, longest ms; messages seen: number, count)");
                            }
                            if !waits.is_empty() {
                                tracing::info!(?waits, "the title's main thread waiting in the system (caller module, caller offset, handle, time-out ms (-1 none), hits)");
                            }
                        }
                        let [gaps, opened, answered, again, passed] = vcs_mem::win::handler::take_fault_counts();
                        if gaps + opened + answered + again + passed > 0 {
                            tracing::info!(gaps, read_only_opened = opened, no_access_answered = answered, made_again = again, passed_on = passed, "access violations in the last 5 s");
                        }
                        // Where the title's threads spend time in the device's methods.
                        let times = vcs_device::timing::take();
                        if !times.is_empty() {
                            let line: Vec<String> = times.iter().map(|(m, n, total, most)| format!("{m}: {n} calls, {total:.0} ms, longest {most:.1} ms")).collect();
                            tracing::info!("device methods in the last 5 s: {}", line.join("; "));
                        }
                        // The debug layer's errors (with `--debug-layer`): each new kind
                        // with its text, then the counts of the last 5 s.
                        if let Some(d) = &desc {
                            let (new, counts) = d.debug_report();
                            for m in new {
                                tracing::warn!("debug layer: {m}");
                            }
                            if !counts.is_empty() {
                                tracing::info!(?counts, "debug layer: errors in the last 5 s by message id");
                            }
                        }
                    }
                }
            })
            .context("starting the frame thread")?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }

    fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The title's manifest, persistent storage and drives.
fn title_frame(cfg: &vcs_core::Config, exe: &Path) -> Result<()> {
    let title_dir = exe.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest = std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = vcs_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    tracing::info!("title {:08X}, storage {} ({} MB)", title.id, storage.display(), title.storage_bytes >> 20);
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    vcs_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    vcs_hle::modules::files::mount_at('T', &temp);
    vcs_hle::runtime::set_title(vcs_hle::runtime::Title { storage, ..title });
    Ok(())
}

/// Logs which seam has what (the ones nothing fills yet say so).
fn log_seams(gpu: bool, mem: &str) {
    let lines = [
        ("hle mem", mem.to_owned()),
        ("hle gpu", "vcs-device's device layer (plug::gpu_front)".to_owned()),
        ("hle desc", "vcs-desc's encoder through vcs-device (XG's texture view descriptors)".to_owned()),
        ("hle bench", "none: no timeline or in-run A/B in this build".to_owned()),
        ("hle ui", "none: no F1 menu in this build".to_owned()),
        ("hle title_ui", "none: the title profile carries no screen readers".to_owned()),
        ("hle host", "none: threads stay where Windows puts them".to_owned()),
        (
            "res",
            if gpu {
                "descriptors probed on the device, frame clock from gpu-back's pacing, console device from vcs-device; ray tracing, cores, bench, host memory: defaults".to_owned()
            } else {
                "defaults (no device)".to_owned()
            },
        ),
    ];
    for (seam, what) in lines {
        tracing::info!("seam {seam}: {what}");
    }
}

/// Names the console the title runs on to both crates that answer by it: the HLE (device
/// type, memory) and `vcs-res`, whose pipe configuration gpu-back's texture fills tile
/// by. Series S has fewer pipes, so its XOR-mode textures lie elsewhere in memory.
fn choose_console(series_s: bool) {
    let (hle, res) = if series_s {
        (vcs_hle::console::Console::SeriesS, vcs_res::console::Console::SeriesS)
    } else {
        (vcs_hle::console::Console::SeriesX, vcs_res::console::Console::SeriesX)
    };
    vcs_hle::console::set(hle);
    vcs_res::console::set(res);
}

/// `VCSTORE_MEM_CENSUS=N` (a diagnostic, off by default, #159): every N seconds (at the
/// next 5 s line), and at the end of the run, the class census of `mem`
/// (`vcs_mem::census`): bytes, aliases and stable bytes per class, and what was counted
/// under each since the last census. Walks every class record under mem's lock.
fn census_every() -> Option<Duration> {
    let secs: u64 = std::env::var("VCSTORE_MEM_CENSUS").ok()?.parse().ok()?;
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// What [`log_at_end`] reads: `mem` and the command front of the run.
static AT_END: std::sync::OnceLock<(Arc<SharedMem>, Arc<StreamFront>)> = std::sync::OnceLock::new();

/// The run's counters, last in its log (a `kernel::at_exit` summary).
fn log_at_end() {
    if let Some((mem, front)) = AT_END.get() {
        tracing::info!(mem = ?mem.counters(), front = ?front.counters(), "at the end");
        tracing::info!("gpu events at the end (whole run): {}", vcs_gpu_front::events::census());
        if census_every().is_some()
            && let Some(c) = mem.with(|m| m.census())
        {
            tracing::info!("mem census at the end (whole run): {}", c.line(&vcs_mem::census::Census::default()));
        }
    }
}

/// The pacing [`log_fps_at_end`] reads.
static FPS: std::sync::OnceLock<Arc<vcs_gpu_back::pacing::Pacing<D3d12Host>>> = std::sync::OnceLock::new();

/// The frame rate, from the time between presents: in the window's caption every second
/// (the last second's average, and the run's 1 % and 0.1 % lows), in the log every
/// 5 s and at the end of the run. On a thread of its own: setting the caption waits on the
/// title's thread (a short time-out at most).
fn start_fps(pacing: Arc<vcs_gpu_back::pacing::Pacing<D3d12Host>>) {
    let _ = FPS.set(Arc::clone(&pacing));
    vcs_hle::modules::kernel::at_exit(log_fps_at_end);
    let spawned = std::thread::Builder::new().name("vcstore-fps".into()).spawn(move || {
        let (mut second, mut five, mut ticks) = (0usize, 0usize, 0u32);
        loop {
            std::thread::sleep(Duration::from_secs(1));
            ticks += 1;
            let (last, n) = pacing.fps(second);
            second = n;
            let (Some(run), _) = pacing.fps(0) else { continue };
            let now = last.map_or(0.0, |f| f.average);
            vcs_hle::modules::lifecycle::show_status(&format!(
                "{now:.1} fps · 1% low {:.1} · 0.1% low {:.1}",
                run.low_1, run.low_0_1
            ));
            if ticks.is_multiple_of(5) {
                let (recent, n) = pacing.fps(five);
                five = n;
                tracing::info!(
                    last_5s = format_args!("{:.1}", recent.map_or(0.0, |f| f.average)),
                    average = format_args!("{:.1}", run.average),
                    low_1 = format_args!("{:.1}", run.low_1),
                    low_0_1 = format_args!("{:.1}", run.low_0_1),
                    frames = run.frames,
                    "fps"
                );
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(%e, "no frame-rate thread: no frame rate in the caption");
    }
}

/// The run's frame rate, with its other summaries at the end.
fn log_fps_at_end() {
    if let Some((Some(run), _)) = FPS.get().map(|p| p.fps(0)) {
        tracing::info!(
            average = format_args!("{:.1}", run.average),
            low_1 = format_args!("{:.1}", run.low_1),
            low_0_1 = format_args!("{:.1}", run.low_0_1),
            frames = run.frames,
            "fps over the run"
        );
    }
}

/// `vcstore run` (module documentation).
pub fn run(run: &Run, folder: &RunFolder) -> Result<u32> {
    vcs_hle::modules::lifecycle::wait_for_previous();
    // First-seen times of the GPU-event census count from here.
    vcs_gpu_front::events::start();
    vcs_loader::report_crashes();
    vcs_loader::log_crashes_to(folder.crashes());
    // `VCSTORE_STACKS` (every thread's stack to stderr at the times listed) and
    // `VCSTORE_PROFILE` (the busiest threads' stacks sampled, counted into a file):
    // nothing without them. Their times count from here.
    vcs_loader::dump_stacks_on_schedule();
    vcs_loader::profile_on_schedule(|| 0);
    let cfg = vcs_core::Config::load()?;
    if let Some(dir) = cfg.prepare_page_files()? {
        vcs_hle::modules::xmem::use_page_files(dir);
    }
    choose_console(run.series_s);
    tracing::info!("console {}", vcs_hle::console::current().name());
    // However the run ends (the title exits or crashes, or the window closes), the log
    // ends with every graphics call left unanswered or answered quietly, with counts
    // and the first and last call (seconds from here).
    vcs_res::object::start_clock();
    vcs_hle::modules::kernel::at_exit(vcs_res::object::log_unanswered);

    // The device first: `mem`'s card is on it.
    let device = if run.gpu {
        Some(
            vcs_gpu_back::d3d12::create_device(run.warp, run.debug_layer)
                .map_err(|e| anyhow::anyhow!("no Direct3D 12 device: {e}"))?,
        )
    } else {
        None
    };
    let card = device.as_ref().and_then(|d| {
        CardShared::new(d, TITLE_WINDOW)
            .inspect_err(|e| tracing::error!(%e, "title memory cannot be mirrored on the card: works that read it are skipped"))
            .ok()
    });
    let (mem, taken, mem_what) = memory(card.as_ref(), run.mem_oracle);
    vcs_mem::win::set_sink(Arc::clone(&mem));
    vcs_hle::seam::mem::install_shared(Arc::clone(&mem));
    tracing::info!("mem: {mem_what}");

    let images = cfg.cache_subdir("images")?;
    let loaded = title::load(run, &images)?;
    title_frame(&cfg, &loaded.exe)?;
    vcs_hle::runtime::set_title_args(run.title_args.clone());

    let mut gpu = if let Some(device) = device {
        Some(Gpu::start(run, device, card, &mem, taken, folder)?)
    } else {
        tracing::info!("no device (--no-gpu): nothing presented, no back end");
        None
    };
    let ctx = gpu.as_ref().and_then(|g| g.context(&mem));
    let plugged = plug::gpu_front(ctx.as_ref());
    tracing::info!("gpu-front: {}", plugged.front.name());
    // The counters close the log however the run ends: here, or when the closed title's
    // window ends the suspended title (which ends the process before this function returns).
    let _ = AT_END.set((Arc::clone(&mem), Arc::clone(&plugged.front)));
    vcs_hle::modules::kernel::at_exit(log_at_end);
    vcs_hle::seam::gpu::install(plugged.gpu_side);
    vcs_device::heap::install_xg_views();
    vcs_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let mut frames = None;
    if let Some(g) = gpu.as_mut() {
        vcs_res::seam::install(vcs_res::seam::Seams {
            descriptors: Some(Box::new(DescProbe(g.device.clone()))),
            frames: g
                .backend
                .as_ref()
                .map(|b| Box::new(FrameClockHandle(Arc::clone(b.pacing().frames()))) as Box<dyn vcs_res::seam::FrameClock>),
            device: plugged.device,
            ..Default::default()
        });
        // The resource side makes host pipelines (and its own passes) on this device;
        // its lists run on the graphics queue through the back end's inbox.
        if let Some(b) = g.backend.as_ref() {
            let submission = vcs_gpu_back::d3d12::ResSubmission::new(Arc::clone(&g.host), Arc::clone(b.inbox()));
            let adapter = vcs_res::host::adapter_of(&g.device);
            if let Err(e) = vcs_res::host::install(g.device.clone(), adapter, Box::new(submission)) {
                tracing::warn!(%e, "the resource side has no host device: no host pipelines");
            }
        }
        let backend = g.backend.take().context("the back end")?;
        start_fps(Arc::clone(backend.pacing()));
        let recorder = Recorder::new(Arc::clone(&g.host), plugged.encoder);
        let runner = Runner::new(Arc::new(recorder), backend, Arc::clone(&g.waits), vcs_graph::Config::default());
        frames = Some(FrameThread::spawn(
            Arc::clone(&plugged.front),
            runner,
            Arc::clone(&mem),
            Arc::clone(&g.waits),
            plugged.encoded.clone(),
            g.card.clone(),
            g.desc.clone(),
            vcs_res::host::adapter_of(&g.device),
        )?);
    }
    log_seams(run.gpu, mem_what);

    vcs_hle::runtime::use_console_timers();
    let _awake = if vcs_hle::awake::asked() { vcs_hle::awake::hold() } else { None };
    // SAFETY: imports are bound; from here on title code runs.
    let main = unsafe { Arc::clone(&loaded.image).spawn_main(loaded.dlls)? };
    // The title's thread runs its window. Closing it never returns here: the HLE ends the
    // suspended title's process once the run's summaries are logged.
    let ended = main.join().map_err(|_| anyhow::anyhow!("the title's main thread panicked")).and_then(|c| c);

    if let Some(f) = frames.as_mut() {
        f.stop();
    }
    if let Some(g) = gpu.as_ref() {
        g.waits.stop();
        g.close();
    }
    // Logs "at the end" (`log_at_end`) with the other summaries.
    vcs_hle::modules::kernel::exiting();
    ended
}

#[cfg(test)]
mod tests {
    use super::*;
    use vcs_gpu_back::d3d12::Readback;

    /// `VCSTORE_SPAN_MEMO`: off unless asked; `1` and `all` turn both parts on, `blocks`
    /// and `spans` one each.
    #[test]
    fn the_span_memo_switch_is_off_unless_asked() {
        let (both, blocks, spans) = (
            SpanMemo { blocks: true, spans: true },
            SpanMemo { blocks: true, spans: false },
            SpanMemo { blocks: false, spans: true },
        );
        assert_eq!(span_memo_of(None), SpanMemo::default());
        assert_eq!(span_memo_of(Some("0")), SpanMemo::default());
        assert_eq!(span_memo_of(Some("1")), both);
        assert_eq!(span_memo_of(Some("all")), both);
        assert_eq!(span_memo_of(Some(" blocks ")), blocks);
        assert_eq!(span_memo_of(Some("spans")), spans);
    }
    use vcs_gpu_back::{Host, HostKind, HostPriority};
    use windows::Win32::UI::WindowsAndMessaging::{DestroyWindow, SWP_NOMOVE, SWP_NOZORDER, SetWindowPos};

    /// Without `--size` the chain is the window's client size, capped at the title's
    /// plane's in each dimension (a 1080p window gets no 4K chain to scale down; a
    /// larger window never gets more than the title draws); `--size` wins; without a
    /// usable window size, the plane's; without either, 1920x1080.
    #[test]
    fn the_chain_follows_the_window_capped_at_the_titles_plane_unless_asked() {
        let (uhd, fhd) = (Some((3840, 2160)), Some((1920, 1080)));
        assert_eq!(chain_size(None, uhd, fhd), (1920, 1080), "1080p window, 4K plane");
        assert_eq!(chain_size(None, uhd, Some((5120, 2880))), (3840, 2160), "window larger than the plane");
        assert_eq!(chain_size(None, uhd, Some((2560, 2880))), (2560, 2160), "capped in each dimension");
        assert_eq!(chain_size(None, Some((1280, 720)), fhd), (1280, 720), "a small plane");
        assert_eq!(chain_size(Some((1280, 720)), uhd, fhd), (1280, 720), "--size wins");
        assert_eq!(chain_size(None, uhd, None), (3840, 2160), "no window size: the plane's");
        assert_eq!(chain_size(None, uhd, Some((0, 0))), (3840, 2160), "no client area: the plane's");
        assert_eq!(chain_size(None, None, Some((2560, 1440))), (2560, 1440), "no plane: the window's");
        assert_eq!(chain_size(None, None, None), (1920, 1080));
        assert_eq!(chain_size(None, Some((1, 1)), None), (1920, 1080));
        assert_eq!(chain_size(None, Some((u64::from(u32::MAX) + 1, 2160)), None), (1920, 1080));
    }

    /// `--series-s` reaches every crate that answers by the console: gpu-back's fills
    /// tile with the Series S pipes, as the HLE's layouts do; Series X again without it.
    #[test]
    fn the_console_chosen_reaches_the_hle_and_the_texture_fills() {
        for series_s in [true, false] {
            choose_console(series_s);
            assert_eq!(vcs_hle::console::current() == vcs_hle::console::Console::SeriesS, series_s);
            assert_eq!(vcs_res::console::current().pipes(), vcs_hle::console::current().pipes(), "series_s={series_s}");
        }
    }

    /// Keeps the captures the chain takes.
    struct Keep(Arc<Mutex<Vec<Readback>>>);

    impl CaptureSink for Keep {
        fn wanted(&mut self) -> bool {
            true
        }
        fn taken(&mut self, r: Readback) {
            self.0.lock().unwrap().push(r);
        }
    }

    /// The presenter shows nothing before the title has made its window, makes its chain
    /// on that window (made through the HLE, as the title makes it) at the next present,
    /// presents and captures there, keeps presenting at the render size when the window is
    /// resized, and closes at the end. Only with `VCSTORE_TEST_DEVICE` set (`1`: the
    /// default adapter, `warp`: WARP).
    #[test]
    fn device_presents_and_captures_on_the_titles_window() {
        let Ok(v) = std::env::var("VCSTORE_TEST_DEVICE") else {
            return;
        };
        let device = vcs_gpu_back::d3d12::create_device(v.eq_ignore_ascii_case("warp"), false).expect("a device");
        let host = D3d12Host::new(&device, false).expect("host");
        let queue = host.create_queue(HostKind::Direct, HostPriority::Normal).expect("queue");
        let kept = Arc::new(Mutex::new(Vec::new()));
        let shared = Arc::new(Mutex::new(Presenting {
            screen: Screen::default(),
            sink: Some(Box::new(Keep(Arc::clone(&kept)))),
            size: Some((64, 32)),
        }));
        let mut presenter = SharedChain(Arc::clone(&shared));
        assert_eq!(vcs_hle::modules::lifecycle::title_window(), None, "no window of the title's yet");
        assert_eq!(presenter.present(&host, queue, &[]), PresentOutcome::Skipped);

        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        let null = std::ptr::null_mut();
        let made = vcs_hle::modules::lifecycle::CreateWindowExW(0, class.as_ptr(), class.as_ptr(), 0, 0, 0, 200, 100, null, null, null, std::ptr::null());
        assert!(!made.is_null());
        let hwnd = HWND(made);
        assert_eq!(vcs_hle::modules::lifecycle::title_window(), Some(made as isize));
        assert!(matches!(presenter.present(&host, queue, &[]), PresentOutcome::Shown { .. }));
        // SAFETY: our window, on this thread.
        unsafe { SetWindowPos(hwnd, None, 0, 0, 333, 177, SWP_NOMOVE | SWP_NOZORDER) }.expect("resized");
        assert!(matches!(presenter.present(&host, queue, &[]), PresentOutcome::Shown { .. }));

        let chain = shared.lock().unwrap().screen.close().expect("a chain was made");
        let end = chain.capture_now(&host, queue).expect("the capture at the end");
        let mut captures = std::mem::take(&mut *kept.lock().unwrap());
        assert_eq!(captures.len(), 2, "the sink went to the chain made on the window");
        captures.push(end);
        for r in &captures {
            assert_eq!((r.width, r.height), (64, 32), "the render size, whatever the window's");
            let start = Instant::now();
            while host.queue_completed(r.queue) < r.value {
                assert!(start.elapsed() < Duration::from_secs(10), "the copy finishes");
                std::thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(r.rgba().map(|p| p.len()), Some(64 * 32 * 4));
        }
        chain.close(&host, queue).expect("the chain closes once its queue is idle");
        assert_eq!(presenter.present(&host, queue, &[]), PresentOutcome::Skipped, "none made after the end");
        // SAFETY: our window.
        unsafe { DestroyWindow(hwnd) }.expect("destroyed");
        assert_eq!(vcs_hle::modules::lifecycle::title_window(), None);
    }
}
