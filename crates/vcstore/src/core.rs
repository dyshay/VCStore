// The title's manifest, storage and drives below follow VIctory (GPL-3.0),
// apps/victory/src/run.rs at 3126bff1, adapted for VCStore; the rest is new.
//! `vcstore run`: every part wired together, in the order a title needs them.
//!
//! 1. **The run's frame**: crash log, the console model, the title's manifest, storage
//!    and drives (`G:` the package, `T:` temporary files).
//! 2. **`mem`** ([`memory`]): "always copy" (the first build is the
//!    oracle) on the title's own pages, or `ClassMem` with the Windows guards when
//!    `VCSTORE_MEM_CLASSES=1` (a path being measured: off by default). Its card is the
//!    device's (`vcs_gpu_back::card`: the title's graphics window mirrored in one
//!    reserved buffer, tiles mapped as submissions reach them), made with the device
//!    first thing. It sits behind the shared front, installed in the HLE's seam and as the
//!    fault handler's sink, and shared with the back end's bridge.
//! 3. **The title**, prepared, mapped and bound ([`crate::title`]).
//! 4. **The device and the back end** ([`Gpu`]): a Direct3D 12 device, `gpu-back`'s
//!    host, back end, lander and pacing, the window and its flip-model swap chain.
//!    `vcs-desc` ([`crate::descs`]) puts the title's view heaps on the host's
//!    shader-visible heap, checked before each submission; lists are opened with it.
//! 5. **`gpu-front`** ([`crate::plug`]), then the seams that need it: the HLE's GPU side,
//!    the resource side's seams (descriptor heaps probed on the device, the frame clock,
//!    the console device) and its host device (host pipelines made on it, its own lists
//!    run on the graphics queue).
//! 6. **The frame thread**: takes each frame `gpu-front` hands over and runs it through
//!    the work graph's runner (workers translate, one thread submits).
//! 7. **The title's main thread**; the main thread pumps the window's messages until
//!    the title ends or the window is closed. Then the frame thread stops and the swap
//!    chain is closed once its queue is idle (`SwapChain::close`).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use vcs_gpu_back::backend::{Backend, BackendConfig};
use vcs_gpu_back::card::{CardShared, D3d12Card};
use vcs_gpu_back::d3d12::{D3d12Host, SwapChain};
use vcs_gpu_back::mem_bridge::Taken;
use vcs_gpu_back::{FrameClockHandle, HostQueueId, MemOver, PresentOutcome, Presenter, Recorder, Tap};
use vcs_device::StreamFront;
use vcs_graph::{Front, Plane, Queue, Runner};
use vcs_mem::{AlwaysCopy, CardMemory, ClassMem, FakeCard, SharedHandle, SharedMem, Span};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

use crate::cli::Run;
use crate::descs::{DescBridge, DescRun};
use crate::plug::{self, FrontContext};
use crate::runfolder::RunFolder;
use crate::title;
use crate::waits::{self, CpuWaits};

/// The card's side of `mem` with no device (`--no-gpu`, or a card that cannot mirror the
/// title's window): the card's copy kept in RAM. With no device no submission is made.
type RamCard = FakeCard;

/// The title addresses mirrored on the card: from the lowest start of the title's 32-bit
/// graphics window (1 GiB) to the reach of the HLE's by-address directory (256 GiB),
/// below which it places all title memory. Reserved only: tiles are mapped as used.
const TITLE_WINDOW: Span = Span::new(1 << 30, 256 << 30);

/// `VCSTORE_MEM_CLASSES=1`: `mem`'s class mechanisms with the Windows guards instead of
/// "always copy". A path being measured: off by
/// default.
fn classes_asked() -> bool {
    std::env::var_os("VCSTORE_MEM_CLASSES").is_some_and(|v| v == "1")
}

/// `mem` behind its shared front, and the stagings it hands the back end. On the device's
/// card (`card`), the back end's copies are the card's uploads; in RAM, the card takes
/// them itself.
fn memory(card: Option<&Arc<CardShared>>) -> (Arc<SharedMem>, Taken, &'static str) {
    let inner: Box<dyn CardMemory + Send> = match card {
        Some(c) => Box::new(D3d12Card(Arc::clone(c))),
        None => Box::new(RamCard::default()),
    };
    let (tap, taken) = Tap::new(inner, card.is_none());
    let title = vcs_mem::win::ProcessTitle;
    let (mem, what): (Box<dyn vcs_mem::Mem + Send>, _) = if classes_asked() {
        (
            Box::new(ClassMem::new(title, tap, vcs_mem::win::WinGuards::new(), vcs_mem::Config::default())),
            "classes (VCSTORE_MEM_CLASSES=1), Windows guards and write-watch",
        )
    } else {
        (Box::new(AlwaysCopy::new(title, tap)), "always copy (the oracle)")
    };
    (SharedMem::new(mem), taken, what)
}

/// The presenter, shared so the chain can be closed (not dropped) at the end.
struct SharedChain(Arc<Mutex<Option<SwapChain>>>);

impl Presenter<D3d12Host> for SharedChain {
    fn present(&mut self, host: &D3d12Host, queue: HostQueueId, planes: &[Plane]) -> PresentOutcome {
        match self.0.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
            Some(chain) => chain.present(host, queue, planes),
            None => PresentOutcome::Skipped,
        }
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
    chain: Arc<Mutex<Option<SwapChain>>>,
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
        title: &str,
        folder: &RunFolder,
    ) -> Result<Self> {
        let host = Arc::new(D3d12Host::new(&device, false).map_err(|e| anyhow::anyhow!("{e}"))?);
        tracing::info!(model = ?vcs_gpu_back::Host::model(&*host), warp = run.warp, "device");
        if let Some(c) = &card {
            host.set_card_space(Box::new(Arc::clone(c)));
        }
        // The title's view heaps on the host's (they need the card side for buffer views).
        let desc = card.as_ref().zip(host_heaps(&device)).and_then(|(c, heaps)| {
            DescRun::new(&device, heaps.views, Arc::clone(c), Arc::clone(&host), crate::descs::guards_asked() && !classes_asked())
                .inspect_err(|e| tracing::error!(%e, "no host view heap: descriptor tables are skipped"))
                .ok()
        });
        if let Some(d) = &desc {
            host.set_view_heap(Some(d.heap()));
            vcs_device::heap::set_view_heaps(Some(Arc::clone(d) as Arc<dyn vcs_device::heap::ViewHeaps>));
        }
        let bridge = Arc::new(DescBridge {
            inner: MemOver::new(mem.handle(), taken),
            desc: desc.clone(),
        });
        let mut backend = Backend::new(Arc::clone(&host), bridge, BackendConfig::default());
        if let Some(d) = &desc {
            let d = Arc::clone(d);
            backend.lander().on_landed(move |upto| d.retire(upto));
        }
        let queue = backend
            .host_queue(Queue::GRAPHICS)
            .map_err(|e| anyhow::anyhow!("the graphics queue: {e}"))?;
        let (w, h) = run.size;
        let hwnd = crate::window::open(title, w, h)?;
        let mut chain = SwapChain::new(&host, queue, hwnd, w, h, DXGI_FORMAT_R8G8B8A8_UNORM)
            .map_err(|e| anyhow::anyhow!("swap chain: {e}"))?;
        let captures = match crate::capture::Captures::start(Arc::clone(&host), folder.path()) {
            Ok((c, sink)) => {
                chain.set_capture(Some(sink));
                Some(c)
            }
            Err(e) => {
                tracing::warn!(%e, "no frame captures");
                None
            }
        };
        let chain = Arc::new(Mutex::new(Some(chain)));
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
        let chain = self.chain.lock().unwrap_or_else(PoisonError::into_inner).take();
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

impl FrameThread {
    fn spawn(
        front: Arc<StreamFront>,
        mut runner: Runner<Recorder<D3d12Host, plug::AnyEncoder>, Backend<D3d12Host, Bridge>, CpuWaits>,
        mem: Arc<SharedMem>,
        waits: Arc<CpuWaits>,
        encoded: Option<Arc<vcs_gpu_front::EncodeStats>>,
        card: Option<Arc<CardShared>>,
        desc: Option<Arc<DescRun>>,
    ) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let s = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("vcstore-frames".into())
            .spawn(move || {
                let mut said = Instant::now();
                let mut pushes = 0u64;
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
                        // Card memory behind title memory (tiles mapped for pages in use).
                        if let Some(c) = &card {
                            let n = c.counters();
                            tracing::info!(
                                mapped_mib = n.mapped >> 20,
                                read_back_mib = n.read_back >> 20,
                                outside = n.outside,
                                misaligned = n.misaligned,
                                remapped = n.remapped,
                                late = n.late,
                                unlanded_mib = n.unlanded >> 20,
                                "card: title memory mapped"
                            );
                        }
                        if let Some(d) = &desc {
                            tracing::info!("desc: {}", d.line());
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

/// What [`log_at_end`] reads: `mem` and the command front of the run.
static AT_END: std::sync::OnceLock<(Arc<SharedMem>, Arc<StreamFront>)> = std::sync::OnceLock::new();

/// The run's counters, last in its log (a `kernel::at_exit` summary).
fn log_at_end() {
    if let Some((mem, front)) = AT_END.get() {
        tracing::info!(mem = ?mem.counters(), front = ?front.counters(), "at the end");
    }
}

/// `vcstore run` (module documentation).
pub fn run(run: &Run, folder: &RunFolder) -> Result<u32> {
    vcs_hle::modules::lifecycle::wait_for_previous();
    vcs_loader::report_crashes();
    vcs_loader::log_crashes_to(folder.crashes());
    let cfg = vcs_core::Config::load()?;
    if let Some(dir) = cfg.prepare_page_files()? {
        vcs_hle::modules::xmem::use_page_files(dir);
    }
    vcs_hle::console::set(if run.series_s {
        vcs_hle::console::Console::SeriesS
    } else {
        vcs_hle::console::Console::SeriesX
    });
    tracing::info!("console {}", vcs_hle::console::current().name());
    // However the run ends (the title exits or crashes, or the window closes), the log
    // ends with every graphics call left unanswered, with counts.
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
    let (mem, taken, mem_what) = memory(card.as_ref());
    vcs_mem::win::set_sink(Arc::clone(&mem));
    vcs_hle::seam::mem::install_shared(Arc::clone(&mem));
    tracing::info!("mem: {mem_what}");

    let images = cfg.cache_subdir("images")?;
    let loaded = title::load(run, &images)?;
    title_frame(&cfg, &loaded.exe)?;
    vcs_hle::runtime::set_title_args(run.title_args.clone());

    // The window is ours: its caption names the program, never the title.
    let name = vcs_hle::modules::lifecycle::WINDOW_TITLE;
    let mut gpu = if let Some(device) = device {
        Some(Gpu::start(run, device, card, &mem, taken, name, folder)?)
    } else {
        tracing::info!("no device (--no-gpu): no window, no back end");
        None
    };
    let ctx = gpu.as_ref().and_then(|g| g.context(&mem));
    let plugged = plug::gpu_front(ctx.as_ref());
    tracing::info!("gpu-front: {}", plugged.front.name());
    // The counters close the log however the run ends: here, or when a closed window ends
    // the suspended title (which ends the process before this function returns).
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
        )?);
    }
    log_seams(run.gpu, mem_what);

    vcs_hle::runtime::use_console_timers();
    let _awake = if vcs_hle::awake::asked() { vcs_hle::awake::hold() } else { None };
    // SAFETY: imports are bound; from here on title code runs.
    let main = unsafe { Arc::clone(&loaded.image).spawn_main(loaded.dlls)? };
    let result: Arc<Mutex<Option<Result<u32>>>> = Arc::new(Mutex::new(None));
    let r = Arc::clone(&result);
    let watcher = std::thread::Builder::new()
        .name("vcstore-title-watch".into())
        .spawn(move || {
            let code = main.join().map_err(|_| anyhow::anyhow!("the title's main thread panicked")).and_then(|c| c);
            *r.lock().unwrap_or_else(PoisonError::into_inner) = Some(code);
            crate::window::close();
        })
        .context("watching the title's main thread")?;
    if run.gpu {
        crate::window::pump();
    } else {
        let _ = watcher.join();
    }

    if let Some(f) = frames.as_mut() {
        f.stop();
    }
    if let Some(g) = gpu.as_ref() {
        g.waits.stop();
        g.close();
    }
    // Logs "at the end" (`log_at_end`) with the other summaries.
    vcs_hle::modules::kernel::exiting();
    let ended = result.lock().unwrap_or_else(PoisonError::into_inner).take();
    if let Some(code) = ended {
        code
    } else {
        tracing::info!("the window was closed while the title ran: the run ends here");
        Ok(0)
    }
}
