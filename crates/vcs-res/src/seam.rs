//! The seams between the resource side taken from VIctory and the parts of
//! VCStore written new (`mem`, `gpu-front`, `gpu-back`, `desc`, `bench`).
//!
//! VIctory's resource code called straight into modules VCStore replaces
//! (submission and flights, frame pacing, residency, the descriptor host
//! heaps, the ray-tracing builder, the A/B bench). Each such call now goes
//! through one small trait here. The new core installs its implementation
//! once, at start ([`install`]); until it does, every seam answers with the
//! default documented on it, which is what a run without that part would
//! do. Tests install the fakes in [`fake`].
//!
//! Each trait says what VIctory's code did and what VCStore needs from its
//! implementation.

use std::sync::OnceLock;

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList;

use crate::object::{HRESULT, Iid, This};

/// Running our own command lists on the card: compositions at a present,
/// detiling passes, the pipeline tests.
///
/// VIctory: `host.rs`'s `Host::new_list` gave a list with its allocator,
/// scratch memory, texture-state book and deferred heap work, and
/// `Host::execute` ran it inside the submission machinery (flights, the
/// prelude that fixed texture states, the shadow and land passes);
/// `host::settle` waited for every submission in flight.
///
/// VCStore needs: a plain open list whose recording the resource side owns
/// entirely (it records its own barriers), run in order after the
/// submissions made before it on the queue that presents; `settle` returns
/// once everything submitted so far has finished on the card. `gpu-back`
/// implements it on its graph (a segment of its own).
#[cfg(windows)]
pub trait Submission: Send + Sync {
    /// A new list, open for recording.
    fn new_list(&self) -> windows::core::Result<HostList>;
    /// Closes and runs `lists` in order.
    fn execute(&self, lists: &[&HostList]);
    /// Waits until everything submitted so far has run.
    fn settle(&self);
}

/// A command list the resource side records into, and the allocator behind
/// it. VIctory's `HostList` held much more (see [`Submission`]); only the
/// list itself is ours to use.
#[cfg(windows)]
pub struct HostList {
    pub list: ID3D12GraphicsCommandList,
    pub allocator: windows::Win32::Graphics::Direct3D12::ID3D12CommandAllocator,
}

#[cfg(windows)]
impl HostList {
    /// Closes the list (running it closes it too; a second close is
    /// harmless).
    pub fn close(&self) {
        // SAFETY: a list of ours.
        let _ = unsafe { self.list.Close() };
    }
}

/// The host's shader-visible heaps.
///
/// VIctory: `descriptor/host.rs`'s `probe_view_limit` created the host's
/// shader-visible heap once, read the card's limit (NVIDIA: about
/// 1,000,000 views) and told the translator (`vcs_shader::emit`'s view heap
/// limit) as a side effect, so that indices past it read the null slot.
///
/// VCStore needs: the same fact, probed once at start with the device, before
/// any translation or translation key, and **returned**: the limit and the
/// direct regions `desc` lays out below it enter the translation key
/// explicitly ([`crate::shader_cache::HostFacts`]), and the translator is
/// told from the facts ([`crate::shader_cache::HostFacts::apply`]), the same
/// way in a preload child that has no device. `desc` implements it
/// (`vcs_desc::d3d12::probe_view_limit`, then `vcs_desc::HostHeaps::over`).
pub trait Descriptors: Send + Sync {
    /// The host's heaps: the view heap's size (its null slot) and the direct
    /// regions of the view and sampler heaps. Called once. Default: `None`,
    /// no limit known (translations clamp nothing; a run without `desc`).
    fn probe_view_limit(&self) -> Option<vcs_desc::HostHeaps> {
        None
    }
}

/// The title's frame count.
///
/// VIctory: `frame.rs`'s `current`, the frames the title had begun (its
/// frame waits that ended), read to rest the ray-tracing builder for two
/// frames, to date dropped draws and to order pipeline requests.
///
/// VCStore needs: the same count; `gpu-back` keeps it at the title's frame
/// events. Default: 0 (no frame yet).
pub trait FrameClock: Send + Sync {
    fn current(&self) -> u64 {
        0
    }
}

/// Hardware ray tracing (DXR) for the title's structure builder.
///
/// VIctory: `hwrt.rs`, whose `requested` decided once whether ray tracing
/// runs on the card's hardware (switch and card), `active` whether it built
/// structures this frame, and `note_program` recorded which translated
/// programs ask ray queries.
///
/// VCStore needs: the same answers after milestone A, when `hwrt` is taken.
/// Default: no hardware ray tracing.
pub trait RayTracing: Send + Sync {
    fn requested(&self) -> bool {
        false
    }
    fn active(&self) -> bool {
        false
    }
    fn note_program(&self, _container: &[u8], _ray_queries: &vcs_shader::emit::RayQueries) {}
}

/// Host memory: how much the PC has left, and what our own copies hold.
///
/// VIctory: `residency.rs` (the pressure state set by its admission of
/// texture work, the free headroom it computed, the time until uploads may
/// be retried, whether the PC has 32 GB or less, and how far the pagefiles
/// can still grow), `shadow.rs`'s bytes of host copies of title buffers and
/// `texture.rs`'s bytes of staging buffers. The memory guard of the driver's
/// compiles (`memguard`, `compilemem`) and the pipeline library's saves read
/// them.
///
/// VCStore needs: `mem` to give the same figures for the copies it keeps.
/// Defaults: no pressure, nothing held, no pagefile growth counted (the
/// commit limit of the moment, which is the conservative answer).
pub trait HostMemory: Send + Sync {
    fn pressured(&self) -> bool {
        false
    }
    fn limited_host_ram(&self) -> bool {
        false
    }
    fn upload_refused(&self) -> bool {
        false
    }
    /// Free memory `mem` keeps in reserve for itself, if it counts one.
    fn headroom(&self) -> Option<u64> {
        None
    }
    /// How much the system's commit limit can still grow by.
    fn commit_growth(&self) -> u64 {
        0
    }
    /// Bytes of host copies of title buffers, and of staging buffers.
    fn held_bytes(&self) -> (u64, u64) {
        (0, 0)
    }
    /// Reads title memory at `src` into `dst`; false if a page of it is not
    /// readable. VIctory read through its write watch's books
    /// (`host::read_into`); default: the system's read of our own process,
    /// which fails instead of faulting.
    #[cfg(windows)]
    fn read(&self, src: *const u8, dst: &mut [u8]) -> bool {
        crate::host::read_plain(src, dst)
    }
}

/// Thread placement on hybrid and dual-cache processors.
///
/// VIctory: `cores.rs` moved the pipeline workers off the frame's cores,
/// and onto the fast ones while a draw waited for their pipeline.
///
/// VCStore needs: the placement the core keeps for its own threads; taken
/// with `cores.rs` later. Default: threads stay where Windows puts them.
pub trait Cores: Send + Sync {
    fn keep_off_the_frames_cores(&self, _what: &str) {}
    fn hold_on_fast_cores(&self, _on: bool) {}
    fn hold_long_on_fast_cores(&self) -> bool {
        false
    }
}

/// Measuring: A/B phases, timeline spans, counters, frame captures.
///
/// VIctory: `ab.rs` (switches that change at a present),
/// `timeline.rs` (spans per thread), `copystat.rs` (the time draws waited
/// for pipelines), `capture.rs` (a line in a frame's capture) and
/// `indirect.rs`'s `early` (the argument clamps made with the pipeline
/// workers).
///
/// VCStore needs: `bench` to record the same things. Default: nothing
/// recorded, no A/B.
pub trait Bench: Send + Sync {
    /// The A/B bit of `switch` when the bench cycles it.
    fn ab_bit(&self, _switch: &str) -> Option<u32> {
        None
    }
    /// Whether A/B bit `bit` is on in this phase.
    fn ab_on(&self, _bit: u32) -> bool {
        false
    }
    /// A span of the timeline, closed when the guard drops.
    fn span(&self, _what: &'static str) -> Option<Box<dyn std::any::Any>> {
        None
    }
    /// Microseconds a draw waited for its pipeline.
    fn pipeline_wait_us(&self, _us: u64) {}
    /// A line for the frame capture.
    fn capture_line(&self, _line: &dyn Fn() -> String) {}
    /// The pipeline workers started: other passes of ours may be made now.
    fn workers_started(&self) {}
}

/// The console device object the title holds.
///
/// VIctory: `device.rs` (the device's COM object and its method table),
/// `fence.rs` and `dxgi.rs`. Objects answered "which device made you" with
/// it, and a pipeline description that could not be loaded went to the
/// device's refusal (`unknown_pipeline`, which also dumped it).
///
/// VCStore needs: the device object of the HLE's device layer, and its
/// refusal. Defaults: no device (null), nothing is a device, refusal with
/// `E_NOTIMPL`.
pub trait ConsoleDevice: Send + Sync {
    fn device(&self) -> This {
        std::ptr::null()
    }
    fn is_device(&self, _iid: *const Iid) -> bool {
        false
    }
    /// Refuses a pipeline description that cannot be loaded, at device
    /// method `slot`.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    fn unknown_pipeline(&self, _slot: usize, _desc: *const u8, _iid: *const Iid, out: *mut This) -> HRESULT {
        if !out.is_null() {
            // SAFETY: the title's out pointer.
            unsafe { *out = std::ptr::null() };
        }
        crate::object::E_NOTIMPL
    }
}

struct Defaults;
impl Descriptors for Defaults {}
impl FrameClock for Defaults {}
impl RayTracing for Defaults {}
impl HostMemory for Defaults {}
impl Cores for Defaults {}
impl Bench for Defaults {}
impl ConsoleDevice for Defaults {}

/// What the core installs: one implementation per seam, `None` for the
/// default.
#[derive(Default)]
pub struct Seams {
    pub descriptors: Option<Box<dyn Descriptors>>,
    pub frames: Option<Box<dyn FrameClock>>,
    pub ray_tracing: Option<Box<dyn RayTracing>>,
    pub memory: Option<Box<dyn HostMemory>>,
    pub cores: Option<Box<dyn Cores>>,
    pub bench: Option<Box<dyn Bench>>,
    pub device: Option<Box<dyn ConsoleDevice>>,
}

static SEAMS: OnceLock<Seams> = OnceLock::new();
static DEFAULTS: Defaults = Defaults;

/// Installs the core's seams; only the first call counts. Returns whether
/// it was the first.
pub fn install(seams: Seams) -> bool {
    SEAMS.set(seams).is_ok()
}

macro_rules! seam {
    ($name:ident, $field:ident, $trait:ident) => {
        pub(crate) fn $name() -> &'static dyn $trait {
            match SEAMS.get().and_then(|s| s.$field.as_deref()) {
                Some(s) => s,
                None => &DEFAULTS,
            }
        }
    };
}
seam!(descriptors, descriptors, Descriptors);
seam!(frames, frames, FrameClock);
seam!(ray_tracing, ray_tracing, RayTracing);
seam!(memory, memory, HostMemory);
seam!(cores, cores, Cores);
seam!(bench, bench, Bench);
seam!(device, device, ConsoleDevice);

/// Fakes for tests, and for tools that run the resource side alone.
#[cfg(windows)]
pub mod fake {
    use std::sync::Mutex;

    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    use super::{HostList, Submission};

    /// [`Submission`] on a direct queue of its own: each `execute` runs its
    /// lists and waits for them, so `settle` has nothing left to wait for.
    pub struct OwnQueue {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        state: Mutex<(u64, HANDLE)>,
    }

    // SAFETY: D3D12 devices, queues and fences are free-threaded; the event
    // is only waited on under `state`.
    unsafe impl Send for OwnQueue {}
    // SAFETY: as above.
    unsafe impl Sync for OwnQueue {}

    impl OwnQueue {
        pub fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
            // SAFETY: plain object creation.
            unsafe {
                let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                let event = CreateEventW(None, false, false, None)?;
                Ok(Self { device: device.clone(), queue, fence, state: Mutex::new((0, event)) })
            }
        }

        /// The queue, for code that presents on it.
        pub fn queue(&self) -> &ID3D12CommandQueue {
            &self.queue
        }
    }

    impl Drop for OwnQueue {
        fn drop(&mut self) {
            let event = self.state.get_mut().unwrap_or_else(|e| e.into_inner()).1;
            // SAFETY: our own event, made in `new`.
            unsafe {
                let _ = CloseHandle(event);
            }
        }
    }

    impl Submission for OwnQueue {
        fn new_list(&self) -> windows::core::Result<HostList> {
            // SAFETY: plain object creation; the list starts open.
            unsafe {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                Ok(HostList { list, allocator })
            }
        }

        fn execute(&self, lists: &[&HostList]) {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let raw: Vec<Option<ID3D12CommandList>> = lists
                .iter()
                .map(|l| {
                    // SAFETY: an open list of ours.
                    let _ = unsafe { l.list.Close() };
                    l.list.cast::<ID3D12CommandList>().ok()
                })
                .collect();
            state.0 += 1;
            // SAFETY: closed lists, then a signal and a wait for it.
            unsafe {
                self.queue.ExecuteCommandLists(&raw);
                if self.queue.Signal(&self.fence, state.0).is_ok()
                    && self.fence.GetCompletedValue() < state.0
                    && self.fence.SetEventOnCompletion(state.0, state.1).is_ok()
                {
                    WaitForSingleObject(state.1, INFINITE);
                }
            }
        }

        fn settle(&self) {}
    }
}
