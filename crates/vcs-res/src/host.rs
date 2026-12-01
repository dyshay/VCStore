// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/host.rs at 3126bff1, adapted for VCStore.
//! The host device as the resource side sees it: the D3D12 device, its
//! adapter, the debug layer's messages, rings of render-target and depth
//! views, and the small helpers VIctory's `host.rs` gave every module
//! (barriers, names, clocks, the trail of what was done to host objects,
//! compiling our own shaders).
//!
//! VIctory's `host.rs` also made the device and ran every submission; in
//! VCStore `gpu-back` makes the device and hands it here ([`install`]), and
//! our own lists run through its [`Submission`].

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

pub(crate) use crate::seam::HostList;
use crate::seam::Submission;

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub struct Host {
    pub device: ID3D12Device,
    /// The adapter the device is on, for the driver's version; `None` if
    /// the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// With the debug layer on: its messages.
    messages: Option<ID3D12InfoQueue>,
    rtvs: Ring,
    dsvs: Ring,
    submission: Box<dyn Submission>,
}

/// A ring of CPU-only views.
struct Ring {
    // Kept alive so `start` remains valid.
    _heap: ID3D12DescriptorHeap,
    start: usize,
    size: u32,
    next: AtomicU32,
}

impl Ring {
    fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE) -> windows::core::Result<Self> {
        // SAFETY: plain object creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: RTV_RING,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })?;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let size = device.GetDescriptorHandleIncrementSize(kind);
            Ok(Self { _heap: heap, start, size, next: AtomicU32::new(0) })
        }
    }

    fn take(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + (slot * self.size) as usize }
    }
}

// SAFETY: D3D12 devices, info queues and descriptor heaps are
// free-threaded; the submission is `Send + Sync` itself.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

static HOST: OnceLock<Host> = OnceLock::new();

/// Hands the resource side the device `gpu-back` made, its adapter and the
/// way our own lists run. Only the first call counts; later ones return
/// an error.
pub fn install(
    device: ID3D12Device,
    adapter: Option<IDXGIAdapter3>,
    submission: Box<dyn Submission>,
) -> windows::core::Result<()> {
    let host = Host {
        messages: device.cast::<ID3D12InfoQueue>().ok(),
        rtvs: Ring::new(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV)?,
        dsvs: Ring::new(&device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV)?,
        device,
        adapter,
        submission,
    };
    HOST.set(host)
        .map_err(|_| windows::core::Error::new(windows::Win32::Foundation::E_FAIL, "the host was installed already"))
}

/// The adapter `device` was made on, for [`install`]; `None` if the system
/// does not name it.
#[must_use]
pub fn adapter_of(device: &ID3D12Device) -> Option<IDXGIAdapter3> {
    // SAFETY: plain DXGI queries.
    unsafe {
        let luid = device.GetAdapterLuid();
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        factory.EnumAdapterByLuid::<IDXGIAdapter3>(luid).ok()
    }
}

/// The host if it has been installed. In tests with
/// `VCSTORE_TEST_DEVICE=warp`, a WARP device on a queue of its own
/// ([`crate::seam::fake::OwnQueue`]) the first time it is asked for.
pub(crate) fn host() -> Option<&'static Host> {
    #[cfg(test)]
    if HOST.get().is_none() && std::env::var_os("VCSTORE_TEST_DEVICE").is_some_and(|v| v == "warp") {
        static MADE: std::sync::Once = std::sync::Once::new();
        MADE.call_once(|| {
            let made = warp_adapter().and_then(|adapter| {
                let mut device: Option<ID3D12Device> = None;
                // SAFETY: plain device creation.
                unsafe {
                    windows::Win32::Graphics::Direct3D12::D3D12CreateDevice(
                        &adapter,
                        windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
                        &mut device,
                    )?
                };
                let device = device.ok_or_else(|| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))?;
                let queue = crate::seam::fake::OwnQueue::new(&device)?;
                install(device, adapter.cast().ok(), Box::new(queue))
            });
            if let Err(e) = made {
                tracing::warn!(error = %e, "no WARP device for the tests");
            }
        });
    }
    HOST.get()
}

/// The host if it has been made (never makes it).
pub(crate) fn host_made() -> Option<&'static Host> {
    HOST.get()
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0))
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// Whether the host GPU runs mesh shaders (tier 1, shader model 6.6);
    /// logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: windows::Win32::Graphics::Direct3D12::D3D_SHADER_MODEL_6_6 };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS7, (&raw mut options).cast(), size_of_val(&options) as u32)
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= windows::Win32::Graphics::Direct3D12::D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// A buffer of `size` bytes in CPU memory the card reads and writes
    /// (unordered access), mapped for good: our own small notes, never the
    /// title's memory (which is `mem`'s). VIctory cut such buffers from its
    /// pools (`pool.rs`, `ahead.rs`); here each is an allocation of its own.
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .and_then(|()| buffer.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data)))
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(size, error = %e, "no shared buffer");
                None
            }
        }
    }

    /// A new list, open for recording ([`Submission::new_list`]).
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.submission.new_list()
    }

    /// Runs `lists` in order ([`Submission::execute`]).
    pub(crate) fn execute(&self, lists: &[&HostList]) {
        self.submission.execute(lists);
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let queue = self.messages.as_ref()?;
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let handle = self.rtvs.take();
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe { self.device.CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle) };
        handle
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let handle = self.dsvs.take();
        // SAFETY: a slot of our heap and a live resource.
        unsafe { self.device.CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle) };
        handle
    }
}

/// Waits until everything submitted so far has run ([`Submission::settle`]).
pub(crate) fn settle() {
    if let Some(host) = host_made() {
        host.submission.settle();
    }
}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// What was done to the host's objects lately, for a device-loss report:
/// when (`now_us`), on which thread, what.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_TRAIL").is_none_or(|v| v != "0"))
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// The trail, oldest first, one line an entry: for the core's device-loss
/// report.
pub fn trail_lines() -> Vec<String> {
    TRAIL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(us, thread, what)| format!("{us} us thread {thread}: {what}"))
        .collect()
}

/// Whether host objects get names (for the device-removed report's
/// allocations): set by the core when it turns device-removed data on.
static NAMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Host objects are named from now on ([`name`]).
pub fn name_objects(on: bool) {
    NAMING.store(on, Ordering::Relaxed);
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit.
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if NAMING.load(Ordering::Relaxed)
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// How many references are held on a host object (its COM count).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable (`mem`'s read, [`crate::seam::HostMemory::read`]).
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    crate::seam::memory().read(src, dst)
}

/// The system's read of our own process: fails instead of faulting.
pub(crate) fn read_plain(src: *const u8, dst: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut read = 0usize;
    // SAFETY: the system checks the source; the destination is ours.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.as_mut_ptr().cast(), dst.len(), &mut read)
    } != 0;
    ok && read == dst.len()
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
        }
        Ok(adapter)
    }
}

/// Compiles function `entry` of `source` for `target` with DXC
/// ([`crate::hlsl::compile_for`]).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    // SAFETY: both are NUL-terminated literals of our own.
    let (entry, target) = unsafe { (entry.to_string().unwrap_or_default(), target.to_string().unwrap_or_default()) };
    crate::hlsl::compile_for("a shader of ours", source, &entry, &target)
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Records `barriers` on `list`. (VIctory counted them on the way,
/// `barstat::rb`; counting is `bench`'s now.)
pub(crate) fn barrier(list: &ID3D12GraphicsCommandList, barriers: &[D3D12_RESOURCE_BARRIER]) {
    // SAFETY: barriers over live resources of the caller's.
    unsafe { list.ResourceBarrier(barriers) };
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Whether what our caches let go is kept a while when RAM is plentiful
/// (`VCSTORE_KEEP_FREED=0`: no).
fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (the
/// mapped pipeline library among them), scaled down when free physical RAM
/// is low. Never returns less than 2,000 ms. With plenty of it five minutes
/// ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    let memory = crate::seam::memory();
    let effective = match (avail_phys, memory.headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    ram_idle_for(effective, keep_freed() && !memory.limited_host_ram())
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn idle_time_shrinks_with_free_ram() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::ram_idle_for(Some(16 * GIB), true), 300_000);
        assert_eq!(super::ram_idle_for(Some(16 * GIB), false), 10_000);
        assert_eq!(super::ram_idle_for(Some(3 * GIB), false), 5_000);
        assert_eq!(super::ram_idle_for(Some(GIB), true), 2_000);
        assert_eq!(super::ram_idle_for(None, true), 10_000);
    }

    #[test]
    fn our_own_memory_reads_and_a_null_page_does_not() {
        let src = [1u8, 2, 3, 4];
        let mut dst = [0u8; 4];
        assert!(super::read_plain(src.as_ptr(), &mut dst));
        assert_eq!(dst, src);
        assert!(!super::read_plain(std::ptr::null(), &mut dst));
    }
}
