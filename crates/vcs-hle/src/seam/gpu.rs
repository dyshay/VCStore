//! The GPU side, as the HLE hands work to it.
//!
//! New code for VCStore. The HLE serves `d3d12_xs.dll`'s entry points; what they make
//! (the device, and through it every queue, list, resource and pipeline) belongs to the
//! work graph (`vcs-graph`), which installs a [`GpuSide`] before the title starts. The HLE
//! stops here: command lists and submissions never pass through it, they go from the
//! title to the device the graph made.
//!
//! Every method has a default that does nothing, or refuses with `E_NOTIMPL`, so the HLE
//! runs (and its tests pass) without a GPU side.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

use crate::com::{HRESULT, Iid};

/// `E_NOTIMPL`: what an entry point answers when no GPU side is installed.
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;

/// What the HLE gives the GPU side before the device is made: the title's own allocator
/// (it honours the title's allocation hooks) for resource memory, the HLE's page-mapping
/// copies, and what to do when the host GPU fails for good.
#[derive(Clone, Copy)]
pub struct DeviceHooks {
    /// `XMemAlloc(size, attributes)`.
    pub alloc: extern "system" fn(usize, u64) -> *mut c_void,
    /// `XMemFree(address, attributes)`.
    pub free: extern "system" fn(*mut c_void, u64),
    /// Shows the title's pages at `from` again at `to` (`len` bytes); false if it could
    /// not.
    pub map_alias: fn(u64, u64, u64) -> bool,
    /// Many [`map_alias`](Self::map_alias) at once: `(to, from, len)` each.
    pub map_aliases: fn(&[(u64, u64, u64)]) -> bool,
    /// Ends the run like a crash, with what failed.
    pub on_failure: fn(&str) -> !,
}

/// The GPU side, as the work graph provides it.
///
/// The `extern "system"` entry points of `d3d12_xs.dll` call these with the title's
/// arguments unchanged: pointers the title passed, which the implementation must check
/// as the console would (a null may be tolerated).
#[allow(unused_variables)]
pub trait GpuSide: Sync {
    /// Called before each device creation.
    fn prepare(&self, hooks: DeviceHooks) {}

    /// `D3D12ConfigureVirtualMemoryX(config)`.
    fn configure_virtual_memory(&self, config: *mut c_void) -> HRESULT {
        E_NOTIMPL
    }

    /// `D3D12XboxCreateDevice(adapter, parameters, iid, out)`.
    fn create_device(
        &self,
        adapter: *const c_void,
        parameters: *const u32,
        iid: *const Iid,
        out: *mut *const c_void,
    ) -> HRESULT {
        E_NOTIMPL
    }

    /// `D3D12CreateDevice(adapter, minimum feature level, iid, out)`.
    fn create_device_with_level(
        &self,
        adapter: *const c_void,
        minimum: u32,
        iid: *const Iid,
        out: *mut *const c_void,
    ) -> HRESULT {
        E_NOTIMPL
    }

    /// `D3D12SerializeRootSignature(desc, version, blob, error)`.
    fn serialize_root_signature(
        &self,
        desc: *const c_void,
        version: u32,
        blob: *mut *mut c_void,
        error: *mut *mut c_void,
    ) -> HRESULT {
        E_NOTIMPL
    }

    /// `D3D12SerializeVersionedRootSignature(desc, blob, error)`.
    fn serialize_versioned_root_signature(
        &self,
        desc: *const c_void,
        blob: *mut *mut c_void,
        error: *mut *mut c_void,
    ) -> HRESULT {
        E_NOTIMPL
    }

    /// `D3D12CreateRootSignatureDeserializer(blob, size, iid, out)`, and its versioned
    /// form when `versioned`.
    fn create_root_signature_deserializer(
        &self,
        versioned: bool,
        blob: *const u8,
        size: usize,
        iid: *const Iid,
        out: *mut *mut c_void,
    ) -> HRESULT {
        E_NOTIMPL
    }

    /// `D3D10CreateBlob(size, out)`.
    fn create_blob(&self, size: usize, out: *mut *mut c_void) -> HRESULT {
        E_NOTIMPL
    }

    /// The runtime stub build the title initialised with (`XGameRuntimeInitialize`):
    /// device and list layouts depend on it.
    fn note_runtime_build(&self, build: u64) {}

    /// Keeps translated shaders in `dir` and compiled pipelines beside it.
    fn use_shader_cache(&self, dir: PathBuf) {}

    /// Translates one shader container into the cache ahead of a run: whether it was
    /// there already, or why it does not translate.
    fn precompile(&self, container: &[u8]) -> Result<bool, String> {
        Err("no GPU side".into())
    }

    /// The title is suspending or ending: write the pipeline cache out.
    fn save_pipeline_cache(&self) {}

    /// The title asked for a screenshot, to be written to `path`.
    fn screenshot(&self, path: PathBuf) {}

    /// A full-screen movie began (`opened`), ended, or showed a frame (`None`): frame
    /// generation and upscaling leave movies alone.
    fn movie(&self, opened: Option<bool>) {}

    /// Frames the title has begun, for logs.
    fn frames_begun(&self) -> u64 {
        0
    }

    /// When the title first presented a frame of the world (past its menus and loading
    /// screens), if it has: scripted input may count from it.
    fn world_since(&self) -> Option<Instant> {
        None
    }

    /// The title polled input for the first time: periodic captures count from now.
    fn input_clock_started(&self) {}

    /// Logs the GPU side's memory counters (when the title is suspended or ends).
    fn log_memory_counters(&self) {}

    /// Lets go of spare host memory the GPU side keeps (upload space); the bytes freed.
    /// The HLE asks when the host refused to commit title memory.
    fn trim_spare_memory(&self) -> u64 {
        0
    }

    /// The address to bind for a host function the title imports, `address` being the
    /// host's own: the GPU side may wrap it (calls that write title memory or descriptor
    /// heaps behind the GPU's back).
    fn host_import(&self, name: &str, address: usize) -> usize {
        address
    }
}

struct Nothing;

impl GpuSide for Nothing {}

static SIDE: OnceLock<&'static dyn GpuSide> = OnceLock::new();

/// Installs the GPU side, once, before the title starts; false if one was there.
pub fn install(side: &'static dyn GpuSide) -> bool {
    SIDE.set(side).is_ok()
}

/// The GPU side installed, or one that does nothing.
pub fn side() -> &'static dyn GpuSide {
    SIDE.get().copied().unwrap_or(&Nothing)
}
