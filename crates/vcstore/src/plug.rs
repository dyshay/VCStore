//! **Where `gpu-front` plugs in.** One function, [`gpu_front`], gives the core the
//! command translator's four parts; until `vcs-gpu-front` exists it gives stubs:
//!
//! | Part | Stands for | Stub until then |
//! |---|---|---|
//! | [`Plugged::front`] (`vcs_graph::Front`) | the title's queue calls in, frames of the work graph out | [`DropFront`]: every call counted and dropped, no frame |
//! | [`Plugged::encoder`] (`vcs_gpu_back::Encoder`) | the title's commands recorded into host lists on the graph's workers | [`DropEncoder`]: records nothing, counts |
//! | [`Plugged::gpu_side`] (`vcs_hle::seam::gpu::GpuSide`) | `d3d12_xs.dll`'s entry points: the device the title makes, and through it its queues, lists, resources and pipelines; frame events | [`NoDeviceLayer`]: refuses the device with `E_NOTIMPL`, and says so in the log |
//! | [`Plugged::device`] (`vcs_res::seam::ConsoleDevice`) | the device object the resource side's objects answer with | none (the seam's default) |
//!
//! To plug `gpu-front` in: add `vcs-gpu-front` to `crates/vcstore/Cargo.toml` and make
//! [`gpu_front`] build its parts from the [`FrontContext`]. Nothing else in the core
//! changes. The context holds what the device layer needs of the core: the host device
//! and queues ([`D3d12Host`]), the resource side's submission (`Inbox`, for
//! `vcs_gpu_back::d3d12::ResSubmission`), frame pacing (`Pacing::wait_slot` and the frame
//! count, for the title's frame events) and `mem` (its shared front).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use vcs_gpu_back::backend::Inbox;
use vcs_gpu_back::d3d12::{D3d12Host, D3d12List, D3d12Rec};
use vcs_gpu_back::pacing::Pacing;
use vcs_gpu_back::record::EncodeWork;
use vcs_gpu_back::{Encoder, MemUse};
use vcs_graph::{ConsoleActions, DropFront, Front, Plane, Queue};
use vcs_hle::com::{HRESULT, Iid};
use vcs_hle::seam::gpu::{E_NOTIMPL, GpuSide};
use vcs_mem::SharedMem;

/// What the device layer needs of the core (read by `gpu-front` once it is plugged in).
#[allow(dead_code)]
pub struct FrontContext {
    pub host: Arc<D3d12Host>,
    pub inbox: Arc<Inbox<D3d12List>>,
    pub pacing: Arc<Pacing<D3d12Host>>,
    pub mem: Arc<SharedMem>,
}

/// The command translator's parts (module documentation).
pub struct Plugged {
    pub front: Arc<dyn Front>,
    pub encoder: AnyEncoder,
    pub gpu_side: &'static dyn GpuSide,
    pub device: Option<Box<dyn vcs_res::seam::ConsoleDevice>>,
}

/// The parts of `gpu-front`, or the stubs until it exists. `None`: a run with no device
/// (`--no-gpu`).
pub fn gpu_front(_ctx: Option<&FrontContext>) -> Plugged {
    static NO_DEVICE: NoDeviceLayer = NoDeviceLayer { said: AtomicBool::new(false) };
    Plugged {
        front: Arc::new(DropFront::new()),
        encoder: AnyEncoder(Box::new(DropEncoder::default())),
        gpu_side: &NO_DEVICE,
        device: None,
    }
}

/// An encoder behind a box, so the core's recorder has one type whatever is plugged in.
pub struct AnyEncoder(pub Box<dyn Encoder<D3d12Host>>);

impl Encoder<D3d12Host> for AnyEncoder {
    fn encode(&self, host: &D3d12Host, rec: &mut D3d12Rec, work: &EncodeWork<'_>, memory: &mut MemUse) {
        self.0.encode(host, rec, work, memory);
    }
    fn actions(&self, host: &D3d12Host, rec: &mut D3d12Rec, actions: ConsoleActions) {
        self.0.actions(host, rec, actions);
    }
    fn compose(&self, host: &D3d12Host, rec: &mut D3d12Rec, queue: Queue, planes: &[Plane], memory: &mut MemUse) {
        self.0.compose(host, rec, queue, planes, memory);
    }
}

/// Records nothing; counts what it was given.
#[derive(Default)]
pub struct DropEncoder {
    pub commands: AtomicU64,
    pub compositions: AtomicU64,
}

impl Encoder<D3d12Host> for DropEncoder {
    fn encode(&self, _: &D3d12Host, _: &mut D3d12Rec, _: &EncodeWork<'_>, _: &mut MemUse) {
        self.commands.fetch_add(1, Ordering::Relaxed);
    }
    fn compose(&self, _: &D3d12Host, _: &mut D3d12Rec, _: Queue, _: &[Plane], _: &mut MemUse) {
        self.compositions.fetch_add(1, Ordering::Relaxed);
    }
}

/// The HLE's GPU side with no device layer: the title's device is refused.
pub struct NoDeviceLayer {
    said: AtomicBool,
}

impl NoDeviceLayer {
    fn refuse(&self, what: &str) -> HRESULT {
        if !self.said.swap(true, Ordering::Relaxed) {
            tracing::error!(
                "the title asked for a Direct3D device ({what}): no device layer yet, `gpu-front` is not plugged in (crates/vcstore/src/plug.rs); refused with E_NOTIMPL"
            );
        }
        E_NOTIMPL
    }
}

impl GpuSide for NoDeviceLayer {
    fn create_device(
        &self,
        _adapter: *const std::ffi::c_void,
        _parameters: *const u32,
        _iid: *const Iid,
        out: *mut *const std::ffi::c_void,
    ) -> HRESULT {
        if !out.is_null() {
            // SAFETY: the title's out pointer, checked.
            unsafe { *out = std::ptr::null() };
        }
        self.refuse("D3D12XboxCreateDevice")
    }

    fn create_device_with_level(
        &self,
        _adapter: *const std::ffi::c_void,
        _minimum: u32,
        _iid: *const Iid,
        out: *mut *const std::ffi::c_void,
    ) -> HRESULT {
        if !out.is_null() {
            // SAFETY: the title's out pointer, checked.
            unsafe { *out = std::ptr::null() };
        }
        self.refuse("D3D12CreateDevice")
    }
}
