//! **Where `gpu-front` plugs in.** One function, [`gpu_front`], gives the core the
//! command translator's four parts:
//!
//! | Part | What | Made by |
//! |---|---|---|
//! | [`Plugged::front`] (`vcs_graph::Front`) | the title's queue calls in, frames of the work graph out; the queues it made | `vcs-device`'s [`StreamFront`]: lists decoded by `vcs-gpu-front` at submission (open lists with their kickoffs and close); calls handed over at a present or when the frame thread asks |
//! | [`Plugged::encoder`] (`vcs_gpu_back::Encoder`) | the graph's works recorded as Direct3D 12 commands on the workers | `vcs-gpu-front`'s `FrontEncoder` over `D3d12Commands`, with [`HostObjectsNotYet`] |
//! | [`Plugged::gpu_side`] (`vcs_hle::seam::gpu::GpuSide`) | `d3d12_xs.dll`'s entry points: the device the title makes, and through it its queues, lists, fences, heaps, resources; frame events and presents | `vcs-device`'s device layer, on the back end's pacer (period, frame slots, tokens, present admission) |
//! | [`Plugged::device`] (`vcs_res::seam::ConsoleDevice`) | the device the resource side's objects answer with | `vcs-device` |
//!
//! Without a device (`--no-gpu`) the front completes every signal at once (the title's
//! fence waits pass) and the encoder records nothing.
//!
//! **What the encoder cannot reach yet** ([`HostObjectsNotYet`]): the resource side's
//! host pipelines and root signatures (`vcs-res` makes them on a draw it records itself),
//! host command signatures, `mem`'s card side on Direct3D 12 (title memory as card
//! buffers; the core runs `mem` over a card kept in RAM) and `vcs-desc`'s tables. Until
//! they answer, each work is skipped and counted (`Skip::Missing`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use vcs_gpu_back::backend::Inbox;
use vcs_gpu_back::d3d12::{D3d12Host, D3d12List, D3d12Rec};
use vcs_gpu_back::pacing::Pacing;
use vcs_gpu_back::record::EncodeWork;
use vcs_gpu_back::{Encoder, MemUse};
use vcs_gpu_front::d3d12::{D3d12Commands, HostObjects};
use vcs_gpu_front::stream::{Bind, PipelineId, RootSigId, SignatureId};
use vcs_gpu_front::FrontEncoder;
use vcs_device::StreamFront;
use vcs_graph::{ConsoleActions, Plane, Queue};
use vcs_hle::seam::gpu::GpuSide;
use vcs_mem::SharedMem;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_GPU_DESCRIPTOR_HANDLE, ID3D12CommandSignature, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};

/// What the device layer may need of the core: the host device and queues
/// ([`D3d12Host`]), the resource side's submission (`Inbox`), frame pacing and `mem`.
#[allow(dead_code)]
pub struct FrontContext {
    pub host: Arc<D3d12Host>,
    pub inbox: Arc<Inbox<D3d12List>>,
    pub pacing: Arc<Pacing<D3d12Host>>,
    pub mem: Arc<SharedMem>,
}

/// The command translator's parts (module documentation).
pub struct Plugged {
    pub front: Arc<StreamFront>,
    pub encoder: AnyEncoder,
    pub gpu_side: &'static dyn GpuSide,
    pub device: Option<Box<dyn vcs_res::seam::ConsoleDevice>>,
}

/// The parts of `gpu-front`. `None`: a run with no device (`--no-gpu`).
pub fn gpu_front(ctx: Option<&FrontContext>) -> Plugged {
    let with_device = ctx.is_some();
    if !vcs_device::init(!with_device) {
        tracing::warn!("the device layer was set up before: its front is kept");
    }
    if let Some(c) = ctx {
        vcs_device::frame::set_pacing(Arc::clone(&c.pacing));
        // Textures the card writes get a host copy when the title creates them, before
        // any work names them (a clear, a target, a barrier).
        vcs_device::resource::set_host(Some(Arc::clone(&c.host) as Arc<dyn vcs_gpu_back::TitleResources>));
    }
    let front = Arc::clone(&vcs_device::layer().front);
    let encoder: Box<dyn Encoder<D3d12Host>> = if with_device {
        Box::new(FrontEncoder::new(D3d12Commands::new(HostObjectsNotYet)))
    } else {
        Box::new(DropEncoder::default())
    };
    Plugged {
        front,
        encoder: AnyEncoder(encoder),
        gpu_side: &vcs_device::DEVICE_LAYER,
        device: Some(Box::new(vcs_device::device::ConsoleDevice)),
    }
}

/// The host objects the encoder asks for, none of which is reachable yet (module
/// documentation).
pub struct HostObjectsNotYet;

impl HostObjects for HostObjectsNotYet {
    fn pipeline(&self, _: PipelineId) -> Option<ID3D12PipelineState> {
        None
    }
    fn root_signature(&self, _: RootSigId) -> Option<ID3D12RootSignature> {
        None
    }
    fn command_signature(&self, _: SignatureId) -> Option<ID3D12CommandSignature> {
        None
    }
    fn locate(&self, _: u64, _: u64) -> Option<(ID3D12Resource, u64)> {
        None
    }
    fn gpu_address(&self, _: u64) -> Option<u64> {
        None
    }
    fn table(&self, _: Bind, _: u32, _: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        None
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
