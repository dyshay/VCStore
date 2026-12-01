//! **Where `gpu-front` plugs in.** One function, [`gpu_front`], gives the core the
//! command translator's four parts:
//!
//! | Part | What | Made by |
//! |---|---|---|
//! | [`Plugged::front`] (`vcs_graph::Front`) | the title's queue calls in, frames of the work graph out; the queues it made | `vcs-device`'s [`StreamFront`]: lists decoded by `vcs-gpu-front` at submission (open lists with their kickoffs and close); calls handed over at a present or when the frame thread asks |
//! | [`Plugged::encoder`] (`vcs_gpu_back::Encoder`) | the graph's works recorded as Direct3D 12 commands on the workers | `vcs-gpu-front`'s `FrontEncoder` over `D3d12Commands`, with [`TitleObjects`]; its counts in [`Plugged::encoded`] |
//! | [`Plugged::gpu_side`] (`vcs_hle::seam::gpu::GpuSide`) | `d3d12_xs.dll`'s entry points: the device the title makes, and through it its queues, lists, fences, heaps, resources; frame events and presents | `vcs-device`'s device layer, on the back end's pacer (period, frame slots, tokens, present admission) |
//! | [`Plugged::device`] (`vcs_res::seam::ConsoleDevice`) | the device the resource side's objects answer with | `vcs-device` |
//!
//! Without a device (`--no-gpu`) the front completes every signal at once (the title's
//! fence waits pass) and the encoder records nothing.
//!
//! **What the encoder reaches** ([`TitleObjects`]): the resource side's host pipelines,
//! each with its root signature and where it takes the title's root arguments
//! (`vcs_res::host_binding_of`, never waited for: a pipeline still being made skips its
//! work, counted); where title memory lies on the card (`vcs_gpu_back::card`: one buffer
//! over the title's window, so root views, vertex, index and constant buffers are bound
//! at a fixed offset from their title address; an address outside the window skips its
//! work); descriptor tables at their byte offset in the title's view heap, whose slots
//! `vcs-desc` places on the host's heap at their own index ([`crate::descs`]). **Not
//! yet:** host command signatures. Each work that needs something missing
//! is skipped and counted by reason (`vcs_gpu_front::EncodeStats`, in the run's 5-second
//! line).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use vcs_gpu_back::backend::Inbox;
use vcs_gpu_back::card::CardShared;
use vcs_gpu_back::d3d12::{D3d12Host, D3d12List, D3d12Rec};
use vcs_gpu_back::pacing::Pacing;
use vcs_gpu_back::record::EncodeWork;
use vcs_gpu_back::{Encoder, MemUse};
use vcs_gpu_front::binding::{Binding, RootView, StageBinding, UserWord, ViewKind, ViewUse, Word};
use vcs_gpu_front::d3d12::{D3d12Commands, HostObjects, HostPipeline};
use vcs_gpu_front::stream::{Bind, PipelineId, RootSigId, SignatureId};
use vcs_gpu_front::{EncodeStats, FrontEncoder, Skip};
use vcs_device::StreamFront;
use vcs_graph::{ConsoleActions, Plane, Queue};
use vcs_hle::seam::gpu::GpuSide;
use vcs_mem::SharedMem;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_GPU_DESCRIPTOR_HANDLE, ID3D12CommandSignature, ID3D12Resource, ID3D12RootSignature,
};

/// What the device layer may need of the core: the host device and queues
/// ([`D3d12Host`]), the resource side's submission (`Inbox`), frame pacing and `mem`.
#[allow(dead_code)]
pub struct FrontContext {
    pub host: Arc<D3d12Host>,
    pub inbox: Arc<Inbox<D3d12List>>,
    pub pacing: Arc<Pacing<D3d12Host>>,
    pub mem: Arc<SharedMem>,
    /// `mem`'s card side, where title memory lies on the card (none: the card could not
    /// mirror the title's window, and works that read title memory are skipped).
    pub card: Option<Arc<CardShared>>,
    /// `vcs-desc`'s heaps on the host (none: descriptor tables are skipped).
    pub desc: Option<Arc<crate::descs::DescRun>>,
}

/// The command translator's parts (module documentation).
pub struct Plugged {
    pub front: Arc<StreamFront>,
    pub encoder: AnyEncoder,
    pub gpu_side: &'static dyn GpuSide,
    pub device: Option<Box<dyn vcs_res::seam::ConsoleDevice>>,
    /// What the encoder recorded and skipped (with a device).
    pub encoded: Option<Arc<EncodeStats>>,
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
    let (encoder, encoded): (Box<dyn Encoder<D3d12Host>>, _) = if with_device {
        let objects = TitleObjects {
            card: ctx.and_then(|c| c.card.clone()),
            desc: ctx.and_then(|c| c.desc.clone()),
            ..TitleObjects::default()
        };
        let e = FrontEncoder::new(D3d12Commands::new(objects));
        let stats = e.stats();
        (Box::new(e), Some(stats))
    } else {
        (Box::new(DropEncoder::default()), None)
    };
    Plugged {
        front,
        encoder: AnyEncoder(encoder),
        gpu_side: &vcs_device::DEVICE_LAYER,
        device: Some(Box::new(vcs_device::device::ConsoleDevice)),
        encoded,
    }
}

/// The host objects the encoder asks for in a run (module documentation).
#[derive(Default)]
pub struct TitleObjects {
    /// Bindings made from the resource side's layouts, by serial, with the host pipeline
    /// they were made for (a serial used again names another pipeline).
    bindings: Mutex<HashMap<u32, (usize, Arc<Binding>)>>,
    /// Where title memory lies on the card.
    card: Option<Arc<CardShared>>,
    /// The title's view heaps on the host.
    desc: Option<Arc<crate::descs::DescRun>>,
}

/// Where a translated pipeline takes the title's root arguments, from the resource side's
/// layout of its root signature.
#[must_use]
pub fn binding_of(l: &vcs_res::HostLayout) -> Binding {
    use vcs_res::WordKind;
    let word = |w: &vcs_res::LayoutWord| UserWord {
        index: w.index,
        slot: u32::from(w.slot),
        dword: w.dword,
        word: match w.kind {
            WordKind::Constant => Word::Constant,
            WordKind::Table => Word::Table,
            WordKind::Fixed(v) => Word::Fixed(v),
            WordKind::RootAddress { high } => Word::RootAddress { high },
            WordKind::ViewBias => Word::ViewBias,
            WordKind::Zero => Word::Zero,
            WordKind::Host(what) => Word::Unsupported(what),
        },
    };
    let view = |v: &vcs_res::LayoutView, kind| RootView {
        slot: u32::from(v.slot),
        param: v.param,
        kind,
        table: v.table,
        biased: v.biased,
        use_: match v.own {
            None => ViewUse::Title,
            Some(vcs_res::OWN_PAIR_MISSES) => {
                vcs_res::pair_misses_address().map_or(ViewUse::Unsupported(vcs_res::OWN_PAIR_MISSES), ViewUse::Ours)
            }
            Some(what) => ViewUse::Unsupported(what),
        },
    };
    Binding {
        stages: l
            .stages
            .iter()
            .map(|s| StageBinding {
                user: s.user_data,
                words: s.words.iter().map(word).collect(),
                views: s
                    .cbvs
                    .iter()
                    .map(|v| view(v, ViewKind::Cbv))
                    .chain(s.srvs.iter().map(|v| view(v, ViewKind::Srv)))
                    .chain(s.uavs.iter().map(|v| view(v, ViewKind::Uav)))
                    .collect(),
                table_uavs: s.table_uavs.iter().map(|&(slot, entry)| (u32::from(slot), entry)).collect(),
            })
            .collect(),
        rects: l.rects,
        mesh: l.mesh,
    }
}

/// Slots of a descriptor table whose buffer views a work is taken to read (the table's
/// length is the translation's; this many cover what the title's tables hold).
const TABLE_SLOTS: u64 = 32;
/// Bytes of a buffer view taken as read at most.
const TABLE_VIEW_BYTES: u64 = 16 << 20;

/// The title memory the buffer views of the descriptor table at `handle` show, as the
/// title's heap holds them now (read from title memory: the table may have been written
/// after `desc`'s last check), each cut to the title resource that holds it (none: not
/// taken). Images are the textures' host copies; nulls and invalid slots show nothing.
fn table_buffers(handle: u64) -> Vec<vcs_mem::Span> {
    table_buffers_from(handle, TABLE_SLOTS)
}

/// [`table_buffers`] of `slots` slots from `handle`.
fn table_buffers_from(handle: u64, slots: u64) -> Vec<vcs_mem::Span> {
    use vcs_mem::TitleMemory;
    let bytes = (slots * vcs_desc::heap::VIEW_SLOT_BYTES) as usize;
    let mut raw = vec![0u8; bytes];
    let none = vcs_mem::PhysSpan::new(vcs_mem::Backing::Pages, vcs_mem::Span::new(0, 0));
    if vcs_mem::win::ProcessTitle.read(handle, none, &mut raw).is_err() {
        return Vec::new();
    }
    raw.as_chunks::<32>()
        .0
        .iter()
        .filter_map(|slot| match vcs_desc::decode_view(vcs_desc::decode::view_words(slot)) {
            // Within the title resource that holds it: `mem` refuses a submission that
            // reads memory it does not know, and a view's record count may run past.
            Ok(vcs_desc::View::Buffer(b)) if b.address != 0 => {
                use vcs_gpu_front::Objects;
                let (_, r) = vcs_device::layer().registry.resource_at(b.address)?;
                let end = (b.address + b.bytes().clamp(1, TABLE_VIEW_BYTES)).min(r.span.end);
                (end > b.address).then(|| vcs_mem::Span::new(b.address, end))
            }
            _ => None,
        })
        .collect()
}

/// Where the translated shaders of the pipelines looked at are saved (the run folder's
/// `shaders`, set when the device starts; never in the repository).
pub static SHADER_DIR: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

impl HostObjects for TitleObjects {
    fn buffer_at(&self, at: u64) -> Option<vcs_mem::Span> {
        table_buffers_from(at, 1).into_iter().next()
    }

    fn writable(&self, at: u64) {
        if let Some(desc) = &self.desc {
            desc.writable(at);
        }
    }
    fn table_spans(&self, args: &[(u32, vcs_gpu_front::stream::RootValue)]) -> Vec<vcs_mem::Span> {
        args.iter()
            .filter_map(|(_, v)| match v {
                vcs_gpu_front::stream::RootValue::Table(h) => Some(*h),
                _ => None,
            })
            .flat_map(table_buffers)
            .collect()
    }
    fn table_bytes(&self, args: &[(u32, vcs_gpu_front::stream::RootValue)]) -> Vec<(String, u64, u64)> {
        let Some(desc) = &self.desc else { return Vec::new() };
        args.iter()
            .filter_map(|(slot, v)| match v {
                vcs_gpu_front::stream::RootValue::Table(h) => Some((*slot, *h)),
                _ => None,
            })
            .flat_map(|(slot, h)| desc.table_bytes(h, 8).into_iter().map(move |(what, a, n)| (format!("root slot {slot}, {what}"), a, n)))
            .collect()
    }
    fn describe(&self, pipeline: PipelineId, args: &[(u32, vcs_gpu_front::stream::RootValue)], why: &'static str) {
        use vcs_gpu_front::stream::RootValue;
        let d = vcs_res::describe_of(pipeline.0);
        let stages: Vec<String> = d.as_ref().map(|d| d.stages.iter().map(|(stage, hash, dxil, used)| format!("{stage} {hash} ({} bytes of DXIL), uses {used}", dxil.len())).collect()).unwrap_or_default();
        tracing::info!(
            pipeline = pipeline.0,
            state = d.as_ref().map_or("unknown", |d| d.state.as_str()),
            ?stages,
            ?args,
            "{why}: its pipeline as the host made it (blend, sample mask, rasterizer, depth, ..., targets; the stages' uses) and its root arguments"
        );
        if let (Some(d), Some(dir)) = (&d, SHADER_DIR.get()) {
            let _ = std::fs::create_dir_all(dir);
            for (stage, hash, dxil, _) in &d.stages {
                let path = dir.join(format!("pipeline-{}-{stage}-{hash}.dxil", pipeline.0));
                if let Err(e) = std::fs::write(&path, dxil) {
                    tracing::warn!(%e, path = %path.display(), "a translated shader not saved");
                }
            }
        }
        if let Some(desc) = &self.desc {
            for (slot, v) in args {
                if let RootValue::Table(handle) = v {
                    for line in desc.describe_table(*handle, 8) {
                        tracing::info!(pipeline = pipeline.0, slot, "table slot: {line}");
                    }
                }
            }
        }
    }

    fn pipeline(&self, id: PipelineId) -> Result<HostPipeline, Skip> {
        let l = match vcs_res::host_binding_of(id.0) {
            vcs_res::HostAsk::Ready(l) => l,
            vcs_res::HostAsk::Building => return Err(Skip::Missing("host pipeline (being made)")),
            vcs_res::HostAsk::Unknown => return Err(Skip::Missing("pipeline (unknown to the resource side)")),
            vcs_res::HostAsk::LeftOut(_) => return Err(Skip::Unsupported("a pipeline left out on purpose")),
            vcs_res::HostAsk::Refused => {
                return Err(Skip::Unsupported("a pipeline with no host pipeline (not translated, or refused)"));
            }
        };
        let key = windows::core::Interface::as_raw(&l.pso) as usize;
        let mut bindings = self.bindings.lock().unwrap_or_else(PoisonError::into_inner);
        let binding = match bindings.get(&id.0) {
            Some((k, b)) if *k == key => Arc::clone(b),
            _ => {
                let b = Arc::new(binding_of(&l));
                bindings.insert(id.0, (key, Arc::clone(&b)));
                b
            }
        };
        Ok(HostPipeline {
            pso: l.pso,
            root: Some((l.root, binding)),
        })
    }
    fn root_signature(&self, _: RootSigId) -> Option<ID3D12RootSignature> {
        // Every title pipeline is translated: its host root signature is its own.
        None
    }
    fn command_signature(&self, _: SignatureId) -> Option<ID3D12CommandSignature> {
        None
    }
    fn locate(&self, addr: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        self.card.as_ref()?.locate_title(addr, len)
    }
    fn gpu_address(&self, addr: u64) -> Option<u64> {
        self.card.as_ref()?.gpu_address(addr)
    }
    fn table(&self, _: Bind, _: u32, _: u64) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        None
    }
    fn table_offset(&self, handle: u64) -> Result<u32, Skip> {
        self.desc
            .as_ref()
            .ok_or(Skip::Missing("the title's view heap on the host"))?
            .table_offset(handle)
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
