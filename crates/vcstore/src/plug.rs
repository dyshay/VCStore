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
//! `vcs-desc` places on the host's heap at their own index, and tables outside the part
//! the host mirrors so, and one-view tables for root views, made in the host heap's ring
//! ([`crate::descs`]); host command signatures, made on first use from the signature the
//! title made through the device layer (`vcs_gpu_front::indirect::HostSignatures`: those
//! whose arguments the host cannot express are refused by reason, counted in the run's
//! 5-second line). Each work that needs something missing is skipped and counted by
//! reason (`vcs_gpu_front::EncodeStats`, in the run's 5-second line).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use vcs_gpu_back::backend::Inbox;
use vcs_gpu_back::card::CardShared;
use vcs_gpu_back::directory::DirectoryBinding;
use vcs_gpu_back::d3d12::{D3d12Host, D3d12List, D3d12Rec};
use vcs_gpu_back::pacing::Pacing;
use vcs_gpu_back::record::EncodeWork;
use vcs_gpu_back::{Encoder, MemUse};
use vcs_gpu_front::binding::{
    Binding, RootView, StageBinding, TableAsk, TablePick, TableSpan, UserWord, ViewKind, ViewUse, Word,
};
use vcs_gpu_front::d3d12::{D3d12Commands, HostObjects, HostPipeline};
use vcs_gpu_front::encode::TableWrite;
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
            device: ctx.map(|c| c.host.device().clone()),
            mem: ctx.map(|c| Arc::clone(&c.mem)),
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
    /// The title memory of every buffer view of the direct region, cut to the resources
    /// holding them, with the versions it was made at (`desc`'s list, the registry's).
    heap_buffers: Mutex<Option<HeapBuffers>>,
    /// `mem`, asked which parts of those buffers it maps.
    mem: Option<Arc<SharedMem>>,
    /// The host device command signatures are made on.
    device: Option<windows::Win32::Graphics::Direct3D12::ID3D12Device>,
    /// The host's command signatures, by the title's.
    signatures: vcs_gpu_front::indirect::HostSignatures<ID3D12CommandSignature>,
}

/// The host signature of the title's signature `id`, from the signatures the device layer
/// learnt (`objects`), made by `make` the first time.
fn host_signature<T: Clone>(
    objects: &impl vcs_gpu_front::Objects,
    table: &vcs_gpu_front::indirect::HostSignatures<T>,
    id: SignatureId,
    make: impl FnOnce(&[vcs_gpu_front::indirect::HostArgument], u32) -> Option<T>,
) -> Result<(T, vcs_gpu_front::Signature), Skip> {
    table.get(id, || objects.signature(id), make)
}

/// [`TitleObjects`]' heap buffers: `desc`'s version, the registry's, the spans.
type HeapBuffers = (u64, u64, Arc<Vec<vcs_mem::Span>>);

/// Where a translated pipeline takes the title's root arguments, from the resource side's
/// layout of its root signature, with the directory of title memory by address where the
/// card keeps one (`vcs_gpu_back::directory`; without it, works that need it are skipped).
/// The table of strides (`vcs_gpu_back::tables`) is bound where the card keeps one, at
/// `strides`.
#[must_use]
pub fn binding_of(l: &vcs_res::HostLayout, memory: Option<DirectoryBinding>, strides: Option<u64>) -> Binding {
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
            WordKind::ViewAddress { high } => Word::ViewAddress { high },
            WordKind::ViewBias => Word::ViewBias,
            WordKind::Zero => Word::Zero,
            WordKind::MemoryBase => memory.map_or(Word::Unsupported(vcs_res::OWN_MEMORY_DIRECTORY), |m| Word::Fixed(m.base)),
            WordKind::GroupOffset { axis } => Word::GroupOffset { axis },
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
            Some(what @ vcs_res::OWN_MEMORY_DIRECTORY) => memory.map_or(ViewUse::Unsupported(what), |m| ViewUse::Ours(m.directory)),
            Some(what @ vcs_res::OWN_MEMORY_FAULTS) => memory.map_or(ViewUse::Unsupported(what), |m| ViewUse::Ours(m.faults)),
            Some(what @ (vcs_res::OWN_STRIDES | vcs_res::OWN_TABLE_STRIDES)) => strides.map_or(ViewUse::Unsupported(what), ViewUse::Ours),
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
                tables: s
                    .tables
                    .iter()
                    .map(|t| TableSpan { slot: u32::from(t.slot), entries: t.entries, exact: t.exact })
                    .collect(),
                picks: s
                    .picks
                    .iter()
                    .map(|p| TablePick {
                        slot: u32::from(p.table_slot),
                        constant_slot: u32::from(p.constant_slot),
                        constant_dword: p.constant_dword,
                        byte_offset: p.byte_offset,
                        shift: p.shift,
                    })
                    .collect(),
            })
            .collect(),
        rects: l.rects,
        mesh: l.mesh,
        whole_heap: l.stages.iter().flat_map(|s| s.srvs.iter()).any(|v| v.own == Some(vcs_res::OWN_STRIDES)),
        by_address: l.stages.iter().flat_map(|s| s.srvs.iter()).any(|v| v.own == Some(vcs_res::OWN_MEMORY_DIRECTORY)),
        name: l.name.clone(),
    }
}

/// Slots of a descriptor table whose buffer views a work is taken to read (the table's
/// length is the translation's; this many cover what the title's tables hold).
const TABLE_SLOTS: u64 = 32;
/// The most slots of one table read for a work's buffer views (a bound on the read of
/// title memory per work; tables are far shorter).
const TABLE_SLOTS_MOST: u32 = 4096;
/// Bytes of a buffer view of the whole heap taken as read at most ([`heap_spans`]).
const TABLE_VIEW_BYTES: u64 = 16 << 20;
/// Bytes of a written view no title resource holds taken at most: a host view shows no
/// more ([`written_view`]).
const ADDRESS_VIEW_MOST: u64 = 4 << 30;

/// The title memory the buffer views of the descriptor table at `handle` show, as the
/// title's heap holds them now (read from title memory: the table may have been written
/// after `desc`'s last check), each cut to the title resource that holds it (none: not
/// taken). Images are the textures' host copies; nulls and invalid slots show nothing.
fn table_buffers(handle: u64) -> Vec<vcs_mem::Span> {
    table_buffers_from(handle, TABLE_SLOTS)
}

/// [`table_buffers`] of `slots` slots from `handle`.
///
/// A view a work **reads** is taken whole, to the end of the resource holding it: a
/// program reads a record wherever its view holds it, and one past the first
/// [`TABLE_VIEW_BYTES`] of a larger view was never brought to the card for the work
/// (`mem` copies only what is not fresh there, whatever is declared). The views it
/// **writes** through are [`written_view`]'s.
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
                let end = b.address.saturating_add(b.bytes().max(1)).min(r.span.end);
                (end > b.address).then(|| vcs_mem::Span::new(b.address, end))
            }
            _ => None,
        })
        .collect()
}

/// The buffer view in the slot of the title's view heap at title address `at`, as the
/// heap holds it now: its address and bytes. `None` for an image, a null or an invalid
/// slot, or a slot that cannot be read.
fn buffer_view_at(at: u64) -> Option<(u64, u64)> {
    use vcs_mem::TitleMemory;
    let mut raw = [0u8; 32];
    let none = vcs_mem::PhysSpan::new(vcs_mem::Backing::Pages, vcs_mem::Span::new(0, 0));
    vcs_mem::win::ProcessTitle.read(at, none, &mut raw).ok()?;
    match vcs_desc::decode_view(vcs_desc::decode::view_words(&raw)) {
        Ok(vcs_desc::View::Buffer(b)) if b.address != 0 => Some((b.address, b.bytes())),
        _ => None,
    }
}

/// A buffer view of `bytes` at `address` a program writes through, as it is declared:
/// whole, because the program may store anywhere in it and a store that is not declared
/// never lands in title memory (the card side brings back only the 64 KiB pieces that
/// changed of a large write: `vcs_gpu_back::card`).
///
/// - Within the title resource that holds its address (`resource`): to the view's end,
///   or the resource's if the view's record count runs past it.
/// - In no title resource (a view the title made over memory it placed no resource the
///   registry knows at): by its address range, as far as `mem` maps it without a gap
///   from `address` (`mapped`: the mapped parts of a span, in order; asked only then),
///   and [`ADDRESS_VIEW_MOST`] at most. What lies past a gap is not the view's: a
///   descriptor's record count may run past what the title mapped for it.
fn written_view(address: u64, bytes: u64, resource: Option<vcs_mem::Span>, mapped: &mut dyn FnMut(vcs_mem::Span) -> Vec<vcs_mem::Span>) -> TableWrite {
    if let Some(r) = resource {
        let end = address.saturating_add(bytes.max(1)).min(r.end);
        return TableWrite { span: (end > address).then(|| vcs_mem::Span::new(address, end)), view: end.saturating_sub(address), by_address: false };
    }
    let view = bytes.min(ADDRESS_VIEW_MOST);
    let want = vcs_mem::Span::new(address, address.saturating_add(view));
    let mut end = address;
    for p in mapped(want) {
        if p.start > end {
            break;
        }
        end = end.max(p.end.min(want.end));
    }
    TableWrite { span: (end > address).then(|| vcs_mem::Span::new(address, end)), view, by_address: true }
}

/// The title memory of the buffer views `list` (address, bytes) as a work may read it:
/// each cut to the title resource that holds its start (none, or no bytes: left out) and
/// to [`TABLE_VIEW_BYTES`], joined where they touch, then cut to the parts `mem` maps
/// (`parts`: the mapped parts of a span, in order). `mem` refuses a submission that names
/// memory it does not map, and a resource's span may hold bytes it does not map (a
/// placed resource over part of a heap, a released allocation).
fn heap_spans(list: &[(u64, u64)], resource_at: impl Fn(u64) -> Option<vcs_mem::Span>, parts: &mut dyn FnMut(vcs_mem::Span) -> Vec<vcs_mem::Span>) -> Vec<vcs_mem::Span> {
    heap_parts(&heap_joined(list, resource_at), parts)
}

/// [`heap_spans`]' spans before `mem` is asked: each view cut to its resource, sorted and
/// joined.
fn heap_joined(list: &[(u64, u64)], resource_at: impl Fn(u64) -> Option<vcs_mem::Span>) -> Vec<vcs_mem::Span> {
    let mut spans: Vec<vcs_mem::Span> = list
        .iter()
        .filter(|&&(a, bytes)| a != 0 && bytes != 0)
        .filter_map(|&(a, bytes)| {
            let r = resource_at(a)?;
            let end = (a + bytes.min(TABLE_VIEW_BYTES)).min(r.end);
            (end > a).then(|| vcs_mem::Span::new(a, end))
        })
        .collect();
    spans.sort_unstable_by_key(|s| (s.start, s.end));
    let mut joined: Vec<vcs_mem::Span> = Vec::with_capacity(spans.len());
    for s in spans {
        match joined.last_mut() {
            Some(l) if s.start <= l.end => l.end = l.end.max(s.end),
            _ => joined.push(s),
        }
    }
    joined
}

/// [`heap_spans`]' answer from the joined spans and `mem`'s mapped parts of each.
fn heap_parts(joined: &[vcs_mem::Span], parts: &mut dyn FnMut(vcs_mem::Span) -> Vec<vcs_mem::Span>) -> Vec<vcs_mem::Span> {
    let mut out: Vec<vcs_mem::Span> = Vec::with_capacity(joined.len());
    for &s in joined {
        for p in parts(s) {
            let p = vcs_mem::Span::new(p.start.max(s.start), p.end.min(s.end));
            if p.is_empty() {
                continue;
            }
            match out.last_mut() {
                Some(l) if l.end == p.start => l.end = p.end,
                _ => out.push(p),
            }
        }
    }
    out
}

impl TitleObjects {
    /// The host pipeline of the title's pipeline `id`, made under the list's sample mask
    /// `mask` (`None`: the list set none), with the layout of its root signature.
    fn pipeline_for(&self, id: PipelineId, mask: Option<u32>) -> Result<HostPipeline, Skip> {
        let l = match vcs_res::host_binding_of_masked(id.0, mask) {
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
                let card = self.card.as_ref();
                let b = Arc::new(binding_of(&l, card.and_then(|c| c.directory()), card.and_then(|c| c.strides_address())));
                bindings.insert(id.0, (key, Arc::clone(&b)));
                b
            }
        };
        Ok(HostPipeline {
            pso: l.pso,
            root: Some((l.root, binding)),
        })
    }
}

impl HostObjects for TitleObjects {
    fn heap_buffers(&self) -> Option<Arc<Vec<vcs_mem::Span>>> {
        let desc = self.desc.as_ref()?;
        let registry = &vcs_device::layer().registry;
        let (version, generation) = (desc.direct_buffers_version(), registry.generation());
        let mem = self.mem.as_ref()?;
        let mut cached = self.heap_buffers.lock().unwrap_or_else(PoisonError::into_inner);
        // Kept until the heap's buffer views or the registry's resources change. Not asked
        // of `mem` again at each use (that held its lock against the submitting thread for
        // every such work): a part it unmaps meanwhile is cut out by the bridge.
        if let Some((v, g, spans)) = cached.as_ref()
            && (*v, *g) == (version, generation)
        {
            return Some(Arc::clone(spans));
        }
        let (version, list) = desc.direct_buffers();
        // With `VCSTORE_LANDER_NO_WAIT` (`vcs_mem::shared::lander_no_wait`): the views are
        // cut to their resources before `mem` is asked, and `mem` is asked span by span,
        // letting its lock go to waiting callers between two spans (`SharedMem::with_each`):
        // in one hold, this question held it up to 49 ms with the lander waiting.
        if vcs_mem::shared::lander_no_wait() {
            let joined = heap_joined(&list, |a| {
                use vcs_gpu_front::Objects;
                registry.resource_at(a).map(|(_, r)| r.span)
            });
            // A `mem` that keeps no address space refuses nothing as unmapped.
            let mut answers = mem.with_each(&joined, |m, &s| m.mapped_parts(s).unwrap_or_else(|| vec![s])).into_iter();
            let spans = Arc::new(heap_parts(&joined, &mut |_| answers.next().unwrap_or_default()));
            *cached = Some((version, generation, Arc::clone(&spans)));
            return Some(spans);
        }
        // One hold of `mem` for every question.
        let spans = Arc::new(mem.with(|m| {
            heap_spans(
                &list,
                |a| {
                    use vcs_gpu_front::Objects;
                    registry.resource_at(a).map(|(_, r)| r.span)
                },
                // A `mem` that keeps no address space refuses nothing as unmapped.
                &mut |s| m.mapped_parts(s).unwrap_or_else(|| vec![s]),
            )
        }));
        *cached = Some((version, generation, Arc::clone(&spans)));
        Some(spans)
    }

    fn written_view(&self, at: u64) -> Option<TableWrite> {
        use vcs_gpu_front::Objects;
        let (address, bytes) = buffer_view_at(at)?;
        let resource = vcs_device::layer().registry.resource_at(address).map(|(_, r)| r.span);
        // A `mem` that keeps no address space refuses nothing as unmapped.
        let mut mapped = |s| self.mem.as_ref().and_then(|m| m.with(|m| m.mapped_parts(s))).unwrap_or_else(|| vec![s]);
        Some(written_view(address, bytes, resource, &mut mapped))
    }

    fn writable(&self, at: u64) {
        if let Some(desc) = &self.desc {
            desc.writable(at);
        }
    }
    fn table_buffers(&self, handle: u64, entries: u32) -> Vec<vcs_mem::Span> {
        table_buffers_from(handle, u64::from(entries.min(TABLE_SLOTS_MOST)))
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
    fn pipeline(&self, id: PipelineId) -> Result<HostPipeline, Skip> {
        self.pipeline_for(id, None)
    }
    fn pipeline_with_mask(&self, id: PipelineId, mask: Option<u32>) -> Result<HostPipeline, Skip> {
        self.pipeline_for(id, mask)
    }
    fn root_signature(&self, _: RootSigId) -> Option<ID3D12RootSignature> {
        // Every title pipeline is translated: its host root signature is its own.
        None
    }
    fn command_signature(&self, id: SignatureId) -> Result<(ID3D12CommandSignature, vcs_gpu_front::Signature), Skip> {
        let device = self.device.as_ref().ok_or(Skip::Missing("host device"))?;
        host_signature(&*vcs_device::layer().registry, &self.signatures, id, |args, stride| {
            vcs_gpu_front::d3d12::make_command_signature(device, args, stride)
        })
    }
    fn console_signature(&self, id: SignatureId) -> Option<vcs_gpu_front::Signature> {
        use vcs_gpu_front::Objects;
        vcs_device::layer().registry.signature(id)
    }
    fn read_title(&self, addr: u64, out: &mut [u8]) -> bool {
        use vcs_mem::TitleMemory;
        let none = vcs_mem::PhysSpan::new(vcs_mem::Backing::Pages, vcs_mem::Span::new(0, 0));
        vcs_mem::win::ProcessTitle.read(addr, none, out).is_ok()
    }
    fn pipeline_stages(&self, id: PipelineId) -> Option<String> {
        vcs_res::pipeline_stages(id.0)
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
    fn table_offset(&self, handle: u64, ask: &TableAsk, held: &mut Vec<u64>) -> Result<u32, Skip> {
        self.desc
            .as_ref()
            .ok_or(Skip::Missing("the title's view heap on the host"))?
            .table_offset(handle, ask, held)
    }
    fn root_table(&self, kind: ViewKind, address: u64, biased: bool, held: &mut Vec<u64>) -> Result<D3D12_GPU_DESCRIPTOR_HANDLE, Skip> {
        let desc = self
            .desc
            .as_ref()
            .ok_or(Skip::Missing("a one-view table for a root view (the title's view heap on the host)"))?;
        match kind {
            ViewKind::Srv | ViewKind::Uav => desc.root_table(kind == ViewKind::Uav, address, biased, held),
            ViewKind::Cbv => Err(Skip::Unsupported("a constant buffer as a one-view table")),
        }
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

#[cfg(test)]
mod tests {
    use vcs_gpu_front::indirect::{HostArgument, HostSignatures, NEVER_MADE};
    use vcs_gpu_front::{Argument, Signature, SignatureId, Skip};

    /// A signature the title made through the device (registered at creation) reaches
    /// the host when an indirect execution names it: before, the host side had no
    /// command signature at all and every indirect execution was skipped.
    #[test]
    fn a_signature_the_title_made_reaches_the_host() {
        let registry = vcs_device::registry::Registry::new();
        let draw = registry.add_signature(0x1000, Signature { stride: 20, args: vec![Argument::DrawIndexed] });
        let padded = registry.add_signature(
            0x2000,
            Signature { stride: 32, args: vec![Argument::DispatchX, Argument::BreakBatch, Argument::Padding { bytes: 12 }] },
        );
        let rooted = registry.add_signature(
            0x3000,
            Signature { stride: 24, args: vec![Argument::Constant { root: 2, offset: 0, count: 1 }, Argument::DrawIndexed] },
        );
        let table = HostSignatures::<u32>::default();
        let made = std::cell::RefCell::new(Vec::new());
        let make = |args: &[HostArgument], stride: u32| {
            let mut m = made.borrow_mut();
            m.push((args.to_vec(), stride));
            Some(m.len() as u32)
        };
        assert_eq!(super::host_signature(&registry, &table, draw, make).map(|r| r.0), Ok(1));
        assert_eq!(super::host_signature(&registry, &table, padded, make).map(|r| r.0), Ok(2));
        // Made once: the second use takes the first one.
        assert_eq!(super::host_signature(&registry, &table, draw, make).map(|r| r.0), Ok(1));
        assert_eq!(*made.borrow(), vec![(vec![HostArgument::DrawIndexed], 20), (vec![HostArgument::Dispatch], 32)]);
        // Root constants would land in the translated root signature's parameters.
        assert!(matches!(super::host_signature(&registry, &table, rooted, make), Err(Skip::Unsupported(_))));
        // A signature the device never saw is told apart from one the host refused.
        assert_eq!(super::host_signature(&registry, &table, SignatureId(999_999), make).map(|r| r.0), Err(NEVER_MADE));
        assert_eq!(made.borrow().len(), 2);
    }

    /// Translated shaders clamp a sampler index they compute to the sampler heap's guard
    /// (`vcs_desc::HostHeaps::clamps`), laid out on a heap of every host's size; the
    /// encoder binds its own sampler heap: it must hold every slot up to that guard.
    #[test]
    fn the_encoders_sampler_heap_holds_the_translators_sampler_bound() {
        let guard = vcs_desc::SamplerLayout::default().guard();
        assert!(vcs_gpu_front::d3d12::OWN_SAMPLERS > guard);
        assert_eq!(vcs_gpu_front::d3d12::OWN_SAMPLERS, vcs_desc::HOST_SAMPLERS);
    }

    /// A view a program writes through is declared whole: one of 174 MiB to its end (it
    /// was cut at 16 MiB, and what the card wrote past that never landed), one whose
    /// record count runs past its resource to the resource's end.
    #[test]
    fn a_written_view_is_declared_whole() {
        use vcs_mem::Span;
        let r = Span::new(0x1000_0000, 0x1000_0000 + (200 << 20));
        let mut never = |_| -> Vec<Span> { panic!("mem is asked only for a view in no resource") };
        let small = super::written_view(r.start + 0x100, 0x1000, Some(r), &mut never);
        assert_eq!((small.span, small.undeclared()), (Some(Span::new(r.start + 0x100, r.start + 0x1100)), 0));
        let large = super::written_view(r.start + 0x1_0000, 174 << 20, Some(r), &mut never);
        assert_eq!(large.span, Some(Span::new(r.start + 0x1_0000, r.start + 0x1_0000 + (174 << 20))));
        assert_eq!((large.view, large.undeclared(), large.by_address), (174 << 20, 0, false));
        let past = super::written_view(r.end - 0x800, 0x1000, Some(r), &mut never);
        assert_eq!((past.span, past.undeclared()), (Some(Span::new(r.end - 0x800, r.end)), 0));
    }

    /// A written view in no title resource is declared by its address range (it was not
    /// taken at all): what `mem` maps from its address on, up to the first gap; none of
    /// it when its address is not title memory, which is counted as left out.
    #[test]
    fn a_written_view_in_no_resource_is_declared_by_its_address_range() {
        use vcs_mem::Span;
        // `mem` maps two runs, with a gap between them.
        let runs = [Span::new(0x7000_0000, 0x7000_3000), Span::new(0x7000_3000, 0x7000_5000), Span::new(0x7000_8000, 0x7001_0000)];
        let mut mapped = |s: Span| -> Vec<Span> { runs.iter().filter_map(|r| r.intersect(s)).collect() };
        // Within what is mapped: all of it, across two mappings that touch.
        let whole = super::written_view(0x7000_1000, 0x3800, None, &mut mapped);
        assert_eq!((whole.span, whole.by_address, whole.undeclared()), (Some(Span::new(0x7000_1000, 0x7000_4800)), true, 0));
        // Its record count runs over a gap: up to the gap.
        let cut = super::written_view(0x7000_1000, 0x1_0000, None, &mut mapped);
        assert_eq!((cut.span, cut.undeclared()), (Some(Span::new(0x7000_1000, 0x7000_5000)), 0x1_0000 - 0x4000));
        // Not title memory at its address: nothing to declare.
        let lone = super::written_view(0x7000_6000, 0x4000, None, &mut mapped);
        assert_eq!((lone.span, lone.by_address, lone.undeclared()), (None, true, 0x4000));
        // A descriptor of no sensible length names no more than a host view shows.
        let mut all = |s: Span| vec![s];
        let huge = super::written_view(0x7000_0000, u64::MAX, None, &mut all);
        assert_eq!(huge.span.map(vcs_mem::Span::len), Some(super::ADDRESS_VIEW_MOST));
    }

    /// What a work that picks buffers from the whole heap is taken to read: each buffer
    /// view cut to the resource holding it (none: left out), joined where they touch.
    #[test]
    fn heap_buffers_are_cut_to_their_resources_and_joined() {
        use vcs_mem::Span;
        let resources = [Span::new(0x1000, 0x2000), Span::new(0x2000, 0x2400), Span::new(0x8000, 0x9000)];
        let at = |a: u64| resources.iter().copied().find(|r| (r.start..r.end).contains(&a));
        let list = [
            (0x1800, 0x1000), // runs past its resource: cut at 0x2000
            (0x2000, 0x100),  // touches the first: joined
            (0x1000, 0x10),   // inside the first
            (0x8100, 0x100),
            (0x5000, 0x100), // no resource: left out
            (0, 0x100),      // a null address: left out
        ];
        let mut all = |s| vec![s];
        assert_eq!(
            super::heap_spans(&list, at, &mut all),
            [Span::new(0x1000, 0x1010), Span::new(0x1800, 0x2100), Span::new(0x8100, 0x8200)]
        );
    }

    /// A whole-heap work's views over memory `mem` does not map, and of no bytes, name
    /// nothing `mem` would refuse: only mapped parts are kept, a zero-length view is
    /// dropped (it was one byte before).
    #[test]
    fn heap_buffers_keep_only_what_mem_maps() {
        use vcs_mem::Span;
        let resource = Span::new(0x10_0000, 0x20_0000);
        let at = |a: u64| (resource.start..resource.end).contains(&a).then_some(resource);
        // `mem` maps the resource but for two holes (a 2-byte one, as in the run, and a
        // 4 KiB one).
        let holes = [Span::new(0x10_fa14, 0x10_fa16), Span::new(0x18_0000, 0x18_1000)];
        let mapped = |s: Span| holes.iter().all(|h| h.end <= s.start || s.end <= h.start);
        let mut parts = |s: Span| {
            let mut out = Vec::new();
            let mut at = s.start;
            for h in holes.iter().filter(|h| !mapped(s) && h.start < s.end && h.end > s.start) {
                out.push(Span::new(at, h.start.max(at)));
                at = h.end;
            }
            out.push(Span::new(at, s.end));
            out
        };
        let list = [
            (0x10_0000, 0x1_0000),  // over the small hole
            (0x10_8000, 0x10_0000), // over both, past the resource's end
            (0x11_0000, 0),         // no bytes: dropped
            (0x1f_fff0, 0),         // no bytes at the resource's end: dropped
        ];
        let spans = super::heap_spans(&list, at, &mut parts);
        assert_eq!(
            spans,
            [Span::new(0x10_0000, 0x10_fa14), Span::new(0x10_fa16, 0x18_0000), Span::new(0x18_1000, 0x20_0000)]
        );
        assert!(spans.iter().all(|&s| mapped(s)));
    }
}
