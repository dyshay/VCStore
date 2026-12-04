// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/pipeline.rs at 3126bff1, adapted for VCStore.
//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute), then the
//! rest of the graphics state; streams carry it as subobjects of the
//! standard types and the console's own.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex or mesh plus pixel pipelines and compute pipelines
//! get host pipelines; tessellation and geometry stages keep their
//! containers only.
//!
//! **The packet.** Every console pipeline object holds, right after its
//! header (offset 0x10), the 8-dword command packet that sets it. The
//! title's inlined code reads it whatever the command-list limits: setting a
//! pipeline copies all 8 dwords into the list's pipeline shadow before the
//! limit check, the root-argument writers read the shadow's geometry and
//! tessellation bits, compute dispatches read the wave32 bit, and the title
//! may copy the packet into its own bundles and indirect records. The
//! runtime that makes the pipeline chooses the packet; ours is [`packet`].
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::format::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::roles::Role>,
    /// A pixel program's part in a mirror's view ([`crate::mirror`]).
    #[cfg(windows)]
    pub(crate) mirror: Option<crate::roles::Part>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// A pixel shader translated for draws under the console's sample mask
    /// ([`Shader::masked`]).
    #[cfg(windows)]
    masked: bool,
    #[cfg(windows)]
    masked_twin: OnceLock<Arc<Shader>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute").then(|| crate::roles::role(bytes)).flatten(),
                #[cfg(windows)]
                mirror: (stage == "pixel").then(|| crate::roles::part(bytes)).flatten(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                masked: false,
                #[cfg(windows)]
                masked_twin: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: vcs_shader::emit::HostShader,
    /// Oversized mesh templates are linked to a pixel signature at PSO creation.
    mesh_requires_link: bool,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<vcs_shader::UsedResource>,
    pub(crate) tables: crate::tables::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it can store anywhere a later command may read, textures
    /// included ([`writes`]).
    pub(crate) writes: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                // Time spent here is part of a slow pipeline's time
                // (`slow-pipelines.txt`); this tells it from the driver's.
                let began = std::time::Instant::now();
                let done = translate(&self.container, self.masked);
                let ms = began.elapsed().as_millis() as u64;
                // `VCSTORE_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VCSTORE_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                if let Ok(t) = &done
                    && t.host.root_uavs.contains(&vcs_shader::emit::SLOT_PAIR_MISSES)
                {
                    crate::pairmiss::name(&self.container, &self.hash);
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        ms,
                        "shader translated"
                    ),
                    Err(e) => {
                        refused::untranslated(&self.hash);
                        tracing::warn!(
                            stage = self.stage,
                            hash = %self.hash,
                            error = %e,
                            ms,
                            "shader does not translate; its pipelines' draws are dropped"
                        )
                    }
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// This pixel shader as translated for draws under the console's sample
    /// mask (`vcs_shader::emit::with_pixel_mask`): another shader to
    /// pipelines and the pipeline library (its hash ends in "-mask").
    pub(crate) fn masked(&self) -> Arc<Shader> {
        self.masked_twin
            .get_or_init(|| {
                Arc::new(Shader {
                    stage: self.stage,
                    hash: format!("{}-mask", self.hash),
                    container: self.container.clone(),
                    ambient: None,
                    mirror: self.mirror,
                    translated: OnceLock::new(),
                    masked: true,
                    masked_twin: OnceLock::new(),
                })
            })
            .clone()
    }

    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<vcs_shader::NativeProgram>> {
        use vcs_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        vcs_shader::native_programs(part.data).ok()
    }
}

#[cfg(windows)]
fn translate(container: &[u8], masked: bool) -> Result<Translated, String> {
    use vcs_shader::{Container, FourCC, HwStage};
    // The translation depends on the host's facts (a view index past a capped
    // heap, the direct regions): probed and given to the translator once.
    let _ = crate::shader_cache::Settings::current();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => vcs_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = if masked {
        crate::shader_cache::host_shader_masked(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    let (stores, stores_by_address) = store_kinds(&programs);
    let threads = programs.iter().find_map(|p| match &p.io {
        vcs_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let writes = stores || programs.iter().any(writes);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let mut tables = crate::tables::TablePlan::new(&used, &host.root_indexed_views);
    tables.declare(container);
    crate::seam::ray_tracing().note_program(container, &host.ray_queries);
    let mesh_requires_link = host.stage == HwStage::Ms
        && vcs_shader::emit::mesh_link_enabled()
        && vcs_shader::emit::mesh_requires_link(&host.dxil).map_err(|e| e.to_string())?;
    Ok(Translated {
        mesh_requires_link,
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        writes,
        picks: Default::default(),
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VCSTORE_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use vcs_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| vcs_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(vcs_shader::spill::is_spilled))
}

/// `VCSTORE_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VCSTORE_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::seam::frames().current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// `VCSTORE_BVH_BUILDER=1` (ray tracing on) on a card without ray-tracing
/// hardware: with it ([`crate::hwrt::requested`]) the title's builder is ours
/// and its stages never run.
#[cfg(windows)]
pub(crate) fn builder_allowed() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        std::env::var_os("VCSTORE_BVH_BUILDER").is_some_and(|v| v == "1") && !crate::seam::ray_tracing().requested()
    })
}

/// Whether the title's rays find what is there this frame: its structure
/// builder runs, or hardware ray tracing ([`crate::hwrt`])
/// builds the structures. The stand-ins for traced light
/// (`crate::ambient`, `crate::mirror`) stand aside then.
#[cfg(windows)]
pub(crate) fn rays_found() -> bool {
    builder_runs() || crate::seam::ray_tracing().active()
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    if !builder_allowed() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::seam::frames().current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether the programs can store to buffer memory and through raw addresses
/// (`crate::memory`). Empty programs are conservative for both answers.
#[cfg(windows)]
fn store_kinds(programs: &[vcs_shader::NativeProgram]) -> (bool, bool) {
    if programs.is_empty() {
        return (true, true);
    }
    let mut out = (false, false);
    for program in programs {
        let (stores, stores_by_address) = classify_stores(program);
        out = (out.0 || stores, out.1 || stores_by_address);
        if out.0 && out.1 {
            break;
        }
    }
    out
}

/// Classifies a console program's store capabilities in a single decode
/// pass, returning `(stores, stores_by_address)`.
///
/// `stores`: the program can store to buffer memory (buffer, typed-buffer,
/// scalar-memory, flat or global store or atomic, or undecodable code).
/// Stores to textures and scratch do not count.
///
/// `stores_by_address`: the program can store through raw addresses (flat
/// or global store or atomic, or undecodable code).
#[cfg(windows)]
fn classify_stores(program: &vcs_shader::NativeProgram) -> (bool, bool) {
    use vcs_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true);
    };
    let mut out = (false, false);
    for instruction in code {
        let name = instruction.name();
        match instruction.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => {
                if name.is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                }) {
                    out.0 = true;
                    if matches!(instruction.encoding, Encoding::Flat | Encoding::Global) {
                        out.1 = true;
                    }
                }
            }
            Encoding::Sop1 => {
                if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                    out.0 = true;
                }
            }
            _ => {}
        }
        if out.0 && out.1 {
            break;
        }
    }
    out
}

/// Whether a console program can store to a texture (an image store or
/// atomic), or code that does not decode: with [`stores`], whether a later
/// command may read what it wrote.
#[cfg(windows)]
fn writes(program: &vcs_shader::NativeProgram) -> bool {
    use vcs_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        i.encoding == Encoding::Mimg && i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// The host pipelines whose state carries a sample mask the list set
    /// ([`host_binding_of_masked`]), by mask: D3D12 takes the sample mask with
    /// the pipeline, so each mask the title draws under has its own. Empty
    /// until a list draws under one other than the state's own.
    #[cfg(windows)]
    masks: Mutex<HashMap<u32, Arc<make::Pending>>>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// Process-local creation ID for correlating a trace across pointer reuse.
    #[cfg(windows)]
    trace_creation: u64,
    /// The pipeline it was derived from, held while it lives (null: none).
    source: This,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

impl Drop for Pipeline {
    fn drop(&mut self) {
        let me = std::ptr::from_ref(self) as usize;
        let mut serials = serials();
        if serials.get(&self.packet[5]) == Some(&me) {
            serials.remove(&self.packet[5]);
        }
        drop(serials);
        if !self.source.is_null() {
            release(self.source);
        }
    }
}

/// The live pipelines by the serial their packet carries (dword 5), which
/// is how a list's stream names them.
fn serials() -> std::sync::MutexGuard<'static, HashMap<u32, usize>> {
    static SERIALS: OnceLock<Mutex<HashMap<u32, usize>>> = OnceLock::new();
    SERIALS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// The host pipeline of the title pipeline whose packet carries `serial`,
/// and the root signature it was made under (one of ours, which its
/// translated shaders' bindings define, not the title's): `None` while it is
/// being made, when it cannot be made, or for a serial no live pipeline
/// has. The first ask queues it on the pipeline workers; this never waits
/// for a compile, so a recording thread may ask for every work.
#[cfg(windows)]
#[must_use]
pub fn host_pipeline_of(
    serial: u32,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12PipelineState, windows::Win32::Graphics::Direct3D12::ID3D12RootSignature)> {
    let this = {
        let serials = serials();
        let this = *serials.get(&serial)? as This;
        // Held under the lock: the pipeline cannot be freed meanwhile (its
        // drop takes the lock to leave the map).
        object::add_ref_alive(this).then_some(this)?
    };
    let made = make::made_or_start(&pipeline(this).host).map(|h| (h.pso.clone(), h.root.clone()));
    release(this);
    made
}

/// What [`host_binding_of`] finds for a serial.
#[cfg(windows)]
pub enum HostAsk {
    /// No live pipeline carries the serial.
    Unknown,
    /// Left out on purpose (the reason).
    LeftOut(&'static str),
    /// Being made (its first ask queued it); never waited for here.
    Building,
    /// Its shaders do not translate, or the host refused it.
    Refused,
    Ready(HostLayout),
}

/// One root view of a host pipeline: the title's root parameter (or a slot of the
/// translation's own), the host root parameter, a one-view table rather than a root
/// view, and whether it is bound from the 16 bytes below its address.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub struct LayoutView {
    pub slot: u8,
    pub param: u32,
    pub table: bool,
    pub biased: bool,
    /// One of the translation's own buffers, not the title's: which.
    pub own: Option<&'static str>,
}

/// What a user-data dword of a translated shader holds (`vcs_shader::emit`'s notes).
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordKind {
    /// The dword of the root constants at the slot.
    Constant,
    /// The byte offset of the slot's descriptor table in its heap.
    Table,
    /// A value fixed for every draw.
    Fixed(u32),
    /// The low or high half of the slot's root view address.
    RootAddress { high: bool },
    /// The low or high half of the title address of the buffer view at the dword of the
    /// slot's descriptor table (`vcs_shader::emit::USER_VIEW_ADDRESS`).
    ViewAddress { high: bool },
    /// The bytes the slot's root view starts after the 16-byte boundary below it.
    ViewBias,
    /// Nothing the slot gives: 0.
    Zero,
    /// The view heap slot of the null view before the views of the host's copies of
    /// title memory by address (`vcs_shader::emit::USER_MEMORY_BASE`).
    MemoryBase,
    /// What a compute dispatch adds to the host's group id along dimension `axis`
    /// (`vcs_shader::emit::USER_GROUP_OFFSET`): 0 unless a dispatch is cut.
    GroupOffset { axis: u8 },
    /// A host value the caller must make and cannot yet: what.
    Host(&'static str),
}

/// One user-data dword: where it goes, the title's root parameter and dword in it.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub struct LayoutWord {
    pub index: u32,
    pub slot: u8,
    pub dword: u32,
    pub kind: WordKind,
}

/// What a user-data dword holds.
#[cfg(windows)]
fn word_kind(u: &vcs_shader::emit::UserData) -> WordKind {
    use vcs_shader::RootType;
    use vcs_shader::emit::{
        USER_DISPATCH_THREADS_X, USER_GROUP_OFFSET, USER_MEMORY_BASE, USER_PIXEL_MASK, USER_ROOT_ADDRESS,
        USER_VIEW_ADDRESS, USER_VIEW_BIAS,
    };
    match u.root {
        RootType::Constants => WordKind::Constant,
        RootType::Table => WordKind::Table,
        RootType::Other(k) if k == USER_PIXEL_MASK => WordKind::Fixed(0xf),
        RootType::Other(k) if k == USER_DISPATCH_THREADS_X => WordKind::Fixed(0),
        RootType::Other(k) if k == USER_ROOT_ADDRESS => WordKind::RootAddress { high: false },
        RootType::Other(k) if k == USER_ROOT_ADDRESS + 1 => WordKind::RootAddress { high: true },
        RootType::Other(k) if k == USER_VIEW_BIAS => WordKind::ViewBias,
        RootType::Other(k) if k == USER_MEMORY_BASE => WordKind::MemoryBase,
        RootType::Other(k) if k == USER_GROUP_OFFSET => WordKind::GroupOffset { axis: u.dword.min(2) as u8 },
        RootType::Other(k) if k == USER_VIEW_ADDRESS => WordKind::ViewAddress { high: false },
        RootType::Other(k) if k == USER_VIEW_ADDRESS + 1 => WordKind::ViewAddress { high: true },
        RootType::Other(_) => WordKind::Host("a host value this build does not know"),
        _ => WordKind::Zero,
    }
}

/// One stage of a host pipeline: its user data (host root parameter, dwords, what each
/// dword holds) and its root views.
#[cfg(windows)]
#[derive(Clone, Debug, Default)]
pub struct LayoutStage {
    pub user_data: Option<(u32, u32)>,
    pub words: Vec<LayoutWord>,
    pub cbvs: Vec<LayoutView>,
    pub srvs: Vec<LayoutView>,
    pub uavs: Vec<LayoutView>,
    /// The descriptor-table entries the stage writes through (unordered access): the
    /// title's root parameter of the table and the entry's index in it.
    pub table_uavs: Vec<(u8, u32)>,
    /// How many entries of each view table the stage reads (`crate::tables`).
    pub tables: Vec<crate::tables::TableSpan>,
    /// Entries of a table the stage picks with a root constant: the table's slot, the
    /// constant's slot and dword, and the entry's byte `(constant << shift) + offset`.
    pub picks: Vec<vcs_shader::resource::RootIndexedView>,
}

/// A host pipeline and where its root signature takes the title's root arguments.
#[cfg(windows)]
#[derive(Clone)]
pub struct HostLayout {
    pub pso: windows::Win32::Graphics::Direct3D12::ID3D12PipelineState,
    pub root: windows::Win32::Graphics::Direct3D12::ID3D12RootSignature,
    pub compute: bool,
    pub mesh: bool,
    pub rects: bool,
    pub stages: Vec<LayoutStage>,
    /// Its shaders, for reports.
    pub name: String,
}

/// The host pipeline of the title pipeline whose packet carries `serial`, with the
/// layout of its root signature ([`HostLayout`]), or why there is none now. Like
/// [`host_pipeline_of`], the first ask queues it on the workers and nothing waits.
#[cfg(windows)]
#[must_use]
pub fn host_binding_of(serial: u32) -> HostAsk {
    host_binding_of_masked(serial, None)
}

/// [`host_binding_of`] for a draw whose list set its sample mask to `sample_mask`
/// (`None`: the list set none): the pipeline's state carries that mask, so each mask
/// gets a pipeline of its own ([`pending_for_mask`]).
#[cfg(windows)]
#[must_use]
pub fn host_binding_of_masked(serial: u32, sample_mask: Option<u32>) -> HostAsk {
    let this = {
        let serials = serials();
        let Some(&this) = serials.get(&serial) else {
            return HostAsk::Unknown;
        };
        let this = this as This;
        if !object::add_ref_alive(this) {
            return HostAsk::Unknown;
        }
        this
    };
    let pending = match sample_mask {
        Some(mask) => pending_for_mask(pipeline(this), mask),
        None => Arc::clone(&pipeline(this).host),
    };
    let pending = &pending;
    let ask = if let Some(why) = make::left_out_why(pending) {
        HostAsk::LeftOut(why)
    } else {
        match make::made_or_start(pending) {
            Some(h) => {
                let tabled = host::bounded_root_srvs();
                // Root views: CBVs stay root descriptors; the title's SRVs and UAVs
                // are one-view tables with bounded root views, the translation's own
                // stay descriptors (`host::is_ours`).
                let views = |v: &[host::RootViewBinding], kind: u8| -> Vec<LayoutView> {
                    v.iter()
                        .map(|b| {
                            let own = if kind == 0 { None } else { host::own_name(b.slot, kind == 2) };
                            LayoutView {
                                slot: b.slot,
                                param: b.param,
                                table: kind != 0 && tabled && own.is_none(),
                                biased: b.biased,
                                own,
                            }
                        })
                        .collect()
                };
                HostAsk::Ready(HostLayout {
                    pso: h.pso.clone(),
                    root: h.root.clone(),
                    compute: h.compute,
                    mesh: h.mesh,
                    rects: h.rects,
                    name: h.name.clone(),
                    stages: h
                        .stages
                        .iter()
                        .map(|s| LayoutStage {
                            user_data: s.user_data,
                            words: s
                                .translated()
                                .host
                                .user_data
                                .iter()
                                .map(|u| LayoutWord { index: u.index, slot: u.slot, dword: u.dword, kind: word_kind(u) })
                                .collect(),
                            cbvs: views(&s.root_cbvs, 0),
                            srvs: views(&s.root_srvs, 1),
                            uavs: views(&s.root_uavs, 2),
                            table_uavs: s
                                .translated()
                                .used
                                .iter()
                                .filter(|u| u.kind == vcs_shader::ResourceType::Uav && u.root == vcs_shader::RootType::Table)
                                .map(|u| (u.slot, u.table_offset_dwords / 8))
                                .collect(),
                            tables: s.translated().tables.spans().to_vec(),
                            picks: s.translated().host.root_indexed_views.clone(),
                        })
                        .collect(),
                })
            }
            None if make::refused(pending) => HostAsk::Refused,
            None => HostAsk::Building,
        }
    };
    release(this);
    ask
}

/// The stages of the title pipeline whose packet carries `serial`, each with
/// its container's short hash as logged at its first bind (`stage:hash`,
/// space-separated), for diagnostics; `None` for a serial no live pipeline
/// has. Known at creation: no host pipeline is asked for.
#[must_use]
pub fn pipeline_stages(serial: u32) -> Option<String> {
    let this = {
        let serials = serials();
        let this = *serials.get(&serial)? as This;
        object::add_ref_alive(this).then_some(this)?
    };
    let stages = pipeline(this)
        .shaders
        .iter()
        .map(|s| format!("{}:{}", s.stage, s.hash))
        .collect::<Vec<_>>()
        .join(" ");
    release(this);
    Some(stages)
}

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::seam::frames().current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
    #[cfg(windows)]
    loose_trace::first_bind(this, p.trace_creation, &p.shaders);
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The pending host pipeline of a title pipeline for a draw whose list set `mask` as its
/// sample mask. D3D12 takes the sample mask with the pipeline, so this is the title's
/// graphics state with `mask` in place of the mask its description gave: one pipeline per
/// mask the title draws under (a handful), made on its first draw. The title's own
/// pipeline is used when its state already carries the mask, and a compute pipeline (no
/// graphics state) has no mask to set.
#[cfg(windows)]
fn pending_for_mask(p: &Pipeline, mask: u32) -> Arc<make::Pending> {
    let Some(graphics) = p.host.graphics.as_deref() else {
        return Arc::clone(&p.host);
    };
    if graphics.sample_mask == mask {
        return Arc::clone(&p.host);
    }
    let mut masks = p.masks.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(masks.entry(mask).or_insert_with(|| {
        let mut state = Box::new(graphics.clone());
        state.sample_mask = mask;
        Arc::new(make::Pending::new(p.shaders.clone(), Some(state)))
    }))
}

/// Whether one of the containers of the title pipeline `this` is one `f`
/// picks (false for none bound). Known at the call, before any host
/// pipeline is made.
#[cfg(windows)]
pub(crate) fn shaders_any(this: This, f: impl Fn(&Shader) -> bool) -> bool {
    !this.is_null() && pipeline(this).shaders.iter().any(|s| f(s))
}

/// A frame reached our window (`VCSTORE_HELD_FRAME_MS`).
#[cfg(windows)]
pub(crate) fn presented() {
    make::presented();
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches asked of pipelines left out on purpose since the last
/// call (ray-tracing passes without the structure builder).
#[cfg(windows)]
pub(crate) fn take_left_out() -> u64 {
    make::take_left_out()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VCSTORE_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VCSTORE_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::seam::bench().capture_line(&|| format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    #[cfg(windows)] trace: Option<loose_trace::Created>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = make::adopt(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let kinds = packet_kinds(&shaders);
    let mut pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        masks: Mutex::new(HashMap::new()),
        #[cfg(windows)]
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
        #[cfg(windows)]
        trace_creation: trace.as_ref().map_or(0, loose_trace::Created::seq),
        source: std::ptr::null(),
    });
    let address = std::ptr::from_ref(&*pipeline) as u64;
    pipeline.packet = packet(address, kinds);
    let serial = pipeline.packet[5];
    #[cfg(windows)]
    let pointer = address as usize;
    let result = object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out);
    if result == crate::object::S_OK {
        serials().insert(serial, address as usize);
    }
    #[cfg(windows)]
    if let Some(trace) = trace {
        trace.record(if result == crate::object::S_OK { pointer } else { 0 }, result);
    }
    result
}

/// What the packet says of a pipeline ([`packet`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PacketKinds {
    pub compute: bool,
    /// Compute: its program runs in waves of 32 lanes.
    pub wave32: bool,
    /// Graphics: a stage runs on the hardware hull stage (tessellation).
    pub tessellation: bool,
    /// Graphics: a stage runs on the hardware geometry stage.
    pub geometry: bool,
}

/// The packet's header: a type-3 packet with an opcode no hardware packet
/// uses, so a reader of command buffers that does not know it skips it by
/// its count.
pub const PACKET_OPCODE: u32 = 0xFE;
/// The context hash's tessellation and geometry bits, the wave32 bit of
/// dword 4 (the console's own places for them).
pub const PACKET_TESSELLATION: u32 = 0x1;
pub const PACKET_GEOMETRY: u32 = 0x2;
pub const PACKET_WAVE32: u32 = 0x10_0000;
/// Dword 4's mark of a compute pipeline.
pub const PACKET_COMPUTE: u32 = 0x8000_0000;
/// The one-dword filler packet the console pads with.
pub const PACKET_FILLER: u32 = 0x8000_0000;

/// The 8 dwords at offset 0x10 of the pipeline object at `address`, laid out
/// as the console's pipeline descriptor: a header, the context hash, then
/// data; graphics uses 6 dwords, compute 7; the rest is filler.
///
/// | Dword | Holds |
/// |---|---|
/// | 0 | header: type 3, opcode [`PACKET_OPCODE`], body count (5 graphics, 6 compute) |
/// | 1 | context hash: serial << 2, tessellation (bit 0), geometry (bit 1) |
/// | 2, 3 | the object's address, low then high |
/// | 4 | wave32 (bit 20), compute mark (bit 31) |
/// | 5 | the serial (unique per process) |
/// | 6 | compute: 0; graphics: filler |
/// | 7 | filler |
///
/// The address and serial let a reader of the title's own bundles or indirect
/// records find the pipeline again ([`pipeline_of_packet`]).
pub fn packet(address: u64, kinds: PacketKinds) -> [u32; 8] {
    static SERIAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
    let serial = SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    packet_with_serial(address, kinds, serial)
}

fn packet_with_serial(address: u64, kinds: PacketKinds, serial: u32) -> [u32; 8] {
    let body: u32 = if kinds.compute { 6 } else { 5 };
    let header = 0xC000_0000 | (body - 1) << 16 | PACKET_OPCODE << 8;
    let mut hash = serial << 2;
    if !kinds.compute {
        hash |= if kinds.tessellation { PACKET_TESSELLATION } else { 0 };
        hash |= if kinds.geometry { PACKET_GEOMETRY } else { 0 };
    }
    let mut flags = 0;
    if kinds.compute {
        flags |= PACKET_COMPUTE;
        flags |= if kinds.wave32 { PACKET_WAVE32 } else { 0 };
    }
    [
        header,
        hash,
        address as u32,
        (address >> 32) as u32,
        flags,
        serial,
        if kinds.compute { 0 } else { PACKET_FILLER },
        PACKET_FILLER,
    ]
}

/// The pipeline object a packet of ours names (the object address in dwords 2
/// and 3), checked against the packet the object holds; `None` for a packet
/// that is not one of ours or names a pipeline whose packet differs.
///
/// # Safety
/// The packet must come from a pipeline the title has not released.
pub unsafe fn pipeline_of_packet(words: &[u32]) -> Option<This> {
    let [header, _, low, high, _, _, ..] = *words else { return None };
    if header & 0xC000_FF00 != 0xC000_0000 | PACKET_OPCODE << 8 {
        return None;
    }
    let address = u64::from(low) | u64::from(high) << 32;
    if address == 0 {
        return None;
    }
    let this = address as This;
    let body = ((header >> 16) & 0x3FFF) as usize + 1;
    if body > 6 || words.len() <= body {
        return None;
    }
    // SAFETY: the caller's promise: the packet names a live pipeline.
    let held = unsafe { &(*this.cast::<Pipeline>()).packet };
    (held[..=body] == words[..=body]).then_some(this)
}

/// What the packet says of a pipeline with these stages. A program's hardware
/// stage decides when its container can be read: a vertex or mesh program
/// the compiler put on the hardware geometry stage counts as geometry, since
/// its root arguments must then be written to that stage's registers too
/// (the reason the console's bits exist).
fn packet_kinds(shaders: &[Arc<Shader>]) -> PacketKinds {
    use vcs_shader::HwStage;
    let mut kinds = PacketKinds::default();
    for shader in shaders {
        match shader.stage {
            "compute" => kinds.compute = true,
            "hull" | "domain" => kinds.tessellation = true,
            "geometry" => kinds.geometry = true,
            _ => {}
        }
        for program in shader.programs().unwrap_or_default() {
            match program.stage {
                HwStage::Cs => kinds.wave32 |= !program.wave64,
                HwStage::Hs | HwStage::Ls => kinds.tessellation = true,
                HwStage::Gs | HwStage::Es | HwStage::Ms => kinds.geometry = true,
                _ => {}
            }
        }
    }
    if kinds.compute {
        kinds.tessellation = false;
        kinds.geometry = false;
    } else {
        kinds.wave32 = false;
    }
    kinds
}

/// Device method 0x50 `CreateGraphicsPipelineState(desc, iid, out)`: the
/// stages and the graphics state of the plain description.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    graphics(desc, Extensions::NONE, iid, out)
}

/// Device method 0x1e0 `CreateGraphicsPipelineStateX(desc, extension count,
/// extensions, iid, out)`: the plain description plus the console's
/// extended descriptions ([`Extensions`]).
pub(crate) extern "system" fn create_graphics_x(
    _: This,
    desc: *const GraphicsHead,
    count: u32,
    extensions: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(extensions) = Extensions::graphics(count, extensions) else {
        return E_INVALIDARG;
    };
    graphics(desc, extensions, iid, out)
}

fn graphics(desc: *const GraphicsHead, extensions: Extensions, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(head) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if extensions.depth_stencil {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!("graphics pipelines with the console's depth-stencil options: made without them (logged once)"));
    }
    let stages = GRAPHICS_STAGES.iter().zip(&head.stages);
    let shaders: Vec<_> = stages.filter_map(|(s, c)| copy(s, c)).collect();
    #[cfg(windows)]
    let trace = loose_trace::begin(loose_trace::Operation::Graphics)
        .map(|event| loose_trace::Created::new(event, head.root as usize, &shaders));
    // SAFETY: the description is the whole plain graphics description, of
    // which `GraphicsHead` is the start.
    #[cfg(windows)]
    let state = unsafe {
        host::GraphicsState::from_desc(&*desc.cast::<windows::Win32::Graphics::Direct3D12::D3D12_GRAPHICS_PIPELINE_STATE_DESC>())
    };
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(state)),
        #[cfg(windows)]
        trace,
        iid,
        out,
    )
}

/// The console's extended descriptions of `CreateGraphicsPipelineStateX` and
/// `CreateComputePipelineStateX`: each a type, then the largest of its kinds
/// (graphics: 64 bytes in all, compute: 28). What they set is how the
/// console's hardware schedules the pipeline's waves (shader limits,
/// tessellation parameters), the order of its depth test and pixel shader
/// (pixel shader options) and stencil settings beyond the host's description
/// (per-face masks and reference values, colour writes on depth failure);
/// none of them changes what a translated shader computes.
/// shortcut: the host pipeline is made without them; the depth-stencil
/// options are counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Extensions {
    /// Depth-stencil options asked for (graphics type 1).
    depth_stencil: bool,
}

impl Extensions {
    const NONE: Extensions = Extensions { depth_stencil: false };
    const GRAPHICS_SIZE: usize = 64;
    const COMPUTE_SIZE: usize = 28;

    /// The extended graphics descriptions; `None` (a bad argument) for a count
    /// with no array or a type the console does not have (0-3).
    fn graphics(count: u32, at: *const u8) -> Option<Extensions> {
        let types = Self::types(count, at, Self::GRAPHICS_SIZE)?;
        types.iter().all(|&t| t <= 3).then(|| Extensions { depth_stencil: types.contains(&1) })
    }

    /// The extended compute descriptions (only shader limits, type 0).
    fn compute(count: u32, at: *const u8) -> Option<Extensions> {
        Self::types(count, at, Self::COMPUTE_SIZE)?.iter().all(|&t| t == 0).then_some(Self::NONE)
    }

    fn types(count: u32, at: *const u8, size: usize) -> Option<Vec<u32>> {
        if count == 0 {
            return Some(Vec::new());
        }
        if at.is_null() {
            return None;
        }
        // SAFETY: the title passes `count` descriptions of `size` bytes.
        Some((0..count as usize).map(|i| unsafe { at.add(i * size).cast::<u32>().read_unaligned() }).collect())
    }
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    compute(desc, iid, out, false)
}

fn compute(desc: *const ComputeHead, iid: *const Iid, out: *mut This, _extended: bool) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let shaders: Vec<_> = copy("compute", &desc.stage).into_iter().collect();
    #[cfg(windows)]
    let trace = if _extended {
        loose_trace::begin(loose_trace::Operation::ComputeX)
            .map(|event| loose_trace::Created::new(event, desc.root as usize, &shaders))
    } else {
        None
    };
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        #[cfg(windows)]
        trace,
        iid,
        out,
    )
}

/// Device method 0x1f0 `CreateComputePipelineStateX(desc, extension count,
/// extensions, iid, out)`: the plain compute description plus the console's
/// extended descriptions (shader limits only, [`Extensions`]). The console's
/// `CreateComputePipelineState` is inlined to this with no extension.
pub(crate) extern "system" fn create_compute_x(
    _: This,
    desc: *const ComputeHead,
    count: u32,
    extensions: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if Extensions::compute(count, extensions).is_none() {
        return E_INVALIDARG;
    }
    compute(desc, iid, out, true)
}

/// The largest part of a console pipeline that is believed (the biggest seen
/// is 127 KiB of code).
#[allow(dead_code)]
const MAX_LOOSE_PART: usize = 16 << 20;

/// A container holding one `ACCC` part: an `FSPX` of `entries` (kind, data), as
/// the console compiler stores a compute program that another compiler made
/// (`vcs_shader::native::fspx_program` reads it back).
#[allow(dead_code)]
fn fspx_container(entries: &[(u32, &[u8])]) -> Vec<u8> {
    let mut fspx = b"FSPX".to_vec();
    fspx.extend(1u32.to_le_bytes());
    fspx.extend((entries.len() as u32).to_le_bytes());
    fspx.extend(0u32.to_le_bytes());
    let mut at = 0x10 + 16 * entries.len();
    for (kind, data) in entries {
        for word in [*kind, at as u32, data.len() as u32, 0] {
            fspx.extend(word.to_le_bytes());
        }
        at += data.len();
    }
    for (_, data) in entries {
        fspx.extend_from_slice(data);
    }
    let size = fspx.len() as u32;
    fspx[12..16].copy_from_slice(&size.to_le_bytes());
    // The container: header, one part offset, the part.
    let total = 0x20 + 4 + 8 + fspx.len();
    let mut out = b"DXBC".to_vec();
    out.extend([0u8; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend(0x24u32.to_le_bytes());
    out.extend(b"ACCC");
    out.extend(size.to_le_bytes());
    out.extend(fspx);
    out
}

/// The container of a description of device method 0x218: the root signature
/// and (address, size) pairs of a compute pipeline's registers (0x1c bytes),
/// hash (0x14), GFX10 code and program metadata, then its registers again.
/// `None` when a part is missing or implausible.
///
/// # Safety
/// Every pair names bytes of the title that are mapped.
#[allow(dead_code)]
unsafe fn loose_compute(desc: &[u64; 11]) -> Option<Vec<u8>> {
    let part = |at: usize| -> Option<&[u8]> {
        let (address, size) = (desc[at], desc[at + 1] as usize);
        // SAFETY: the caller's.
        (address != 0 && (1..=MAX_LOOSE_PART).contains(&size))
            .then(|| unsafe { std::slice::from_raw_parts(address as *const u8, size) })
    };
    Some(fspx_container(&[(0, part(1)?), (1, part(3)?), (6, part(5)?), (7, part(7)?)]))
}

/// Device method 0x218 `(this, description, iid, out)`: a compute pipeline
/// whose console parts come loose, not in a container. They are put into one
/// and the pipeline goes on as any other.
#[allow(dead_code)]
pub(crate) extern "system" fn create_loose_compute(
    _: This,
    desc: *const [u64; 11],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // Off unless `VCSTORE_LOOSE_COMPUTE=1`. Answering `E_NOTIMPL` is not going without the
    // pipeline: the title then makes it from a container through method 0x1f0
    // ([`create_compute_x`]), and those containers translate far better than the loose
    // parts do (a play session: 765 compute programs translated with the fallback, 225
    // with this, and 3 % of the draws dropped for want of a host pipeline against 29 %).
    // A 0x218 that succeeds makes the title skip the fallback.
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VCSTORE_LOOSE_COMPUTE").is_some_and(|v| v == "1")) {
        return E_NOTIMPL;
    }
    // SAFETY: the title passes a description (null is tolerated); its pairs
    // name its own mapped bytes.
    let container = unsafe { desc.as_ref().and_then(|desc| loose_compute(desc)) };
    let Some(container) = container else {
        return E_INVALIDARG;
    };
    hand_out(
        vec![shader("compute", &container)],
        #[cfg(windows)]
        None,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// One stage of a deserialize description: the native code and its
/// metadata, each a pointer and a byte count.
#[repr(C)]
pub(crate) struct DeserializedStage {
    code: *const u8,
    code_size: usize,
    metadata: *const u8,
    metadata_size: usize,
}

/// What device method 0x218 (`DeserializeComputePipelineStateX`) takes: the
/// root signature, the pipeline's register packet and metadata, then the
/// compute stage.
#[repr(C)]
pub(crate) struct DeserializeCompute {
    root: This,
    packet: *const u8,
    packet_size: usize,
    metadata: *const u8,
    metadata_size: usize,
    cs: DeserializedStage,
}

/// The kinds of an `FSPX` blob's entries that a compute pipeline has: the
/// register packet, the pipeline metadata, the code and its metadata.
const FSPX_KINDS: [u32; 4] = [0, 1, 6, 7];

/// The parts of a pipeline the console serialized, put back the way its
/// compiler stores them in a shader container: an `FSPX` blob (the four
/// parts, kinds [`FSPX_KINDS`], each 16-byte aligned) as the data of an
/// `ACCC` part, alone in a `DXBC` container. The translator reads that as
/// it reads the FidelityFX shaders that come as such containers
/// (`vcs_shader::native::fspx_program`). The container's digest is the
/// blob's BLAKE3, cut to 16 bytes: no console compiler computed it.
pub(crate) fn fspx_container_parts(parts: [&[u8]; 4]) -> Vec<u8> {
    const HEADER: usize = 16;
    let align = |n: usize| n.next_multiple_of(16);
    let mut blob = vec![0u8; align(HEADER + 16 * parts.len())];
    let mut entries = Vec::with_capacity(parts.len());
    for (kind, part) in FSPX_KINDS.into_iter().zip(parts) {
        entries.push((kind, blob.len(), part.len()));
        blob.extend_from_slice(part);
        blob.resize(align(blob.len()), 0);
    }
    let total = blob.len();
    blob[0..4].copy_from_slice(b"FSPX");
    blob[4..8].copy_from_slice(&1u32.to_le_bytes());
    blob[8..12].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    blob[12..16].copy_from_slice(&(total as u32).to_le_bytes());
    for (i, (kind, offset, size)) in entries.into_iter().enumerate() {
        let at = HEADER + 16 * i;
        blob[at..at + 4].copy_from_slice(&kind.to_le_bytes());
        blob[at + 4..at + 8].copy_from_slice(&(offset as u32).to_le_bytes());
        blob[at + 8..at + 12].copy_from_slice(&(size as u32).to_le_bytes());
    }
    // DXBC: magic, digest, version 1.0, total size, one part at 0x24.
    const PART: usize = 0x24;
    let size = PART + 8 + blob.len();
    let mut container = Vec::with_capacity(size);
    container.extend_from_slice(b"DXBC");
    container.extend_from_slice(&blake3::hash(&blob).as_bytes()[..16]);
    container.extend_from_slice(&1u16.to_le_bytes());
    container.extend_from_slice(&0u16.to_le_bytes());
    container.extend_from_slice(&(size as u32).to_le_bytes());
    container.extend_from_slice(&1u32.to_le_bytes());
    container.extend_from_slice(&(PART as u32).to_le_bytes());
    container.extend_from_slice(b"ACCC");
    container.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    container.extend_from_slice(&blob);
    container
}

/// Whether compute pipelines the console serialized are loaded
/// (`VCSTORE_DESERIALIZE_COMPUTE=1`). Off by default: refused, the title
/// builds those pipelines itself, from shaders that translate. Loaded, many
/// of its own compute pipelines (not only FidelityFX's) came from console
/// code the translator does not take, and their dispatches were dropped:
/// the scene stayed grey behind the interface (2026-11-28).
fn deserialize_compute_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_DESERIALIZE_COMPUTE").is_some_and(|v| v == "1"))
}

/// Device method 0x218 `DeserializeComputePipelineStateX(desc, iid, out)`:
/// a compute pipeline from the parts `SerializeComputePipelineStateX` gave
/// on a console. The title's FidelityFX upscaler loads its pipelines this
/// way, from the same `FSPX` parts its shader containers carry, so they
/// become such a container ([`fspx_container`]) and a pipeline like any
/// other. Like [`create_compute`], the root signature is the one the list
/// binds. Only with [`deserialize_compute_on`]; otherwise refused as an
/// unloaded pipeline is ([`crate::device::unknown_pipeline`]).
pub(crate) extern "system" fn deserialize_compute(
    this: This,
    desc: *const DeserializeCompute,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    // SAFETY: the title passes a description (null is tolerated).
    if let Some(d) = unsafe { desc.as_ref() } {
        dump_description(desc.cast(), std::slice::from_ref(&d.cs), &["cs"]);
    }
    if !deserialize_compute_on() {
        return { let _ = this; crate::seam::device().unknown_pipeline(0x218, desc.cast(), iid, out) };
    }
    load_compute(desc, iid, out)
}

/// [`deserialize_compute`]'s loading. A description with a part missing,
/// or whose program does not read, fails as a bad argument with `out` null.
fn load_compute(desc: *const DeserializeCompute, iid: *const Iid, out: *mut This) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    // SAFETY: the title passes a description (null is tolerated).
    let Some(d) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let part = |at: *const u8, size: usize| -> Option<&[u8]> {
        // SAFETY: the title passes `size` bytes at each part.
        (!at.is_null() && size > 0).then(|| unsafe { std::slice::from_raw_parts(at, size) })
    };
    let parts = [
        part(d.packet, d.packet_size),
        part(d.metadata, d.metadata_size),
        part(d.cs.code, d.cs.code_size),
        part(d.cs.metadata, d.cs.metadata_size),
    ];
    let [
        Some(packet),
        Some(metadata),
        Some(code),
        Some(code_metadata),
    ] = parts
    else {
        tracing::warn!("DeserializeComputePipelineStateX: a part is missing");
        return E_INVALIDARG;
    };
    // The title's own pipelines carry the registers, the code and stage
    // metadata of the shorter forms (`vcs_shader::loose_metadata`); the
    // upscaler's, the metadata of its `FSPX` blobs. Either becomes the
    // container of an `FSPX` program.
    let container = match vcs_shader::loose_compute(packet, code, code_metadata) {
        Ok(container) => container,
        Err(loose) => {
            let container = fspx_container_parts([packet, metadata, code, code_metadata]);
            if let Err(e) = vcs_shader::native::fspx_program(&container[0x2c..]) {
                tracing::warn!(%e, %loose, "DeserializeComputePipelineStateX: the program does not read");
                return E_INVALIDARG;
            }
            container
        }
    };
    hand_out(
        vec![shader("compute", &container)],
        #[cfg(windows)]
        None,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// What device method 0x1c8 (`DeserializeGraphicsPipelineStateX`) takes: the
/// root signature, the pipeline's register packet and metadata, then seven
/// stages ([`GRAPHICS_BLOB_STAGES`]), each its native code and metadata.
#[repr(C)]
pub(crate) struct DeserializeGraphics {
    root: This,
    packet: *const u8,
    packet_size: usize,
    metadata: *const u8,
    metadata_size: usize,
    stages: [DeserializedStage; 7],
}

/// The stages of a serialized graphics pipeline, in description order:
/// pixel, vertex, geometry, export, hull, local, fetch.
const GRAPHICS_BLOB_STAGES: [&str; 7] = ["ps", "vs", "gs", "es", "hs", "ls", "fs"];

/// Device method 0x1c8 `DeserializeGraphicsPipelineStateX(desc, iid, out)`:
/// a graphics pipeline from the parts the console's offline tools
/// serialized. The console loads them without compiling anything, and
/// refuses parts made for another release of its runtime (the title then
/// goes without the pipeline, or makes it from its shader containers).
///
/// shortcut: refused, always, with `out` null. Such parts are the driver's
/// own: a register packet (388 bytes in the title seen) holding the blend,
/// rasterizer, depth and target state in a layout not decoded, pipeline
/// metadata naming the input elements, and per stage native code (the
/// vertex stage fetches its own vertices) with metadata that gives the root
/// layout but not the stage's inputs and outputs, which the translator
/// needs to link the stages. `VCSTORE_DESERIALIZE_DUMP=<dir>` saves each
/// description's parts so the layouts can be worked out
/// ([`dump_description`]).
pub(crate) extern "system" fn deserialize_graphics(
    _: This,
    desc: *const DeserializeGraphics,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    // SAFETY: the title passes a description (null is tolerated).
    if let Some(d) = unsafe { desc.as_ref() } {
        dump_description(desc.cast(), &d.stages, &GRAPHICS_BLOB_STAGES);
    }
    crate::seam::device().unknown_pipeline(0x1c8, desc.cast(), iid, out)
}

/// `VCSTORE_DESERIALIZE_DUMP=<dir>` (off by default; a tool for working out
/// the layouts of serialized pipelines, never for a run that is measured):
/// each distinct deserialize description's parts go into a folder of their
/// own under `dir`, named by the BLAKE3 of the parts, as `packet`,
/// `metadata`, `<stage>.code` and `<stage>.meta`. At most 4,096 folders.
/// Title data: `dir` must lie outside the repository.
///
/// `desc` is the description: the root signature, then the packet and
/// metadata as (address, size) pairs, then `stages`.
fn dump_description(desc: *const u8, stages: &[DeserializedStage], names: &[&str]) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    static SAVED: AtomicU32 = AtomicU32::new(0);
    let Some(dir) = DIR.get_or_init(|| std::env::var_os("VCSTORE_DESERIALIZE_DUMP").map(Into::into)) else {
        return;
    };
    if SAVED.load(Ordering::Relaxed) >= 4096 {
        return;
    }
    if dump_into(dir, desc, stages, names) {
        SAVED.fetch_add(1, Ordering::Relaxed);
    }
}

/// [`dump_description`]'s saving: whether a new folder was written.
fn dump_into(dir: &std::path::Path, desc: *const u8, stages: &[DeserializedStage], names: &[&str]) -> bool {
    let read = |at: *const u8, size: usize| -> Vec<u8> {
        if at.is_null() || size == 0 || size > MAX_LOOSE_PART {
            return Vec::new();
        }
        let mut bytes = vec![0u8; size];
        if crate::seam::memory().read(at, &mut bytes) { bytes } else { Vec::new() }
    };
    // SAFETY: the packet and metadata pairs follow the root signature in
    // every deserialize description.
    let pairs = unsafe { desc.add(8).cast::<[(*const u8, usize); 2]>().read_unaligned() };
    let mut files = vec![("packet".to_owned(), read(pairs[0].0, pairs[0].1)), ("metadata".to_owned(), read(pairs[1].0, pairs[1].1))];
    for (stage, name) in stages.iter().zip(names) {
        files.push((format!("{name}.code"), read(stage.code, stage.code_size)));
        files.push((format!("{name}.meta"), read(stage.metadata, stage.metadata_size)));
    }
    let mut hasher = blake3::Hasher::new();
    for (name, bytes) in &files {
        hasher.update(name.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    let folder = dir.join(&hasher.finalize().to_hex()[..16]);
    if folder.exists() || std::fs::create_dir_all(&folder).is_err() {
        return false;
    }
    for (name, bytes) in files.iter().filter(|(_, b)| !b.is_empty()) {
        let _ = std::fs::write(folder.join(name), bytes);
    }
    true
}

/// `DXGI_ERROR_UNSUPPORTED`.
pub(crate) const UNSUPPORTED: HRESULT = 0x887A_0004_u32 as i32;

/// One description of `CreateDerivedGraphicsPipelineStateX`: a type, then the
/// largest of its kinds (a blend description), 332 bytes in all.
const DERIVED_GRAPHICS_SIZE: usize = 4 + 328;
/// One of `CreateDerivedComputePipelineStateX`: a type, then shader limits.
const DERIVED_COMPUTE_SIZE: usize = 4 + 24;

/// Device method 0x1b8 `CreateDerivedGraphicsPipelineStateX(source, count,
/// descriptions, iid, out)`: a graphics pipeline with the source's shaders
/// and state, the depth-stencil (type 0), rasterizer (1), blend (2) or
/// sample mask (3) of the descriptions in place of the source's. Depth-stencil
/// options (5) may turn the depth bounds test off; the other types 4 to 7
/// (pixel shader options, shader limits, tessellation parameters) change
/// nothing a translated shader computes and are taken as the extended
/// descriptions are ([`Extensions`]). As on the console, the
/// shaders are not translated again (the source's are shared) and the new
/// pipeline holds a reference to its source while it lives. A source that is
/// not a graphics pipeline of ours, a count without descriptions or a type
/// past 7 is a bad argument.
pub(crate) extern "system" fn create_derived_graphics(
    _: This,
    source: This,
    count: u32,
    descs: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    if source.is_null() || (count > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    let src = pipeline(source);
    let Some(mut state) = src.host.graphics.as_deref().cloned() else {
        return E_INVALIDARG;
    };
    /// A subobject as [`host::GraphicsState::read`] takes it.
    #[repr(C, align(8))]
    struct Sub<T>(u32, T);
    for i in 0..count as usize {
        // SAFETY: the title passes `count` descriptions.
        let at = unsafe { descs.add(i * DERIVED_GRAPHICS_SIZE) };
        // SAFETY: as above: a type, then its data at +4.
        let (kind, data) = unsafe { (at.cast::<u32>().read_unaligned(), at.add(4)) };
        use windows::Win32::Graphics::Direct3D12::{D3D12_BLEND_DESC, D3D12_DEPTH_STENCIL_DESC, D3D12_RASTERIZER_DESC};
        // SAFETY (each): the description's data, of its type's kind.
        unsafe {
            match kind {
                0 => state.read(11, std::ptr::from_ref(&Sub(11, data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned())).cast()),
                1 => state.read(10, std::ptr::from_ref(&Sub(10, data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned())).cast()),
                2 => state.read(8, std::ptr::from_ref(&Sub(8, data.cast::<D3D12_BLEND_DESC>().read_unaligned())).cast()),
                3 => state.read(9, std::ptr::from_ref(&Sub(9, data.cast::<u32>().read_unaligned())).cast()),
                // Depth-stencil options: read as the stream's (a type, then its data at +4).
                5 => state.read(26, at),
                4 | 6 | 7 => {}
                _ => return E_INVALIDARG,
            }
        }
    }
    state.settle_depth_bounds();
    derived(source, src.shaders.clone(), Some(Box::new(state)), iid, out)
}

/// Device method 0x1f8 `CreateDerivedComputePipelineStateX(source, count,
/// descriptions, iid, out)`: the source compute pipeline under other shader
/// limits (type 0, the only one), which change nothing a translated shader
/// computes: the same shaders, a pipeline of its own holding its source.
pub(crate) extern "system" fn create_derived_compute(
    _: This,
    source: This,
    count: u32,
    descs: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    if source.is_null() || (count > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    let src = pipeline(source);
    if src.host.graphics.is_some() || !src.shaders.iter().any(|s| s.stage == "compute") {
        return E_INVALIDARG;
    }
    for i in 0..count as usize {
        // SAFETY: the title passes `count` descriptions.
        if unsafe { descs.add(i * DERIVED_COMPUTE_SIZE).cast::<u32>().read_unaligned() } != 0 {
            return E_INVALIDARG;
        }
    }
    derived(source, src.shaders.clone(), None, iid, out)
}

/// A pipeline of `shaders` and `graphics` that holds `source` while it lives.
fn derived(source: This, shaders: Vec<Arc<Shader>>, graphics: Option<Box<host::GraphicsState>>, iid: *const Iid, out: *mut This) -> HRESULT {
    let hr = hand_out(shaders, graphics, None, iid, out);
    // SAFETY: the title's out pointer, written on success.
    if hr == object::S_OK && let Some(&made) = unsafe { out.as_ref() } && !made.is_null() {
        object::add_ref(source);
        // SAFETY: the pipeline just made, which no other thread has yet.
        unsafe { (*made.cast_mut().cast::<Pipeline>()).source = source };
    }
    hr
}

/// Device methods 0x1c0 `SerializeGraphicsPipelineStateX(pipeline, flags,
/// out)` and 0x210 `SerializeComputePipelineStateX`: the console serializes
/// pipelines only in offline tools and on development kits run with debug
/// and instrumentation flags, never in a title as shipped; refused as
/// unsupported, with every blob of the answer (`WORDS` pointers) null.
pub(crate) extern "system" fn serialize<const WORDS: usize>(_: This, _: This, _: u32, out: *mut *mut std::ffi::c_void) -> HRESULT {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::info!("the title asked to serialize a pipeline: unsupported, as on a retail console (logged once)"));
    if !out.is_null() {
        // SAFETY: the title's answer: `WORDS` blob pointers.
        unsafe { std::ptr::write_bytes(out, 0, WORDS) };
    }
    UNSUPPORTED
}

/// Device method 0x298 `CreatePipelineLibrary(blob, size, iid, out)`: the
/// device reports no pipeline library (the shader-cache feature query says
/// so), and the console's answer then is always "unsupported", with `out`
/// null. Our own library of host pipelines (`library`) is not the title's.
pub(crate) extern "system" fn create_library(_: This, _: *const u8, _: usize, _: *const Iid, out: *mut This) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    UNSUPPORTED
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included, padded to 8 bytes), and the stage
/// it is if it is a shader. The console numbers amplification and mesh
/// shaders 23 and 24 (PC: 24 and 25), its own subobjects 25 to 29 (pixel
/// shader options, depth-stencil options, graphics shader limits,
/// tessellation parameters, compute shader limits) and the later standard
/// ones from 100 (depth-stencil 2, rasterizer 1 and 2).
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_DEPTH_STENCIL_DESC2, D3D12_RASTERIZER_DESC1, D3D12_RASTERIZER_DESC2};
    /// A subobject of 32-bit fields: the type, then `T` at +4.
    const fn sized<T>() -> usize {
        (4 + size_of::<T>()).next_multiple_of(8)
    }
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        // Pixel shader options: 8 words.
        25 => Some((40, None)),
        // Depth-stencil options: 4 words and 6 bytes.
        26 => Some((32, None)),
        // Graphics shader limits: 15 words.
        27 => Some((64, None)),
        // Tessellation parameters: 3 words.
        28 => Some((16, None)),
        // Compute shader limits: 6 words.
        29 => Some((32, None)),
        100 => Some((sized::<D3D12_DEPTH_STENCIL_DESC2>(), None)),
        101 => Some((sized::<D3D12_RASTERIZER_DESC1>(), None)),
        102 => Some((sized::<D3D12_RASTERIZER_DESC2>(), None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    #[cfg(windows)]
    let mut has_depth_stencil = false;
    #[cfg(windows)]
    let event = loose_trace::begin(loose_trace::Operation::Stream);
    #[cfg(windows)]
    let mut root = 0;
    let mut at = 0;
    while desc.size.saturating_sub(at) >= 8 {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if at.checked_add(size).is_none_or(|end| end > desc.size) {
            tracing::warn!(
                kind,
                at,
                size,
                stream = desc.size,
                "truncated pipeline subobject; the rest is ignored"
            );
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8 (may be unaligned).
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        #[cfg(windows)]
        if kind == 0 && event.is_some() && size <= desc.size - at {
            root = loose_trace::stream_root(desc.stream, at + 8);
        }
        #[cfg(windows)]
        {
            // SAFETY: a whole subobject of this kind lies at `at`.
            unsafe {
                graphics.read(kind, desc.stream.add(at))
            };
            has_depth_stencil |= matches!(kind, 11 | 21 | 100);
        }
        at += size;
    }
    #[cfg(windows)]
    graphics.apply_stream_defaults(has_depth_stencil);
    #[cfg(windows)]
    let trace = event.map(|event| loose_trace::Created::new(event, root, &shaders));
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        #[cfg(windows)]
        trace,
        iid,
        out,
    )
}

#[cfg(all(test, windows))]
pub(super) fn read_stream_graphics(stream: &[u8]) -> host::GraphicsState {
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let mut out = std::ptr::null();
    assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out), object::S_OK);
    // SAFETY: `create_stream` returned one of our `Pipeline` objects.
    let g = unsafe { &*out.cast::<Pipeline>() }
        .host
        .graphics
        .as_deref()
        .expect("stream pipeline has graphics state")
        .clone();
    assert_eq!(release(out), 0);
    g
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// `GetInformationX(type, options, blob)` (0x58): the console
/// driver's facts about the pipeline's own native shader, its scratch size
/// per wave (type 0) or its symbol table (type 1). The host's translated
/// shaders have neither, so this fails with the blob null, as `_Out_`
/// asks (the generic stub left it as the caller had it); each type is
/// logged once. AMD's upscaler asks on Series S.
extern "system" fn information_x(
    _: This,
    kind: u32,
    _options: u64,
    out: *mut *mut std::ffi::c_void,
) -> HRESULT {
    use std::sync::atomic::{AtomicU32, Ordering};
    static ASKED: AtomicU32 = AtomicU32::new(0);
    if !out.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    if kind < 32 && ASKED.fetch_or(1 << kind, Ordering::Relaxed) & (1 << kind) == 0 {
        tracing::info!(
            kind,
            "GetInformationX: the console shader's information is not known here"
        );
    }
    object::E_NOTIMPL
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[11] = information_x as *const (); // 0x58
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::PIPELINE);

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
pub(crate) mod loose_trace;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod samplers;
#[cfg(windows)]
pub(crate) mod refused;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a
/// title's run: a library grown too large is rebuilt with the pipelines the
/// run used, `library::finish`).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    refused::summary(true);
    library::finish();
}

#[cfg(test)]
mod tests {
    /// A table entry's view address is a host value the encoder makes from the entry (the
    /// two halves apart), not a reason to skip the work.
    #[cfg(windows)]
    #[test]
    fn a_view_address_word_is_read_from_its_table() {
        use vcs_shader::RootType;
        use vcs_shader::emit::{USER_VIEW_ADDRESS, UserData};
        let kind = |k| super::word_kind(&UserData { index: 3, slot: 2, root: RootType::Other(k), dword: 16 });
        assert_eq!(kind(USER_VIEW_ADDRESS), super::WordKind::ViewAddress { high: false });
        assert_eq!(kind(USER_VIEW_ADDRESS + 1), super::WordKind::ViewAddress { high: true });
    }

    /// `GetInformationX` (slot 0x58) fails for both of its types and leaves
    /// the blob null, whatever the caller's pointer held.
    #[test]
    fn information_is_refused_with_a_null_blob() {
        type Info =
            extern "system" fn(super::This, u32, u64, *mut *mut std::ffi::c_void) -> super::HRESULT;
        // SAFETY: slot 0x58 holds `information_x`, of this signature.
        let info: Info = unsafe { std::mem::transmute(super::FUNCTIONS.0[0x58 / 8]) };
        for kind in [0, 1] {
            let mut blob = std::ptr::dangling_mut::<std::ffi::c_void>();
            assert_eq!(
                info(std::ptr::null(), kind, 0, &mut blob),
                crate::object::E_NOTIMPL
            );
            assert!(blob.is_null());
        }
        assert_eq!(
            info(std::ptr::null(), 0, 0, std::ptr::null_mut()),
            crate::object::E_NOTIMPL
        );
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    #[cfg(windows)]
    fn program(words: &[u32]) -> vcs_shader::NativeProgram {
        vcs_shader::NativeProgram {
            stage: vcs_shader::HwStage::Cs,
            wave64: false,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: vcs_shader::native::StageIo::None,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// The two store answers come from one decode of each program, and keep
    /// the conservative answers for empty and undecodable code.
    #[cfg(windows)]
    #[test]
    fn store_classification_keeps_both_kinds() {
        const ENDPGM: u32 = 0xBF81_0000;
        let classification = |words: &[u32]| classify_stores(&program(words));
        assert_eq!(classification(&[ENDPGM]), (false, false));
        assert_eq!(
            classification(&[0xE070_0000, 0, ENDPGM]),
            (true, false),
            "buffer_store_dword"
        );
        assert_eq!(
            classification(&[0xDC70_0000, 0, ENDPGM]),
            (true, true),
            "flat_store_dword"
        );
        assert_eq!(
            classification(&[0xDC70_8000, 0, ENDPGM]),
            (true, true),
            "global_store_dword"
        );
        assert_eq!(
            classification(&[0xDC70_4000, 0, ENDPGM]),
            (false, false),
            "scratch_store_dword"
        );

        assert_eq!(store_kinds(&[]), (true, true));
        assert_eq!(
            store_kinds(&[
                program(&[0xE070_0000, 0, ENDPGM]),
                program(&[ENDPGM]),
                program(&[0xDC70_0000, 0, ENDPGM]),
            ]),
            (true, true)
        );
        let mut undecodable = program(&[ENDPGM]);
        undecodable.code.push(0);
        assert_eq!(store_kinds(&[undecodable]), (true, true));
    }

    /// The parts of a `VCSTORE_DUMP_PSO` file: the 128-byte description, then
    /// each (address, size, bytes).
    fn dumped_parts(file: &[u8]) -> Vec<&[u8]> {
        let (mut parts, mut at) = (Vec::new(), 128);
        while at + 16 <= file.len() {
            let size = u64::from_le_bytes(file[at + 8..at + 16].try_into().unwrap()) as usize;
            parts.push(&file[at + 16..at + 16 + size]);
            at += 16 + size;
        }
        parts
    }

    /// The four parts of a program that does nothing (`s_endpgm`, one thread
    /// to a group), made by hand, go into a container that reads back as one
    /// compute program of that code.
    #[test]
    fn loose_parts_make_a_container_that_reads_back() {
        let code = 0xBF81_0000u32.to_le_bytes();
        // Registers (0x1c bytes): thread-group size 1 x 1 x 1 at +0x0c, flags at +0x12.
        let mut packet = vec![0u8; 0x1c];
        for axis in 0..3 {
            packet[0x0c + 2 * axis] = 1;
        }
        let hash = [0u8; 0x14];
        // Metadata: the header (0x403, its size less 0x14, code dwords, 0, 0x40, first
        // user data dword, no 0x41 record), then the 0x43 record that ends it.
        let mut meta = vec![0u8; 0x18 + 32];
        meta[0..4].copy_from_slice(&0x403u32.to_le_bytes());
        let size = meta.len() as u32 - 0x14;
        meta[4..8].copy_from_slice(&size.to_le_bytes());
        meta[8..12].copy_from_slice(&1u32.to_le_bytes());
        meta[20] = 0x40;
        meta[0x18] = 0x43;
        let container = fspx_container(&[(0, &packet), (1, &hash), (6, &code), (7, &meta)]);
        let c = vcs_shader::Container::parse(&container).expect("a container");
        let part = c.part(vcs_shader::FourCC::ACCC).expect("the ACCC part");
        let programs = vcs_shader::native_programs(part.data).expect("reads as native programs");
        let [program] = programs.as_slice() else { panic!("{} programs", programs.len()) };
        assert_eq!(program.stage, vcs_shader::HwStage::Cs);
        assert_eq!(program.code, code);
        // The same parts give the same container; another code another one.
        let again = fspx_container(&[(0, &packet), (1, &hash), (6, &code), (7, &meta)]);
        assert_eq!(container, again);
        let other = fspx_container(&[(0, &packet), (1, &hash), (6, &[0u8; 4]), (7, &meta)]);
        assert_ne!(container, other);
    }

    /// `VCSTORE_TEST_PSO_DIR=<dir>` of `VCSTORE_DUMP_PSO` files: every
    /// `0x218-*.bin` goes into a container, which has to read as a compute
    /// program and translate.
    #[test]
    #[ignore = "needs VCSTORE_TEST_PSO_DIR"]
    fn loose_compute_dumps_translate() {
        let Some(dir) = std::env::var_os("VCSTORE_TEST_PSO_DIR") else { return };
        // A host with 32 lanes in a wave, as the run's GPU says.
        vcs_shader::emit::set_host_max_wave(32);
        let (mut seen, mut read, mut translated) = (0, 0, 0);
        let mut errors = std::collections::BTreeMap::<String, u32>::new();
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            if !entry.file_name().to_string_lossy().starts_with("0x218-") {
                continue;
            }
            let file = std::fs::read(entry.path()).unwrap();
            let parts = dumped_parts(&file);
            let [packet, hash, code, meta, ..] = parts.as_slice() else { continue };
            seen += 1;
            let container = fspx_container(&[(0, packet), (1, hash), (6, code), (7, meta)]);
            let c = vcs_shader::Container::parse(&container).unwrap();
            let part = c.part(vcs_shader::FourCC::ACCC).unwrap();
            match vcs_shader::native_programs(part.data) {
                Ok(programs) if programs.len() == 1 => read += 1,
                other => {
                    *errors.entry(format!("read: {:?}", other.err())).or_default() += 1;
                    continue;
                }
            }
            match vcs_shader::emit::translate(&container) {
                Ok(_) => translated += 1,
                Err(e) => *errors.entry(format!("translate: {e}")).or_default() += 1,
            }
        }
        eprintln!("{seen} dumps, {read} read, {translated} translated");
        for (what, n) in &errors {
            eprintln!("  {n:4} {what}");
        }
        assert!(seen > 0 && read == seen, "{seen} dumps, {read} read");
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    /// A compute pipeline's serialized parts, made up: an 8x4x2 group of
    /// wave32 lanes, two code dwords, no resources (the metadata's records
    /// end at once with the hash record).
    fn compute_parts() -> [Vec<u8>; 4] {
        let mut packet = vec![0u8; 0x1c];
        for (i, n) in [8u16, 4, 2].into_iter().enumerate() {
            packet[0x0c + 2 * i..0x0e + 2 * i].copy_from_slice(&n.to_le_bytes());
        }
        packet[0x12..0x14].copy_from_slice(&(1u16 << 4).to_le_bytes());
        packet[0x14..0x18].copy_from_slice(&3u32.to_le_bytes());
        packet[0x18..0x1c].copy_from_slice(&0x90u32.to_le_bytes());
        let metadata = vec![7u8; 20];
        let code = [0xbf81_0000u32, 0xbf81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>();
        let mut code_metadata = vec![0u8; 0x18 + 32];
        code_metadata[0..4].copy_from_slice(&0x403u32.to_le_bytes());
        code_metadata[4..8].copy_from_slice(&((0x18 + 32 - 0x14) as u32).to_le_bytes());
        code_metadata[8..12].copy_from_slice(&2u32.to_le_bytes());
        code_metadata[0x18] = 0x43;
        [packet, metadata, code, code_metadata]
    }

    /// The parts come back as the compiler's own containers carry them: the
    /// translator's reader finds the same program in them.
    #[test]
    fn serialized_compute_parts_read_as_a_shader_container() {
        let parts = compute_parts();
        let container = fspx_container_parts([&parts[0], &parts[1], &parts[2], &parts[3]]);
        let c = vcs_shader::Container::parse(&container).unwrap();
        assert_eq!(c.parts.len(), 1);
        let accc = c.part(vcs_shader::FourCC::ACCC).unwrap();
        let programs = vcs_shader::native_programs(accc.data).unwrap();
        assert_eq!(programs.len(), 1);
        let p = &programs[0];
        assert!(!p.wave64);
        assert_eq!(p.vgprs, 32);
        assert_eq!(p.code, parts[2]);
        match &p.io {
            vcs_shader::native::StageIo::Cs(cs) => {
                assert_eq!(cs.threads, [8, 4, 2]);
                assert_eq!(cs.rsrc2, 0x90);
            }
            other => panic!("not a compute program: {other:?}"),
        }
    }

    /// A compute pipeline's packet: a 7-dword packet our header names, the
    /// wave32 bit of dword 4 from its program (wave32 here), no geometry or
    /// tessellation bits, filler in dword 7; it leads back to the object.
    #[test]
    fn compute_packets_carry_wave32_and_lead_back() {
        let parts = compute_parts();
        let container = fspx_container_parts([&parts[0], &parts[1], &parts[2], &parts[3]]);
        let desc = ComputeHead {
            root: std::ptr::null(),
            stage: Bytecode {
                code: container.as_ptr(),
                size: container.len(),
            },
        };
        let mut p = std::ptr::null();
        assert_eq!(create_compute(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        // What the title's inlined code reads: the 8 dwords at offset 0x10.
        // SAFETY: `p` is one of our pipelines.
        let words = unsafe { *p.cast::<u8>().add(0x10).cast::<[u32; 8]>() };
        assert_eq!(words[0], 0xC005_FE00, "type 3, six body dwords");
        assert_eq!(words[1] & 3, 0);
        assert_ne!(words[4] & PACKET_WAVE32, 0, "wave32 program");
        assert_ne!(words[4] & PACKET_COMPUTE, 0);
        assert_eq!(u64::from(words[2]) | u64::from(words[3]) << 32, p as u64);
        assert_eq!((words[6], words[7]), (0, PACKET_FILLER));
        // SAFETY: `p` is live.
        assert_eq!(unsafe { pipeline_of_packet(&words[..7]) }, Some(p));
        let mut other = words;
        other[5] ^= 1;
        // SAFETY: as above.
        assert_eq!(unsafe { pipeline_of_packet(&other[..7]) }, None, "a packet the object does not hold");
    }

    /// Graphics packets: six dwords, then filler; the context hash's bits
    /// follow the stages (hull or domain: tessellation; geometry: geometry);
    /// a wave64 compute program leaves dword 4's wave32 bit clear; each
    /// pipeline has its own serial.
    #[test]
    fn graphics_packets_carry_their_stage_bits() {
        let plain = PacketKinds::default();
        let p = packet_with_serial(0x1234_5678_9ABC, plain, 7);
        assert_eq!(p, [0xC004_FE00, 7 << 2, 0x5678_9ABC, 0x1234, 0, 7, PACKET_FILLER, PACKET_FILLER]);
        let tess = PacketKinds {
            tessellation: true,
            geometry: true,
            ..plain
        };
        assert_eq!(packet_with_serial(0, tess, 1)[1] & 3, PACKET_TESSELLATION | PACKET_GEOMETRY);
        let wave64 = PacketKinds {
            compute: true,
            ..plain
        };
        assert_eq!(packet_with_serial(0, wave64, 1)[4], PACKET_COMPUTE);
        // Stage names alone (containers that do not read) still set the bits.
        // Containers are shared by content: each stage gets bytes of its own.
        let shader = |stage: &'static str| super::shader(stage, format!("packet test {stage}").as_bytes());
        let kinds = packet_kinds(&[shader("vertex"), shader("hull"), shader("domain"), shader("pixel")]);
        assert!(kinds.tessellation && !kinds.geometry && !kinds.compute);
        let kinds = packet_kinds(&[shader("vertex"), shader("geometry"), shader("pixel")]);
        assert!(kinds.geometry && !kinds.tessellation);
        assert_ne!(packet(0, plain)[5], packet(0, plain)[5]);
    }

    /// `DeserializeComputePipelineStateX` makes a pipeline of that container;
    /// one with a part missing or a program that does not read fails with
    /// `out` null.
    #[test]
    fn serialized_compute_pipelines_load() {
        let parts = compute_parts();
        let stage = |code: &[u8], meta: &[u8]| DeserializedStage {
            code: code.as_ptr(),
            code_size: code.len(),
            metadata: meta.as_ptr(),
            metadata_size: meta.len(),
        };
        let desc = |cs| DeserializeCompute {
            root: std::ptr::null(),
            packet: parts[0].as_ptr(),
            packet_size: parts[0].len(),
            metadata: parts[1].as_ptr(),
            metadata_size: parts[1].len(),
            cs,
        };
        let mut p = std::ptr::dangling();
        let whole = desc(stage(&parts[2], &parts[3]));
        assert_eq!(
            load_compute(&whole, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        let programs = pipeline(p).shaders[0].programs().expect("reads");
        let [program] = programs.as_slice() else { panic!("{} programs", programs.len()) };
        assert_eq!(program.code, parts[2]);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);

        let mut q = std::ptr::dangling();
        let no_code = desc(stage(&[], &parts[3]));
        assert_eq!(
            load_compute(&no_code, &PIPELINE_IIDS[0], &mut q),
            E_INVALIDARG
        );
        assert!(q.is_null());
        // The code's size disagrees with its metadata.
        let short = desc(stage(&parts[2][..4], &parts[3]));
        let mut r = std::ptr::dangling();
        assert_eq!(
            load_compute(&short, &PIPELINE_IIDS[0], &mut r),
            E_INVALIDARG
        );
        assert!(r.is_null());
    }

    /// The title's own serialized compute pipelines carry the shorter stage
    /// metadata (version 2 here, the records from +0x10): they load too, as
    /// a container whose program is that code.
    #[test]
    fn serialized_compute_pipelines_of_the_short_form_load() {
        let parts = compute_parts();
        let mut meta = [0u8; 0x10 + 32];
        meta[0..4].copy_from_slice(&2u32.to_le_bytes());
        let size = (meta.len() - 0xc) as u32;
        meta[4..8].copy_from_slice(&size.to_le_bytes());
        meta[8..12].copy_from_slice(&2u32.to_le_bytes());
        meta[12] = 0x40;
        meta[0x10] = 0x43;
        let desc = DeserializeCompute {
            root: std::ptr::null(),
            packet: parts[0].as_ptr(),
            packet_size: parts[0].len(),
            metadata: parts[1].as_ptr(),
            metadata_size: parts[1].len(),
            cs: DeserializedStage { code: parts[2].as_ptr(), code_size: parts[2].len(), metadata: meta.as_ptr(), metadata_size: meta.len() },
        };
        let mut p = std::ptr::null();
        assert_eq!(load_compute(&desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        let programs = pipeline(p).shaders[0].programs().expect("reads");
        assert_eq!(programs.len(), 1);
        assert_eq!(programs[0].code, parts[2]);
        assert_eq!(release_pipeline(p), 0);
    }

    /// Serialized graphics pipelines are refused with `out` null (their
    /// layouts are not known).
    #[test]
    fn serialized_graphics_pipelines_are_refused() {
        let blank = || DeserializedStage { code: std::ptr::null(), code_size: 0, metadata: std::ptr::null(), metadata_size: 0 };
        let desc = DeserializeGraphics {
            root: std::ptr::null(),
            packet: std::ptr::null(),
            packet_size: 0,
            metadata: std::ptr::null(),
            metadata_size: 0,
            stages: [blank(), blank(), blank(), blank(), blank(), blank(), blank()],
        };
        let mut p = std::ptr::dangling();
        assert_ne!(deserialize_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        assert!(p.is_null());
    }

    /// The dump of a description: one folder per distinct description, the
    /// parts as files, nothing for a part that is absent.
    #[test]
    fn deserialize_descriptions_are_dumped_once() {
        let parts = compute_parts();
        let desc = DeserializeCompute {
            root: std::ptr::null(),
            packet: parts[0].as_ptr(),
            packet_size: parts[0].len(),
            metadata: std::ptr::null(),
            metadata_size: 0,
            cs: DeserializedStage { code: parts[2].as_ptr(), code_size: parts[2].len(), metadata: parts[3].as_ptr(), metadata_size: parts[3].len() },
        };
        let dir = tempfile::tempdir().unwrap();
        let stages = std::slice::from_ref(&desc.cs);
        assert!(dump_into(dir.path(), (&raw const desc).cast(), stages, &["cs"]));
        assert!(!dump_into(dir.path(), (&raw const desc).cast(), stages, &["cs"]), "the same description once");
        let folders: Vec<_> = std::fs::read_dir(dir.path()).unwrap().flatten().collect();
        assert_eq!(folders.len(), 1);
        let folder = folders[0].path();
        assert_eq!(std::fs::read(folder.join("packet")).unwrap(), parts[0]);
        assert_eq!(std::fs::read(folder.join("cs.code")).unwrap(), parts[2]);
        assert_eq!(std::fs::read(folder.join("cs.meta")).unwrap(), parts[3]);
        assert!(!folder.join("metadata").exists());
    }

    /// Every `FSPX` blob in the title's FidelityFX upscaler, taken apart
    /// into the parts a deserialize description holds and put back with
    /// [`fspx_container`], reads as the same program as the blob itself.
    /// `VCSTORE_FFX_DLL` names the DLL (`amd_fidelityfx_upscaler_xbox.dll`).
    #[test]
    #[ignore = "needs the title's FidelityFX upscaler: set VCSTORE_FFX_DLL"]
    fn the_upscalers_serialized_pipelines_read_back() {
        let path = std::env::var_os("VCSTORE_FFX_DLL").expect("VCSTORE_FFX_DLL");
        let image = std::fs::read(path).unwrap();
        let le32 =
            |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        let mut checked = 0;
        let mut at = 0;
        while let Some(found) = image[at..].windows(4).position(|w| w == b"FSPX") {
            let start = at + found;
            at = start + 4;
            let Some(blob) = image.get(start..start + le32(&image, start + 12)) else {
                continue;
            };
            let part = |kind: usize| {
                (0..le32(blob, 8))
                    .map(|i| 16 + 16 * i)
                    .find(|&e| le32(blob, e) == kind)
                    .map(|e| {
                        let (offset, size) = (le32(blob, e + 4), le32(blob, e + 8));
                        &blob[offset..offset + size]
                    })
            };
            let (Some(packet), Some(metadata), Some(code), Some(meta)) =
                (part(0), part(1), part(6), part(7))
            else {
                continue;
            };
            let original = vcs_shader::native::fspx_program(blob).unwrap();
            let container = fspx_container_parts([packet, metadata, code, meta]);
            let back = vcs_shader::native::fspx_program(&container[0x2c..]).unwrap();
            assert_eq!(
                format!("{back:?}"),
                format!("{original:?}"),
                "blob at {start:#x}"
            );
            checked += 1;
        }
        assert!(checked > 0, "no FSPX blob found");
        println!("{checked} serialized pipelines read back");
    }

    /// A plain graphics description with a vertex and a pixel stage, as the
    /// title fills one: one `R8G8B8A8_UNORM` target, `D32_FLOAT` depth,
    /// triangles, one input element.
    fn plain_desc(vs: &[u8], ps: &[u8], semantic: &std::ffi::CStr) -> (D3D12_GRAPHICS_PIPELINE_STATE_DESC, Box<[D3D12_INPUT_ELEMENT_DESC; 1]>) {
        let elements = Box::new([D3D12_INPUT_ELEMENT_DESC {
            SemanticName: windows::core::PCSTR(semantic.as_ptr().cast()),
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            ..Default::default()
        }]);
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
            SampleMask: 0xF,
            InputLayout: D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: 1 },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            DSVFormat: DXGI_FORMAT_D32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.RasterizerState.CullMode = D3D12_CULL_MODE_FRONT;
        desc.DepthStencilState.DepthEnable = true.into();
        desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER;
        desc.BlendState.RenderTarget[0].BlendEnable = true.into();
        (desc, elements)
    }

    fn release_pipeline(p: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(p, 0x10)(p)
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let (desc, _elements) = plain_desc(&vs, &ps, c"POSITION");
        let desc: *const GraphicsHead = (&raw const desc).cast();
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(release_pipeline(p), 0);
        assert_eq!(release_pipeline(q), 0);
    }

    /// The plain description's graphics state reaches the host pipeline's
    /// description, as a stream's does (it was dropped: such pipelines got
    /// no host pipeline).
    #[test]
    fn plain_descriptions_carry_their_graphics_state() {
        let (vs, ps) = ([5u8, 1], [5u8, 2]);
        let (desc, elements) = plain_desc(&vs, &ps, c"TEXCOORD");
        let mut p = std::ptr::null();
        assert_eq!(create_graphics(std::ptr::null(), (&raw const desc).cast(), &PIPELINE_IIDS[0], &mut p), S_OK);
        drop(elements);
        let g = pipeline(p).host.graphics.as_deref().expect("graphics state");
        assert_eq!(g.topology, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE);
        assert_eq!((g.targets.NumRenderTargets, g.targets.RTFormats[0]), (1, DXGI_FORMAT_R8G8B8A8_UNORM));
        let (again, _e) = plain_desc(&vs, &ps, c"TEXCOORD");
        // SAFETY: a whole description.
        let fresh = unsafe { host::GraphicsState::from_desc(&again) };
        assert_eq!(g.describe(), fresh.describe());
        let text = g.describe();
        assert!(text.contains("TEXCOORD"), "{text}");
        assert_eq!(release_pipeline(p), 0);
    }

    /// The sample mask a list sets is part of the pipeline: D3D12 takes it with the
    /// pipeline, so the title's own pipeline serves the mask its description already
    /// gave, and every other mask gets one of its own, kept once per mask and named
    /// apart (its state, mask included, is what the library hashes).
    #[test]
    fn a_list_sample_mask_gets_a_pipeline_of_its_own() {
        let (vs, ps) = ([6u8, 1], [6u8, 2]);
        let (desc, _elements) = plain_desc(&vs, &ps, c"POSITION");
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), (&raw const desc).cast(), &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        let pl = pipeline(p);
        let base = Arc::as_ptr(&pl.host) as usize;
        // `plain_desc` gives 0xF: the draw's mask is already the title's.
        assert_eq!(Arc::as_ptr(&pending_for_mask(pl, 0xF)) as usize, base);
        let upper = pending_for_mask(pl, 0xffff_0000);
        assert_ne!(Arc::as_ptr(&upper) as usize, base, "another mask, another pipeline");
        assert_eq!(
            Arc::as_ptr(&pending_for_mask(pl, 0xffff_0000)) as usize,
            Arc::as_ptr(&upper) as usize,
            "a mask is made once"
        );
        let lower = pending_for_mask(pl, 1);
        assert_ne!(Arc::as_ptr(&lower) as usize, Arc::as_ptr(&upper) as usize);
        assert_eq!(pl.masks.lock().unwrap().len(), 2, "two masks, two pipelines");
        let state = pl.host.graphics.as_deref().expect("graphics state");
        let mut upper_state = state.clone();
        upper_state.sample_mask = 0xffff_0000;
        let mut lower_state = state.clone();
        lower_state.sample_mask = 1;
        assert_ne!(state.describe(), upper_state.describe(), "the mask is in the key");
        assert_ne!(upper_state.describe(), lower_state.describe());
        assert_eq!(release_pipeline(p), 0);
    }

    /// `CreateGraphicsPipelineStateX` takes the console's extended
    /// descriptions (types 0 to 3, 64 bytes each) and refuses a count without
    /// an array or a type it does not have; `CreateComputePipelineStateX`
    /// takes shader limits only (28 bytes each).
    #[test]
    fn extended_descriptions_are_checked() {
        let (vs, ps) = ([6u8, 1], [6u8, 2]);
        let (desc, _elements) = plain_desc(&vs, &ps, c"POSITION");
        let desc: *const GraphicsHead = (&raw const desc).cast();
        let mut ext = [0u8; 128];
        ext[64..68].copy_from_slice(&1u32.to_le_bytes());
        let mut p = std::ptr::null();
        assert_eq!(create_graphics_x(std::ptr::null(), desc, 2, ext.as_ptr(), &PIPELINE_IIDS[0], &mut p), S_OK);
        assert_eq!(shaders(p).len(), 2);
        assert_eq!(release_pipeline(p), 0);
        let mut q = std::ptr::null();
        assert_eq!(create_graphics_x(std::ptr::null(), desc, 1, std::ptr::null(), &PIPELINE_IIDS[0], &mut q), E_INVALIDARG);
        ext[64..68].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(create_graphics_x(std::ptr::null(), desc, 2, ext.as_ptr(), &PIPELINE_IIDS[0], &mut q), E_INVALIDARG);
        assert!(q.is_null());

        let parts = compute_parts();
        let container = fspx_container_parts([&parts[0], &parts[1], &parts[2], &parts[3]]);
        let cs = ComputeHead { root: std::ptr::null(), stage: Bytecode { code: container.as_ptr(), size: container.len() } };
        let limits = [0u8; 56];
        let mut c = std::ptr::null();
        assert_eq!(create_compute_x(std::ptr::null(), &cs, 2, limits.as_ptr(), &PIPELINE_IIDS[0], &mut c), S_OK);
        assert_eq!(release_pipeline(c), 0);
        let mut bad = limits;
        bad[28] = 1;
        let mut d = std::ptr::null();
        assert_eq!(create_compute_x(std::ptr::null(), &cs, 2, bad.as_ptr(), &PIPELINE_IIDS[0], &mut d), E_INVALIDARG);
        assert!(d.is_null());
    }

    /// A derived graphics pipeline shares its source's shaders, takes the
    /// descriptions' depth-stencil, rasterizer, blend and sample mask in
    /// place of the source's, keeps the rest, has a packet and serial of its
    /// own, and holds its source while it lives.
    #[test]
    fn derived_graphics_pipelines_change_only_what_they_name() {
        let (vs, ps) = ([8u8, 1], [8u8, 2]);
        let (desc, _elements) = plain_desc(&vs, &ps, c"POSITION");
        let mut src = std::ptr::null();
        assert_eq!(create_graphics(std::ptr::null(), (&raw const desc).cast(), &PIPELINE_IIDS[0], &mut src), S_OK);
        // Two descriptions: depth off (type 0), sample mask 0x3 (type 3).
        let mut descs = vec![0u8; 2 * DERIVED_GRAPHICS_SIZE];
        let depth = D3D12_DEPTH_STENCIL_DESC { DepthEnable: false.into(), DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS, ..Default::default() };
        // SAFETY: plain data, copied as bytes.
        let bytes = unsafe { std::slice::from_raw_parts((&raw const depth).cast::<u8>(), size_of::<D3D12_DEPTH_STENCIL_DESC>()) };
        descs[4..4 + bytes.len()].copy_from_slice(bytes);
        descs[DERIVED_GRAPHICS_SIZE..DERIVED_GRAPHICS_SIZE + 4].copy_from_slice(&3u32.to_le_bytes());
        descs[DERIVED_GRAPHICS_SIZE + 4..DERIVED_GRAPHICS_SIZE + 8].copy_from_slice(&3u32.to_le_bytes());
        let mut d = std::ptr::null();
        assert_eq!(create_derived_graphics(std::ptr::null(), src, 2, descs.as_ptr(), &PIPELINE_IIDS[0], &mut d), S_OK);
        let (s, g) = (pipeline(src), pipeline(d));
        assert!(Arc::ptr_eq(&s.shaders[0], &g.shaders[0]) && Arc::ptr_eq(&s.shaders[1], &g.shaders[1]));
        let (sg, dg) = (s.host.graphics.as_deref().unwrap(), g.host.graphics.as_deref().unwrap());
        assert!(sg.depth.DepthEnable.as_bool() && !dg.depth.DepthEnable.as_bool());
        assert_eq!((sg.sample_mask, dg.sample_mask), (0xF, 3));
        assert_eq!(sg.rasterizer.CullMode, dg.rasterizer.CullMode);
        assert_eq!(sg.targets.RTFormats[0], dg.targets.RTFormats[0]);
        assert_ne!(s.packet[5], g.packet[5], "a serial of its own");
        // The source lives while the derived pipeline does.
        assert_eq!(release_pipeline(src), 1);
        assert!(object::is_alive(src));
        assert_eq!(release_pipeline(d), 0);
        // A type past 7, a count without descriptions, a compute source.
        let mut src2 = std::ptr::null();
        assert_eq!(create_graphics(std::ptr::null(), (&raw const desc).cast(), &PIPELINE_IIDS[0], &mut src2), S_OK);
        let mut bad = vec![0u8; DERIVED_GRAPHICS_SIZE];
        bad[..4].copy_from_slice(&8u32.to_le_bytes());
        let mut e = std::ptr::dangling();
        assert_eq!(create_derived_graphics(std::ptr::null(), src2, 1, bad.as_ptr(), &PIPELINE_IIDS[0], &mut e), E_INVALIDARG);
        assert!(e.is_null());
        assert_eq!(create_derived_graphics(std::ptr::null(), src2, 1, std::ptr::null(), &PIPELINE_IIDS[0], &mut e), E_INVALIDARG);
        assert_eq!(create_derived_compute(std::ptr::null(), src2, 0, std::ptr::null(), &PIPELINE_IIDS[0], &mut e), E_INVALIDARG);
        assert_eq!(release_pipeline(src2), 0);
    }

    /// A derived compute pipeline: the same shader under other limits; a
    /// type other than shader limits, or a graphics source, is refused.
    #[test]
    fn derived_compute_pipelines_share_their_shader() {
        let parts = compute_parts();
        let container = fspx_container_parts([&parts[0], &parts[1], &parts[2], &parts[3]]);
        let cs = ComputeHead { root: std::ptr::null(), stage: Bytecode { code: container.as_ptr(), size: container.len() } };
        let mut src = std::ptr::null();
        assert_eq!(create_compute(std::ptr::null(), &cs, &PIPELINE_IIDS[0], &mut src), S_OK);
        let limits = [0u8; DERIVED_COMPUTE_SIZE];
        let mut d = std::ptr::null();
        assert_eq!(create_derived_compute(std::ptr::null(), src, 1, limits.as_ptr(), &PIPELINE_IIDS[0], &mut d), S_OK);
        assert!(Arc::ptr_eq(&pipeline(src).shaders[0], &pipeline(d).shaders[0]));
        assert_eq!(pipeline(src).packet[4], pipeline(d).packet[4], "the same wave32 and compute bits");
        let mut bad = limits;
        bad[0] = 1;
        let mut e = std::ptr::null();
        assert_eq!(create_derived_compute(std::ptr::null(), src, 1, bad.as_ptr(), &PIPELINE_IIDS[0], &mut e), E_INVALIDARG);
        assert_eq!(create_derived_graphics(std::ptr::null(), src, 0, std::ptr::null(), &PIPELINE_IIDS[0], &mut e), E_INVALIDARG);
        assert_eq!(release_pipeline(d), 0);
        assert_eq!(release_pipeline(src), 0);
    }

    /// Pipelines are found by the serial of their packet while they live: a
    /// pipeline with no host device has no host pipeline (asked without
    /// waiting), and a released one is not found.
    #[test]
    fn pipelines_are_found_by_their_serial_while_they_live() {
        let parts = compute_parts();
        let container = fspx_container_parts([&parts[0], &parts[1], &parts[2], &parts[3]]);
        let cs = ComputeHead { root: std::ptr::null(), stage: Bytecode { code: container.as_ptr(), size: container.len() } };
        let mut p = std::ptr::null();
        assert_eq!(create_compute(std::ptr::null(), &cs, &PIPELINE_IIDS[0], &mut p), S_OK);
        let serial = crate::pipeline_serial(p);
        assert_eq!(serials().get(&serial), Some(&(p as usize)));
        let began = std::time::Instant::now();
        if crate::host::host_made().is_none() {
            assert!(host_pipeline_of(serial).is_none());
        }
        assert!(began.elapsed() < std::time::Duration::from_secs(1), "never waits");
        assert!(object::is_alive(p), "the ask leaves the count as it was");
        assert_eq!(release_pipeline(p), 0);
        assert!(serials().get(&serial).is_none());
        assert!(host_pipeline_of(serial).is_none());
    }

    /// Device test (`VCSTORE_TEST_DEVICE=warp`; returns at once without):
    /// a console compute program, made into a pipeline by the title's call,
    /// gets a real host pipeline and root signature on the device, made by a
    /// worker after the first ask (asked again until it is there).
    #[test]
    fn a_console_compute_program_gets_a_host_pipeline_on_the_device() {
        if crate::host::host().is_none() {
            return;
        }
        let parts = compute_parts();
        let container = fspx_container_parts([&parts[0], &parts[1], &parts[2], &parts[3]]);
        let cs = ComputeHead { root: std::ptr::null(), stage: Bytecode { code: container.as_ptr(), size: container.len() } };
        let mut p = std::ptr::null();
        assert_eq!(create_compute_x(std::ptr::null(), &cs, 0, std::ptr::null(), &PIPELINE_IIDS[0], &mut p), S_OK);
        let serial = crate::pipeline_serial(p);
        let began = std::time::Instant::now();
        let made = loop {
            if let Some(made) = host_pipeline_of(serial) {
                break Some(made);
            }
            if make::missing_now(&pipeline(p).host) || began.elapsed() > std::time::Duration::from_secs(60) {
                break None;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert!(made.is_some(), "no host pipeline: {:?}", pipeline(p).shaders);
        assert_eq!(release_pipeline(p), 0);
    }

    /// Serializing is refused with every blob null; the title's pipeline
    /// library is unsupported, with `out` null.
    #[test]
    fn serializing_and_libraries_are_unsupported() {
        let mut blobs = [std::ptr::dangling_mut::<std::ffi::c_void>(); 16];
        assert_eq!(serialize::<16>(std::ptr::null(), std::ptr::null(), 0, blobs.as_mut_ptr()), UNSUPPORTED);
        assert!(blobs.iter().all(|b| b.is_null()));
        let mut lib = std::ptr::dangling();
        assert_eq!(create_library(std::ptr::null(), std::ptr::null(), 0, &PIPELINE_IIDS[0], &mut lib), UNSUPPORTED);
        assert!(lib.is_null());
    }

    /// A stream with the console's own subobjects (25 to 29) and the later
    /// standard ones (100 to 102) is read to its end: the render target
    /// formats after them are kept (reading stopped at the first of them),
    /// and depth-stencil 2 and rasterizer 2 give their state.
    #[test]
    fn streams_read_past_the_consoles_own_subobjects() {
        fn sub(stream: &mut Vec<u8>, kind: u32, size: usize, fill: impl Fn(&mut [u8])) {
            let mut s = vec![0u8; size];
            s[..4].copy_from_slice(&kind.to_le_bytes());
            fill(&mut s);
            stream.extend(s);
        }
        fn word(s: &mut [u8], at: usize, v: u32) {
            s[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let vs = [7u8; 3];
        let mut stream = Vec::new();
        sub(&mut stream, 1, 24, |s| {
            s[8..16].copy_from_slice(&(vs.as_ptr() as u64).to_le_bytes());
            s[16..24].copy_from_slice(&(vs.len() as u64).to_le_bytes());
        });
        for (kind, size) in [(25, 40), (26, 32), (27, 64), (28, 16), (29, 32)] {
            sub(&mut stream, kind, size, |_| {});
        }
        // Depth-stencil 2 (from +4): depth on, func GREATER (5), stencil on,
        // front masks 0x12 and 0x34, depth bounds on.
        sub(&mut stream, 100, 64, |s| {
            word(s, 4, 1);
            word(s, 8, 1);
            word(s, 12, 5);
            word(s, 16, 1);
            s[4 + 32] = 0x12;
            s[4 + 33] = 0x34;
            word(s, 4 + 56, 1);
        });
        // Rasterizer 2 (from +4): solid (3), cull front (2), depth bias 3.6.
        sub(&mut stream, 102, 48, |s| {
            word(s, 4, 3);
            word(s, 8, 2);
            s[16..20].copy_from_slice(&3.6f32.to_le_bytes());
        });
        sub(&mut stream, 15, 40, |s| {
            word(s, 4, DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32);
            word(s, 36, 1);
        });
        let g = read_stream_graphics(&stream);
        assert_eq!((g.targets.NumRenderTargets, g.targets.RTFormats[0]), (1, DXGI_FORMAT_R16G16B16A16_FLOAT));
        assert!(g.depth.DepthEnable.as_bool() && g.depth.StencilEnable.as_bool() && g.depth_bounds);
        assert_eq!(g.depth.DepthFunc, D3D12_COMPARISON_FUNC_GREATER);
        assert_eq!((g.depth.StencilReadMask, g.depth.StencilWriteMask), (0x12, 0x34));
        assert_eq!((g.rasterizer.CullMode, g.rasterizer.DepthBias), (D3D12_CULL_MODE_FRONT, 4));
        assert_eq!(subobject(100).map(|s| s.0), Some(64));
        assert_eq!(subobject(101).map(|s| s.0), Some(48));
        assert_eq!(subobject(102).map(|s| s.0), Some(48));
    }

    /// The stream layout the title builds: root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }
}

#[cfg(test)]
mod safety_tests {
    use super::*;
    use crate::object::{S_OK, slot};

    struct PipelineGuard(This);
    impl PipelineGuard {
        fn release_now(&mut self) -> u32 {
            let ptr = std::mem::replace(&mut self.0, std::ptr::null());
            if ptr.is_null() {
                0
            } else {
                slot::<extern "system" fn(This) -> u32>(ptr, 0x10)(ptr)
            }
        }
    }
    impl Drop for PipelineGuard {
        fn drop(&mut self) {
            let _ = self.release_now();
        }
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn unaligned_stream_yields_its_shaders() {
        let vs = [1u8, 2, 3, 4];
        let mut backing = [0u64; 5];
        // SAFETY: `backing` is 40 contiguous bytes; slicing at +1 leaves 39
        // bytes and guarantees non-8-byte alignment.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), size_of_val(&backing))
        };
        let stream = &mut bytes[1..25];
        assert_ne!(stream.as_ptr() as usize % 8, 0);
        stream[0..4].copy_from_slice(&1u32.to_le_bytes());
        stream[8..16].copy_from_slice(&(vs.as_ptr() as usize).to_le_bytes());
        stream[16..24].copy_from_slice(&vs.len().to_le_bytes());

        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut raw = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut raw),
            S_OK
        );
        let mut p = PipelineGuard(raw);
        assert_eq!(shaders(p.0), [("vertex", vs.to_vec())]);
        assert_eq!(p.release_now(), 0);
    }

    #[test]
    fn truncated_shader_subobject_does_not_read_past_stream() {
        let mut stream = [0u8; 16];
        stream[0..4].copy_from_slice(&1u32.to_le_bytes());
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut raw = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut raw),
            S_OK
        );
        let mut p = PipelineGuard(raw);
        assert!(shaders(p.0).is_empty());
        assert_eq!(p.release_now(), 0);
    }
}
