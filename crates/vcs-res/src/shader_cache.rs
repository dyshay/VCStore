// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/shader_cache.rs at 3126bff1, adapted for VCStore.
//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, and [`FORMAT`] raised.

use std::path::PathBuf;
use std::sync::{Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

use vcs_pipeline::{Cache, CacheKey, Converter};
use vcs_shader::emit::{HostShader, StaticSampler, UserData};
use vcs_shader::resource::RootIndexedView;
use vcs_shader::{HwStage, RootType};

/// The form of an entry. This file is not part of the translator's
/// fingerprint (`build.rs`), so a change to `encode` or `decode` that old
/// entries do not read back right must raise it.
pub(crate) const FORMAT: u32 = 1;

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
/// `VCSTORE_SHADER_CACHE_DAYS=n`: entries not used for `n` days are removed,
/// on a thread of their own (a folder kept every translation each translator
/// change made: 77,082 entries, 2.7 GB).
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let days = std::env::var("VCSTORE_SHADER_CACHE_DAYS").ok().and_then(|v| v.parse::<u64>().ok());
            if let Some(days) = days.filter(|&d| d > 0) {
                let cache = cache.clone();
                let max_age = std::time::Duration::from_secs(days * 24 * 60 * 60);
                let _ = std::thread::Builder::new()
                    .name("shader cache prune".into())
                    .spawn(move || {
                        cache.prune(max_age);
                    });
            }
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Switches VIctory keyed by hand, by name and value. Without them there, a
/// run with `VCSTORE_WAVE_WIDE=0` was served the translations an earlier run
/// of the same executable had cached with the switch unset. VCStore keys
/// every switch the translator's source reads (`vcs_shader::emit::switches`,
/// found by its build script, so a new one cannot be missed) and these too,
/// for those read outside the translator.
const KEYED: [&str; 45] = [
    "VCSTORE_WAVE_WIDE",
    "VCSTORE_WAVE_DEEP_SKIPS",
    "VCSTORE_WAVE_OWN_BITS",
    "VCSTORE_WAVE_LOCAL",
    "VCSTORE_LDS_WRITE_ONLY_OK",
    "VCSTORE_LDS_LAST_RESORT",
    "VCSTORE_WAVE_WIDE_FALLBACK",
    "VCSTORE_WAVE_WIDE_FALLBACK_SKIP",
    "VCSTORE_F16_NEAREST",
    "VCSTORE_FILTER_3D",
    "VCSTORE_HELPER_OWN",
    "VCSTORE_FIRSTLANE_OWN",
    "VCSTORE_FIRST_HALF",
    "VCSTORE_STRICT_JOINS",
    "VCSTORE_UNIFORM_LOADS",
    "VCSTORE_MESH_OUTPUT_STRICT",
    "VCSTORE_BVH_FENCES",
    "VCSTORE_BVH_BOUNDS",
    "VCSTORE_BVH_MISS",
    "VCSTORE_SHADOW_RAYS_LIT",
    "VCSTORE_NAN_SCRUB",
    "VCSTORE_MEMORY_NEAR",
    "VCSTORE_MESH_LINK",
    "VCSTORE_QUAD_DIVERGENT",
    "VCSTORE_THREAD_TICKET",
    "VCSTORE_LDS_LOOP_ATOMICS",
    "VCSTORE_LDS_BOUNDS",
    "VCSTORE_LDS_BOUNDS_EXEMPT",
    "VCSTORE_LDS_MESH_FREE",
    "VCSTORE_RAW_HIGH",
    "VCSTORE_LOOPS_WAVE",
    "VCSTORE_LDS_FIRST_INIT",
    "VCSTORE_LDS_INIT_HOIST",
    "VCSTORE_HDR_CLAMP",
    "VCSTORE_SAMPLED_MARKS",
    "VCSTORE_SAFE_SINGLE_WAVE",
    "VCSTORE_CODE_TABLE_AFTER",
    "VCSTORE_WAVE_FOLDED",
    "VCSTORE_WAVE_FOLDED_ONLY",
    "VCSTORE_WAVE_FOLDED_SKIP",
    "VCSTORE_WAVE_PAIR",
    "VCSTORE_WAVE_PAIR_NOT",
    "VCSTORE_MINMAX_NONZERO",
    "VCSTORE_MED3_CLAMP",
    "VCSTORE_VMEM_ALIGN4",
];

/// Switches the translator reads that change no translation: what it says
/// or writes out beside one, the adapter and debug layer, where its tools
/// are, and its tests' (VIctory's list, checked by its tests). Every other
/// switch it reads is in the key, a new one included until it is listed
/// here.
const NOT_OUTPUT: &[&str] = &[
    "VCSTORE_WAVE_WHY",
    "VCSTORE_HW_RT_WHY",
    "VCSTORE_KNOWN_SHADERS",
    "VCSTORE_FOLD_DUMP",
    "VCSTORE_DESC_WHY",
    "VCSTORE_EMIT_DUMP",
    "VCSTORE_SHADER_CENSUS",
    "VCSTORE_ADAPTER",
    "VCSTORE_WARP",
    "VCSTORE_D3D12_DEBUG",
    "VCSTORE_DXIL",
    "VCSTORE_PC_DXC",
    "VCSTORE_CONSOLE_DXC",
    "VCSTORE_DIFF_ONLY",
    "VCSTORE_PROBE",
    "VCSTORE_REF_VS",
    "VCSTORE_REF_PS",
    "VCSTORE_SHADER_SOURCE_HASH",
    "VCSTORE_SHADER_SWITCHES",
    "VCSTORE_REQUIRE_HW_GPU",
];

/// What the host is, as far as the form of a translation depends on it:
/// probed **once, at start, with the device**, and written down for preload
/// children, which have no device of their own. VIctory probed some of them
/// lazily, on first use, so a preload without a device computed another key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostFacts {
    /// The widest wave the host runs (32 on NVIDIA).
    pub wave: u32,
    /// The null slot of the host's shader-visible view heap, its last: a view
    /// index past it reads it (0: no limit).
    pub view_limit: u32,
    /// The guard after the view heap's direct region (`T`): an index a
    /// program computes into the whole view heap is clamped to it (0: none).
    pub view_direct: u32,
    /// The same for the sampler heap (0: none).
    pub sampler_direct: u32,
    /// Whether views are read raw (the translator's raw views).
    pub raw_views: u32,
    /// The RDNA float forms in use (0 off RDNA).
    pub rdna: u32,
    /// Whether ray tracing runs on the card's hardware (traversal loops
    /// lifted to ray queries).
    pub hw_rt: bool,
}

impl HostFacts {
    /// The facts of this host, probed with the device (call it after the
    /// device is made), and given to the translator ([`HostFacts::apply`]).
    /// The view heap's limit and direct regions are the ones
    /// [`crate::seam::Descriptors::probe_view_limit`] returns, not read back
    /// from the translator.
    pub fn probed() -> Self {
        let heaps = crate::seam::descriptors().probe_view_limit();
        crate::seam::ray_tracing().requested();
        let [wave, _, raw_views, rdna] = vcs_shader::emit::host_settings();
        let facts = Self {
            wave,
            view_limit: 0,
            view_direct: 0,
            sampler_direct: 0,
            raw_views,
            rdna,
            hw_rt: vcs_shader::emit::hw_rt(),
        }
        .with_heaps(heaps);
        facts.apply();
        facts
    }

    /// These facts with the host heaps `heaps` (`None`: no limit).
    pub fn with_heaps(self, heaps: Option<vcs_desc::HostHeaps>) -> Self {
        let [view_limit, view_direct, sampler_direct] = heaps.map_or([0; 3], |h| h.clamps());
        Self { view_limit, view_direct, sampler_direct, ..self }
    }

    /// Tells the translator the heap facts: what [`HostFacts::probed`] does
    /// with the device's, and what a preload child does with its parent's
    /// ([`HostFacts::parse`]) before it translates.
    pub fn apply(&self) {
        vcs_shader::emit::set_view_heap_limit(self.view_limit);
        vcs_shader::emit::set_direct_bounds(self.view_direct, self.sampler_direct);
    }

    /// One line, for a preload child to read back ([`HostFacts::parse`]).
    pub fn to_line(&self) -> String {
        format!(
            "wave={} view_limit={} view_direct={} sampler_direct={} raw_views={} rdna={} hw_rt={}",
            self.wave,
            self.view_limit,
            self.view_direct,
            self.sampler_direct,
            self.raw_views,
            self.rdna,
            u8::from(self.hw_rt)
        )
    }

    /// The facts of [`HostFacts::to_line`]; `None` if a field is missing.
    pub fn parse(line: &str) -> Option<Self> {
        let field = |name: &str| {
            line.split_whitespace()
                .find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='))
                .and_then(|v| v.parse::<u32>().ok())
        };
        Some(Self {
            wave: field("wave")?,
            view_limit: field("view_limit")?,
            view_direct: field("view_direct")?,
            sampler_direct: field("sampler_direct")?,
            raw_views: field("raw_views")?,
            rdna: field("rdna")?,
            hw_rt: field("hw_rt")? != 0,
        })
    }
}

/// Everything a translation depends on besides the program: the translator
/// (its source hash and our entries' format), every switch that can change
/// its output (by name, presence and value), the settings the translator
/// derives from them, and the host's facts. Built in one place,
/// [`Settings::gather`], with no default filled in by a caller: in VIctory a
/// preload filled in play's defaults for switches its launcher did not set,
/// computed another key, and after a 47-minute preload the game found none
/// of its translations (`a5f5974b`, `3126bff1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    fixed: Vec<u8>,
    host: HostFacts,
    /// The switches set, as `NAME=value`, for the log line.
    set: Vec<String>,
}

impl Settings {
    /// The settings of a process whose switches `env` reads and whose host
    /// is `host`. Preload, game and replay call this and nothing else.
    pub fn gather(env: &dyn Fn(&str) -> Option<std::ffi::OsString>, host: HostFacts) -> Self {
        let mut names: Vec<&str> =
            vcs_shader::emit::switches().filter(|n| !NOT_OUTPUT.contains(n)).chain(KEYED).collect();
        names.sort_unstable();
        names.dedup();
        let mut fixed = Vec::new();
        fixed.extend_from_slice(b"vcstore translation\0");
        fixed.extend_from_slice(env!("VCSTORE_TRANSLATOR").as_bytes());
        fixed.extend_from_slice(&FORMAT.to_le_bytes());
        let mut set = Vec::new();
        for name in names {
            let value = env(name);
            fixed.extend_from_slice(name.as_bytes());
            append_setting_value(&mut fixed, value.as_deref());
            if let Some(v) = value {
                set.push(format!("{name}={}", v.to_string_lossy()));
            }
        }
        // Settings the translator derives from those switches (its own
        // reading of them: a derived default changes the key too).
        fixed.extend_from_slice(&vcs_shader::emit::loop_limit().to_le_bytes());
        fixed.push(vcs_shader::emit::group_sync());
        fixed.extend_from_slice(&vcs_shader::emit::shader_opt().to_le_bytes());
        fixed.push(u8::from(vcs_shader::emit::bvh_miss()));
        fixed.push(u8::from(vcs_shader::emit::early_depth()));
        fixed.push(u8::from(vcs_shader::emit::sampled_marks_on()));
        fixed.push(u8::from(vcs_shader::emit::bvh_no_hit()));
        fixed.push(u8::from(vcs_shader::emit::constants_raw()));
        fixed.push(u8::from(vcs_shader::emit::hw_rt_lift()));
        if let Some(knee) = vcs_shader::emit::particle_knee() {
            fixed.extend_from_slice(b"particle knee");
            fixed.extend_from_slice(&knee.to_bits().to_le_bytes());
        }
        // And the host.
        fixed.extend_from_slice(host.to_line().as_bytes());
        Self { fixed, host, set }
    }

    /// The settings of this process: its environment and the host facts
    /// probed now, gathered once.
    pub fn current() -> &'static Settings {
        static CURRENT: OnceLock<Settings> = OnceLock::new();
        CURRENT.get_or_init(|| {
            let limit = vcs_shader::emit::loop_limit();
            if limit != vcs_shader::emit::DEFAULT_LOOP_LIMIT {
                tracing::warn!(limit, "VCSTORE_SHADER_LOOP_LIMIT: translated loops stop sooner");
            }
            let settings = Settings::gather(&|name| std::env::var_os(name), HostFacts::probed());
            settings.log();
            settings
        })
    }

    /// The digest of the settings alone, for keys that name every
    /// translation of a run (the pipeline book's).
    pub fn digest(&self) -> [u8; 32] {
        *blake3::hash(&self.fixed).as_bytes()
    }

    /// The host facts the settings were gathered with.
    pub fn host(&self) -> HostFacts {
        self.host
    }

    /// Logs the key's parts at start, so a preload's and a game's can be
    /// compared line by line.
    fn log(&self) {
        tracing::info!(
            settings = %&blake3::Hash::from(self.digest()).to_hex()[..16],
            host = %self.host.to_line(),
            set = %self.set.join(" "),
            "shader translations keyed"
        );
    }
}

/// **The** translation key: a program and the [`Settings`] it is translated
/// under. Preload, game and replay use this function and no other, so a
/// preload's cache is the game's.
pub fn translation_key(program: &[u8], settings: &Settings) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&settings.fixed);
    hash.update(&(program.len() as u64).to_le_bytes());
    hash.update(program);
    *hash.finalize().as_bytes()
}

/// Unset can select a built-in policy while an explicitly empty value opts out.
/// Encode presence separately. Environment values cannot contain a NUL.
fn append_setting_value(bytes: &mut Vec<u8>, value: Option<&std::ffi::OsStr>) {
    bytes.push(b'=');
    bytes.push(u8::from(value.is_some()));
    if let Some(value) = value {
        bytes.extend_from_slice(value.as_encoded_bytes());
    }
    bytes.push(0);
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`vcstore shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// Translations the pipeline workers run at once, when
/// `VCSTORE_TRANSLATE_JOBS` is set: `n`, or `auto` for the host's
/// processors less the title's (an Xbox Series title has 7 cores, 14
/// threads), at least one. Unset, the workers translate as many as they
/// are. The title's own threads never wait here: a draw that asks for a
/// shader first translates it at once.
const TITLE_THREADS: usize = 14;

struct Turns {
    limit: usize,
    busy: Mutex<usize>,
    free: Condvar,
}

struct Turn<'a>(&'a Turns);

impl Turns {
    fn new(limit: usize) -> Self {
        Self { limit: limit.max(1), busy: Mutex::new(0), free: Condvar::new() }
    }

    fn take(&self) -> Turn<'_> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        while *busy >= self.limit {
            busy = self.free.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
        *busy += 1;
        Turn(self)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        self.0.free.notify_one();
    }
}

/// A turn to translate when this is a pipeline worker (`pipeline::make`)
/// and `VCSTORE_TRANSLATE_JOBS` asks for a limit.
fn worker_turn() -> Option<Turn<'static>> {
    static TURNS: OnceLock<Option<Turns>> = OnceLock::new();
    if !std::thread::current().name().is_some_and(|n| n.starts_with("vcstore-pipelines-")) {
        return None;
    }
    let turns = TURNS.get_or_init(|| {
        let asked = std::env::var("VCSTORE_TRANSLATE_JOBS").ok()?;
        let processors = std::thread::available_parallelism().map_or(2, |n| n.get());
        let limit = match asked.trim() {
            "auto" => processors.saturating_sub(TITLE_THREADS),
            n => n.parse().ok()?,
        };
        tracing::info!(limit = limit.max(1), "translations at once on the pipeline workers");
        Some(Turns::new(limit))
    });
    turns.as_ref().map(Turns::take)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    shader_variant(container, None)
}

pub(crate) enum MeshLink<'a> {
    Pixel { masked: bool },
    Mesh(Option<&'a [u8]>),
}

pub(crate) fn linked_shader(container: &[u8], link: MeshLink<'_>) -> Result<HostShader, String> {
    shader_variant(container, Some(link))
}

/// The translation of a pixel shader container for draws under the
/// console's sample mask (`vcs_shader::emit::with_pixel_mask`), cached
/// apart from its plain one.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn host_shader_masked(container: &[u8]) -> Result<HostShader, String> {
    shader_variant_as(container, None, true)
}

fn shader_variant(container: &[u8], link: Option<MeshLink<'_>>) -> Result<HostShader, String> {
    shader_variant_as(container, link, false)
}

fn variant_masked(link: Option<&MeshLink<'_>>, masked: bool) -> bool {
    masked || matches!(link, Some(MeshLink::Pixel { masked: true }))
}

fn variant_key(
    base: [u8; 32],
    link: Option<&MeshLink<'_>>,
    masked: bool,
) -> [u8; 32] {
    let masked = variant_masked(link, masked);
    let mut key = base;
    if let Some(link) = link {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        match link {
            MeshLink::Pixel { .. } => {
                hasher.update(b"linked pixel");
            }
            MeshLink::Mesh(pixel) => {
                hasher.update(b"linked mesh");
                if let Some(pixel) = pixel {
                    hasher.update(pixel);
                }
            }
        }
        key = *hasher.finalize().as_bytes();
    }
    if masked {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        hasher.update(b"pixel-mask");
        key = *hasher.finalize().as_bytes();
    }
    key
}

fn shader_variant_as(container: &[u8], link: Option<MeshLink<'_>>, masked: bool) -> Result<HostShader, String> {
    let masked = variant_masked(link.as_ref(), masked);
    use vcs_shader::emit;
    // (The container's name as run logs give it, for the settings that name programs.)
    let translate = |c: &[u8]| {
        let _turn = worker_turn();
        let hash = blake3::hash(c).to_hex();
        let run = || match &link {
            None => emit::translate(c),
            Some(MeshLink::Pixel { .. }) => emit::link_pixel(c),
            Some(MeshLink::Mesh(pixel)) => emit::link_mesh(c, *pixel),
        };
        emit::with_program(&hash[..16], || {
            let out = if masked { emit::with_pixel_mask(run) } else { run() };
            // (The programs still held to their header's LDS size, to find the face ones
            // missing from the exempt list.)
            #[cfg(feature = "diagnostics")]
            if emit::lds_clamped() > 0 {
                tracing::info!(
                    shader = %&hash[..16],
                    accesses = emit::lds_clamped(),
                    mesh = emit::lds_clamped_mesh(),
                    "LDS bounds kept"
                );
            }
            out
        })
        .map_err(|e| e.to_string())
    };
    let key = variant_key(translation_key(container, Settings::current()), link.as_ref(), masked);
    let shader = match CACHE.get() {
        Some(cache) => cached(cache, &key, container, translate),
        None => translate(container),
    }?;
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.static_samplers);
    Ok(shader)
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out, retaining the shader for the caller.
struct Translate<F> {
    translate: F,
    produced: Mutex<Option<HostShader>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        let encoded = encode(&shader);
        *self.produced.lock().unwrap_or_else(|e| e.into_inner()) = Some(shader);
        Ok(encoded)
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let mut converter = Translate {
        translate,
        produced: Mutex::new(None),
    };
    let key = CacheKey::new(&converter, &input);
    let path = cache.path_for(&key);
    if let Some(shader) = std::fs::read(&path).ok().and_then(|bytes| decode(&bytes)) {
        if !vcs_shader::emit::sampled_marks_on() && shader.root_uavs.contains(&vcs_shader::emit::SLOT_SAMPLED) {
            tracing::debug!(
                entry = %entry_name(&path),
                "shader cache entry carries SLOT_SAMPLED while VCSTORE_SAMPLED_MARKS=0; translating again"
            );
            let _ = std::fs::remove_file(&path);
        } else {
            HITS.fetch_add(1, Ordering::Relaxed);
            Cache::mark_used(&path);
            tracing::debug!(entry = %entry_name(&path), "shader from the cache");
            return Ok(shader);
        }
    }

    let published = cache.convert_and_store(&key, &converter, &input);
    if let Some(shader) = converter.produced.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
        MISSES.fetch_add(1, Ordering::Relaxed);
        match published {
            Ok(()) => tracing::debug!(entry = %entry_name(&path), "shader translated and cached"),
            Err(error) => tracing::debug!(entry = %entry_name(&path), %error, "shader translated, cache write failed"),
        }
        return Ok(shader);
    }
    Err(format!("{:#}", published.expect_err("successful conversion retains its shader")))
}

/// An entry's name without the folders above it (they are the user's).
fn entry_name(path: &std::path::Path) -> String {
    let parent = path.parent().and_then(|p| p.file_name()).unwrap_or_default();
    format!("<path>/{}/{}", parent.to_string_lossy(), path.file_name().unwrap_or_default().to_string_lossy())
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Exact VSH1 serialized size: ten fixed words, byte payloads and records.
fn encoded_len(s: &HostShader) -> usize {
    40 + s.dxil.len()
        + 16 * s.user_data.len()
        + 16 * s.samplers.len()
        + 40 * s.static_samplers.len()
        + s.root_cbvs.len()
        + s.root_srvs.len()
        + s.root_uavs.len()
        + 20 * s.root_indexed_views.len()
        + ray_queries_len(&s.ray_queries)
}

/// With hardware ray tracing: the ray queries' record after the rest, none for
/// a program without any (so the entries of every other one are as before).
fn ray_queries_len(q: &vcs_shader::emit::RayQueries) -> usize {
    if *q == vcs_shader::emit::RayQueries::default() {
        return 0;
    }
    16 + 12 * q.tlas_srvs.len() + q.why.as_ref().map_or(0, String::len)
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    // Allocate once; avoid growing and copying a potentially large DXIL
    // payload when its metadata is appended.
    let mut out = Vec::with_capacity(encoded_len(s));
    out.extend_from_slice(MAGIC);
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    let q = &s.ray_queries;
    if ray_queries_len(q) > 0 {
        word(&mut out, q.tlas_srvs.len() as u32);
        for &(tlas, table, dword) in &q.tlas_srvs {
            word(&mut out, u32::from(tlas));
            word(&mut out, u32::from(table));
            word(&mut out, dword);
        }
        word(&mut out, u32::from(q.found[0]) | u32::from(q.found[1]) << 16);
        word(&mut out, u32::from(q.lifted[0]) | u32::from(q.lifted[1]) << 16);
        let why = q.why.as_deref().unwrap_or("");
        word(&mut out, why.len() as u32);
        out.extend(why.as_bytes());
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        // Reject impossible record counts before allocation or iteration.
        // Division avoids overflow even when a corrupt count is u32::MAX.
        fn count(&mut self, stride: usize) -> Option<usize> {
            let n = self.word()? as usize;
            (n <= self.0.len() / stride).then_some(n)
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.count(16)?;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.count(16)?;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.count(40)?;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.count(20)?;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let mut ray_queries = vcs_shader::emit::RayQueries::default();
    if !r.0.is_empty() {
        let n = r.count(12)?;
        for _ in 0..n {
            ray_queries.tlas_srvs.push((
                u8::try_from(r.word()?).ok()?,
                u8::try_from(r.word()?).ok()?,
                r.word()?,
            ));
        }
        let (found, lifted) = (r.word()?, r.word()?);
        ray_queries.found = [found as u16, (found >> 16) as u16];
        ray_queries.lifted = [lifted as u16, (lifted >> 16) as u16];
        let why = r.list()?;
        if !why.is_empty() {
            ray_queries.why = Some(String::from_utf8(why).ok()?);
        }
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        ray_queries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic host, as a parent process writes its facts down: NVIDIA's
    /// view heap with `desc`'s default layouts.
    const FACTS: HostFacts = HostFacts {
        wave: 32,
        view_limit: 999_999,
        view_direct: 720_896,
        sampler_direct: 1024,
        raw_views: 1,
        rdna: 0,
        hw_rt: false,
    };

    /// The facts of a host whose `Descriptors` seam returned the default
    /// layouts over `views`.
    fn probed_with(views: u32) -> HostFacts {
        let heaps = vcs_desc::HostHeaps::over(vcs_desc::ViewLimit { views }).expect("layouts");
        FACTS.with_heaps(Some(heaps))
    }

    /// The launcher's switches: what a user's launcher sets, the same for
    /// the preload and the game.
    fn launcher() -> std::collections::HashMap<&'static str, std::ffi::OsString> {
        [("VCSTORE_WAVE_WIDE", "0"), ("VCSTORE_BVH_MISS", "1"), ("VCSTORE_LOOPS_WAVE", "")]
            .into_iter()
            .map(|(k, v)| (k, std::ffi::OsString::from(v)))
            .collect()
    }

    /// The preload's path: a child process, without a device, given the
    /// launcher's switches and the facts its parent probed and wrote down.
    fn preload_settings(env: &std::collections::HashMap<&'static str, std::ffi::OsString>) -> Settings {
        let written = FACTS.to_line();
        let facts = HostFacts::parse(&written).expect("the parent's facts read back");
        Settings::gather(&|name| env.get(name).cloned(), facts)
    }

    /// The game's path: the launcher's switches and the facts probed with
    /// the device at start.
    fn game_settings(env: &std::collections::HashMap<&'static str, std::ffi::OsString>) -> Settings {
        Settings::gather(&|name| env.get(name).cloned(), probed_with(1_000_000))
    }

    /// The design's test (part 2, 3.4): for the same launcher, the preload
    /// and the game compute the same key for every program, through the one
    /// key function.
    #[test]
    fn preload_and_game_compute_the_same_translation_key() {
        let env = launcher();
        let (preload, game) = (preload_settings(&env), game_settings(&env));
        assert_eq!(preload, game);
        for program in [&b""[..], b"a program", &[0u8; 4096]] {
            assert_eq!(translation_key(program, &preload), translation_key(program, &game));
        }
        assert_ne!(translation_key(b"one", &game), translation_key(b"two", &game));
    }

    /// VIctory's failure: a preload that filled in play's default for a
    /// switch its launcher left unset keyed another set of translations.
    /// The key tells unset from set, so such a caller is caught by the test
    /// above rather than by a 47-minute preload.
    #[test]
    fn a_default_filled_in_by_a_caller_changes_the_key() {
        let env = launcher();
        let mut filled = env.clone();
        let unset = vcs_shader::emit::switches()
            .find(|n| !env.contains_key(n) && !NOT_OUTPUT.contains(n))
            .expect("an output switch the launcher left unset");
        filled.insert(unset, std::ffi::OsString::from("0"));
        assert_ne!(
            translation_key(b"p", &preload_settings(&filled)),
            translation_key(b"p", &game_settings(&env))
        );
        // And an empty value is not an unset one.
        let mut empty = env.clone();
        empty.insert(unset, std::ffi::OsString::new());
        assert_ne!(game_settings(&empty), game_settings(&env));
    }

    /// Each host fact is in the key: a translation for a 64-lane host or
    /// another view limit is never served to this one.
    #[test]
    fn every_host_fact_is_in_the_key() {
        let env = launcher();
        let base = translation_key(b"p", &game_settings(&env));
        let others = [
            HostFacts { wave: 64, ..FACTS },
            HostFacts { view_limit: 1 << 20, ..FACTS },
            HostFacts { view_direct: 1 << 19, ..FACTS },
            HostFacts { sampler_direct: 512, ..FACTS },
            HostFacts { raw_views: 0, ..FACTS },
            HostFacts { rdna: 15, ..FACTS },
            HostFacts { hw_rt: true, ..FACTS },
        ];
        for facts in others {
            assert_ne!(translation_key(b"p", &Settings::gather(&|n| env.get(n).cloned(), facts)), base, "{facts:?}");
        }
    }

    /// The view limit the `Descriptors` seam returns is in the key: the same
    /// probe gives the same key, another limit another key.
    #[test]
    fn a_different_view_limit_gives_a_different_key() {
        let env = launcher();
        let key = |views| translation_key(b"p", &Settings::gather(&|n| env.get(n).cloned(), probed_with(views)));
        assert_eq!(probed_with(1_000_000), FACTS);
        assert_eq!(key(1_000_000), key(1_000_000));
        assert_ne!(key(1_000_000), key(1 << 21));
        // No `desc` (no limit known) is a host of its own too.
        let none = Settings::gather(&|n| env.get(n).cloned(), FACTS.with_heaps(None));
        assert_ne!(translation_key(b"p", &none), key(1_000_000));
    }

    #[test]
    fn host_facts_read_back_as_written() {
        assert_eq!(HostFacts::parse(&FACTS.to_line()), Some(FACTS));
        assert_eq!(HostFacts::parse("wave=32 view_limit=1"), None);
    }

    /// Every switch the translator reads is in the key, VIctory's hand-kept
    /// list too.
    #[test]
    fn every_translator_switch_is_keyed() {
        let env = launcher();
        let base = game_settings(&env);
        for name in vcs_shader::emit::switches().filter(|n| !NOT_OUTPUT.contains(n)).chain(KEYED) {
            let mut one = env.clone();
            one.insert(name, std::ffi::OsString::from("vcstore-test"));
            assert_ne!(game_settings(&one), base, "{name}");
        }
    }

    fn shader() -> HostShader {
        HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
        }
    }

    #[test]
    fn a_program_with_ray_queries_comes_back_with_them_and_one_without_as_before() {
        let plain = shader();
        assert_eq!(encode(&plain).len(), encoded_len(&plain));
        let mut lifted = shader();
        lifted.ray_queries = vcs_shader::emit::RayQueries {
            tlas_srvs: vec![(vcs_shader::emit::SLOT_TLAS_BASE, 1, 16)],
            found: [3, 1],
            lifted: [2, 0],
            why: Some("bvh32: orphan inner/unpaired bvh32".to_owned()),
        };
        let bytes = encode(&lifted);
        assert_eq!(bytes.len(), encoded_len(&lifted));
        let back = decode(&bytes).expect("decoded");
        assert_eq!(back.ray_queries, lifted.ray_queries);
        assert_eq!(decode(&encode(&plain)).expect("decoded").ray_queries, Default::default());
        assert!(decode(&bytes[..bytes.len() - 1]).is_none(), "a cut record is no entry");
    }

    #[test]
    fn unset_and_empty_settings_do_not_reuse_a_cached_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let runs = AtomicU64::new(0);
        let mut outputs = Vec::new();
        for setting in [Some(""), None, Some("skip-one"), None, Some("")] {
            let mut input = b"setting".to_vec();
            append_setting_value(&mut input, setting.map(std::ffi::OsStr::new));
            let build = blake3::hash(&input);
            let result = cached(&cache, build.as_bytes(), b"synthetic", |_| {
                runs.fetch_add(1, Ordering::Relaxed);
                let mut value = shader();
                value.dxil.push(match setting { None => 0, Some("") => 1, _ => 2 });
                Ok(value)
            }).unwrap();
            outputs.push(*result.dxil.last().unwrap());
        }
        assert_eq!(outputs, [1, 0, 2, 0, 1]);
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn nv06_linked_pixel_mask_cache_identity() {
        let base = [7u8; 32];

        let linked = MeshLink::Pixel { masked: false };
        let linked_masked = MeshLink::Pixel { masked: true };
        let depth_only = MeshLink::Mesh(None);
        let paired_a = MeshLink::Mesh(Some(b"synthetic pixel A"));
        let paired_b = MeshLink::Mesh(Some(b"synthetic pixel B"));

        assert!(!variant_masked(None, false));
        assert!(variant_masked(None, true));
        assert!(!variant_masked(Some(&linked), false));
        assert!(variant_masked(Some(&linked_masked), false));
        assert!(!variant_masked(Some(&depth_only), false));

        let keys = [
            variant_key(base, None, false),
            variant_key(base, None, true),
            variant_key(base, Some(&linked), false),
            variant_key(base, Some(&linked_masked), false),
            variant_key(base, Some(&depth_only), false),
            variant_key(base, Some(&paired_a), false),
            variant_key(base, Some(&paired_b), false),
        ];

        let distinct: std::collections::HashSet<_> =
            keys.iter().collect();

        assert_eq!(distinct.len(), keys.len());
        assert_eq!(keys[0], base);

        // Existing linked-pixel cache keys remain unchanged.
        let mut hash = blake3::Hasher::new();
        hash.update(&base);
        hash.update(b"linked pixel");
        assert_eq!(keys[2], *hash.finalize().as_bytes());

        // The linked and masked modes compose into a distinct key.
        let mut hash = blake3::Hasher::new();
        hash.update(&keys[2]);
        hash.update(b"pixel-mask");
        assert_eq!(keys[3], *hash.finalize().as_bytes());

        assert_eq!(
            keys[3],
            variant_key(base, Some(&linked_masked), true)
        );
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    /// No more than the limit translate at once, and every one gets a turn.
    #[test]
    fn turns_hold_the_limit() {
        use std::sync::atomic::AtomicU32;
        let turns = &Turns::new(3);
        let (now, most) = (&AtomicU32::new(0), &AtomicU32::new(0));
        std::thread::scope(|s| {
            for _ in 0..12 {
                s.spawn(move || {
                    for _ in 0..20 {
                        let _turn = turns.take();
                        most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                        std::thread::yield_now();
                        now.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!((1..=3).contains(&most.load(Ordering::SeqCst)));
        assert_eq!(*turns.busy.lock().unwrap(), 0);
        assert_eq!(Turns::new(0).limit, 1);
    }

    #[test]
    fn unreplaceable_cache_entry_still_yields_the_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7; 32];
        let container = b"synthetic shader";
        assert_eq!(cached(&cache, &build, container, |_| Ok(shader())), Ok(shader()));
        // Entries are in folders below the root; the root also holds the
        // cache's own marker (`TOUCHED_SINCE`, for pruning).
        let entries = || walk(dir.path()).into_iter().filter(|p| p.parent() != Some(dir.path())).collect::<Vec<_>>();
        let path = entries().pop().expect("published cache entry");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let runs = AtomicU64::new(0);
        assert_eq!(cached(&cache, &build, container, |_| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        }), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert!(path.is_dir());
        assert!(entries().is_empty());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn encoded_size_matches_large_and_empty_records() {
        let mut large = shader();
        large.dxil = vec![0x5a; 1 << 20];
        large.user_data = (0..513).map(|_| shader().user_data.remove(0)).collect();
        large.samplers = vec![[1, 2, 3, 4]; 257];
        large.root_indexed_views = (0..513).map(|_| shader().root_indexed_views.remove(0)).collect();
        let encoded = encode(&large);
        assert_eq!(encoded.len(), encoded_len(&large));
        assert_eq!(decode(&encoded), Some(large));

        let mut empty = shader();
        empty.dxil.clear();
        empty.user_data.clear();
        empty.samplers.clear();
        empty.static_samplers.clear();
        empty.root_cbvs.clear();
        empty.root_srvs.clear();
        empty.root_uavs.clear();
        empty.root_indexed_views.clear();
        assert_eq!(encoded_len(&empty), 40);
        assert_eq!(decode(&encode(&empty)), Some(empty));
    }

    #[test]
    fn impossible_record_counts_and_all_truncated_prefixes_are_rejected() {
        let s = shader();
        let bytes = encode(&s);
        let user = 12 + s.dxil.len();
        let samplers = user + 4 + 16 * s.user_data.len();
        let static_samplers = samplers + 4 + 16 * s.samplers.len();
        let indexed = static_samplers + 4 + 40 * s.static_samplers.len()
            + 12 + s.root_cbvs.len() + s.root_srvs.len() + s.root_uavs.len();
        for offset in [user, samplers, static_samplers, indexed] {
            let mut corrupt = bytes.clone();
            corrupt[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(decode(&corrupt), None, "count at {offset}");
        }
        for end in 0..bytes.len() {
            assert_eq!(decode(&bytes[..end]), None, "truncation at {end}");
        }
        assert_eq!(decode(&bytes), Some(s));
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    /// Toggling `VCSTORE_BVH_NO_HIT` or `VCSTORE_BVH_BUILDER` separates the
    /// shader cache key so no-hit translations never collide with full BVH
    /// traversal translations.
    #[test]
    fn bvh_no_hit_changes_the_shader_cache_key() {
        const CHILD: &str = "VCSTORE_CACHE_BVH_NO_HIT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nbvh-cache-key={}", blake3::Hash::from_bytes(Settings::current().digest()));
            return;
        }
        let key = |no_hit: Option<&str>, builder: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "bvh_no_hit_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VCSTORE_BVH_NO_HIT")
            .env_remove("VCSTORE_BVH_BUILDER");
            if let Some(v) = no_hit {
                cmd.env("VCSTORE_BVH_NO_HIT", v);
            }
            if let Some(v) = builder {
                cmd.env("VCSTORE_BVH_BUILDER", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("bvh-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None, None);
        let disabled = key(Some("0"), None);
        let builder_on = key(None, Some("1"));
        let builder_overrides_no_hit = key(Some("1"), Some("1"));
        let opt_in_on = key(Some("1"), None);
        let opt_in_builder_off = key(Some("1"), Some("0"));
        // VCStore keys every output switch by presence and value (no default
        // filled in): `=0` and unset, or a builder that is off, are two keys
        // where VIctory had one. That costs a translation, never a wrong hit.
        assert_ne!(default_key, disabled);
        assert_ne!(default_key, builder_on);
        assert_ne!(default_key, builder_overrides_no_hit);
        assert_ne!(opt_in_on, opt_in_builder_off);
        assert_ne!(default_key, opt_in_on, "VCSTORE_BVH_NO_HIT=1 must use a distinct key");
    }

    /// Every switch the translator reads (`vcs_shader::emit::SWITCHES`,
    /// gathered from its sources at build time) is in the key by name
    /// ([`KEYED`]), in it another way, or changes no translation. A new one
    /// that is none of these fails here instead of being served translations
    /// made without it.
    #[test]
    fn every_switch_of_the_translator_is_in_the_key() {
        // `loop_limit`, `group_sync`, `early_depth`, `shader_opt`, `bvh_no_hit` (which reads
        // `VCSTORE_BVH_BUILDER` too), and `host_settings` (`host_rdna`).
        const ELSEWHERE: &[&str] = &[
            "VCSTORE_SHADER_LOOP_LIMIT",
            "VCSTORE_GROUP_SYNC",
            "VCSTORE_EARLY_DEPTH",
            "VCSTORE_SHADER_OPT",
            "VCSTORE_BVH_NO_HIT",
            "VCSTORE_BVH_BUILDER",
            "VCSTORE_RDNA_FLOAT",
            // #404: keyed only when on, beside VCSTORE_BVH_NO_HIT.
            "VCSTORE_PORT_CBV",
            // #2156: keyed only when set, beside the fixed part (`particle_knee`).
            "VCSTORE_PARTICLE_KNEE",
            // Keyed only when 0 and hardware ray tracing is on (no loop lifted).
            "VCSTORE_HW_RT_LIFT",
        ];
        let read: Vec<&str> = vcs_shader::emit::SWITCHES.split(',').filter(|s| !s.is_empty()).collect();
        assert!(read.contains(&"VCSTORE_WAVE_WIDE"), "the translator's switches are listed: {read:?}");
        let unkeyed: Vec<&str> = read
            .iter()
            .copied()
            .filter(|s| !KEYED.contains(s) && !ELSEWHERE.contains(s) && !NOT_OUTPUT.contains(s))
            .collect();
        assert!(unkeyed.is_empty(), "switches the translator reads that the shader cache's key leaves out: {unkeyed:?}");
        // And no name above is one the translator no longer reads.
        for name in KEYED.iter().chain(ELSEWHERE).chain(NOT_OUTPUT) {
            assert!(read.contains(name), "{name} is not read by the translator any more");
        }
    }

    /// The key of a run with `vars` set (and the other names of `clear`
    /// unset), from a process of its own: the key is made once a process.
    fn key_with(test: &str, clear: &[&str], vars: &[(&str, &str)]) -> String {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([test, "--nocapture", "--test-threads=1"]).env(KEY_CHILD, "1");
        for name in clear {
            cmd.env_remove(name);
        }
        for (name, value) in vars {
            cmd.env(name, value);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find_map(|line| line.split_once("cache-key-of-child=").map(|(_, k)| k.to_owned()))
            .expect("child printed its cache key")
    }

    const KEY_CHILD: &str = "VCSTORE_CACHE_KEY_CHILD";

    /// `vcstore play` sets `VCSTORE_BVH_MISS=1` in every run, and the menu's
    /// RAY TRACING sets `VCSTORE_BVH_BUILDER=1` beside it, which turns the
    /// misses off in the translator. The two runs had one key: each was
    /// served the other's translations.
    #[test]
    fn the_builder_beside_bvh_miss_changes_the_shader_cache_key() {
        const ME: &str = "the_builder_beside_bvh_miss_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("\ncache-key-of-child={}", blake3::Hash::from_bytes(Settings::current().digest()));
            return;
        }
        let clear = ["VCSTORE_BVH_MISS", "VCSTORE_BVH_BUILDER", "VCSTORE_BVH_NO_HIT"];
        let miss = key_with(ME, &clear, &[("VCSTORE_BVH_MISS", "1")]);
        let miss_and_builder = key_with(ME, &clear, &[("VCSTORE_BVH_MISS", "1"), ("VCSTORE_BVH_BUILDER", "1")]);
        let miss_builder_off = key_with(ME, &clear, &[("VCSTORE_BVH_MISS", "1"), ("VCSTORE_BVH_BUILDER", "0")]);
        let neither = key_with(ME, &clear, &[]);
        let builder_alone = key_with(ME, &clear, &[("VCSTORE_BVH_BUILDER", "1")]);
        assert_ne!(miss, miss_and_builder, "rays that miss every node and rays that walk are two translations");
        assert_ne!(miss, neither);
        // Presence and value are keyed (see `bvh_no_hit_changes_the_shader_cache_key`).
        assert_ne!(miss, miss_builder_off);
        assert_ne!(neither, builder_alone);
    }
}
