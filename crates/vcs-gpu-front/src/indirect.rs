//! Indirect execution: the record layout a command signature gives, the title memory it
//! reads, the host layout it maps to, and the check of records on the CPU.
//!
//! A record is the signature's arguments one after the other, each of a fixed size,
//! and records follow each other at the signature's stride. The console adds argument
//! kinds the host does not have: padding (bytes skipped), the primitive topology, a
//! descriptor table, a whole pipeline state, the dispatch with its initiator flags, a
//! dispatch with flags given once in the signature, and a few that only steer the
//! console's front end. A signature whose arguments the host cannot express is refused
//! by [`Signature::host`], and counted by the front, never run wrongly.
//!
//! **Mesh dispatches** (`VCSTORE_MESH_INDIRECT=1`, off by default, being measured: a
//! risky new path). The console's mesh dispatch argument has the host's layout (three
//! group counts, 12 bytes), so with the switch on a signature of it is made on the host
//! and its records run as mesh dispatches under the bound mesh pipeline, bound as
//! graphics with no vertex or index buffers. Records may hold garbage in Y and Z (the
//! console's mesh launches are one-dimensional), and a dimension past 65,535 or a
//! product past 2^22 groups is undefined on the host (it can hang the card). Records
//! the card wrote may not be readable on the CPU yet; like every indirect record they
//! are made safe on the card (below). Without the switch such a signature is refused, as
//! before. The console's mesh dispatch with a payload (`DispatchMeshX`) has another
//! layout and stays refused.
//!
//! **Every record is made safe on the card** (always on). The host takes a record as it
//! finds it, and a record the card wrote wrong (or that the work meant to write it never
//! wrote) can name work the card spins on until the device is removed. Before an
//! indirect execution runs, a small compute pass copies its records into a buffer of the
//! list's own and bounds each record's work ([`normalise_record`], `d3d12`'s
//! `NORMALISE`); the execution reads that copy. The bounds:
//! - a dispatch with a dimension past 65,535 groups runs as several host dispatches when
//!   its program takes a group offset (every translated compute program does;
//!   [`split_dispatch`]): the API documents 65,535 as the most, but the console's command
//!   processor takes a record's 32-bit counts as they are and runs them, while the host
//!   runs at most 65,535 per dimension. The record itself is zeroed, and the pieces run
//!   just after the execution, from a second command signature that sets the group
//!   offset ([`dispatch_chunks`], up to [`SPLIT_MAX`] per execution; `d3d12`'s
//!   `NORMALISE`), counted ([`CUT_WORD`]). Under a program of the host's own, or past
//!   that room, such a record runs nothing, as before;
//! - a dispatch of more than [`DISPATCH_GROUPS_MAX`] groups in all (seconds of work: the
//!   device would be removed) runs nothing (its counts zeroed; a count of 0 runs nothing,
//!   as on the console);
//! - an indexed draw draws at most the indices its bound index buffer holds from its
//!   first index (the host reads zeros past the buffer; a record set by the title names
//!   the bound buffer), and a draw of more than [`DRAW_MAX`] vertices or indices times
//!   instances (seconds of work) draws nothing;
//! - a mesh dispatch runs (X if X <= 65,535 else 0, 1, 1) ([`normalise_mesh`]).
//!
//! The bounds are a safety net: they zero only what no frame can run. The pass counts on
//! the card the records it changed, by reason, and keeps the last dispatch and draw it
//! zeroed ([`clamps`], the 5-second line), so a run shows what fired. The executions of a segment whose records no earlier work of the
//! segment may write share one pass ([`crate::meshclamp`]). The count of an execution
//! with a count buffer is left to the host, which runs at most its maximum (every
//! record up to the maximum is bounded).
//!
//! Direct mesh dispatches (`DispatchMesh`, and `DispatchMeshX` launching the mesh
//! program with no payload) run under the same switch ([`direct_mesh`]).
//!
//! **Census** (always on, log only): the first [`CENSUS_SAMPLES`] executions of each
//! signature are logged with their record's three work dwords as the CPU sees them, and
//! the first execution under each pipeline with that pipeline's stages ([`Census`]).
//!
//! The records' check on the CPU at submission (counts past what the host can run are
//! zeroed record by record, never all the records after one) is [`check_records`];
//! calling it at submission, once the segment's waits are met, belongs to the
//! submitting side.

/// One argument of a record, as the title's signature describes it (its type code and
/// up to three 32-bit fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Argument {
    Draw,
    DrawIndexed,
    Dispatch,
    VertexBuffer { slot: u32 },
    IndexBuffer,
    Constant { root: u32, offset: u32, count: u32 },
    Cbv { root: u32 },
    Srv { root: u32 },
    Uav { root: u32 },
    DispatchRays,
    /// A mesh dispatch (three group counts).
    DispatchMesh,
    /// Console kinds.
    Padding { bytes: u32 },
    Topology,
    DescriptorTable { root: u32 },
    PipelineState,
    DispatchX,
    /// A dispatch whose flags are given once, in the signature.
    DispatchFlagged { flags: u32 },
    BreakBatch,
    DispatchMeshX,
    FlushPipeline,
    LaunchParameters,
    /// A type code no console signature has: kept so the signature is refused by
    /// reason rather than read with an argument missing.
    Unknown { kind: u32 },
}

/// Bytes the console's padding argument may skip at most.
pub const PADDING_MAX: u32 = 64;

impl Argument {
    /// From the title's description: its type code and fields. `None` for a code no
    /// console signature has.
    #[must_use]
    pub const fn from_desc(kind: u32, f: [u32; 3]) -> Option<Self> {
        Some(match kind {
            0 => Self::Draw,
            1 => Self::DrawIndexed,
            2 => Self::Dispatch,
            3 => Self::VertexBuffer { slot: f[0] },
            4 => Self::IndexBuffer,
            5 => Self::Constant {
                root: f[0],
                offset: f[1],
                count: f[2],
            },
            6 => Self::Cbv { root: f[0] },
            7 => Self::Srv { root: f[0] },
            8 => Self::Uav { root: f[0] },
            9 => Self::DispatchRays,
            10 => Self::DispatchMesh,
            100 => Self::Padding { bytes: f[0] },
            101 => Self::Topology,
            102 => Self::DescriptorTable { root: f[0] },
            103 => Self::PipelineState,
            104 => Self::DispatchX,
            105 => Self::DispatchFlagged { flags: f[0] },
            106 => Self::BreakBatch,
            107 => Self::DispatchMeshX,
            108 => Self::FlushPipeline,
            109 => Self::LaunchParameters,
            _ => return None,
        })
    }

    /// [`Argument::from_desc`], with a code no console signature has kept as
    /// [`Argument::Unknown`].
    #[must_use]
    pub const fn of_desc(kind: u32, f: [u32; 3]) -> Self {
        match Self::from_desc(kind, f) {
            Some(a) => a,
            None => Self::Unknown { kind },
        }
    }

    /// Bytes it takes in a record; `None` where the size is not one we know.
    #[must_use]
    pub const fn bytes(self) -> Option<u32> {
        Some(match self {
            Self::Draw | Self::VertexBuffer { .. } | Self::IndexBuffer | Self::DispatchX | Self::DispatchMeshX => 16,
            Self::DrawIndexed => 20,
            Self::Dispatch | Self::DispatchFlagged { .. } | Self::DispatchMesh => 12,
            Self::Constant { count, .. } => match count.checked_mul(4) {
                Some(b) => b,
                None => return None,
            },
            // Two dwords of launch bitfields for the last.
            Self::Cbv { .. } | Self::Srv { .. } | Self::Uav { .. } | Self::DescriptorTable { .. } | Self::LaunchParameters => 8,
            Self::Padding { bytes } => bytes,
            // One dword each: the break flag, the flush flags.
            Self::Topology | Self::BreakBatch | Self::FlushPipeline => 4,
            Self::PipelineState => 24,
            Self::DispatchRays | Self::Unknown { .. } => return None,
        })
    }

    /// Whether it is the record's work (a draw or a dispatch) rather than state.
    #[must_use]
    pub const fn is_work(self) -> bool {
        matches!(
            self,
            Self::Draw
                | Self::DrawIndexed
                | Self::Dispatch
                | Self::DispatchX
                | Self::DispatchFlagged { .. }
                | Self::DispatchRays
                | Self::DispatchMesh
                | Self::DispatchMeshX
        )
    }
}

/// A command signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    pub stride: u32,
    pub args: Vec<Argument>,
}

/// What the work of a record is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkKind {
    Draw,
    DrawIndexed,
    Dispatch,
    /// A mesh dispatch: bound as graphics, with no vertex or index buffers.
    DispatchMesh,
}

/// An argument of the host's indirect execution, at its byte offset in the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostArgument {
    Draw,
    DrawIndexed,
    Dispatch,
    /// A mesh dispatch (`VCSTORE_MESH_INDIRECT=1` only).
    DispatchMesh,
    VertexBuffer { slot: u32 },
    IndexBuffer,
    Constant { root: u32, offset: u32, count: u32 },
    Cbv { root: u32 },
    Srv { root: u32 },
    Uav { root: u32 },
}

/// `VCSTORE_MESH_INDIRECT=1` (off by default, being measured): signatures of the
/// console's mesh dispatch argument are made on the host and run (module notes). Read
/// once.
#[must_use]
pub fn mesh_indirect() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VCSTORE_MESH_INDIRECT").is_some_and(|v| v == "1");
        if on {
            tracing::warn!("VCSTORE_MESH_INDIRECT: indirect mesh dispatches run on the host (records checked on the CPU)");
        }
        on
    })
}

/// Why the host cannot run a signature as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// An argument kind the host has no equivalent for.
    Kind(Argument),
    /// Bytes skipped before the record's last argument (the host reads its arguments
    /// packed).
    Gap,
    /// The arguments need more bytes than the stride.
    Stride,
    /// No draw or dispatch, or more than one, or not last.
    Work,
    /// An argument of unknown size.
    Size,
    /// Root constants or root views: the host's root parameters are the translated
    /// shaders' own, not the title's, so a record cannot write them where the title
    /// meant.
    RootArguments,
    /// A dispatch whose flags (given in the signature) make its counts threads, not
    /// groups: the host would run the counts as groups.
    ThreadDimensions,
}

impl Refused {
    /// The reason, as counters and skipped works name it.
    #[must_use]
    pub const fn reason(self) -> &'static str {
        match self {
            Self::Kind(a) => match a {
                Argument::PipelineState => "an indirect signature that sets the pipeline",
                Argument::DescriptorTable { .. } => "an indirect signature that sets a descriptor table",
                Argument::Topology => "an indirect signature that sets the topology",
                Argument::DispatchRays => "an indirect signature of ray dispatches",
                Argument::DispatchMesh | Argument::DispatchMeshX => "an indirect signature of mesh dispatches",
                Argument::FlushPipeline => "an indirect signature that flushes the pipeline",
                Argument::LaunchParameters => "an indirect signature that sets compute launch parameters",
                Argument::Unknown { .. } => "an indirect signature with an unknown argument type",
                _ => "an indirect signature with an argument the host has not",
            },
            Self::Gap => "an indirect signature with bytes skipped before its work",
            Self::Stride => "an indirect signature whose arguments pass its stride",
            Self::Work => "an indirect signature with no single draw or dispatch last",
            Self::Size => "an indirect signature with an argument of unknown size",
            Self::RootArguments => "an indirect signature that sets root arguments (translated root signatures)",
            Self::ThreadDimensions => "an indirect signature of dispatches counted in threads",
        }
    }
}

/// The dispatch flag that makes a dispatch's counts threads rather than groups.
pub const DISPATCH_THREAD_DIMENSIONS: u32 = 0x20;

impl Signature {
    /// Bytes one record's arguments take.
    #[must_use]
    pub fn record_bytes(&self) -> Option<u32> {
        self.args.iter().try_fold(0u32, |n, a| n.checked_add(a.bytes()?))
    }

    /// The record's work.
    #[must_use]
    pub fn work(&self) -> Option<WorkKind> {
        self.args.iter().rev().find_map(|a| match a {
            Argument::Draw => Some(WorkKind::Draw),
            Argument::DrawIndexed => Some(WorkKind::DrawIndexed),
            Argument::Dispatch | Argument::DispatchX | Argument::DispatchFlagged { .. } => {
                Some(WorkKind::Dispatch)
            }
            Argument::DispatchMesh => Some(WorkKind::DispatchMesh),
            _ => None,
        })
    }

    /// The byte offset of the record's (last) work, its draw or dispatch, in a record.
    #[must_use]
    pub fn work_offset(&self) -> Option<u32> {
        let mut at = 0u32;
        let mut found = None;
        for a in &self.args {
            if a.is_work() {
                found = Some(at);
            }
            at = at.checked_add(a.bytes()?)?;
        }
        found
    }

    /// The host's layout of the record: its arguments, packed from offset 0, and the
    /// stride. Padding is accepted only at the record's end (then it is stride), the
    /// dispatch's trailing flags word likewise, and a break-batch dword too (the host has
    /// no batch binning to steer). A dispatch whose signature flags count threads is
    /// refused. A mesh dispatch is run only with `VCSTORE_MESH_INDIRECT=1`
    /// ([`Signature::host_for`]).
    pub fn host(&self) -> Result<(Vec<HostArgument>, u32), Refused> {
        self.host_for(mesh_indirect())
    }

    /// [`Signature::host`], with mesh dispatches run if `mesh`.
    pub fn host_for(&self, mesh: bool) -> Result<(Vec<HostArgument>, u32), Refused> {
        let need = self.record_bytes().ok_or(Refused::Size)?;
        if need > self.stride {
            return Err(Refused::Stride);
        }
        let works = self.args.iter().filter(|a| a.is_work()).count();
        let last_work = self.args.iter().rposition(|a| a.is_work());
        let trailing_ok = |from: usize| {
            self.args[from..]
                .iter()
                .all(|a| matches!(a, Argument::Padding { .. } | Argument::BreakBatch))
        };
        match last_work {
            Some(i) if works == 1 && trailing_ok(i + 1) => {}
            _ => return Err(Refused::Work),
        }
        let mut out = Vec::new();
        let mut done = false;
        for a in &self.args {
            let host = match *a {
                Argument::Draw => HostArgument::Draw,
                Argument::DrawIndexed => HostArgument::DrawIndexed,
                // The flags of both console forms have no host meaning: the dispatch's
                // three counts come first in either.
                Argument::DispatchFlagged { flags } if flags & DISPATCH_THREAD_DIMENSIONS != 0 => {
                    return Err(Refused::ThreadDimensions);
                }
                Argument::Dispatch | Argument::DispatchFlagged { .. } | Argument::DispatchX => {
                    HostArgument::Dispatch
                }
                // The host's layout: three group counts.
                Argument::DispatchMesh if mesh => HostArgument::DispatchMesh,
                Argument::VertexBuffer { slot } => HostArgument::VertexBuffer { slot },
                Argument::IndexBuffer => HostArgument::IndexBuffer,
                Argument::Constant {
                    root,
                    offset,
                    count,
                } => HostArgument::Constant {
                    root,
                    offset,
                    count,
                },
                Argument::Cbv { root } => HostArgument::Cbv { root },
                Argument::Srv { root } => HostArgument::Srv { root },
                Argument::Uav { root } => HostArgument::Uav { root },
                // A break-batch dword steers the console's batch binning, which the host
                // has not: skipped like padding, so only after the work.
                Argument::BreakBatch => {
                    if !done {
                        return Err(Refused::Gap);
                    }
                    continue;
                }
                Argument::Padding { bytes } => {
                    if !done || bytes > PADDING_MAX || !bytes.is_multiple_of(4) {
                        return Err(Refused::Gap);
                    }
                    continue;
                }
                other => return Err(Refused::Kind(other)),
            };
            // `DispatchX`'s flags word follows its counts: that is the record's tail,
            // since the work is last.
            done = a.is_work();
            out.push(host);
        }
        Ok((out, self.stride))
    }

    /// [`Signature::host`] for pipelines whose root signature is the translated
    /// shaders' own (every pipeline the encoder runs): no root arguments.
    pub fn host_without_roots(&self) -> Result<(Vec<HostArgument>, u32), Refused> {
        self.host_without_roots_for(mesh_indirect())
    }

    /// [`Signature::host_without_roots`], with mesh dispatches run if `mesh`.
    pub fn host_without_roots_for(&self, mesh: bool) -> Result<(Vec<HostArgument>, u32), Refused> {
        let (args, stride) = self.host_for(mesh)?;
        if args.iter().any(|a| {
            matches!(
                a,
                HostArgument::Constant { .. } | HostArgument::Cbv { .. } | HostArgument::Srv { .. } | HostArgument::Uav { .. }
            )
        }) {
            return Err(Refused::RootArguments);
        }
        Ok((args, stride))
    }
}

/// What became of the title's command signatures (whole run): made by the title (seen by
/// the device layer), made on the host, refused by reason, and named by an indirect
/// execution without the title having made them through the device.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SignatureCounts {
    pub registered: u64,
    pub made: u64,
    /// The host's own refusal of a description it was given.
    pub host_failed: u64,
    pub never_made: u64,
    pub refused: Vec<(&'static str, u64)>,
}

impl SignatureCounts {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

impl std::fmt::Display for SignatureCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "command signatures: made by the title {}, made on the host {}, host failed {}, named but never made {}",
            self.registered, self.made, self.host_failed, self.never_made
        )?;
        for (why, n) in &self.refused {
            write!(f, "; refused: {why}: {n}")?;
        }
        Ok(())
    }
}

mod counts {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

    pub static REGISTERED: AtomicU64 = AtomicU64::new(0);
    pub static MADE: AtomicU64 = AtomicU64::new(0);
    pub static HOST_FAILED: AtomicU64 = AtomicU64::new(0);
    pub static NEVER_MADE: AtomicU64 = AtomicU64::new(0);
    pub static REFUSED: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());
}

/// The device layer registered a signature the title made.
pub fn note_registered() {
    counts::REGISTERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The run's [`SignatureCounts`] so far.
#[must_use]
pub fn signature_counts() -> SignatureCounts {
    use std::sync::atomic::Ordering::Relaxed;
    SignatureCounts {
        registered: counts::REGISTERED.load(Relaxed),
        made: counts::MADE.load(Relaxed),
        host_failed: counts::HOST_FAILED.load(Relaxed),
        never_made: counts::NEVER_MADE.load(Relaxed),
        refused: counts::REFUSED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(k, v)| (*k, *v))
            .collect(),
    }
}

/// The reason a work is skipped when its signature was never made through the device.
pub const NEVER_MADE: crate::Skip = crate::Skip::Missing("command signature (never made by the title through the device)");
/// The reason a work is skipped when the host would not make its signature.
pub const HOST_FAILED: crate::Skip = crate::Skip::Unsupported("an indirect signature the host would not make");

/// A host signature with the console one it was made from, or why there is none.
type Judged<T> = Result<(T, Signature), crate::Skip>;

/// The host's signatures for the title's, made once each on first use (`T`: the host's
/// object), with the console signature they were made from. A refusal is kept too: a
/// signature is judged once, and counted once in [`signature_counts`].
pub struct HostSignatures<T> {
    made: std::sync::Mutex<std::collections::HashMap<crate::stream::SignatureId, Judged<T>>>,
    /// Mesh dispatches are made on the host ([`Signature::host_for`]).
    mesh: bool,
}

impl<T> Default for HostSignatures<T> {
    /// Mesh dispatches as `VCSTORE_MESH_INDIRECT` says.
    fn default() -> Self {
        Self::new(mesh_indirect())
    }
}

impl<T> HostSignatures<T> {
    /// An empty table; mesh dispatches are made on the host if `mesh`.
    #[must_use]
    pub fn new(mesh: bool) -> Self {
        Self {
            made: std::sync::Mutex::default(),
            mesh,
        }
    }
}

impl<T: Clone> HostSignatures<T> {
    /// The host signature of `id`: the console signature from `console` (`None`: the
    /// title never made it through the device), translated ([`Signature::host_without_roots`])
    /// and made by `make` from the host's arguments and stride (`None`: the host refused).
    pub fn get(
        &self,
        id: crate::stream::SignatureId,
        console: impl FnOnce() -> Option<Signature>,
        make: impl FnOnce(&[HostArgument], u32) -> Option<T>,
    ) -> Result<(T, Signature), crate::Skip> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut made = self.made.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(r) = made.get(&id) {
            return r.clone();
        }
        let r = match console() {
            None => {
                counts::NEVER_MADE.fetch_add(1, Relaxed);
                tracing::warn!(id = id.0, "an indirect execution names a command signature the device never made");
                Err(NEVER_MADE)
            }
            Some(sig) => match sig.host_without_roots_for(self.mesh) {
                Err(why) => {
                    *counts::REFUSED
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .entry(why.reason())
                        .or_default() += 1;
                    tracing::warn!(id = id.0, stride = sig.stride, args = ?sig.args, ?why, "command signature refused");
                    Err(crate::Skip::Unsupported(why.reason()))
                }
                Ok((args, stride)) => {
                    if let Some(t) = make(&args, stride) {
                        counts::MADE.fetch_add(1, Relaxed);
                        tracing::info!(id = id.0, stride, ?args, "command signature made on the host");
                        Ok((t, sig))
                    } else {
                        counts::HOST_FAILED.fetch_add(1, Relaxed);
                        tracing::warn!(id = id.0, stride, ?args, "the host would not make a command signature");
                        Err(HOST_FAILED)
                    }
                }
            },
        };
        made.insert(id, r.clone());
        r
    }
}

/// Records one indirect execution runs at most, whatever its maximum says.
pub const MAX_COMMANDS: u32 = 65_535;

/// The records an indirect execution runs: the given maximum, capped at
/// [`MAX_COMMANDS`], and the count read from memory when there is one.
#[must_use]
pub fn command_count(max: u32, count: Option<u32>) -> u32 {
    let max = max.min(MAX_COMMANDS);
    count.map_or(max, |c| c.min(max))
}

/// The bytes indirect execution may read: up to `max` records (capped as
/// [`command_count`] caps them) from `args`, and the count.
#[must_use]
pub fn reads(sig: &Signature, max: u32, args: u64, count: Option<u64>) -> Vec<vcs_mem::Span> {
    let mut out = Vec::new();
    let max = command_count(max, None);
    if max > 0 {
        let last = u64::from(max - 1) * u64::from(sig.stride);
        let bytes = last + u64::from(sig.record_bytes().unwrap_or(sig.stride));
        if let Some(s) = vcs_mem::Span::at(args, bytes) {
            out.push(s);
        }
    }
    if let Some(c) = count.and_then(|c| vcs_mem::Span::at(c, 4)) {
        out.push(c);
    }
    out
}

/// Host limits a record is checked against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Groups per dimension of one dispatch (the host's and the console's limit).
    pub groups: u32,
    /// Vertices or indices times instances of one draw.
    pub vertex_instances: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            groups: 65_535,
            vertex_instances: 1 << 26,
        }
    }
}

/// What [`check_records`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Checked {
    /// Records run.
    pub records: u32,
    /// Records whose work was zeroed, by index.
    pub zeroed: Vec<u32>,
}

fn word(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn zero(bytes: &mut [u8], at: usize, len: usize) {
    if let Some(b) = bytes.get_mut(at..at + len) {
        b.fill(0);
    }
}

/// Checks `records` records in `bytes` (the argument buffer from the first record)
/// against `limits`. A record whose draw or dispatch is past them has its work's counts
/// zeroed: it runs empty, alone; the records after it are left as they are.
#[must_use]
pub fn check_records(sig: &Signature, bytes: &mut [u8], records: u32, limits: Limits) -> Checked {
    let records = command_count(records, None);
    let mut out = Checked {
        records,
        zeroed: Vec::new(),
    };
    let mut offset = 0usize;
    let mut work = None;
    for a in &sig.args {
        if a.is_work() {
            work = Some((*a, offset));
        }
        offset += a.bytes().unwrap_or(0) as usize;
    }
    let Some((kind, at)) = work else { return out };
    for r in 0..records {
        let base = r as usize * sig.stride as usize + at;
        let w = |i: usize| word(bytes, base + 4 * i);
        let bad = match kind {
            Argument::Draw | Argument::DrawIndexed => {
                u64::from(w(0)) * u64::from(w(1)) > limits.vertex_instances
            }
            Argument::Dispatch | Argument::DispatchX | Argument::DispatchFlagged { .. } | Argument::DispatchMesh => {
                (0..3).any(|i| w(i) > limits.groups)
            }
            _ => false,
        };
        if bad {
            let len = match kind {
                Argument::Draw | Argument::DrawIndexed => 8,
                _ => 12,
            };
            zero(bytes, base, len);
            out.zeroed.push(r);
        }
    }
    out
}

/// The most groups a mesh dispatch runs in X on the host (with Y = Z = 1 the product
/// stays under the host's 2^22).
pub const MESH_X_MAX: u32 = 65_535;

/// What the normalise pass makes of one mesh dispatch record's group counts (the CPU
/// model of `d3d12`'s `NORMALISE`): X kept up to [`MESH_X_MAX`], else 0 (nothing runs);
/// Y and Z 1. Also whether X was zeroed and whether Y or Z was not 1.
#[must_use]
pub const fn normalise_mesh(x: u32, y: u32, z: u32) -> ([u32; 3], bool, bool) {
    let past = x > MESH_X_MAX;
    ([if past { 0 } else { x }, 1, 1], past, y != 1 || z != 1)
}

/// The groups in X a direct mesh dispatch runs on the host, or why it does not run:
/// with `VCSTORE_MESH_INDIRECT` off (`on`), none; past [`MESH_X_MAX`], none; Y and Z
/// are taken as 1 (the console's launches are one-dimensional); the console's launch
/// with fields of its own runs only as a plain launch of the mesh program (flags 0, no
/// amplification records, no payload).
pub fn direct_mesh(op: &crate::stream::Call, on: bool) -> Result<u32, crate::Skip> {
    use crate::Skip::Unsupported;
    use crate::stream::Call;
    let x = match *op {
        Call::DispatchMesh { x, .. } => x,
        Call::DispatchMeshX { x, flags, args, payload } => {
            if flags != 0 {
                return Err(Unsupported("a mesh launch of the amplification program (DispatchMeshX flags)"));
            }
            if args != 0 {
                return Err(Unsupported("a mesh launch that names amplification records"));
            }
            if payload != 0 {
                return Err(Unsupported("a mesh launch with a payload"));
            }
            x
        }
        _ => return Err(Unsupported("not a mesh dispatch")),
    };
    if !on {
        return Err(Unsupported("a mesh dispatch (VCSTORE_MESH_INDIRECT off)"));
    }
    if x > MESH_X_MAX {
        return Err(Unsupported("a mesh dispatch of more groups than the host runs"));
    }
    Ok(x)
}

/// Groups one host dispatch runs at most along each dimension.
pub const GROUPS_PER_DIMENSION: u32 = 65_535;

/// The dispatches the host runs for one of `groups` (the console's counts, each up to
/// 2^32 - 1): the groups cut into blocks of at most [`GROUPS_PER_DIMENSION`] along each
/// dimension, X fastest, each with the group it starts at (the offset its programs add to
/// their group id, `vcs_shader::emit::USER_GROUP_OFFSET`) and its counts. One block (no
/// offset) for a dispatch the host runs as it is; none when a count is 0.
pub fn dispatch_chunks(groups: [u32; 3]) -> impl Iterator<Item = ([u32; 3], [u32; 3])> {
    let n = groups.map(|g| u64::from(g.div_ceil(GROUPS_PER_DIMENSION)));
    (0..n[0] * n[1] * n[2]).map(move |k| {
        let at = [k % n[0], k / n[0] % n[1], k / (n[0] * n[1])];
        let offset: [u32; 3] = std::array::from_fn(|d| at[d] as u32 * GROUPS_PER_DIMENSION);
        let counts = std::array::from_fn(|d| (groups[d] - offset[d]).min(GROUPS_PER_DIMENSION));
        (offset, counts)
    })
}

/// Cut dispatches the normalise pass keeps room for per indirect execution whose program
/// takes a group offset: a record past [`GROUPS_PER_DIMENSION`] in some dimension runs as
/// up to this many dispatches (X alone: up to 2,097,120 groups).
pub const SPLIT_MAX: u32 = 32;

/// What the normalise pass makes of an indirect dispatch record of `groups` whose program
/// takes a group offset, with `room` cut dispatches left in its execution (the CPU model
/// of `d3d12`'s `NORMALISE`): the dispatches that run in its place
/// ([`dispatch_chunks`]; the record itself then runs nothing), or `None` when the record
/// is left to [`normalise_record`]: it fits the host, a count is 0, it is past
/// [`DISPATCH_GROUPS_MAX`] groups in all, or it needs more than `room` dispatches.
#[must_use]
pub fn split_dispatch(groups: [u32; 3], room: u32) -> Option<Vec<([u32; 3], [u32; 3])>> {
    let [x, y, z] = groups;
    if groups.iter().all(|&g| g <= GROUPS_PER_DIMENSION) || groups.contains(&0) {
        return None;
    }
    if u128::from(x) * u128::from(y) * u128::from(z) > u128::from(DISPATCH_GROUPS_MAX) {
        return None;
    }
    let n: u32 = groups.iter().map(|g| g.div_ceil(GROUPS_PER_DIMENSION)).product();
    (n <= room).then(|| dispatch_chunks(groups).collect())
}

/// The most thread groups an indirect dispatch runs in all (each dimension at most
/// [`MESH_X_MAX`]); past it, nothing runs. Seconds of work for the smallest groups: no
/// frame runs it, and the device would be removed. (A bound of 2^24 zeroed records a run
/// of the title then failed on.)
pub const DISPATCH_GROUPS_MAX: u32 = 1 << 28;

/// The most vertices (or indices) times instances an indirect draw draws; past it,
/// nothing is drawn. Seconds of work: no frame draws it.
pub const DRAW_MAX: u32 = 1 << 30;

/// The kinds of work the normalise pass bounds, as its jobs name them.
pub mod job_kind {
    pub const MESH: u32 = 0;
    pub const DISPATCH: u32 = 1;
    pub const DRAW: u32 = 2;
    pub const DRAW_INDEXED: u32 = 3;
}

/// The job kind of a record's work.
#[must_use]
pub const fn job_kind(work: WorkKind) -> u32 {
    match work {
        WorkKind::DispatchMesh => job_kind::MESH,
        WorkKind::Dispatch => job_kind::DISPATCH,
        WorkKind::Draw => job_kind::DRAW,
        WorkKind::DrawIndexed => job_kind::DRAW_INDEXED,
    }
}

/// What the normalise pass counts, in the order of its counter's first words.
pub const CLAMP_REASONS: [&str; 6] = [
    "mesh X past 65,535 zeroed",
    "mesh Y or Z not 1",
    "dispatch with a dimension past 65,535 zeroed",
    "dispatch past 2^28 groups zeroed",
    "draw past 2^30 vertices x instances zeroed",
    "index count cut to the index buffer",
];

/// Words of the normalise pass's counter: a count per reason ([`CLAMP_REASONS`]), then
/// the last dispatch it zeroed (three counts) and the last draw (count, instances), as
/// the record held them, then the records it cut into several dispatches
/// ([`CUT_WORD`]).
pub const CLAMP_WORDS: usize = 12;

/// The word of the normalise pass's counter that counts the dispatch records it cut
/// into several dispatches ([`split_dispatch`]).
pub const CUT_WORD: usize = 11;

/// The CPU model of the normalise pass (`d3d12`'s `NORMALISE`) on one record's work
/// words `w` (a draw's, an indexed draw's, a dispatch's or a mesh dispatch's, from its
/// first count; words past the work's are kept), for job `kind`, with `elements` indices
/// in the bound index buffer (`u32::MAX`: not known). Returns the words and which of
/// [`CLAMP_REASONS`] it counted.
#[must_use]
pub fn normalise_record(kind: u32, w: [u32; 5], elements: u32) -> ([u32; 5], [bool; 6]) {
    let mut out = w;
    let mut why = [false; 6];
    match kind {
        job_kind::MESH => {
            let (m, past, yz) = normalise_mesh(w[0], w[1], w[2]);
            out[..3].copy_from_slice(&m);
            why[0] = past;
            why[1] = yz;
        }
        job_kind::DISPATCH => {
            // Each dimension at most 65,535 first: the product then fits 64 bits.
            if w[..3].iter().any(|&d| d > MESH_X_MAX) {
                why[2] = true;
            } else if u64::from(w[0]) * u64::from(w[1]) * u64::from(w[2]) > u64::from(DISPATCH_GROUPS_MAX) {
                why[3] = true;
            }
            if why[2] || why[3] {
                out[..3].fill(0);
            }
        }
        job_kind::DRAW | job_kind::DRAW_INDEXED => {
            if kind == job_kind::DRAW_INDEXED && elements != u32::MAX {
                let room = elements.saturating_sub(w[2]);
                if w[0] > room {
                    out[0] = room;
                    why[5] = true;
                }
            }
            if u64::from(out[0]) * u64::from(out[1]) > u64::from(DRAW_MAX) {
                out[0] = 0;
                out[1] = 0;
                why[4] = true;
            }
        }
        _ => {}
    }
    (out, why)
}

/// What the normalise pass did (whole run): records copied, passes recorded, and, as
/// the card counted them, records changed by reason ([`CLAMP_REASONS`]) and the last
/// dispatch and draw it zeroed ([`CLAMP_WORDS`]; `None` where the card's counter cannot
/// be read).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clamps {
    pub records: u64,
    pub passes: u64,
    pub card: Option<[u32; CLAMP_WORDS]>,
}

impl std::fmt::Display for Clamps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "indirect records bounded on the card {} in {} passes", self.records, self.passes)?;
        let Some(c) = self.card else { return write!(f, "; changed: unknown") };
        for (why, n) in CLAMP_REASONS.iter().zip(c) {
            if n > 0 {
                write!(f, "; {why}: {n}")?;
            }
        }
        if c[2] + c[3] > 0 {
            write!(f, "; last dispatch zeroed {:?}", [c[6], c[7], c[8]])?;
        }
        if c[4] > 0 {
            write!(f, "; last draw zeroed {:?}", [c[9], c[10]])?;
        }
        if c[CUT_WORD] > 0 {
            write!(f, "; dispatches past 65,535 groups cut into several: {}", c[CUT_WORD])?;
        }
        Ok(())
    }
}

mod clamps {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;

    pub static RECORDS: AtomicU64 = AtomicU64::new(0);
    pub static PASSES: AtomicU64 = AtomicU64::new(0);
    /// Reads the card's counter.
    pub type Reader = Box<dyn Fn() -> [u32; super::CLAMP_WORDS] + Send + Sync>;
    pub static CARD: Mutex<Option<Reader>> = Mutex::new(None);
}

/// A normalise pass of `records` records was recorded.
pub fn note_normalised(records: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    clamps::RECORDS.fetch_add(records, Relaxed);
    clamps::PASSES.fetch_add(1, Relaxed);
}

/// Where the card's counts of the normalise pass are read from (the latest given).
pub fn set_clamp_reader(read: Box<dyn Fn() -> [u32; CLAMP_WORDS] + Send + Sync>) {
    *clamps::CARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(read);
}

/// The run's [`Clamps`] so far.
#[must_use]
pub fn clamps() -> Clamps {
    use std::sync::atomic::Ordering::Relaxed;
    let card = clamps::CARD.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|r| r());
    Clamps {
        records: clamps::RECORDS.load(Relaxed),
        passes: clamps::PASSES.load(Relaxed),
        card,
    }
}

/// Executions of each signature logged by the census.
pub const CENSUS_SAMPLES: u32 = 64;

/// What the indirect census has logged: executions per signature (up to
/// [`CENSUS_SAMPLES`]) and the pipelines whose stages it has named.
#[derive(Default)]
pub struct Census {
    seen: std::sync::Mutex<std::collections::HashMap<u32, u32>>,
    pipelines: std::sync::Mutex<std::collections::HashSet<u32>>,
}

impl Census {
    /// One more execution of signature `id`: its index if it is one of the first
    /// [`CENSUS_SAMPLES`], to be logged.
    pub fn sample(&self, id: crate::stream::SignatureId) -> Option<u32> {
        let mut seen = self.seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let n = seen.entry(id.0).or_default();
        (*n < CENSUS_SAMPLES).then(|| {
            *n += 1;
            *n - 1
        })
    }

    /// Whether pipeline `id` is bound under an indirect execution for the first time.
    pub fn first_pipeline(&self, id: crate::stream::PipelineId) -> bool {
        self.pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id.0)
    }
}

/// The run's census.
#[must_use]
pub fn census() -> &'static Census {
    static CENSUS: std::sync::OnceLock<Census> = std::sync::OnceLock::new();
    CENSUS.get_or_init(Census::default)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(stride: u32, args: Vec<Argument>) -> Signature {
        Signature { stride, args }
    }

    #[test]
    fn sizes_follow_the_documented_layouts() {
        assert_eq!(Argument::Draw.bytes(), Some(16));
        assert_eq!(Argument::DrawIndexed.bytes(), Some(20));
        assert_eq!(Argument::Dispatch.bytes(), Some(12));
        assert_eq!(Argument::DispatchX.bytes(), Some(16));
        assert_eq!(Argument::PipelineState.bytes(), Some(24));
        assert_eq!(Argument::from_desc(5, [1, 2, 3]), Some(Argument::Constant { root: 1, offset: 2, count: 3 }));
        assert_eq!(Argument::from_desc(105, [7, 0, 0]), Some(Argument::DispatchFlagged { flags: 7 }));
        assert_eq!(Argument::from_desc(50, [0; 3]), None);
        let s = sig(32, vec![Argument::Constant { root: 0, offset: 0, count: 2 }, Argument::DrawIndexed]);
        assert_eq!(s.record_bytes(), Some(28));
        assert_eq!(s.work(), Some(WorkKind::DrawIndexed));
    }

    /// A dispatch past the host's 65,535 groups per dimension runs as blocks of at most
    /// 65,535 each way, X fastest, each told the group it starts at; together they run
    /// every group once.
    #[test]
    fn a_dispatch_past_the_host_groups_runs_as_pieces_that_cover_it() {
        assert_eq!(dispatch_chunks([7, 2, 3]).collect::<Vec<_>>(), [([0; 3], [7, 2, 3])], "one piece when it fits");
        assert_eq!(dispatch_chunks([0, 5, 5]).count(), 0, "a count of 0 runs nothing");
        assert_eq!(
            dispatch_chunks([115_200, 1, 1]).collect::<Vec<_>>(),
            [([0, 0, 0], [65_535, 1, 1]), ([65_535, 0, 0], [49_665, 1, 1])]
        );
        let pieces: Vec<_> = dispatch_chunks([70_000, 3, 65_536]).collect();
        assert_eq!(pieces.len(), 4);
        assert_eq!(pieces[1], ([65_535, 0, 0], [4_465, 3, 65_535]));
        assert_eq!(pieces[3], ([65_535, 0, 65_535], [4_465, 3, 1]));
        let groups: u64 = pieces.iter().map(|(_, n)| n.iter().map(|&g| u64::from(g)).product::<u64>()).sum();
        assert_eq!(groups, 70_000 * 3 * 65_536);
        assert!(pieces.iter().all(|(_, n)| n.iter().all(|&g| (1..=GROUPS_PER_DIMENSION).contains(&g))));
        let full = dispatch_chunks([u32::MAX, 1, 1]).last().expect("pieces");
        assert_eq!(full, ([65_536 * 65_535, 0, 0], [65_535, 1, 1]), "32-bit counts, no overflow");
    }

    /// The normalise pass's model for a record whose program takes a group offset: cut
    /// when past a dimension and within the room and the bound on groups; else left to
    /// the bounds of [`normalise_record`].
    #[test]
    fn indirect_dispatches_past_a_dimension_are_cut_within_their_room() {
        let cut = split_dispatch([115_200, 1, 1], SPLIT_MAX).expect("cut");
        assert_eq!(cut, dispatch_chunks([115_200, 1, 1]).collect::<Vec<_>>());
        assert_eq!(split_dispatch([65_535, 65_535, 1], SPLIT_MAX), None, "fits the host: runs as it is");
        assert_eq!(split_dispatch([115_200, 0, 1], SPLIT_MAX), None, "runs nothing anyway");
        assert_eq!(split_dispatch([115_200, 1, 1], 1), None, "two pieces, room for one");
        assert_eq!(split_dispatch([1 << 21, 1, 1], SPLIT_MAX), None, "33 pieces");
        assert!(split_dispatch([65_535 * 32, 1, 1], SPLIT_MAX).is_some(), "32 pieces");
        assert_eq!(split_dispatch([0xdead_beef, 0xdead_beef, 0xdead_beef], SPLIT_MAX), None, "past 2^28 groups");
        assert_eq!(split_dispatch([70_000, 4_000, 1], SPLIT_MAX), None, "past 2^28 groups");
    }

    #[test]
    fn the_host_runs_what_it_can_express_and_refuses_the_rest() {
        let ok = sig(
            24,
            vec![Argument::Cbv { root: 1 }, Argument::DispatchX],
        );
        assert_eq!(
            ok.host(),
            Ok((vec![HostArgument::Cbv { root: 1 }, HostArgument::Dispatch], 24))
        );
        let tail_pad = sig(32, vec![Argument::Draw, Argument::Padding { bytes: 16 }]);
        assert_eq!(tail_pad.host(), Ok((vec![HostArgument::Draw], 32)));
        let gap = sig(32, vec![Argument::Padding { bytes: 4 }, Argument::Draw]);
        assert_eq!(gap.host(), Err(Refused::Gap));
        let pso = sig(48, vec![Argument::PipelineState, Argument::Draw]);
        assert_eq!(pso.host(), Err(Refused::Kind(Argument::PipelineState)));
        let short = sig(8, vec![Argument::Draw]);
        assert_eq!(short.host(), Err(Refused::Stride));
        let two = sig(32, vec![Argument::Draw, Argument::Draw]);
        assert_eq!(two.host(), Err(Refused::Work));
        let none = sig(8, vec![Argument::Cbv { root: 0 }]);
        assert_eq!(none.host(), Err(Refused::Work));
    }

    #[test]
    fn console_kinds_take_their_documented_bytes() {
        assert_eq!(Argument::of_desc(10, [0; 3]), Argument::DispatchMesh);
        assert_eq!(Argument::DispatchMesh.bytes(), Some(12));
        assert_eq!(Argument::BreakBatch.bytes(), Some(4), "one dword: whether to break the batch");
        assert_eq!(Argument::FlushPipeline.bytes(), Some(4));
        assert_eq!(Argument::LaunchParameters.bytes(), Some(8));
        assert_eq!(Argument::DispatchMeshX.bytes(), Some(16));
        assert_eq!(Argument::of_desc(50, [0; 3]), Argument::Unknown { kind: 50 });
        assert_eq!(Argument::Unknown { kind: 50 }.bytes(), None);
    }

    #[test]
    fn what_the_host_cannot_run_as_the_title_meant_is_refused() {
        // A break-batch dword after the work is the record's tail; before it, the host
        // would read it as the work's first count.
        let tail = sig(20, vec![Argument::Draw, Argument::BreakBatch]);
        assert_eq!(tail.host(), Ok((vec![HostArgument::Draw], 20)));
        let first = sig(20, vec![Argument::BreakBatch, Argument::Draw]);
        assert_eq!(first.host(), Err(Refused::Gap));
        let threads = sig(12, vec![Argument::DispatchFlagged { flags: DISPATCH_THREAD_DIMENSIONS }]);
        assert_eq!(threads.host(), Err(Refused::ThreadDimensions));
        let groups = sig(12, vec![Argument::DispatchFlagged { flags: 0x8 }]);
        assert_eq!(groups.host_without_roots(), Ok((vec![HostArgument::Dispatch], 12)));
        let rooted = sig(24, vec![Argument::Cbv { root: 1 }, Argument::DispatchX]);
        assert_eq!(rooted.host_without_roots(), Err(Refused::RootArguments));
        let mesh_x = sig(16, vec![Argument::DispatchMeshX]);
        assert_eq!(mesh_x.host_for(true), Err(Refused::Kind(Argument::DispatchMeshX)), "a payload the host has not");
        let unknown = sig(32, vec![Argument::Unknown { kind: 50 }, Argument::Draw]);
        assert_eq!(unknown.host(), Err(Refused::Size));
        let vb = sig(52, vec![Argument::VertexBuffer { slot: 1 }, Argument::IndexBuffer, Argument::DrawIndexed]);
        assert_eq!(
            vb.host_without_roots(),
            Ok((vec![HostArgument::VertexBuffer { slot: 1 }, HostArgument::IndexBuffer, HostArgument::DrawIndexed], 52)),
            "vertex and index buffers are not root arguments"
        );
    }

    /// The title's mesh signature (one mesh dispatch, 12 bytes) is refused without
    /// `VCSTORE_MESH_INDIRECT`, and with it made on the host as a mesh dispatch.
    #[test]
    fn a_mesh_signature_runs_only_under_the_switch() {
        let mesh = sig(12, vec![Argument::DispatchMesh]);
        assert_eq!(mesh.host_for(false), Err(Refused::Kind(Argument::DispatchMesh)));
        assert_eq!(mesh.host_without_roots_for(true), Ok((vec![HostArgument::DispatchMesh], 12)));
        assert_eq!(mesh.work(), Some(WorkKind::DispatchMesh));
        assert_eq!(mesh.work_offset(), Some(0));
        let padded = sig(16, vec![Argument::DispatchMesh, Argument::Padding { bytes: 4 }]);
        assert_eq!(padded.host_for(true), Ok((vec![HostArgument::DispatchMesh], 16)));
        let rooted = sig(20, vec![Argument::Cbv { root: 0 }, Argument::DispatchMesh]);
        assert_eq!(rooted.host_without_roots_for(true), Err(Refused::RootArguments));
        assert_eq!(rooted.work_offset(), Some(8));
        let off = HostSignatures::<u32>::new(false);
        let on = HostSignatures::<u32>::new(true);
        let make = |_: &[HostArgument], stride: u32| Some(stride);
        let id = crate::stream::SignatureId(0x4d45_5348);
        assert_eq!(
            off.get(id, || Some(mesh.clone()), make).map(|r| r.0),
            Err(crate::Skip::Unsupported(Refused::Kind(Argument::DispatchMesh).reason()))
        );
        assert_eq!(on.get(id, || Some(mesh.clone()), make).map(|r| r.0), Ok(12));
    }

    #[test]
    fn mesh_records_keep_x_up_to_the_limit_and_take_y_and_z_as_one() {
        assert_eq!(normalise_mesh(0, 1, 1), ([0, 1, 1], false, false));
        assert_eq!(normalise_mesh(65_535, 1, 1), ([65_535, 1, 1], false, false));
        assert_eq!(normalise_mesh(65_536, 1, 1), ([0, 1, 1], true, false));
        assert_eq!(normalise_mesh(4, 0, 1), ([4, 1, 1], false, true), "Y 0 is garbage too: records were seen so");
        assert_eq!(normalise_mesh(4, 1, 0xdead_beef), ([4, 1, 1], false, true));
        assert_eq!(normalise_mesh(u32::MAX, 9, 9), ([0, 1, 1], true, true));
        let s = sig(16, vec![Argument::Padding { bytes: 4 }, Argument::DispatchMesh]);
        let mut bytes = Vec::new();
        for w in [0u32, 3, 1, 1] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let limits = Limits { groups: 2, ..Limits::default() };
        assert_eq!(check_records(&s, &mut bytes, 1, limits).zeroed, vec![0], "check_records knows mesh dispatches");
    }

    #[test]
    fn direct_mesh_dispatches_run_plain_mesh_launches_only() {
        use crate::stream::Call;
        let mesh = |x, y, z| Call::DispatchMesh { x, y, z };
        let x = |x, flags, args, payload| Call::DispatchMeshX { x, flags, args, payload };
        assert_eq!(direct_mesh(&mesh(5, 1, 1), true), Ok(5));
        assert_eq!(direct_mesh(&mesh(5, 3, 0), true), Ok(5), "Y and Z taken as 1");
        assert_eq!(direct_mesh(&mesh(65_535, 1, 1), true), Ok(65_535));
        assert!(direct_mesh(&mesh(65_536, 1, 1), true).is_err());
        assert_eq!(
            direct_mesh(&mesh(5, 1, 1), false),
            Err(crate::Skip::Unsupported("a mesh dispatch (VCSTORE_MESH_INDIRECT off)"))
        );
        assert_eq!(direct_mesh(&x(7, 0, 0, 0), true), Ok(7));
        assert_eq!(direct_mesh(&x(7, 0, 0, 0x1000), true), Err(crate::Skip::Unsupported("a mesh launch with a payload")));
        assert!(direct_mesh(&x(7, 1, 0x100, 0x1000), true).is_err(), "an amplification launch");
        assert!(direct_mesh(&x(7, 0, 0x100, 0), true).is_err());
        assert!(direct_mesh(&Call::Dispatch { x: 1, y: 1, z: 1 }, true).is_err());
    }

    #[test]
    fn the_clamp_line_says_what_the_card_counted() {
        let c = Clamps { records: 9, passes: 2, card: Some([1, 0, 3, 0, 0, 0, 70_000, 1, 1, 0, 0, 0]) };
        assert_eq!(
            c.to_string(),
            "indirect records bounded on the card 9 in 2 passes; mesh X past 65,535 zeroed: 1; \
             dispatch with a dimension past 65,535 zeroed: 3; last dispatch zeroed [70000, 1, 1]"
        );
        let c = Clamps { records: 1, passes: 1, card: None };
        assert!(c.to_string().ends_with("changed: unknown"));
    }

    #[test]
    fn dispatches_zero_only_what_no_frame_runs() {
        use job_kind::DISPATCH;
        let ok = [4, 3, 2, 9, 9];
        assert_eq!(normalise_record(DISPATCH, ok, u32::MAX), (ok, [false; 6]), "words past the work kept");
        let (w, why) = normalise_record(DISPATCH, [65_536, 1, 1, 7, 0], u32::MAX);
        assert_eq!((w, why[2], why[3]), ([0, 0, 0, 7, 0], true, false));
        let (w, why) = normalise_record(DISPATCH, [0xdead_beef, 0xdead_beef, 0xdead_beef, 0, 0], u32::MAX);
        assert_eq!((w[..3].to_vec(), why[2]), (vec![0, 0, 0], true));
        let (_, why) = normalise_record(DISPATCH, [65_535, 65_535, 65_535, 0, 0], u32::MAX);
        assert_eq!((why[2], why[3]), (false, true), "a product past the bound");
        let (_, why) = normalise_record(DISPATCH, [65_535, 4096, 1, 0, 0], u32::MAX);
        assert_eq!(why, [false; 6], "2^28 groups and under run: a big dispatch is no fault (2^24 was too tight)");
        let (_, why) = normalise_record(DISPATCH, [16_384, 16_384, 1, 0, 0], u32::MAX);
        assert_eq!(why, [false; 6], "2^28 groups is the bound itself");
        assert_eq!(normalise_record(DISPATCH, [0, 5, 5, 0, 0], u32::MAX).1, [false; 6], "0 runs nothing already");
    }

    #[test]
    fn draws_stay_within_their_index_buffer_and_the_bound() {
        use job_kind::{DRAW, DRAW_INDEXED};
        // Indexed: count, instances, first index, base vertex, first instance.
        let (w, why) = normalise_record(DRAW_INDEXED, [600, 2, 500, 0, 0], 1000);
        assert_eq!((w, why), ([500, 2, 500, 0, 0], [false, false, false, false, false, true]));
        let (w, _) = normalise_record(DRAW_INDEXED, [6, 1, 2000, 0, 0], 1000);
        assert_eq!(w[0], 0, "a first index past the buffer draws nothing");
        assert_eq!(normalise_record(DRAW_INDEXED, [600, 2, 0, 0, 0], u32::MAX).1, [false; 6], "buffer not known: no cut");
        let (w, why) = normalise_record(DRAW, [0xdead_beef, 0xdead_beef, 3, 4, 0], u32::MAX);
        assert_eq!((w, why[4]), ([0, 0, 3, 4, 0], true));
        let (_, why) = normalise_record(DRAW, [6, 100_000_000, 0, 0, 0], u32::MAX);
        assert!(!why[4], "6 x 10^8 is within the bound: big instanced draws are no fault");
        let (w, why) = normalise_record(DRAW_INDEXED, [u32::MAX, 3, 0, 0, 0], 3 << 29);
        assert_eq!((w[0], why[5], why[4]), (0, true, true), "cut to the buffer, still past the bound");
    }

    #[test]
    fn the_census_logs_64_executions_per_signature_and_each_pipeline_once() {
        use crate::stream::{PipelineId, SignatureId};
        let c = Census::default();
        let got: Vec<_> = (0..70).filter_map(|_| c.sample(SignatureId(1))).collect();
        assert_eq!(got, (0..CENSUS_SAMPLES).collect::<Vec<_>>());
        assert_eq!(c.sample(SignatureId(2)), Some(0), "counted per signature");
        assert!(c.first_pipeline(PipelineId(5)));
        assert!(!c.first_pipeline(PipelineId(5)));
        assert!(c.first_pipeline(PipelineId(6)));
    }

    #[test]
    fn host_signatures_are_judged_once_each() {
        use crate::stream::SignatureId;
        let table = HostSignatures::<u32>::default();
        let made = std::cell::Cell::new(0);
        let make = |_: &[HostArgument], stride: u32| {
            made.set(made.get() + 1);
            (stride != 4).then_some(stride)
        };
        let draw = || Some(sig(16, vec![Argument::Draw]));
        assert_eq!(table.get(SignatureId(1), draw, make).map(|r| r.0), Ok(16));
        assert_eq!(table.get(SignatureId(1), || unreachable!(), make).map(|r| r.0), Ok(16));
        let pso = || Some(sig(48, vec![Argument::PipelineState, Argument::Draw]));
        let refused = Err(crate::Skip::Unsupported(Refused::Kind(Argument::PipelineState).reason()));
        assert_eq!(table.get(SignatureId(2), pso, make).map(|r| r.0), refused);
        assert_eq!(table.get(SignatureId(2), pso, make).map(|r| r.0), refused);
        assert_eq!(table.get(SignatureId(3), || None, make).map(|r| r.0), Err(NEVER_MADE));
        assert_eq!(made.get(), 1, "made once; refusals never reach the host");
        let before = signature_counts();
        assert!(before.made >= 1 && before.never_made >= 1);
        assert!(before.refused.iter().any(|(why, n)| *why == Refused::Kind(Argument::PipelineState).reason() && *n >= 1));
    }

    #[test]
    fn reads_cover_max_records_and_the_count() {
        let s = sig(32, vec![Argument::Constant { root: 0, offset: 0, count: 1 }, Argument::Dispatch]);
        let r = reads(&s, 3, 0x1000, Some(0x2000));
        assert_eq!(r, vec![vcs_mem::Span::new(0x1000, 0x1000 + 64 + 16), vcs_mem::Span::new(0x2000, 0x2004)]);
        assert!(reads(&s, 0, 0x1000, None).is_empty());
    }

    #[test]
    fn the_count_is_capped_at_the_maximum_and_at_65535() {
        assert_eq!(command_count(10, None), 10);
        assert_eq!(command_count(10, Some(3)), 3);
        assert_eq!(command_count(10, Some(30)), 10);
        assert_eq!(command_count(100_000, None), MAX_COMMANDS);
        assert_eq!(command_count(100_000, Some(90_000)), MAX_COMMANDS);
        let s = sig(16, vec![Argument::Dispatch]);
        let r = reads(&s, 1_000_000, 0, None);
        assert_eq!(r[0].len(), u64::from(MAX_COMMANDS - 1) * 16 + 12);
    }

    #[test]
    fn a_record_past_the_limits_is_zeroed_alone() {
        let s = sig(16, vec![Argument::Constant { root: 0, offset: 0, count: 1 }, Argument::Dispatch]);
        let mut bytes = Vec::new();
        for rec in [[9u32, 1, 1, 1], [9, 70_000, 1, 1], [9, 2, 2, 2]] {
            for w in rec {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        let c = check_records(&s, &mut bytes, 3, Limits::default());
        assert_eq!(c.zeroed, vec![1]);
        let w = |i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!((w(4), w(5), w(6), w(7)), (9, 0, 0, 0), "its counts zeroed, its constant kept");
        assert_eq!((w(9), w(10), w(11)), (2, 2, 2), "the record after it untouched");
        let d = sig(16, vec![Argument::Draw]);
        let mut bytes = Vec::new();
        for w in [1u32 << 20, 1 << 10, 0, 0] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        assert_eq!(check_records(&d, &mut bytes, 1, Limits::default()).zeroed, vec![0]);
    }
}
