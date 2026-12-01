//! What the title records: commands in a list's stream, memory waits and
//! label writes, fences, presentation planes, and resource states in host
//! terms.

use std::sync::Arc;

/// The kind of a console queue. The console has exactly one graphics queue;
/// compute and copy (DMA) queues are placed on hardware slots
/// ([`crate::queue::QueueDesc`]), so a queue is a kind and an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum QueueKind {
    Graphics,
    Compute,
    Copy,
}

/// One queue of the title.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Queue {
    pub kind: QueueKind,
    pub index: u8,
}

impl Queue {
    /// The one graphics queue.
    pub const GRAPHICS: Self = Self {
        kind: QueueKind::Graphics,
        index: 0,
    };
    pub const COMPUTE: Self = Self {
        kind: QueueKind::Compute,
        index: 0,
    };
    pub const COPY: Self = Self {
        kind: QueueKind::Copy,
        index: 0,
    };

    #[must_use]
    pub const fn new(kind: QueueKind, index: u8) -> Self {
        Self { kind, index }
    }

    /// Whether the console could have it: there is exactly one graphics
    /// queue, so a graphics queue other than [`Queue::GRAPHICS`] cannot be.
    #[must_use]
    pub const fn possible(self) -> bool {
        !matches!(self.kind, QueueKind::Graphics) || self.index == 0
    }
}

/// Width of a value in memory that a wait reads or a label writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Width {
    W32,
    W64,
}

impl Width {
    #[must_use]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::W32 => 4,
            Self::W64 => 8,
        }
    }

    /// The value cut to this width.
    #[must_use]
    pub const fn cut(self, value: u64) -> u64 {
        match self {
            Self::W32 => value & 0xFFFF_FFFF,
            Self::W64 => value,
        }
    }
}

/// How a wait compares the (masked) memory value with its reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl Compare {
    /// From the console's comparison code: the eight standard comparisons,
    /// 1 (never) to 8 (always). Any other code is an error, never a wait
    /// taken as met.
    pub const fn from_code(code: u32) -> Result<Self, WaitError> {
        Ok(match code {
            1 => Self::Never,
            2 => Self::Less,
            3 => Self::Equal,
            4 => Self::LessEqual,
            5 => Self::Greater,
            6 => Self::NotEqual,
            7 => Self::GreaterEqual,
            8 => Self::Always,
            _ => return Err(WaitError::BadCompare(code)),
        })
    }

    #[must_use]
    pub const fn holds(self, value: u64, reference: u64) -> bool {
        match self {
            Self::Never => false,
            Self::Less => value < reference,
            Self::Equal => value == reference,
            Self::LessEqual => value <= reference,
            Self::Greater => value > reference,
            Self::NotEqual => value != reference,
            Self::GreaterEqual => value >= reference,
            Self::Always => true,
        }
    }
}

/// Which engine of the console's command processor performs a wait.
///
/// On the console a wait on the micro engine (the default) does not stop the
/// prefetch parser or the constant engine, which fetch indirect arguments and
/// bundles ahead of it. A D3D12 queue that waits stops as a whole, the
/// strictest of the three, so the choice is carried for the bench and the
/// translator and changes nothing on the host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WaitEngine {
    #[default]
    MicroEngine,
    /// Only greater-or-equal memory waits are possible on it.
    PrefetchParser,
    ConstantEngine,
}

/// The engines a queue-level fence wait stops: a plain wait stops all three;
/// the console's extended wait stops the micro engine and those the title
/// names. On the host, as for [`WaitEngine`], the whole queue stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaitEngines(pub u8);

impl WaitEngines {
    /// The micro engine alone.
    pub const MICRO: Self = Self(1);
    pub const PREFETCH: Self = Self(2);
    pub const CONSTANT: Self = Self(4);
    /// A plain fence wait.
    pub const ALL: Self = Self(7);
}

impl Default for WaitEngines {
    fn default() -> Self {
        Self::ALL
    }
}

/// Why a console wait was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaitError {
    /// A comparison code outside 1-8.
    BadCompare(u32),
    /// A prefetch-parser wait with another comparison than greater-or-equal.
    PrefetchCompare(Compare),
    /// The address is not aligned to the width.
    Misaligned(u64),
}

impl std::fmt::Display for WaitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadCompare(c) => write!(f, "comparison code {c} is not one of 1-8"),
            Self::PrefetchCompare(c) => write!(
                f,
                "a prefetch-parser wait can only be greater-or-equal, not {c:?}"
            ),
            Self::Misaligned(a) => write!(f, "wait address {a:#x} is not aligned to its width"),
        }
    }
}

impl std::error::Error for WaitError {}

/// A console wait for a value in memory: the commands after it in its list
/// run once `(memory & mask) compare reference` holds. The mask applies to
/// the memory value only, not to the reference; 64-bit waits have no mask
/// of their own (all ones).
///
/// A wait that is never met holds its queue for ever, as it hangs the
/// console's GPU: nothing lets it go as if met.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaitMemory {
    pub addr: u64,
    pub width: Width,
    pub compare: Compare,
    pub reference: u64,
    pub mask: u64,
    /// The engine that waits.
    pub engine: WaitEngine,
}

impl WaitMemory {
    /// A wait with no mask.
    #[must_use]
    pub const fn new(addr: u64, width: Width, compare: Compare, reference: u64) -> Self {
        Self {
            addr,
            width,
            compare,
            reference,
            mask: u64::MAX,
            engine: WaitEngine::MicroEngine,
        }
    }

    /// A wait as the title gave it: address, width, comparison code,
    /// reference, mask (ignored for 64-bit waits, which have none) and
    /// engine. Refused, never taken as met, when the console could not run
    /// it.
    pub const fn from_console(
        addr: u64,
        width: Width,
        code: u32,
        reference: u64,
        mask: u64,
        engine: WaitEngine,
    ) -> Result<Self, WaitError> {
        let compare = match Compare::from_code(code) {
            Ok(c) => c,
            Err(e) => return Err(e),
        };
        if matches!(engine, WaitEngine::PrefetchParser) && !matches!(compare, Compare::GreaterEqual)
        {
            return Err(WaitError::PrefetchCompare(compare));
        }
        if !addr.is_multiple_of(width.bytes()) {
            return Err(WaitError::Misaligned(addr));
        }
        let mask = match width {
            Width::W32 => mask,
            Width::W64 => u64::MAX,
        };
        Ok(Self {
            addr,
            width,
            compare,
            reference,
            mask,
            engine,
        })
    }

    /// A wait for every bit of `bits` set.
    #[must_use]
    pub const fn bits_set(addr: u64, width: Width, bits: u64) -> Self {
        Self {
            addr,
            width,
            compare: Compare::Equal,
            reference: bits,
            mask: bits,
            engine: WaitEngine::MicroEngine,
        }
    }

    /// A wait for every bit of `bits` clear.
    #[must_use]
    pub const fn bits_clear(addr: u64, width: Width, bits: u64) -> Self {
        Self {
            addr,
            width,
            compare: Compare::Equal,
            reference: 0,
            mask: bits,
            engine: WaitEngine::MicroEngine,
        }
    }

    /// Whether the wait is met with `memory` at its address.
    #[must_use]
    pub const fn holds_for(&self, memory: u64) -> bool {
        let value = self.width.cut(memory) & self.width.cut(self.mask);
        self.compare.holds(value, self.width.cut(self.reference))
    }
}

/// What a label write does to the value at its address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LabelOp {
    /// Writes the value: the console's value writes are all of this kind.
    Set,
    /// Sets the bits of the value (an atomic OR from a raw packet).
    SetBits,
    /// Clears the bits of the value (an atomic AND with its complement).
    ClearBits,
    /// Adds the value (an atomic add from a raw packet).
    Add,
    /// Writes a clock reading (the value is ignored): something the graph
    /// cannot know when it is built, so a wait on it always goes the CPU
    /// path. The backend reads the host's clock when the label's queue
    /// passes it.
    Timestamp(TimeSource),
}

/// The clock a timestamp label reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TimeSource {
    /// The GPU's timestamp counter (on the host: the queue's, at the
    /// frequency the host reports for it).
    Gpu,
    /// The system clock (on the host: the performance counter).
    System,
}

/// When, relative to the work before it in its queue, a label is written
/// on the console. The host never writes a label earlier than the console
/// would; it lands every label at the end of its segment, which is the
/// latest of these and so allowed for all of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LabelTiming {
    /// When the command processor reaches it.
    TopOfPipe,
    /// When one shader stage of the work before it is done.
    EndOfStage,
    /// When all shader and back-end work before it is done.
    BottomOfPipe,
}

/// Cache actions the console performs with a label or a fence signal
/// (invalidates, write-backs, partial flushes), as the title asked for them.
///
/// Carried in the model; they change nothing on the host. D3D12 makes a
/// submission's writes visible at its fence and at barriers, which is at
/// least what any of these asks for, since the backend never lands a label
/// before the work it follows has finished.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SyncFlags(pub u32);

impl SyncFlags {
    pub const NONE: Self = Self(0);
    /// Texture (L1/L2) caches invalidated.
    pub const INVALIDATE: Self = Self(1 << 0);
    /// L2 written back to memory.
    pub const WRITEBACK: Self = Self(1 << 1);
    /// Shader stages drained (partial flushes).
    pub const PARTIAL_FLUSH: Self = Self(1 << 2);
    /// Colour and depth blocks flushed.
    pub const BLOCK_FLUSH: Self = Self(1 << 3);

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// A GPU write of a value into title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WriteLabel {
    pub addr: u64,
    pub width: Width,
    pub op: LabelOp,
    pub value: u64,
    pub timing: LabelTiming,
    /// Cache actions asked for with it.
    pub sync: SyncFlags,
}

impl WriteLabel {
    /// A bottom-of-pipe write of `value`.
    #[must_use]
    pub const fn set(addr: u64, width: Width, value: u64) -> Self {
        Self {
            addr,
            width,
            op: LabelOp::Set,
            value,
            timing: LabelTiming::BottomOfPipe,
            sync: SyncFlags::NONE,
        }
    }

    #[must_use]
    pub const fn with_op(addr: u64, width: Width, op: LabelOp, value: u64) -> Self {
        Self {
            addr,
            width,
            op,
            value,
            timing: LabelTiming::BottomOfPipe,
            sync: SyncFlags::NONE,
        }
    }

    /// The value at the address after this write, from the value before it.
    /// `None` when the result cannot be known ([`LabelOp::Timestamp`]).
    #[must_use]
    pub const fn apply(&self, before: u64) -> Option<u64> {
        let v = self.width.cut(self.value);
        let before = self.width.cut(before);
        Some(self.width.cut(match self.op {
            LabelOp::Set => v,
            LabelOp::SetBits => before | v,
            LabelOp::ClearBits => before & !v,
            LabelOp::Add => before.wrapping_add(v),
            LabelOp::Timestamp(_) => return None,
        }))
    }

    /// Whether its value depends on what is in memory or on a clock: the
    /// backend performs it when its queue passes it, instead of landing a
    /// value known at submission.
    #[must_use]
    pub const fn performed_late(&self) -> bool {
        !matches!(self.op, LabelOp::Set)
    }

    /// Whether it writes any byte of `[addr, addr + bytes)`.
    #[must_use]
    pub const fn overlaps(&self, addr: u64, width: Width) -> bool {
        self.addr < addr + width.bytes() && addr < self.addr + self.width.bytes()
    }
}

/// A title fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FenceId(pub u32);

/// A command list the title executed before closing it (the console runs
/// its segments as they are kicked off, and holds later work on its queue
/// until it is closed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OpenId(pub u32);

/// A title resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResourceId(pub u32);

/// One sub-resource (mip and slice and plane) of a resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Subresource {
    pub resource: ResourceId,
    pub index: u32,
}

impl Subresource {
    #[must_use]
    pub const fn new(resource: u32, index: u32) -> Self {
        Self {
            resource: ResourceId(resource),
            index,
        }
    }
}

/// A resource state in host terms: a set of usages. Read usages combine;
/// a write usage stands alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct State(pub u32);

impl State {
    pub const COMMON: Self = Self(0);
    pub const RENDER_TARGET: Self = Self(1 << 0);
    pub const UNORDERED_ACCESS: Self = Self(1 << 1);
    pub const DEPTH_WRITE: Self = Self(1 << 2);
    pub const COPY_DEST: Self = Self(1 << 3);
    pub const DEPTH_READ: Self = Self(1 << 8);
    pub const SHADER_RESOURCE: Self = Self(1 << 9);
    pub const COPY_SOURCE: Self = Self(1 << 10);
    pub const INDIRECT_ARGUMENT: Self = Self(1 << 11);
    pub const PRESENT: Self = Self(1 << 12);

    const WRITES: u32 = 0xFF;

    #[must_use]
    pub const fn is_write(self) -> bool {
        self.0 & Self::WRITES != 0
    }

    /// Two usages one command needs at once: reads combine; with a write,
    /// the write wins (a command that writes and reads one sub-resource
    /// needs it in the writable state).
    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        match (self.is_write(), other.is_write()) {
            (false, false) => Self(self.0 | other.0),
            (true, _) => self,
            (false, true) => other,
        }
    }
}

/// A use of a sub-resource by a command, in a state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Access {
    pub sub: Subresource,
    pub state: State,
}

impl Access {
    #[must_use]
    pub const fn new(sub: Subresource, state: State) -> Self {
        Self { sub, state }
    }
}

/// Console barrier and flush actions that D3D12 has no barrier for: cache
/// flushes and invalidations, metadata decompression, fast-clear
/// elimination, waits for the display to release a resource. They are
/// recorded, counted per frame, and handed to the translator, which may
/// need a real pass for some (design part 2, 4.3 item 5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ConsoleActions(pub u32);

impl ConsoleActions {
    pub const CACHE_FLUSH: Self = Self(1 << 0);
    pub const CACHE_INVALIDATE: Self = Self(1 << 1);
    pub const DECOMPRESS_DEPTH: Self = Self(1 << 2);
    pub const DECOMPRESS_COLOR: Self = Self(1 << 3);
    pub const ELIMINATE_FAST_CLEAR: Self = Self(1 << 4);
    pub const ELIMINATE_COLOR_COMPRESSION: Self = Self(1 << 5);
    pub const WAIT_FOR_DISPLAY: Self = Self(1 << 6);
    pub const WAIT_FOR_RESOURCE: Self = Self(1 << 7);

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// What a console DMA (copy) list can do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DmaKind {
    /// Memory to memory.
    Copy,
    /// A range filled with a 32-bit value.
    Fill32,
    /// LZ compression.
    LzCompress,
    /// LZ decompression.
    LzDecompress,
    /// JPEG decoding.
    JpegDecode,
    /// The engine's last error code written to memory.
    ErrorCode,
    /// Raw engine packets (not run on retail consoles).
    RawPackets,
}

impl DmaKind {
    /// Whether the host has a way to do it (a D3D12 copy or a fill). The
    /// others have none yet: the runner and the backend report each one,
    /// never drop it silently.
    #[must_use]
    pub const fn host_path(self) -> bool {
        matches!(self, Self::Copy | Self::Fill32)
    }
}

/// One DMA operation: its kind and the title memory it reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DmaOp {
    pub kind: DmaKind,
    pub src: u64,
    pub dst: u64,
    pub bytes: u64,
    /// The fill value (fills).
    pub value: u32,
}

/// One command of a console list's stream, as a list call appended it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// Work for the translator: the call's words and the sub-resources it
    /// uses.
    Work {
        words: Vec<u32>,
        accesses: Vec<Access>,
    },
    /// A barrier the title recorded: its host transitions are derived from
    /// the accesses around it, so only its console actions are kept.
    Barrier {
        actions: ConsoleActions,
    },
    WaitMemory(WaitMemory),
    WriteLabel(WriteLabel),
    /// An operation of a DMA list, for the translator.
    Dma(DmaOp),
}

/// A recorded console list. Shared, since one list may be named several
/// times in a submission and translated on several workers.
pub type List = Arc<[Command]>;

/// A rectangle in pixels of a source resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rect {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

/// Where a plane goes on the output, as fractions of its size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

impl Placement {
    pub const FULL: Self = Self {
        left: 0.0,
        top: 0.0,
        right: 1.0,
        bottom: 1.0,
    };
}

/// How a plane is scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scaling {
    Default,
    Bilinear,
    Sharp,
}

/// The most planes one present shows (the console's limit).
pub const MAX_PLANES: usize = 2;

/// One plane of a present: a resource, the part of it shown, where it
/// goes, how it is scaled. Planes are given back to front.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub sub: Subresource,
    pub source: Rect,
    pub placement: Placement,
    pub scaling: Scaling,
    /// The title's frame token for the plane (statistics, pacing).
    pub token: u64,
}

/// What the title asked of a present.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PresentFlags(pub u32);

impl PresentFlags {
    pub const NONE: Self = Self(0);
    /// Flip at once, not at the next vertical blank.
    pub const IMMEDIATE: Self = Self(1);
    /// Do not wait: "still drawing" if a plane's resource is on screen or
    /// queued for it.
    pub const DO_NOT_WAIT: Self = Self(2);
    /// Keep the plane on screen.
    pub const PERSIST: Self = Self(4);

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}
