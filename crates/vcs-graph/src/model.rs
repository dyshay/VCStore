//! What the title records: commands in a list's stream, memory waits and
//! label writes, fences, presentation planes, and resource states in host
//! terms.

use std::sync::Arc;

/// The kind of a console queue. The title can create several queues of a
/// kind (it uses five), so a queue is a kind and an index.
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
    /// From the console's comparison code (1 never .. 8 always). Unknown
    /// codes give `None`: the caller decides (the wait then goes the CPU
    /// path, which reads memory and treats an unknown code as met).
    #[must_use]
    pub const fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            1 => Self::Never,
            2 => Self::Less,
            3 => Self::Equal,
            4 => Self::LessEqual,
            5 => Self::Greater,
            6 => Self::NotEqual,
            7 => Self::GreaterEqual,
            8 => Self::Always,
            _ => return None,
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

/// A console wait for a value in memory: the commands after it in its list
/// run once `(memory & mask) compare reference` holds. The mask applies to
/// the memory value only, not to the reference; 64-bit waits have no mask
/// of their own (all ones).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaitMemory {
    pub addr: u64,
    pub width: Width,
    pub compare: Compare,
    pub reference: u64,
    pub mask: u64,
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
        }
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
    /// Writes something the graph cannot know when it is built: a GPU or
    /// system timestamp. A wait on it always goes the CPU path.
    Opaque,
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

/// A GPU write of a value into title memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WriteLabel {
    pub addr: u64,
    pub width: Width,
    pub op: LabelOp,
    pub value: u64,
    pub timing: LabelTiming,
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
        }
    }

    /// The value at the address after this write, from the value before it.
    /// `None` when the result cannot be known ([`LabelOp::Opaque`]).
    #[must_use]
    pub const fn apply(&self, before: u64) -> Option<u64> {
        let v = self.width.cut(self.value);
        let before = self.width.cut(before);
        Some(self.width.cut(match self.op {
            LabelOp::Set => v,
            LabelOp::SetBits => before | v,
            LabelOp::ClearBits => before & !v,
            LabelOp::Add => before.wrapping_add(v),
            LabelOp::Opaque => return None,
        }))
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
