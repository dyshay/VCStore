//! Indirect execution: the record layout a command signature gives, the title memory it
//! reads, the host layout it maps to, and the check of records on the CPU (design part
//! 2, 5.4).
//!
//! A record is the signature's arguments one after the other, each of a fixed size,
//! and records follow each other at the signature's stride. The console adds argument
//! kinds the host does not have: padding (bytes skipped), the primitive topology, a
//! descriptor table, a whole pipeline state, the dispatch with its initiator flags, a
//! dispatch with flags given once in the signature, and a few that only steer the
//! console's front end. A signature whose arguments the host cannot express is refused
//! by [`Signature::host`], and counted by the front, never run wrongly.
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

    /// Bytes it takes in a record; `None` where the size is not one we know.
    #[must_use]
    pub const fn bytes(self) -> Option<u32> {
        Some(match self {
            Self::Draw | Self::VertexBuffer { .. } | Self::IndexBuffer | Self::DispatchX => 16,
            Self::DrawIndexed => 20,
            Self::Dispatch | Self::DispatchFlagged { .. } => 12,
            Self::Constant { count, .. } => match count.checked_mul(4) {
                Some(b) => b,
                None => return None,
            },
            Self::Cbv { .. } | Self::Srv { .. } | Self::Uav { .. } | Self::DescriptorTable { .. } => 8,
            Self::Padding { bytes } => bytes,
            Self::Topology => 4,
            Self::PipelineState => 24,
            Self::BreakBatch => 0,
            Self::DispatchRays | Self::DispatchMeshX | Self::FlushPipeline | Self::LaunchParameters => {
                return None;
            }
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
}

/// An argument of the host's indirect execution, at its byte offset in the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HostArgument {
    Draw,
    DrawIndexed,
    Dispatch,
    VertexBuffer { slot: u32 },
    IndexBuffer,
    Constant { root: u32, offset: u32, count: u32 },
    Cbv { root: u32 },
    Srv { root: u32 },
    Uav { root: u32 },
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
}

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
            _ => None,
        })
    }

    /// The host's layout of the record: its arguments, packed from offset 0, and the
    /// stride. Padding is accepted only at the record's end (then it is stride), the
    /// dispatch's trailing flags word likewise; a break-batch marker takes no bytes and
    /// is dropped (the host has no batch binning to steer).
    pub fn host(&self) -> Result<(Vec<HostArgument>, u32), Refused> {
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
                Argument::Dispatch | Argument::DispatchFlagged { .. } | Argument::DispatchX => {
                    HostArgument::Dispatch
                }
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
                Argument::BreakBatch => continue,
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
            Argument::Dispatch | Argument::DispatchX | Argument::DispatchFlagged { .. } => {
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
