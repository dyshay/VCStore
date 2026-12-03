//! `vcs-gpu-back`'s [`Encoder`]: each work of a segment read back from its words and
//! recorded on the host, and its footprint handed to `mem`.
//!
//! The host side is one trait, [`HostCommands`]: [`crate::d3d12::D3d12Commands`] records
//! Direct3D 12 commands, [`crate::fake::FakeCommands`] logs them on the CPU and gives the
//! fake host the accesses it checks. Transitions are not this crate's: `vcs-gpu-back`'s
//! recorder puts the graph's internal transitions before the command they name, and
//! the stitch lists between segments come from the graph's tracker.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use vcs_gpu_back::record::EncodeWork;
use vcs_gpu_back::{Encoder, Host, MemUse};
use vcs_graph::{Access, ConsoleActions, Plane, Queue};

use crate::stream::{Call, RootValue};
use crate::work::Work;

/// Why a work was not recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Skip {
    /// The host cannot do it (yet): what.
    Unsupported(&'static str),
    /// An object it names is not known to the host: which kind.
    Missing(&'static str),
}

impl std::fmt::Display for Skip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
            Self::Missing(what) => write!(f, "missing: {what}"),
        }
    }
}

/// What a program that reaches title memory by address (the ray-tracing structure
/// builder) writes through its root read-write views stays on the card, but for its
/// dispatches of a structure's size ([`is_size_output`]), whose small buffer the title
/// reads (at most [`KEPT_ON_CARD`] bytes): those land. As the reference does
/// (`VIctory`'s `victory-gpu/src/memory.rs`, `BACK` and `asks_size`): there, the first
/// whole run of the builder wrote garbage over the title's objects. Here too: landing
/// those writes crashed the title in loading, landing none of them did not, and landing
/// those under 256 KiB still did (boots of 2026-12-03).
///
/// shortcut: the title's CPU never sees a structure the builder wrote; a later work that
/// declares reading it gets the title's bytes uploaded over the card's.
pub const KEPT_ON_CARD: u64 = 256 << 10;

/// Whether a dispatch is the builder's program of a structure's size: one thread group of
/// one dispatch (`groups`), and root constants (`constants`, each argument's from its
/// first dword) that start with the structure's 40-bit address and what to store (1 to
/// 3: the compacted size and its kin).
#[must_use]
pub fn is_size_output(groups: [u32; 3], constants: &[&[u32]]) -> bool {
    groups == [1, 1, 1] && constants.iter().any(|c| matches!(**c, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi)))
}

/// The unnamed writes of `unnamed` that land: all but those over a root read-write view
/// at one of `card_only`, unless the buffer is at most `limit` bytes.
#[must_use]
pub fn landed_unnamed(unnamed: &[vcs_mem::Span], card_only: &[u64], limit: u64) -> Vec<vcs_mem::Span> {
    unnamed.iter().copied().filter(|s| !(card_only.contains(&s.start) && s.len() > limit)).collect()
}

/// Records works on a host.
pub trait HostCommands<H: Host>: Send + Sync + 'static {
    /// Records `work`, whose sub-resources are already in the states `accesses` name.
    /// The host tables made for it (held until the list's submission is known) are
    /// pushed to `held`, whether it is recorded or skipped.
    fn record(
        &self,
        host: &H,
        rec: &mut H::Recording,
        work: &Work,
        accesses: &[Access],
        held: &mut Vec<u64>,
    ) -> Result<(), Skip>;

    /// Title memory `work` reads that its words do not name: the buffers its descriptor
    /// tables hold views of, as the title's heap holds them now. Default: none.
    fn table_reads(&self, _work: &Work) -> Vec<vcs_mem::Span> {
        Vec::new()
    }

    /// The title memory every buffer view of the view heap shows, if `work`'s programs pick
    /// buffers from the whole heap (shared: the same for every such work until the heap
    /// changes). Default: none.
    fn whole_heap_reads(&self, _work: &Work) -> Option<Arc<Vec<vcs_mem::Span>>> {
        None
    }

    /// Title memory `work` may write that its words do not name: the buffers of the
    /// descriptor-table entries its programs write through. They are unnamed writes
    /// (landed in full). Default: none.
    fn table_writes(&self, _work: &Work) -> Vec<vcs_mem::Span> {
        Vec::new()
    }

    /// The programs of `work`'s pipeline, for `VCSTORE_TRACE_ADDR`'s line. Default: none.
    fn stages_of(&self, _work: &Work) -> Option<String> {
        None
    }

    /// Each table entry `work`'s programs write through: its title address, its 32
    /// bytes as the title holds them now, and what they describe, for
    /// `VCSTORE_TRACE_ADDR`'s line. Default: none.
    fn written_views(&self, _work: &Work) -> Vec<(u64, [u8; 32], String)> {
        Vec::new()
    }

    /// The table entries `work`'s programs write through, as (root slot, entry in the
    /// table), for `VCSTORE_TRACE_ADDR`'s line. Default: none.
    fn table_write_entries(&self, _work: &Work) -> Vec<(u32, u32)> {
        Vec::new()
    }

    /// The title addresses of `work`'s root read-write views whose writes stay on the card,
    /// and the largest buffer among them whose writes land all the same (0: none): those
    /// of a program that reaches title memory by address ([`KEPT_ON_CARD`]). Default:
    /// none.
    fn kept_on_card(&self, _work: &Work) -> (Vec<u64>, u64) {
        (Vec::new(), 0)
    }

    /// Records the composition of `planes` into the presenter's output. Default:
    /// nothing (composition is the resource side's).
    fn compose(&self, _host: &H, _rec: &mut H::Recording, _queue: Queue, _planes: &[Plane]) {}

    /// Whether [`HostCommands::begin`] wants each segment's works before they are
    /// recorded. Default: no.
    fn plans(&self) -> bool {
        false
    }

    /// The segment's works, before the first is recorded into `rec` (only when
    /// [`HostCommands::plans`]): each with its index in the segment, `None` for a command
    /// that may write title memory unseen (or a work whose words are damaged).
    /// [`recording_index`] names the work [`HostCommands::record`] is then given.
    /// Default: nothing.
    fn begin(&self, _host: &H, _rec: &mut H::Recording, _works: &[Option<(usize, Work)>]) {}
}

thread_local! {
    static INDEX: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Constants told of a root argument in [`describe_args`].
const ARG_DWORDS: usize = 16;

/// A work's root arguments in one line, for `VCSTORE_TRACE_ADDR`'s line: each slot with
/// its constants (the first [`ARG_DWORDS`], from their offset), the address of its root
/// view, or its table's handle. They are the title's data: for the run's log only.
#[must_use]
pub fn describe_args(args: &BTreeMap<u32, RootValue>) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for (slot, value) in args {
        if !out.is_empty() {
            out.push(' ');
        }
        let _ = match value {
            RootValue::Constants { offset, values } => {
                let _ = write!(out, "{slot}:const@{offset}[");
                for (i, v) in values.iter().take(ARG_DWORDS).enumerate() {
                    let _ = write!(out, "{}{v:x}", if i == 0 { "" } else { "," });
                }
                write!(out, "{}]", if values.len() > ARG_DWORDS { ",.." } else { "" })
            }
            RootValue::Cbv(a) => write!(out, "{slot}:cbv@{a:#x}"),
            RootValue::Srv(a) => write!(out, "{slot}:srv@{a:#x}"),
            RootValue::Uav(a) => write!(out, "{slot}:uav@{a:#x}"),
            RootValue::Table(h) => write!(out, "{slot}:table@{h:#x}"),
        };
    }
    out
}

/// The index in its segment of the work being recorded on this thread, while
/// [`FrontEncoder`] hands it to [`HostCommands::record`].
#[must_use]
pub fn recording_index() -> Option<usize> {
    INDEX.with(std::cell::Cell::get)
}

/// The kind of a work, as the counters name it.
#[must_use]
pub const fn kind(op: &Call) -> &'static str {
    match op {
        Call::Draw { .. } | Call::DrawIndexed { .. } => "draw",
        Call::Dispatch { .. } | Call::DispatchX { .. } => "dispatch",
        Call::DispatchMesh { .. } | Call::DispatchMeshX { .. } => "mesh",
        Call::ExecuteIndirect { .. } => "indirect",
        Call::CopyBuffer { .. } | Call::CopyResource { .. } | Call::CopyMemory { .. } => "copy",
        Call::FillMemory { .. } => "fill",
        Call::ClearTarget { .. } | Call::ClearDepth { .. } => "clear",
        _ => "other",
    }
}

/// Counts since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeCounters {
    /// Works recorded on the host, all kinds.
    pub recorded: u64,
    /// Of them: draws, dispatches and indirect executions.
    pub draws: u64,
    pub dispatches: u64,
    pub indirect: u64,
    pub skipped: u64,
    /// Works whose words could not be read.
    pub damaged: u64,
    /// Console barrier actions met (no pass is recorded for them yet).
    pub console_actions: u64,
}

/// What the encoder recorded and why it skipped the rest, shared with whoever reports it
/// (the run's 5-second line).
#[derive(Default)]
pub struct EncodeStats {
    recorded: AtomicU64,
    draws: AtomicU64,
    dispatches: AtomicU64,
    indirect: AtomicU64,
    skipped: AtomicU64,
    damaged: AtomicU64,
    actions: AtomicU64,
    /// Skips by the kind of work and the reason.
    skips: Mutex<BTreeMap<(&'static str, Skip), u64>>,
}

impl EncodeStats {
    #[must_use]
    pub fn counters(&self) -> EncodeCounters {
        EncodeCounters {
            recorded: self.recorded.load(Ordering::Relaxed),
            draws: self.draws.load(Ordering::Relaxed),
            dispatches: self.dispatches.load(Ordering::Relaxed),
            indirect: self.indirect.load(Ordering::Relaxed),
            skipped: self.skipped.load(Ordering::Relaxed),
            damaged: self.damaged.load(Ordering::Relaxed),
            console_actions: self.actions.load(Ordering::Relaxed),
        }
    }

    /// Works skipped, by kind and reason, most frequent first.
    #[must_use]
    pub fn skips(&self) -> Vec<(&'static str, Skip, u64)> {
        let mut v: Vec<_> = self
            .skips
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(&(k, s), &n)| (k, s, n))
            .collect();
        v.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(b.0)).then(a.1.cmp(&b.1)));
        v
    }

    fn recorded(&self, op: &Call) {
        self.recorded.fetch_add(1, Ordering::Relaxed);
        let n = match kind(op) {
            "draw" => &self.draws,
            "dispatch" => &self.dispatches,
            "indirect" => &self.indirect,
            _ => return,
        };
        n.fetch_add(1, Ordering::Relaxed);
    }

    /// Counts a skip; returns how many works were skipped before it.
    fn skipped(&self, op: &Call, skip: Skip) -> u64 {
        *self
            .skips
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry((kind(op), skip))
            .or_default() += 1;
        self.skipped.fetch_add(1, Ordering::Relaxed)
    }
}

impl std::fmt::Display for EncodeStats {
    /// One line: what ran, then each skip reason with its count.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let c = self.counters();
        write!(
            f,
            "recorded {} (draws {}, dispatches {}, indirect {}), skipped {}, damaged {}",
            c.recorded, c.draws, c.dispatches, c.indirect, c.skipped, c.damaged
        )?;
        for (kind, skip, n) in self.skips() {
            write!(f, "; {kind} {skip}: {n}")?;
        }
        Ok(())
    }
}

/// The encoder `vcs_gpu_back::Recorder` runs on the workers.
pub struct FrontEncoder<C> {
    commands: C,
    stats: Arc<EncodeStats>,
}

impl<C> FrontEncoder<C> {
    pub fn new(commands: C) -> Self {
        Self {
            commands,
            stats: Arc::default(),
        }
    }

    pub const fn commands(&self) -> &C {
        &self.commands
    }

    #[must_use]
    pub fn counters(&self) -> EncodeCounters {
        self.stats.counters()
    }

    /// The counters, to report while the encoder runs.
    #[must_use]
    pub fn stats(&self) -> Arc<EncodeStats> {
        Arc::clone(&self.stats)
    }
}

impl<H: Host, C: HostCommands<H>> Encoder<H> for FrontEncoder<C> {
    fn plans(&self) -> bool {
        self.commands.plans()
    }

    /// Hands the segment's works to [`HostCommands::begin`] only when one of them is an
    /// indirect execution (found from the call headers alone, without decoding).
    fn begin(&self, host: &H, rec: &mut H::Recording, ahead: &[vcs_gpu_back::Ahead<'_>]) {
        let indirect = ahead
            .iter()
            .any(|a| matches!(a, vcs_gpu_back::Ahead::Work(w) if Work::op_code(w.words) == Some(crate::stream::op::EXECUTE_INDIRECT)));
        if !indirect {
            return;
        }
        let works: Vec<Option<(usize, Work)>> = ahead
            .iter()
            .map(|a| match a {
                vcs_gpu_back::Ahead::Work(w) => Work::read(w.words).ok().map(|work| (w.index, work)),
                vcs_gpu_back::Ahead::Opaque => None,
            })
            .collect();
        self.commands.begin(host, rec, &works);
    }

    fn encode(&self, host: &H, rec: &mut H::Recording, work: &EncodeWork<'_>, memory: &mut MemUse) {
        let w = match Work::read(work.words) {
            Ok(w) => w,
            Err(e) => {
                self.stats.damaged.fetch_add(1, Ordering::Relaxed);
                tracing::error!(segment = ?work.segment, index = work.index, error = ?e, "a work's words are damaged: not recorded");
                return;
            }
        };
        // What the work reads must be on the card whether or not it runs: what its words
        // name, and the buffers its descriptor tables hold views of.
        memory.reads.extend_from_slice(&w.memory.reads);
        memory.reads.extend(self.commands.table_reads(&w));
        // Every buffer view of the heap, once a segment: many works of a segment pick from
        // the whole heap, and each added the same thousands of spans for `mem` to sort.
        if !memory.heap_read
            && let Some(spans) = self.commands.whole_heap_reads(&w)
        {
            memory.reads.extend_from_slice(&spans);
            memory.heap_read = true;
        }
        let traced = vcs_mem::traced::on()
            && (vcs_mem::traced::hits_any(&w.memory.writes)
                || vcs_mem::traced::hits_any(&w.memory.unnamed));
        let mut held = Vec::new();
        crate::marker::start(work.segment, work.index);
        INDEX.with(|i| i.set(Some(work.index)));
        let recorded = self.commands.record(host, rec, &w, work.accesses, &mut held);
        INDEX.with(|i| i.set(None));
        crate::marker::drop_note();
        // The host tables made for it are given their fence with the segment's.
        memory.tables.extend(held);
        match recorded {
            Ok(()) => {
                self.stats.recorded(&w.op);
                memory.writes.extend_from_slice(&w.memory.writes);
                // The writes over root read-write views of a program that reaches memory by
                // address stay on the card, but for its size outputs ([`KEPT_ON_CARD`]).
                let (card_only, limit) = self.commands.kept_on_card(&w);
                memory.unnamed.extend(landed_unnamed(&w.memory.unnamed, &card_only, limit));
                let written = self.commands.table_writes(&w);
                if traced || vcs_mem::traced::hits_any(&written) {
                    tracing::info!(
                        segment = ?work.segment,
                        index = work.index,
                        op = ?w.op,
                        named = vcs_mem::traced::hits_any(&w.memory.writes),
                        named_spans = ?vcs_mem::traced::touching(&w.memory.writes),
                        unnamed_spans = ?vcs_mem::traced::touching(&w.memory.unnamed),
                        table_spans = ?vcs_mem::traced::touching(&written),
                        pipeline = ?w.state.pipeline,
                        args = %w.bind.map(|b| describe_args(w.state.root_args(b))).unwrap_or_default(),
                        written_entries = ?self.commands.table_write_entries(&w),
                        stages = ?self.commands.stages_of(&w),
                        written_views = ?self.commands.written_views(&w).iter().map(|v| &v.2).collect::<Vec<_>>(),
                        "trace-addr encoded: a recorded work writes it"
                    );
                    // Their words now, compared again when the submission passes.
                    for (at, words, _) in self.commands.written_views(&w) {
                        vcs_gpu_back::verify::note(work.segment, at, words);
                    }
                }
                memory.reads.extend_from_slice(&written);
                memory.unnamed.extend(written);
            }
            Err(skip)
                if traced
                    || vcs_mem::traced::on()
                        && vcs_mem::traced::hits_any(&self.commands.table_writes(&w)) =>
            {
                self.stats.skipped(&w.op, skip);
                tracing::warn!(
                    segment = ?work.segment,
                    index = work.index,
                    op = ?w.op,
                    ?skip,
                    "trace-addr encoded: a work that writes it was skipped: its write never happens"
                );
            }
            Err(skip) => {
                // A work not recorded writes nothing: declaring its writes would land the
                // card's bytes over the title's.
                let n = self.stats.skipped(&w.op, skip);
                if n < 16 || n.is_power_of_two() {
                    tracing::warn!(segment = ?work.segment, op = ?w.op, ?skip, skipped = n + 1, "a work not recorded");
                }
            }
        }
    }

    fn footprint(&self, work: &EncodeWork<'_>) -> Option<MemUse> {
        let w = Work::read(work.words).ok()?;
        Some(MemUse {
            reads: w.memory.reads,
            writes: w.memory.writes,
            unnamed: w.memory.unnamed,
            tables: Vec::new(),
            queue: None,
            heap_read: false,
        })
    }

    fn actions(&self, _host: &H, _rec: &mut H::Recording, actions: ConsoleActions) {
        if !actions.is_empty() {
            self.stats.actions.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn compose(
        &self,
        host: &H,
        rec: &mut H::Recording,
        queue: Queue,
        planes: &[Plane],
        _memory: &mut MemUse,
    ) {
        self.commands.compose(host, rec, queue, planes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_arguments_are_told_slot_by_slot() {
        let mut args = BTreeMap::new();
        args.insert(0, RootValue::Constants { offset: 2, values: vec![0x10, 0, 0xabc] });
        args.insert(1, RootValue::Table(0x8000_1000));
        args.insert(3, RootValue::Uav(0x12_3400));
        args.insert(4, RootValue::Constants { offset: 0, values: vec![7; ARG_DWORDS + 1] });
        assert_eq!(
            describe_args(&args),
            format!("0:const@2[10,0,abc] 1:table@0x80001000 3:uav@0x123400 4:const@0[{},..]", ["7"; ARG_DWORDS].join(","))
        );
        assert_eq!(describe_args(&BTreeMap::new()), "");
    }

    /// Holds a host table for every work, and records only draws.
    struct Holding;

    impl HostCommands<vcs_gpu_back::fake::FakeHost> for Holding {
        fn record(
            &self,
            _: &vcs_gpu_back::fake::FakeHost,
            _: &mut vcs_gpu_back::fake::FakeRec,
            work: &Work,
            _: &[Access],
            held: &mut Vec<u64>,
        ) -> Result<(), Skip> {
            held.push(held.len() as u64 + 40);
            match work.op {
                Call::Draw { .. } => Ok(()),
                _ => Err(Skip::Missing("test")),
            }
        }
    }

    #[test]
    fn the_tables_a_work_holds_reach_the_segment_recorded_or_skipped() {
        use vcs_gpu_back::Host;
        let host = vcs_gpu_back::fake::FakeHost::new(vcs_gpu_back::BarrierModel::Enhanced);
        let mut rec = host.open(vcs_gpu_back::HostKind::Direct).expect("open");
        let e = FrontEncoder::new(Holding);
        let mut memory = MemUse::default();
        for op in [
            Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 },
            Call::Dispatch { x: 1, y: 1, z: 1 },
        ] {
            let words = Work::words(&crate::work::State::default(), None, &op, &crate::work::Footprint::default());
            let w = EncodeWork { segment: vcs_graph::SegmentId { submission: 1, position: 0, part: 0 }, queue: Queue::GRAPHICS, index: 0, words: &words, accesses: &[] };
            e.encode(&host, &mut rec, &w, &mut memory);
        }
        assert_eq!(memory.tables, [40, 40]);
        assert_eq!((e.counters().recorded, e.counters().skipped), (1, 1));
    }

    #[test]
    fn works_are_counted_by_kind_and_skips_by_reason() {
        let s = EncodeStats::default();
        let draw = Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 };
        let dispatch = Call::Dispatch { x: 1, y: 1, z: 1 };
        s.recorded(&draw);
        s.recorded(&dispatch);
        s.recorded(&Call::FillMemory { dst: 0, bytes: 4, value: 0 });
        let card = Skip::Missing("title memory on the card");
        assert_eq!(s.skipped(&draw, card), 0);
        assert_eq!(s.skipped(&draw, card), 1);
        s.skipped(&dispatch, Skip::Unsupported("x"));
        let c = s.counters();
        assert_eq!((c.recorded, c.draws, c.dispatches, c.skipped), (3, 1, 1, 3));
        assert_eq!(s.skips(), [("draw", card, 2), ("dispatch", Skip::Unsupported("x"), 1)]);
        let line = s.to_string();
        assert!(line.starts_with("recorded 3 (draws 1, dispatches 1, indirect 0), skipped 3"), "{line}");
        assert!(line.contains("draw missing: title memory on the card: 2"), "{line}");
    }
}
