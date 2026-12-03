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

use crate::stream::Call;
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

/// A table entry's buffer view at least this long is counted as a large one
/// ([`WriteCensus`]).
pub const LARGE_VIEW: u64 = 16 << 20;

/// A buffer view a program writes through a descriptor-table entry, as the title's heap
/// holds it now, and what of it is declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableWrite {
    /// The title memory declared written (an unnamed write, read too); `None`: none of
    /// it.
    pub span: Option<vcs_mem::Span>,
    /// Bytes the view shows: to the end of the title resource holding it, or as its
    /// descriptor says when no resource holds it.
    pub view: u64,
    /// No title resource holds the view's address: it is known by its address range only.
    pub by_address: bool,
}

impl TableWrite {
    /// A view declared whole, within a title resource.
    #[must_use]
    pub const fn whole(span: vcs_mem::Span) -> Self {
        Self { span: Some(span), view: span.end - span.start, by_address: false }
    }

    /// Bytes of the view that are not declared: what the card writes there never lands.
    #[must_use]
    pub fn undeclared(&self) -> u64 {
        self.view.saturating_sub(self.span.map_or(0, vcs_mem::Span::len))
    }
}

/// What a program that reaches title memory by address keeps on the card
/// ([`HostCommands::kept_on_card`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KeptOnCard {
    /// The work's programs reach title memory by address (through the directory): what
    /// they store there is declared only as far as their root read-write views name it.
    pub by_address: bool,
    /// The title addresses of the root read-write views whose writes stay on the card.
    pub roots: Vec<u64>,
    /// The largest buffer among them whose writes land all the same (0: none).
    pub limit: u64,
}

/// Card writes by how they are declared, counted over recorded works (since the counts
/// were last taken: [`EncodeStats::take_writes`]); a table view is counted once a segment,
/// with the first work that writes through it. The three ways a card write can miss
/// its declaration: a table view cut short, a table view in no title resource, and a
/// program that stores by address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteCensus {
    /// Works that write through a table view of [`LARGE_VIEW`] or more, those views, and
    /// the bytes they show.
    pub large_works: u64,
    pub large_views: u64,
    pub large_bytes: u64,
    /// Works that write through a table view no title resource holds, those views, and
    /// the bytes their descriptors give them.
    pub address_works: u64,
    pub address_views: u64,
    pub address_bytes: u64,
    /// Written table views not declared whole, and their bytes left out: the card's
    /// writes there never land.
    pub undeclared_views: u64,
    pub undeclared_bytes: u64,
    /// Works of programs that reach title memory by address; their root read-write views
    /// kept on the card (not declared), and those views' bytes.
    pub directory_works: u64,
    pub kept_views: u64,
    pub kept_bytes: u64,
}

impl WriteCensus {
    const FIELDS: usize = 11;

    const fn array(&self) -> [u64; Self::FIELDS] {
        [
            self.large_works,
            self.large_views,
            self.large_bytes,
            self.address_works,
            self.address_views,
            self.address_bytes,
            self.undeclared_views,
            self.undeclared_bytes,
            self.directory_works,
            self.kept_views,
            self.kept_bytes,
        ]
    }

    const fn from_array(a: [u64; Self::FIELDS]) -> Self {
        Self {
            large_works: a[0],
            large_views: a[1],
            large_bytes: a[2],
            address_works: a[3],
            address_views: a[4],
            address_bytes: a[5],
            undeclared_views: a[6],
            undeclared_bytes: a[7],
            directory_works: a[8],
            kept_views: a[9],
            kept_bytes: a[10],
        }
    }

    /// Whether nothing was counted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Counts a recorded work: the table views its programs write through (`written`),
    /// its unnamed writes as its words name them (`unnamed`) and those of them that land
    /// (`landed`), and what it keeps on the card (`kept`).
    #[must_use]
    pub fn of(written: &[TableWrite], unnamed: &[vcs_mem::Span], landed: &[vcs_mem::Span], kept: &KeptOnCard) -> Self {
        let mut c = Self::default();
        for w in written {
            if w.view >= LARGE_VIEW {
                c.large_views += 1;
                c.large_bytes += w.view;
            }
            if w.by_address {
                c.address_views += 1;
                c.address_bytes += w.view;
            }
            if w.undeclared() > 0 {
                c.undeclared_views += 1;
                c.undeclared_bytes += w.undeclared();
            }
        }
        c.large_works = u64::from(c.large_views > 0);
        c.address_works = u64::from(c.address_views > 0);
        if kept.by_address {
            c.directory_works = 1;
            c.kept_views = (unnamed.len() - landed.len().min(unnamed.len())) as u64;
            let bytes = |l: &[vcs_mem::Span]| l.iter().map(|s| s.len()).sum::<u64>();
            c.kept_bytes = bytes(unnamed).saturating_sub(bytes(landed));
        }
        c
    }
}

impl std::fmt::Display for WriteCensus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "large table views (16 MiB or more): {} works, {} views, {} MiB; table views in no title resource: {} works, {} views, {} KiB; \
             table views not declared whole: {} views, {} KiB left out; programs storing by address: {} works, {} root views kept on the card, {} KiB",
            self.large_works,
            self.large_views,
            self.large_bytes >> 20,
            self.address_works,
            self.address_views,
            self.address_bytes >> 10,
            self.undeclared_views,
            self.undeclared_bytes >> 10,
            self.directory_works,
            self.kept_views,
            self.kept_bytes >> 10,
        )
    }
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

    /// [`table_writes`](Self::table_writes) view by view, with what each view shows and
    /// how it is known (for the census of declared writes). Default: each span of
    /// `table_writes`, declared whole.
    fn table_write_views(&self, work: &Work) -> Vec<TableWrite> {
        self.table_writes(work).into_iter().map(TableWrite::whole).collect()
    }

    /// Whether `work`'s programs reach title memory by address, the title addresses of
    /// its root read-write views whose writes then stay on the card, and the largest
    /// buffer among them whose writes land all the same ([`KEPT_ON_CARD`]). Default: not
    /// by address, none kept.
    fn kept_on_card(&self, _work: &Work) -> KeptOnCard {
        KeptOnCard::default()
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
    static LANDED: std::cell::RefCell<Vec<vcs_mem::Span>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Title memory the work being recorded on this thread writes beyond what its words name
/// (a texture-region copy into a texture the card only reads also writes the texture's
/// title bytes): read and written by the work if it is recorded, so `mem` lands what the
/// card changed there.
pub fn note_landed(span: vcs_mem::Span) {
    LANDED.with(|l| l.borrow_mut().push(span));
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
        Call::CopyBuffer { .. } | Call::CopyResource { .. } | Call::CopyTexture { .. } | Call::CopyMemory { .. } => "copy",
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
    /// [`WriteCensus`], field by field, since last taken.
    writes: [AtomicU64; WriteCensus::FIELDS],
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

    /// How the card writes of the works recorded since the last call were declared.
    #[must_use]
    pub fn take_writes(&self) -> WriteCensus {
        WriteCensus::from_array(std::array::from_fn(|i| self.writes[i].swap(0, Ordering::Relaxed)))
    }

    fn count_writes(&self, c: &WriteCensus) {
        if c.is_empty() {
            return;
        }
        for (n, v) in self.writes.iter().zip(c.array()) {
            if v != 0 {
                n.fetch_add(v, Ordering::Relaxed);
            }
        }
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
        LANDED.with(|l| l.borrow_mut().clear());
        let recorded = self.commands.record(host, rec, &w, work.accesses, &mut held);
        INDEX.with(|i| i.set(None));
        let landed = LANDED.with(|l| std::mem::take(&mut *l.borrow_mut()));
        crate::marker::drop_note();
        // The host tables made for it are given their fence with the segment's.
        memory.tables.extend(held);
        match recorded {
            Ok(()) => {
                self.stats.recorded(&w.op);
                memory.writes.extend_from_slice(&w.memory.writes);
                memory.reads.extend_from_slice(&landed);
                memory.writes.extend(landed);
                // The writes over root read-write views of a program that reaches memory by
                // address stay on the card, but for its size outputs ([`KEPT_ON_CARD`]).
                let kept = self.commands.kept_on_card(&w);
                let landed = landed_unnamed(&w.memory.unnamed, &kept.roots, kept.limit);
                let views = self.commands.table_write_views(&w);
                // A view many works of the segment write through is counted once (the card
                // brings it back once a submission, however many works name it).
                let first: Vec<TableWrite> = views.iter().copied().filter(|v| v.span.is_none_or(|s| !memory.unnamed.contains(&s))).collect();
                self.stats.count_writes(&WriteCensus::of(&first, &w.memory.unnamed, &landed, &kept));
                memory.unnamed.extend(landed);
                let written: Vec<vcs_mem::Span> = views.iter().filter_map(|v| v.span).collect();
                if traced || vcs_mem::traced::hits_any(&written) {
                    tracing::info!(
                        segment = ?work.segment,
                        index = work.index,
                        op = ?w.op,
                        named = vcs_mem::traced::hits_any(&w.memory.writes),
                        named_spans = ?vcs_mem::traced::touching(&w.memory.writes),
                        unnamed_spans = ?vcs_mem::traced::touching(&w.memory.unnamed),
                        table_spans = ?vcs_mem::traced::touching(&written),
                        "trace-addr encoded: a recorded work writes it"
                    );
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

    /// Writes through a table view cut short and one no resource holds, and keeps a root
    /// read-write view on the card as a program that stores by address does.
    struct Writing;

    const CUT: vcs_mem::Span = vcs_mem::Span::new(0x1000_0000, 0x1000_0000 + LARGE_VIEW);
    const ROOT: vcs_mem::Span = vcs_mem::Span::new(0x20_0000, 0x30_0000);

    impl HostCommands<vcs_gpu_back::fake::FakeHost> for Writing {
        fn record(&self, _: &vcs_gpu_back::fake::FakeHost, _: &mut vcs_gpu_back::fake::FakeRec, work: &Work, _: &[Access], _: &mut Vec<u64>) -> Result<(), Skip> {
            match work.op {
                Call::Dispatch { .. } => Ok(()),
                _ => Err(Skip::Missing("test")),
            }
        }
        fn table_write_views(&self, _: &Work) -> Vec<TableWrite> {
            vec![
                TableWrite { span: Some(CUT), view: 40 << 20, by_address: false },
                TableWrite { span: None, view: 0x2000, by_address: true },
                TableWrite::whole(vcs_mem::Span::new(0x5000, 0x6000)),
            ]
        }
        fn kept_on_card(&self, _: &Work) -> KeptOnCard {
            KeptOnCard { by_address: true, roots: vec![ROOT.start], limit: 0 }
        }
    }

    /// Step 1 of declaring every card write: each recorded work's writes are counted by
    /// how they were declared (a skipped work writes nothing: not counted), and the
    /// counts start again once taken.
    #[test]
    fn card_writes_are_counted_by_how_they_are_declared() {
        use vcs_gpu_back::Host;
        let host = vcs_gpu_back::fake::FakeHost::new(vcs_gpu_back::BarrierModel::Enhanced);
        let mut rec = host.open(vcs_gpu_back::HostKind::Direct).expect("open");
        let e = FrontEncoder::new(Writing);
        let mut memory = MemUse::default();
        let footprint = crate::work::Footprint { unnamed: vec![ROOT], ..crate::work::Footprint::default() };
        // Two dispatches through the same views in one segment (the views are counted
        // once), and a draw the host skips.
        for op in [
            Call::Dispatch { x: 1, y: 1, z: 1 },
            Call::Dispatch { x: 2, y: 1, z: 1 },
            Call::Draw { vertices: 3, instances: 1, first_vertex: 0, first_instance: 0 },
        ] {
            let words = Work::words(&crate::work::State::default(), None, &op, &footprint);
            let w = EncodeWork { segment: vcs_graph::SegmentId { submission: 1, position: 0, part: 0 }, queue: Queue::GRAPHICS, index: 0, words: &words, accesses: &[] };
            e.encode(&host, &mut rec, &w, &mut memory);
        }
        let c = e.stats().take_writes();
        assert_eq!((c.large_works, c.large_views, c.large_bytes), (1, 1, 40 << 20));
        // A view none of which is declared cannot be told from one work to the next.
        assert_eq!((c.address_works, c.address_views, c.address_bytes), (2, 2, 0x4000));
        assert_eq!((c.undeclared_views, c.undeclared_bytes), (3, (40 << 20) - LARGE_VIEW + 0x4000));
        assert_eq!((c.directory_works, c.kept_views, c.kept_bytes), (2, 2, 2 * ROOT.len()));
        // What is declared: the views' spans, written unnamed and read; not the kept root view.
        let small = vcs_mem::Span::new(0x5000, 0x6000);
        assert_eq!(memory.unnamed, [CUT, small, CUT, small]);
        assert!(memory.reads.contains(&CUT));
        assert!(e.stats().take_writes().is_empty(), "taken once");
        let line = c.to_string();
        assert!(line.contains("large table views (16 MiB or more): 1 works, 1 views, 40 MiB"), "{line}");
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
