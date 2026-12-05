//! The interface `mem` gives to `hle` and to the work graph.
//!
//! It is drawn from the 105 paths by which `VIctory`'s HLE uses its GPU crate
//! (`docs/import-map.md`), keeping what milestone A needs. The crate root lists which
//! `VIctory` call each method stands for, and what is left for later.
//!
//! Every call names a range and what happens to it; `mem` decides what that costs. The
//! HLE never asks whether a range is watched, guarded or copied: that is the class model's
//! business, and changing it must not change a caller.

use std::fmt;

use crate::class::ClassCounters;
use crate::range_map::Piece;
use crate::span::{Addr, PhysSpan, Span};

/// The number the HLE gives a section (physical memory the title maps with views).
pub type SectionId = u64;

/// A submission's number. Submissions carry increasing fences, in the order they go to
/// the card.
///
/// With one queue, a fence passed means every submission up to it has finished
/// ([`Mem::retire`]). The console's queues are ordered only by fences and labels, and
/// finish out of order: a label written by one queue is visible as soon as that queue
/// passes it, while a queue submitted earlier may still wait (for the CPU, even). So a
/// submission can also finish alone ([`Mem::retire_one`]); what it wrote lands then,
/// except bytes a later submission also wrote.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Fence(pub u64);

impl Piece for Fence {}

/// What the CPU may do through a view. The title sets it per view: two views of the same
/// physical page can differ (one read-only, one read-write).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Protection(u8);

impl Protection {
    /// No access.
    pub const NONE: Self = Self(0);
    /// Reads.
    pub const READ: Self = Self(1);
    /// Writes.
    pub const WRITE: Self = Self(2);
    /// Code.
    pub const EXECUTE: Self = Self(4);
    /// Reads and writes.
    pub const READ_WRITE: Self = Self(3);

    /// From bits as [`bits`](Self::bits) gives them; unknown bits are dropped.
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & 7)
    }

    /// The bits, for the trace.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether the CPU may read through the view.
    #[must_use]
    pub const fn can_read(self) -> bool {
        self.0 & 1 != 0
    }

    /// Whether the CPU may write through the view.
    #[must_use]
    pub const fn can_write(self) -> bool {
        self.0 & 2 != 0
    }
}

impl fmt::Debug for Protection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let r = if self.can_read() { 'r' } else { '-' };
        let w = if self.can_write() { 'w' } else { '-' };
        let x = if self.0 & 4 != 0 { 'x' } else { '-' };
        write!(f, "{r}{w}{x}")
    }
}

/// What the title said a range is for, when it said it (allocation attributes, the kind
/// of resource placed there). Only a starting guess for the class: classes change with
/// use.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum UseHint {
    /// Nothing said.
    #[default]
    Unknown,
    /// Constant buffers, dynamic rings.
    Constants,
    /// Plain buffers (vertices, indices, structured data).
    Buffer,
    /// Textures.
    Texture,
    /// Render or depth targets.
    RenderTarget,
    /// Descriptor heaps.
    Descriptors,
    /// Indirect arguments.
    IndirectArgs,
    /// Fences and labels the GPU writes and the CPU polls.
    Labels,
}

impl UseHint {
    /// Every hint, in trace order.
    pub const ALL: [Self; 8] = [
        Self::Unknown,
        Self::Constants,
        Self::Buffer,
        Self::Texture,
        Self::RenderTarget,
        Self::Descriptors,
        Self::IndirectArgs,
        Self::Labels,
    ];
}

/// What the GPU may do with a range (set per view, like the CPU's protection).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum GpuAccess {
    /// The GPU does not use it.
    None,
    /// The GPU reads it.
    Read,
    /// The GPU reads and writes it: also what nothing said means (a protection without
    /// graphics bits leaves the GPU free to write; #139 clips card writes elsewhere).
    #[default]
    ReadWrite,
}

impl GpuAccess {
    /// Every value, in trace order.
    pub const ALL: [Self; 3] = [Self::None, Self::Read, Self::ReadWrite];
}

/// How the CPU's caches treat a range. On the console every mapping of the same physical
/// pages must use the same caching, so this belongs to the pages, not to a view.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum CpuCaching {
    /// Cached (the usual case; reads are fast).
    #[default]
    Cached,
    /// Write-combined: the CPU streams writes and rarely reads back (reads are slow).
    WriteCombined,
    /// Not cached.
    Uncached,
}

impl CpuCaching {
    /// Every value, in trace order.
    pub const ALL: [Self; 3] = [Self::Cached, Self::WriteCombined, Self::Uncached];
}

/// Attributes of an allocation or of a range the title described (`VIctory`'s
/// `title_memory_gpu_writable`, `_gpu_readonly`, `_write_combined`).
///
/// They follow what the console lets a title ask for: CPU caching, GPU access, whether the
/// GPU may run commands from it (command buffers), whether the GPU's accesses are coherent
/// with the CPU's caches, and whether the GPU bypasses its own caches. The last two
/// together are how the console's fence write-back memory is made, so the CPU sees GPU
/// writes there promptly: a strong sign of labels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Attrs {
    /// What the GPU may do.
    pub gpu: GpuAccess,
    /// The GPU may execute it (command buffers).
    pub gpu_execute: bool,
    /// The CPU's caching.
    pub cpu: CpuCaching,
    /// GPU accesses are coherent with the CPU's caches.
    pub coherent: bool,
    /// The GPU does not cache it.
    pub gpu_uncached: bool,
    /// What the title said it is for.
    pub hint: UseHint,
}

impl Piece for Attrs {}

/// A value the GPU writes into title memory at the end of a submission (a bottom-of-pipe
/// write: a fence or label the title polls).
///
/// On the console a label is 4 bytes (4-aligned) or 8 bytes (8-aligned), and the value is
/// one the title chose or a GPU or system clock reading. It is written once the work
/// before it has finished executing, **but before that work's memory writes are sure to
/// be visible**, unless the title asked for a cache write-back with it. So landing the data
/// before the label, as `mem` does, is one of the outcomes the console allows (the
/// strictest one), never a change of behaviour.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Label {
    /// Where.
    pub at: Addr,
    /// 4 or 8.
    pub bytes: u8,
    /// The value written. It is a title value: the trace does not keep it.
    pub value: u64,
}

/// What [`Mem::changed_since`] answers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChangedSince {
    /// The number of the last change.
    pub now: u64,
    /// The title ranges changed after the number asked about; `None`: some were not kept,
    /// take every range as changed.
    pub spans: Option<Vec<Span>>,
}

/// The bytes of a label at `at`: 4 bytes 4-aligned or 8 bytes 8-aligned, as the console
/// writes them.
pub(crate) fn label_span(at: Addr, bytes: u8) -> Result<Span, MemError> {
    let sized = matches!(bytes, 4 | 8) && at.is_multiple_of(u64::from(bytes));
    Span::at(at, u64::from(bytes))
        .filter(|_| sized)
        .ok_or(MemError::BadLabel(at))
}

/// What one submission does to title memory, as the graph declares it.
///
/// A submission here is a segment of the graph: the work of one list between
/// two waits. The graph makes this call when the segment is about to go to the card,
/// **after its waits are met**, not when the title queued the list: a console list may
/// wait on a fence that the CPU or a `DirectStorage` queue signals after the title's
/// submit call, and what the segment reads is only right once that has happened.
///
/// `reads` and `writes` are what the submission's commands name. A write the graph cannot
/// name (no explicit target) must not be hidden here: part 1's safety rule makes its
/// range class S and lands it in full, which is for the graph to declare as a write over
/// the whole range.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Submission {
    /// Its point on the card's timeline; greater than every earlier submission's.
    pub fence: Fence,
    /// Ranges its commands read.
    pub reads: Vec<Span>,
    /// Ranges its commands write.
    pub writes: Vec<Span>,
    /// Values it writes at its end.
    pub labels: Vec<Label>,
}

/// A kernel write in progress ([`Mem::kernel_write_begin`]); hand it back to
/// [`Mem::kernel_write_end`] when the kernel is done.
#[must_use = "a kernel write must be ended"]
#[derive(Debug, PartialEq, Eq)]
pub struct KernelWrite {
    id: u64,
}

impl KernelWrite {
    /// A token with this number (for implementations of [`Mem`]).
    pub const fn new(id: u64) -> Self {
        Self { id }
    }

    /// Its number, for the trace.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }
}

/// A range the CPU holds ([`Mem::lock`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LockId(pub u64);

/// Why a call was refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MemError {
    /// Part of the range is not mapped.
    Unmapped(Span),
    /// The range overlaps one already reserved or mapped.
    Overlap(Span),
    /// No such section.
    NoSection(SectionId),
    /// The section exists already.
    SectionExists(SectionId),
    /// A view would pass the end of its section.
    BeyondSection(SectionId),
    /// A submission's fence is not after the last one.
    FenceOrder {
        /// The last fence submitted.
        last: Fence,
        /// The fence given.
        got: Fence,
    },
    /// A fence no submission carried.
    FenceNotSubmitted(Fence),
    /// The range is locked by the CPU ([`Mem::lock`]).
    Locked(Span),
    /// A kernel-write or lock token `mem` did not give.
    UnknownToken(u64),
    /// A label is not 4 or 8 bytes, is not aligned to its size, or spans two views.
    BadLabel(Addr),
    /// Pages may only be mapped into a reserved range.
    NotReserved(Span),
    /// A physical page number whose 64 KiB span is outside the address space.
    BadPage(u64),
    /// The card side failed.
    Card(&'static str),
}

impl fmt::Display for MemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unmapped(s) => write!(f, "not mapped: {s:?}"),
            Self::Overlap(s) => write!(f, "overlaps a range already there: {s:?}"),
            Self::NoSection(id) => write!(f, "no section {id}"),
            Self::SectionExists(id) => write!(f, "section {id} exists already"),
            Self::BeyondSection(id) => write!(f, "view passes the end of section {id}"),
            Self::FenceOrder { last, got } => write!(f, "fence {} is not after {}", got.0, last.0),
            Self::FenceNotSubmitted(fence) => write!(f, "no submission carried fence {}", fence.0),
            Self::Locked(s) => write!(f, "locked by the CPU: {s:?}"),
            Self::UnknownToken(id) => write!(f, "unknown token {id}"),
            Self::BadLabel(at) => write!(f, "bad label at {at:#x}"),
            Self::NotReserved(s) => write!(f, "not reserved: {s:?}"),
            Self::BadPage(page) => write!(f, "physical page {page} is outside the address space"),
            Self::Card(what) => write!(f, "card: {what}"),
        }
    }
}

impl std::error::Error for MemError {}

/// Who asks `mem` which addresses were written since it last asked
/// ([`Mem::written_for`]): each keeps its own record of what it was given.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Watcher {
    /// `desc`, of the title's view heaps.
    Desc = 0,
    /// The back end's fills of the textures the card only reads.
    Fill = 1,
    /// The same fills' checks before a submission, of the copies that changed lately (their
    /// worker asks as [`Watcher::Fill`]).
    Refill = 2,
    /// The device layer's cache of the descriptor tables it reads for depth buffers with
    /// companions (`vcs-device`'s registry).
    Tables = 3,
}

impl Watcher {
    /// How many there are.
    pub const COUNT: usize = 4;
}

/// The title's memory, as `hle` and the work graph see it.
///
/// Methods are grouped as in the crate documentation. Calls are made in the order things
/// happen; `mem` takes `&mut self` and leaves sharing between threads to the layer that
/// owns it (later: the HLE calls from many threads, the fault handler takes no lock the
/// submitting thread holds, part 1, item 4).
pub trait Mem {
    // --- Address space and mappings -----------------------------------------------------

    /// The title reserved `span` (no pages yet): a placeholder views may later fill.
    fn reserve(&mut self, span: Span) -> Result<(), MemError>;
    /// The title released `span`: its reservation and whatever was mapped there.
    fn release(&mut self, span: Span) -> Result<(), MemError>;
    /// The title created a section of `bytes` physical bytes.
    fn section_created(&mut self, section: SectionId, bytes: u64) -> Result<(), MemError>;
    /// The title closed the section's handle. Views already mapped stay valid.
    fn section_gone(&mut self, section: SectionId) -> Result<(), MemError>;
    /// The title mapped 64 KiB physical pages at `at`, one after the other, with `prot`.
    ///
    /// Console titles allocate physical pages by number, with no address, and map any
    /// page at any page of a reserved range, as often as they like: this is how one page
    /// shows at several addresses. Mapping over pages already mapped replaces them. The
    /// range must be reserved.
    fn map_pages(&mut self, at: Addr, pages: &[u64], prot: Protection) -> Result<(), MemError>;
    /// The title freed these physical pages. They must be mapped nowhere.
    fn pages_freed(&mut self, pages: &[u64]) -> Result<(), MemError>;
    /// The title mapped `span` to the section's bytes from `offset`, with `prot`; this
    /// replaces what was mapped there.
    fn map_view(
        &mut self,
        span: Span,
        section: SectionId,
        offset: u64,
        prot: Protection,
    ) -> Result<(), MemError>;
    /// The title unmapped `span` (its reservation stays). The physical bytes stay with
    /// their pages or section.
    fn unmap(&mut self, span: Span) -> Result<(), MemError>;
    /// The title changed the protection of the views over `span`.
    fn protect(&mut self, span: Span, prot: Protection) -> Result<(), MemError>;

    // --- Allocations --------------------------------------------------------------------

    /// The title committed private memory at `span` with these attributes.
    fn allocate(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError>;
    /// The title described `span` again (a resource placed there, a changed attribute).
    fn set_attrs(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError>;
    /// The title freed the private memory at `span`.
    fn free(&mut self, span: Span) -> Result<(), MemError>;

    // --- Kernel writes into title memory ------------------------------------------------

    /// The kernel is about to write `span` (a file read, a `DirectStorage` request into a
    /// title address). `mem` makes the range writable and lands GPU writes in flight over
    /// it first, so they cannot later overwrite what the kernel wrote.
    fn kernel_write_begin(&mut self, span: Span) -> Result<KernelWrite, MemError>;
    /// The kernel finished the write begun with `write`; its bytes are in place.
    fn kernel_write_end(&mut self, write: KernelWrite) -> Result<(), MemError>;
    /// Bytes reached `span` with no [`kernel_write_begin`](Mem::kernel_write_begin)
    /// before (`DirectStorage` writing physical pages through a view of its own). Any GPU
    /// write in flight over it must not land afterwards.
    fn kernel_wrote(&mut self, span: Span) -> Result<(), MemError>;
    /// Bytes reached physical pages with no title address named (`DirectStorage` can
    /// write to a list of physical pages instead of an address).
    fn kernel_wrote_phys(&mut self, phys: PhysSpan) -> Result<(), MemError>;

    // --- Ranges the CPU locks -----------------------------------------------------------

    /// The HLE holds `span` (it is remapping it, or reading it as a whole): until
    /// [`unlock`](Mem::unlock), `mem` neither lands GPU bytes into it nor lets a
    /// submission touch it.
    fn lock(&mut self, span: Span) -> Result<LockId, MemError>;
    /// Ends a [`lock`](Mem::lock); landings held back by it happen now.
    fn unlock(&mut self, lock: LockId) -> Result<(), MemError>;

    // --- The GPU side -------------------------------------------------------------------

    /// A submission is about to go to the card: what it reads must be there.
    fn submit(&mut self, submission: &Submission) -> Result<(), MemError>;
    /// [`submit`](Mem::submit), with writes the graph cannot name: `unnamed` are the ranges
    /// such a write may reach (a read-write view a shader picks from a heap, at an address
    /// it computes). Part 1's safety rule makes them class S, landed in full. By default
    /// they are declared writes, which is what a `mem` with no notion of them must take
    /// them as; never dropped.
    fn submit_unnamed_writes(
        &mut self,
        submission: &Submission,
        unnamed: &[Span],
    ) -> Result<(), MemError> {
        let mut all = submission.clone();
        all.writes.extend_from_slice(unnamed);
        self.submit(&all)
    }
    /// The card passed `fence` and everything before it (one queue): land what
    /// submissions up to it wrote, data before labels (a title that sees a label may read
    /// the data it guards).
    fn retire(&mut self, fence: Fence) -> Result<(), MemError>;
    /// Submission `fence` alone finished, on its own queue; earlier submissions on other
    /// queues may still run (or wait). Land what it wrote, data before labels, except
    /// bytes a later submission also wrote. Several queues need it: retiring in order
    /// would hold a label one queue passed behind a queue that waits for the CPU, which
    /// waits for that label.
    ///
    /// The default refuses: a `mem` that only retires in order says so.
    fn retire_one(&mut self, fence: Fence) -> Result<(), MemError> {
        Err(MemError::FenceNotSubmitted(fence))
    }
    /// [`retire_one`](Self::retire_one), stopping where `mem` is whole when `pause` says
    /// so (`crate::classed::LandSteps`): `Ok(true)` when it stopped
    /// with landing left, which [`land_more`](Self::land_more) goes on with; `Ok(false)`
    /// when everything landed. Every other call may come between the two: one that needs
    /// what is still to land finishes it first.
    ///
    /// The default retires at once.
    fn retire_one_pausing(&mut self, fence: Fence, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        let _ = pause;
        self.retire_one(fence).map(|()| false)
    }
    /// Goes on with a landing [`retire_one_pausing`](Self::retire_one_pausing) stopped,
    /// stopping again when `pause` says so (`Ok(true)`). The default has nothing left.
    fn land_more(&mut self, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        let _ = pause;
        Ok(false)
    }
    /// The shared front this is a handle of, if it is one (the back end's bridge then
    /// retires through the front without its own lock).
    fn front(&self) -> Option<std::sync::Arc<crate::shared::SharedMem>> {
        None
    }
    /// An epoch of the work graph begins (`vcs_graph::Queues::epoch`): the title may have
    /// written, since the last one began, memory the submissions from now on read. A
    /// `mem` that synchronises once per epoch (`crate::Config::epoch_sync`) forgets what
    /// the last epoch found. The default does nothing.
    fn epoch(&mut self) {}
    /// A number that changes whenever a mapping, a protection, attributes or a lock
    /// change, or memory is forgotten: while it stays the same, what
    /// [`maps`](Self::maps) and [`held`](Self::held) answered for a range stays true (a
    /// lock let go can only make fewer ranges held). `None`: this `mem` keeps no such
    /// number, and callers ask every time.
    fn map_generation(&self) -> Option<u64> {
        None
    }
    /// For the log only ([`crate::unchanged_count`]): of `spans`, how many this `mem`
    /// resolved before with no change of mapping, protection, attributes or lock over them
    /// since, how many it saw before a change (or in part), and how many never, by
    /// [`crate::unchanged_count::SpanSeen`]. `None`: it keeps no such memo.
    fn spans_seen(&self, _spans: &[Span]) -> Option<[u64; crate::unchanged_count::SpanSeen::COUNT]> {
        None
    }
    /// The title ranges whose answers to [`maps`](Self::maps) and [`held`](Self::held)
    /// may have changed after change number `seq` (`0`: from the start), and the number of
    /// the last change: a caller that keeps those answers forgets only these ranges.
    /// `None`: this `mem` keeps no such log (callers use
    /// [`map_generation`](Self::map_generation)).
    fn changed_since(&self, _seq: u64) -> Option<ChangedSince> {
        None
    }
    /// The CPU is about to read `span`: wait for and land every GPU write in flight over
    /// it (each writer on its own, not every submission before it).
    fn settle(&mut self, span: Span) -> Result<(), MemError>;
    /// A label whose value depends on the value there (set bits, clear bits, add) or on a
    /// clock, performed when its submission has passed: the `bytes` (4 or 8, aligned to
    /// their size) at `at` in title memory become `f` of the value there, and later
    /// submissions read the new bytes. Returns the value written.
    ///
    /// It waits for no other submission: one still in flight over the label finishes
    /// after it in the card's order, so its bytes land over the label's later (its queue
    /// may wait for the CPU, which may wait for this label).
    ///
    /// The console performs these on the GPU at the label's point in its queue; the host
    /// performs them in title memory at the same point, on the value there then.
    ///
    /// The default refuses: a `mem` with no way into title memory says so.
    fn update_label(
        &mut self,
        at: Addr,
        bytes: u8,
        f: &mut dyn FnMut(u64) -> u64,
    ) -> Result<u64, MemError> {
        let _ = (bytes, f);
        Err(MemError::BadLabel(at))
    }

    // --- Measuring ----------------------------------------------------------------------

    /// Per-class counters since the start.
    fn counters(&self) -> ClassCounters;

    /// The class census ([`crate::census`]): a `mem` that keeps no classes has none.
    fn census(&self) -> Option<crate::census::Census> {
        None
    }

    // --- Faults -------------------------------------------------------------------------

    /// The title's CPU faulted at `at` (`write`: on a write) on one of `mem`'s guards:
    /// whether the fault was `mem`'s (then the access is made again). A `mem` that sets
    /// no guard answers no.
    fn fault(&mut self, at: Addr, write: bool) -> Result<bool, MemError> {
        let _ = (at, write);
        Ok(false)
    }

    // --- What `desc` asks -----------------------------------------------------------------

    /// For `desc`: the parts of `within` the title may have written since the last call
    /// that covered them (by the CPU, the kernel or the card, or whose mapping changed),
    /// in address order, each given once; the first call gives all of `within`. Learnt
    /// from the same bookkeeping as the copies to the card, so the same faults (one fault
    /// handler) and write-watch questions serve both.
    ///
    /// `None`: this `mem` does not learn writes there (no such bookkeeping, or a part of
    /// `within` it does not map), and the caller reads all of `within` itself. The default
    /// answers `None`.
    ///
    /// Ordering: a part is given after the guard that will catch its next write is on, so
    /// a write racing the caller's read of it is given again at the next call, never lost.
    fn interpreted_written(&mut self, within: Span) -> Option<Vec<Span>> {
        let _ = within;
        None
    }

    /// [`interpreted_written`](Self::interpreted_written) for another [`Watcher`], which
    /// keeps its own record of what it was given. The default answers `None`.
    fn written_for(&mut self, who: Watcher, within: Span) -> Option<Vec<Span>> {
        let _ = (who, within);
        None
    }

    /// Whether every byte of `span` is mapped (an address a view names, before a copy is
    /// made of its bytes); `None` when this `mem` keeps no address space.
    fn maps(&self, span: Span) -> Option<bool> {
        let _ = span;
        None
    }

    /// The parts of `span` that are mapped, in address order (each cut to `span`);
    /// `None` when this `mem` keeps no address space.
    fn mapped_parts(&self, span: Span) -> Option<Vec<Span>> {
        let _ = span;
        None
    }

    /// The parts of `span` the HLE holds ([`lock`](Mem::lock), while it remaps them), as
    /// title ranges in address order (each cut to `span`), each with how long its lock
    /// has been held. A submission must not touch them, and the card must not be given
    /// them in place: this is the one place that says which ranges are held. `None` when
    /// this `mem` keeps no locks.
    fn held(&self, span: Span) -> Option<Vec<(Span, std::time::Duration)>> {
        let _ = span;
        None
    }

    /// The bytes mapped without a gap from `at` on, `most` at most (empty when `at` is
    /// not mapped): how far a view reaches that the title points into memory holding no
    /// resource the device layer knows. `None` when this `mem` keeps no address space.
    fn mapped_run(&self, at: Addr, most: u64) -> Option<Span> {
        let _ = (at, most);
        None
    }
}
