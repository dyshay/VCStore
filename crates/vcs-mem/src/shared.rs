//! The front many threads call at once: the HLE's threads, the submitting thread, the
//! landing thread and the fault handler.
//!
//! [`Mem`] takes `&mut self`; [`SharedMem`] keeps it behind one lock, **the core**, and
//! adds two ways in that never wait for it:
//!
//! - **What the HLE says.** Most HLE calls only say what happened (a view was mapped, a
//!   protection changed, the kernel wrote). They need no answer, so when the core is busy
//!   (the submitting thread copying for a submission) the call is put in a journal, and
//!   whoever holds the core next applies the journal first, in order, before its own call.
//!   A title thread that maps pages is not held up by a submission. Calls that need the
//!   core's effect before they return (a kernel write beginning, a lock, a settle) wait
//!   for it.
//! - **Faults.** A write fault on a read-only guard is opened by the fault handler itself
//!   (`win`) and put in a lock-free ring, read by the next holder of the core. The handler
//!   so never takes the core, which the submitting thread holds. Only a fault on bytes
//!   left on the card (a no-access guard) needs them landed first, which only the core
//!   can do: that one waits for the core, whose holders never wait for a title thread.
//!
//! Every way in drains the journal and the ring before its own call, so `mem` sees
//! things in the order they happened on the threads that saw them.
//!
//! **Short holds** (`VCSTORE_MEM_SHORT_HOLDS=1`, off by default while it is measured,
//! [`SharedMem::short_holds`]): the lander's retire ([`SharedMem::retire_one`]) and a
//! submission ([`SharedMem::submit`]) take the core twice, for their decisions and their
//! bookkeeping, and read the card's bytes back, or copy the title's bytes to a staging,
//! with it released in between. The invariants that keep this exact are in
//! [`crate::short`]. Off: each holds the core throughout, as before.
//!
//! How long the core is held and waited for, by the place that took it, is in [`holds`]
//! (the run's 5-second line).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

use crate::class::ClassCounters;
use crate::iface::{
    Attrs, Fence, KernelWrite, LockId, Mem, MemError, Protection, SectionId, Submission,
};
use crate::span::{Addr, PhysSpan, Span};

/// A call that says what happened and needs no answer: applied at once if the core is
/// free, else journaled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Told {
    Reserve(Span),
    Release(Span),
    SectionCreated(SectionId, u64),
    SectionGone(SectionId),
    MapPages(Addr, Vec<u64>, Protection),
    PagesFreed(Vec<u64>),
    MapView(Span, SectionId, u64, Protection),
    Unmap(Span),
    Protect(Span, Protection),
    Allocate(Span, Attrs),
    SetAttrs(Span, Attrs),
    Free(Span),
    KernelWrote(Span),
    KernelWrotePhys(PhysSpan),
}

impl Told {
    /// Its kind, for the first warning of each.
    const fn kind(&self) -> (u32, &'static str) {
        match self {
            Self::Reserve(_) => (0, "a reservation"),
            Self::Release(_) => (1, "a release"),
            Self::SectionCreated(..) => (2, "a section"),
            Self::SectionGone(_) => (3, "a section's end"),
            Self::MapPages(..) => (4, "a page mapping"),
            Self::PagesFreed(_) => (5, "freed pages"),
            Self::MapView(..) => (6, "a view"),
            Self::Unmap(_) => (7, "an unmapping"),
            Self::Protect(..) => (8, "a protection"),
            Self::Allocate(..) => (9, "an allocation"),
            Self::SetAttrs(..) => (10, "a description"),
            Self::Free(_) => (11, "a free"),
            Self::KernelWrote(_) => (12, "a kernel write"),
            Self::KernelWrotePhys(_) => (13, "a kernel write to pages"),
        }
    }

    fn apply(self, m: &mut dyn Mem) -> Result<(), MemError> {
        match self {
            Self::Reserve(s) => m.reserve(s),
            Self::Release(s) => m.release(s),
            Self::SectionCreated(id, bytes) => m.section_created(id, bytes),
            Self::SectionGone(id) => m.section_gone(id),
            Self::MapPages(at, pages, prot) => m.map_pages(at, &pages, prot),
            Self::PagesFreed(pages) => m.pages_freed(&pages),
            Self::MapView(s, id, offset, prot) => m.map_view(s, id, offset, prot),
            Self::Unmap(s) => m.unmap(s),
            Self::Protect(s, prot) => m.protect(s, prot),
            Self::Allocate(s, attrs) => m.allocate(s, attrs),
            Self::SetAttrs(s, attrs) => m.set_attrs(s, attrs),
            Self::Free(s) => m.free(s),
            Self::KernelWrote(s) => m.kernel_wrote(s),
            Self::KernelWrotePhys(p) => m.kernel_wrote_phys(p),
        }
    }
}

/// Faults seen while the core was held: a fixed ring of slots, written by the fault
/// handler with no lock and no allocation, read by the next holder of the core. Order
/// does not matter (each says "this byte was written"), so a slot is any free one.
pub struct FaultRing {
    slots: Box<[AtomicU64]>,
    /// Slots written and not yet read.
    count: AtomicUsize,
    /// Where the next writer starts looking.
    hint: AtomicUsize,
}

/// Slots of the ring.
pub const FAULT_SLOTS: usize = 4096;

impl Default for FaultRing {
    fn default() -> Self {
        Self::new(FAULT_SLOTS)
    }
}

impl FaultRing {
    /// A ring of `slots` slots.
    #[must_use]
    pub fn new(slots: usize) -> Self {
        Self {
            slots: (0..slots.max(1)).map(|_| AtomicU64::new(0)).collect(),
            count: AtomicUsize::new(0),
            hint: AtomicUsize::new(0),
        }
    }

    /// Notes a fault at `at`; false if every slot is taken (the caller then waits for the
    /// core instead). Lock-free; allocates nothing (it runs inside the fault handler).
    pub fn push(&self, at: Addr, write: bool) -> bool {
        // Addresses use 48 bits: the low bit says "write", and 0 is a free slot.
        let value = (at << 2) | (u64::from(write) << 1) | 1;
        let n = self.slots.len();
        let start = self.hint.fetch_add(1, Ordering::Relaxed);
        for i in 0..n {
            let slot = &self.slots[(start + i) % n];
            if slot
                .compare_exchange(0, value, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                self.count.fetch_add(1, Ordering::Release);
                return true;
            }
        }
        false
    }

    /// Takes every fault noted, calling `f` with each.
    pub fn drain(&self, mut f: impl FnMut(Addr, bool)) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        for slot in &self.slots {
            let v = slot.swap(0, Ordering::AcqRel);
            if v != 0 {
                self.count.fetch_sub(1, Ordering::Release);
                f(v >> 2, v & 2 != 0);
            }
        }
    }

    /// Faults noted and not yet taken.
    #[must_use]
    pub fn pending(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }
}

/// What the front did, for the run's log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedCounters {
    /// Calls applied at once, and journaled because the core was busy.
    pub direct: u64,
    pub journaled: u64,
    /// Faults taken through the ring, and by waiting for the core.
    pub faults_ring: u64,
    pub faults_waited: u64,
    /// Calls `mem` refused.
    pub refused: u64,
}

/// [`Mem`] for many threads at once (module documentation).
pub struct SharedMem {
    core: Mutex<Box<dyn Mem + Send>>,
    journal: Mutex<Vec<Told>>,
    journaled: AtomicBool,
    faults: FaultRing,
    said: AtomicU32,
    direct: AtomicU64,
    journaled_n: AtomicU64,
    faults_ring: AtomicU64,
    faults_waited: AtomicU64,
    refused: AtomicU64,
    /// Short holds (module documentation).
    short: AtomicBool,
}

/// `VCSTORE_MEM_SHORT_HOLDS=1` (off by default, being measured): the lander's retire and
/// a submission hold `mem`'s lock only for their decisions and bookkeeping, and read the
/// card back or copy title bytes with it released ([`crate::short`]). Read once.
fn short_holds_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("VCSTORE_MEM_SHORT_HOLDS").ok();
        // Set at all (`0` too, the A/B's other half): holds counted by holder.
        if asked.is_some() {
            holds::by_holder();
        }
        let on = asked.is_some_and(|v| v == "1");
        if on {
            tracing::info!("mem: short holds of its lock, copies and read-backs outside it (VCSTORE_MEM_SHORT_HOLDS)");
        }
        on
    })
}

fn unpoison<T>(r: Result<T, PoisonError<T>>) -> T {
    r.unwrap_or_else(PoisonError::into_inner)
}

thread_local! {
    /// The core is held on this thread (by any [`SharedMem`]).
    static HOLDING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whether this thread holds a core now: the fault handler must not wait for one then.
#[must_use]
pub fn held_here() -> bool {
    HOLDING.get() != 0
}

/// The core, held: counted on this thread while it lives.
struct Held<'a>(
    MutexGuard<'a, Box<dyn Mem + Send>>,
    std::time::Instant,
    &'static std::panic::Location<'static>,
    /// How long it was waited for, if it was busy.
    Option<std::time::Duration>,
);

impl<'a> Held<'a> {
    #[track_caller]
    fn new(guard: MutexGuard<'a, Box<dyn Mem + Send>>) -> Self {
        Self::waited(guard, None)
    }

    #[track_caller]
    fn waited(guard: MutexGuard<'a, Box<dyn Mem + Send>>, waited: Option<std::time::Duration>) -> Self {
        HOLDING.set(HOLDING.get() + 1);
        Self(guard, std::time::Instant::now(), std::panic::Location::caller(), waited)
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        HOLDING.set(HOLDING.get() - 1);
        holds::held(self.1.elapsed(), self.2, self.3);
    }
}

/// How long the core is held, by the place in our code that took it: the longest hold
/// since the last [`take`](holds::take), for the run's 5-second line. A few ns a hold.
pub mod holds {
    use std::panic::Location;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Duration;

    static LONGEST_NS: AtomicU64 = AtomicU64::new(0);
    static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
    static WHERE: Mutex<Option<&'static Location<'static>>> = Mutex::new(None);
    static BY: Mutex<Vec<Holder>> = Mutex::new(Vec::new());
    /// Holds are counted by holder ([`take_holders`]): on with short holds (a global
    /// mutex a hold), so the measured path pays for it and the default path does not.
    static BY_HOLDER: AtomicBool = AtomicBool::new(false);

    /// Counts holds by holder from now on.
    pub fn by_holder() {
        BY_HOLDER.store(true, Ordering::Relaxed);
    }

    /// One place in our code that took the core, since the last [`take_holders`].
    #[derive(Clone, Copy, Debug)]
    pub struct Holder {
        pub at: &'static Location<'static>,
        /// Holds, their time and the longest.
        pub holds: u64,
        pub held_ns: u64,
        pub longest_ns: u64,
        /// Holds that found the core busy (contended), and the time they waited for it.
        pub contended: u64,
        pub waited_ns: u64,
    }

    fn ns_of(d: Duration) -> u64 {
        u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
    }

    pub(super) fn held(took: Duration, at: &'static Location<'static>, waited: Option<Duration>) {
        let ns = ns_of(took);
        TOTAL_NS.fetch_add(ns, Ordering::Relaxed);
        if ns > LONGEST_NS.load(Ordering::Relaxed) && LONGEST_NS.fetch_max(ns, Ordering::Relaxed) < ns {
            *WHERE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(at);
        }
        if !BY_HOLDER.load(Ordering::Relaxed) {
            return;
        }
        let mut by = BY.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let i = if let Some(i) = by.iter().position(|h| std::ptr::eq(h.at, at)) {
            i
        } else {
            by.push(Holder {
                at,
                holds: 0,
                held_ns: 0,
                longest_ns: 0,
                contended: 0,
                waited_ns: 0,
            });
            by.len() - 1
        };
        let h = &mut by[i];
        h.holds += 1;
        h.held_ns += ns;
        h.longest_ns = h.longest_ns.max(ns);
        if let Some(w) = waited {
            h.contended += 1;
            h.waited_ns += ns_of(w);
        }
    }

    /// Every place that took the core since the last call, the longest held first.
    #[must_use]
    pub fn take_holders() -> Vec<Holder> {
        let mut v = std::mem::take(&mut *BY.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        v.sort_by_key(|h| std::cmp::Reverse(h.held_ns));
        v
    }

    /// [`take_holders`] in one line, the `most` longest held: `file:line held ms/holds
    /// (longest ms), contended n waited ms`.
    #[must_use]
    pub fn holders_line(most: usize) -> String {
        take_holders()
            .iter()
            .take(most)
            .map(|h| {
                let file = h.at.file().rsplit(['/', '\\']).next().unwrap_or(h.at.file());
                format!(
                    "{file}:{} {} ms/{} (longest {} ms), contended {} waited {} ms",
                    h.at.line(),
                    h.held_ns / 1_000_000,
                    h.holds,
                    h.longest_ns / 1_000_000,
                    h.contended,
                    h.waited_ns / 1_000_000
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// The time the core was held in all, the longest hold and where it was taken, since
    /// the last call.
    #[must_use]
    pub fn take() -> (Duration, Duration, Option<&'static Location<'static>>) {
        let at = WHERE.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        (
            Duration::from_nanos(TOTAL_NS.swap(0, Ordering::Relaxed)),
            Duration::from_nanos(LONGEST_NS.swap(0, Ordering::Relaxed)),
            at,
        )
    }
}

impl std::ops::Deref for Held<'_> {
    type Target = Box<dyn Mem + Send>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Held<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl SharedMem {
    /// The front over `mem`.
    #[must_use]
    pub fn new(mem: Box<dyn Mem + Send>) -> Arc<Self> {
        Arc::new(Self {
            core: Mutex::new(mem),
            journal: Mutex::new(Vec::new()),
            journaled: AtomicBool::new(false),
            faults: FaultRing::default(),
            said: AtomicU32::new(0),
            direct: AtomicU64::new(0),
            journaled_n: AtomicU64::new(0),
            faults_ring: AtomicU64::new(0),
            faults_waited: AtomicU64::new(0),
            refused: AtomicU64::new(0),
            short: AtomicBool::new(short_holds_asked()),
        })
    }

    /// Whether the lander's retire and submissions take short holds (module
    /// documentation; `VCSTORE_MEM_SHORT_HOLDS`).
    #[must_use]
    pub fn short_holds(&self) -> bool {
        self.short.load(Ordering::Relaxed)
    }

    /// Turns short holds on or off (tests; a run reads `VCSTORE_MEM_SHORT_HOLDS`).
    pub fn set_short_holds(&self, on: bool) {
        self.short.store(on, Ordering::Relaxed);
        if on {
            holds::by_holder();
        }
    }

    /// [`Mem::retire_one`], from the lander. With short holds: the core taken to begin the
    /// landing, released while the card's bytes are read back and compared, taken again
    /// to land them ([`crate::short`]).
    ///
    /// # Errors
    /// What `mem` refuses.
    pub fn retire_one(&self, fence: Fence) -> Result<(), MemError> {
        if !self.short_holds() {
            return self.with(|m| m.retire_one(fence));
        }
        let Some(mut out) = self.with(|m| m.land_begin(fence))? else {
            return Ok(());
        };
        out.fetch();
        self.with(|m| m.land_end(out))
    }

    /// [`Mem::submit_on`], from the submitting thread (`queue`: the card's queue it runs
    /// on, if said). With short holds: the core taken to decide the submission, released
    /// while the title's bytes are copied to its staging, taken again to publish it
    /// ([`crate::short`]).
    ///
    /// # Errors
    /// What `mem` refuses.
    pub fn submit(&self, queue: Option<u32>, submission: &Submission, unnamed: &[Span]) -> Result<(), MemError> {
        if !self.short_holds() {
            return self.with(|m| m.submit_on(queue, submission, unnamed));
        }
        let Some(mut out) = self.with(|m| m.submit_begin(queue, submission, unnamed))? else {
            return Ok(());
        };
        out.run();
        self.with(|m| m.submit_end(out))
    }

    /// Gives `mem` back, if this is the last handle.
    pub fn into_inner(this: Arc<Self>) -> Option<Box<dyn Mem + Send>> {
        Arc::into_inner(this).map(|s| unpoison(s.core.into_inner()))
    }

    fn refused(&self, what: (u32, &'static str), error: &MemError) {
        self.refused.fetch_add(1, Ordering::Relaxed);
        let bit = 1 << what.0;
        if self.said.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            tracing::warn!(%error, "mem refused {} (further refusals of it at debug)", what.1);
        } else {
            tracing::debug!(%error, "mem refused {}", what.1);
        }
    }

    /// Applies what waits (journal, then faults) to the core held.
    fn catch_up(&self, core: &mut Held<'_>) {
        if self.journaled.swap(false, Ordering::AcqRel) {
            let told = std::mem::take(&mut *unpoison(self.journal.lock()));
            for t in told {
                let kind = t.kind();
                if let Err(e) = t.apply(&mut ***core) {
                    self.refused(kind, &e);
                }
            }
        }
        if self.faults.pending() > 0 {
            let mut n = 0;
            self.faults.drain(|at, write| {
                n += 1;
                if let Err(e) = core.fault(at, write) {
                    self.refused((14, "a fault"), &e);
                }
            });
            self.faults_ring.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[track_caller]
    fn hold(&self) -> Held<'_> {
        let mut core = match self.core.try_lock() {
            Ok(g) => Held::new(g),
            Err(TryLockError::Poisoned(p)) => Held::new(p.into_inner()),
            Err(TryLockError::WouldBlock) => {
                let t = std::time::Instant::now();
                let g = unpoison(self.core.lock());
                Held::waited(g, Some(t.elapsed()))
            }
        };
        self.catch_up(&mut core);
        core
    }

    /// Runs `f` on the core, after what waits.
    #[track_caller]
    pub fn with<R>(&self, f: impl FnOnce(&mut dyn Mem) -> R) -> R {
        let mut core = self.hold();
        f(&mut **core)
    }

    /// Says what happened: applied now if the core is free, else journaled for its next
    /// holder. A refusal is logged (the first of each kind as a warning).
    pub fn tell(&self, told: Told) {
        match self.core.try_lock() {
            Ok(core) => {
                let mut core = Held::new(core);
                self.catch_up(&mut core);
                self.direct.fetch_add(1, Ordering::Relaxed);
                let kind = told.kind();
                if let Err(e) = told.apply(&mut **core) {
                    self.refused(kind, &e);
                }
            }
            Err(TryLockError::Poisoned(p)) => {
                let mut core = Held::new(p.into_inner());
                self.catch_up(&mut core);
                let kind = told.kind();
                if let Err(e) = told.apply(&mut **core) {
                    self.refused(kind, &e);
                }
            }
            Err(TryLockError::WouldBlock) => {
                unpoison(self.journal.lock()).push(told);
                self.journaled.store(true, Ordering::Release);
                self.journaled_n.fetch_add(1, Ordering::Relaxed);
                // The holder may have caught up just before the push: if the core is free
                // now, catch up here so the call is not left waiting.
                if let Ok(core) = self.core.try_lock() {
                    self.catch_up(&mut Held::new(core));
                }
            }
        }
    }

    /// The fault handler's way in for a write on a read-only guard it opened itself: no
    /// lock. False if the ring is full (the caller then uses [`fault_now`](Self::fault_now)).
    pub fn fault_seen(&self, at: Addr, write: bool) -> bool {
        self.faults.push(at, write)
    }

    /// The fault handler's way in for a fault only the core can answer (bytes left on the
    /// card): waits for the core. Whether the fault was `mem`'s.
    pub fn fault_now(&self, at: Addr, write: bool) -> bool {
        self.faults_waited.fetch_add(1, Ordering::Relaxed);
        let mut core = self.hold();
        match core.fault(at, write) {
            Ok(ours) => ours,
            Err(e) => {
                self.refused((14, "a fault"), &e);
                false
            }
        }
    }

    /// A handle that is a [`Mem`] (for the back end's bridge and the HLE's seam).
    #[must_use]
    pub fn handle(self: &Arc<Self>) -> SharedHandle {
        SharedHandle(Arc::clone(self))
    }

    #[must_use]
    pub fn counters(&self) -> SharedCounters {
        SharedCounters {
            direct: self.direct.load(Ordering::Relaxed),
            journaled: self.journaled_n.load(Ordering::Relaxed),
            faults_ring: self.faults_ring.load(Ordering::Relaxed),
            faults_waited: self.faults_waited.load(Ordering::Relaxed),
            refused: self.refused.load(Ordering::Relaxed),
        }
    }
}

/// [`SharedMem`] as a [`Mem`]: each call takes the core (after what waits). Calls that
/// need no answer still go through the core here, so their errors reach the caller.
#[derive(Clone)]
pub struct SharedHandle(pub Arc<SharedMem>);

impl Mem for SharedHandle {
    fn reserve(&mut self, span: Span) -> Result<(), MemError> {
        self.0.with(|m| m.reserve(span))
    }
    fn release(&mut self, span: Span) -> Result<(), MemError> {
        self.0.with(|m| m.release(span))
    }
    fn section_created(&mut self, section: SectionId, bytes: u64) -> Result<(), MemError> {
        self.0.with(|m| m.section_created(section, bytes))
    }
    fn section_gone(&mut self, section: SectionId) -> Result<(), MemError> {
        self.0.with(|m| m.section_gone(section))
    }
    fn map_pages(&mut self, at: Addr, pages: &[u64], prot: Protection) -> Result<(), MemError> {
        self.0.with(|m| m.map_pages(at, pages, prot))
    }
    fn pages_freed(&mut self, pages: &[u64]) -> Result<(), MemError> {
        self.0.with(|m| m.pages_freed(pages))
    }
    fn map_view(
        &mut self,
        span: Span,
        section: SectionId,
        offset: u64,
        prot: Protection,
    ) -> Result<(), MemError> {
        self.0.with(|m| m.map_view(span, section, offset, prot))
    }
    fn unmap(&mut self, span: Span) -> Result<(), MemError> {
        self.0.with(|m| m.unmap(span))
    }
    fn protect(&mut self, span: Span, prot: Protection) -> Result<(), MemError> {
        self.0.with(|m| m.protect(span, prot))
    }
    fn allocate(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        self.0.with(|m| m.allocate(span, attrs))
    }
    fn set_attrs(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
        self.0.with(|m| m.set_attrs(span, attrs))
    }
    fn free(&mut self, span: Span) -> Result<(), MemError> {
        self.0.with(|m| m.free(span))
    }
    fn kernel_write_begin(&mut self, span: Span) -> Result<KernelWrite, MemError> {
        self.0.with(|m| m.kernel_write_begin(span))
    }
    fn kernel_write_end(&mut self, write: KernelWrite) -> Result<(), MemError> {
        self.0.with(|m| m.kernel_write_end(write))
    }
    fn kernel_wrote(&mut self, span: Span) -> Result<(), MemError> {
        self.0.with(|m| m.kernel_wrote(span))
    }
    fn kernel_wrote_phys(&mut self, phys: PhysSpan) -> Result<(), MemError> {
        self.0.with(|m| m.kernel_wrote_phys(phys))
    }
    fn lock(&mut self, span: Span) -> Result<LockId, MemError> {
        self.0.with(|m| m.lock(span))
    }
    fn unlock(&mut self, lock: LockId) -> Result<(), MemError> {
        self.0.with(|m| m.unlock(lock))
    }
    fn submit(&mut self, submission: &Submission) -> Result<(), MemError> {
        if self.0.short_holds() {
            return self.0.submit(None, submission, &[]);
        }
        self.0.with(|m| m.submit(submission))
    }
    // Every method with a default body is forwarded too: the default here would answer
    // for the core (a refused `retire_one`, unnamed writes taken as named ones).
    fn submit_unnamed_writes(
        &mut self,
        submission: &Submission,
        unnamed: &[Span],
    ) -> Result<(), MemError> {
        self.0.submit(None, submission, unnamed)
    }
    fn submit_on(
        &mut self,
        queue: Option<u32>,
        submission: &Submission,
        unnamed: &[Span],
    ) -> Result<(), MemError> {
        self.0.submit(queue, submission, unnamed)
    }
    fn retire(&mut self, fence: Fence) -> Result<(), MemError> {
        self.0.with(|m| m.retire(fence))
    }
    fn retire_one(&mut self, fence: Fence) -> Result<(), MemError> {
        self.0.retire_one(fence)
    }
    fn submit_begin(
        &mut self,
        queue: Option<u32>,
        submission: &Submission,
        unnamed: &[Span],
    ) -> Result<Option<crate::short::CopyOut>, MemError> {
        self.0.with(|m| m.submit_begin(queue, submission, unnamed))
    }
    fn submit_end(&mut self, copied: crate::short::CopyOut) -> Result<(), MemError> {
        self.0.with(|m| m.submit_end(copied))
    }
    fn land_begin(&mut self, fence: Fence) -> Result<Option<crate::short::LandOut>, MemError> {
        self.0.with(|m| m.land_begin(fence))
    }
    fn land_end(&mut self, fetched: crate::short::LandOut) -> Result<(), MemError> {
        self.0.with(|m| m.land_end(fetched))
    }
    fn shared_front(&self) -> Option<Arc<SharedMem>> {
        Some(Arc::clone(&self.0))
    }
    fn settle(&mut self, span: Span) -> Result<(), MemError> {
        self.0.with(|m| m.settle(span))
    }
    fn update_label(
        &mut self,
        at: Addr,
        bytes: u8,
        f: &mut dyn FnMut(u64) -> u64,
    ) -> Result<u64, MemError> {
        self.0.with(|m| m.update_label(at, bytes, f))
    }
    fn counters(&self) -> ClassCounters {
        self.0.with(|m| m.counters())
    }
    fn fault(&mut self, at: Addr, write: bool) -> Result<bool, MemError> {
        self.0.with(|m| m.fault(at, write))
    }
    fn interpreted_written(&mut self, within: Span) -> Option<Vec<Span>> {
        self.0.with(|m| m.interpreted_written(within))
    }
    fn written_for(&mut self, who: crate::Watcher, within: Span) -> Option<Vec<Span>> {
        self.0.with(|m| m.written_for(who, within))
    }
    fn maps(&self, span: Span) -> Option<bool> {
        self.0.with(|m| m.maps(span))
    }
    fn mapped_parts(&self, span: Span) -> Option<Vec<Span>> {
        self.0.with(|m| m.mapped_parts(span))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use super::*;
    use crate::copy::FakeAlwaysCopy;

    /// A [`Mem`] that keeps the order of what it was told (and the faults).
    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<String>>>);

    impl Log {
        fn note(&self, s: String) {
            unpoison(self.0.lock()).push(s);
        }
        fn seen(&self) -> Vec<String> {
            unpoison(self.0.lock()).clone()
        }
    }

    impl Mem for Log {
        fn reserve(&mut self, s: Span) -> Result<(), MemError> {
            self.note(format!("reserve {:#x}", s.start));
            Ok(())
        }
        fn release(&mut self, _: Span) -> Result<(), MemError> {
            Ok(())
        }
        fn section_created(&mut self, _: SectionId, _: u64) -> Result<(), MemError> {
            Ok(())
        }
        fn section_gone(&mut self, _: SectionId) -> Result<(), MemError> {
            Ok(())
        }
        fn map_pages(&mut self, _: Addr, _: &[u64], _: Protection) -> Result<(), MemError> {
            Ok(())
        }
        fn pages_freed(&mut self, _: &[u64]) -> Result<(), MemError> {
            Ok(())
        }
        fn map_view(&mut self, s: Span, _: SectionId, _: u64, _: Protection) -> Result<(), MemError> {
            self.note(format!("view {:#x}", s.start));
            Ok(())
        }
        fn unmap(&mut self, _: Span) -> Result<(), MemError> {
            Ok(())
        }
        fn protect(&mut self, _: Span, _: Protection) -> Result<(), MemError> {
            Ok(())
        }
        fn allocate(&mut self, _: Span, _: Attrs) -> Result<(), MemError> {
            Ok(())
        }
        fn set_attrs(&mut self, _: Span, _: Attrs) -> Result<(), MemError> {
            Ok(())
        }
        fn free(&mut self, _: Span) -> Result<(), MemError> {
            Err(MemError::Unmapped(Span::new(0, 1)))
        }
        fn kernel_write_begin(&mut self, _: Span) -> Result<KernelWrite, MemError> {
            Ok(KernelWrite::new(1))
        }
        fn kernel_write_end(&mut self, _: KernelWrite) -> Result<(), MemError> {
            Ok(())
        }
        fn kernel_wrote(&mut self, _: Span) -> Result<(), MemError> {
            Ok(())
        }
        fn kernel_wrote_phys(&mut self, _: PhysSpan) -> Result<(), MemError> {
            Ok(())
        }
        fn lock(&mut self, _: Span) -> Result<LockId, MemError> {
            Ok(LockId(1))
        }
        fn unlock(&mut self, _: LockId) -> Result<(), MemError> {
            Ok(())
        }
        fn submit(&mut self, s: &Submission) -> Result<(), MemError> {
            self.note(format!("submit {}", s.fence.0));
            Ok(())
        }
        fn retire(&mut self, _: Fence) -> Result<(), MemError> {
            Ok(())
        }
        fn settle(&mut self, _: Span) -> Result<(), MemError> {
            Ok(())
        }
        fn counters(&self) -> ClassCounters {
            ClassCounters::default()
        }
        fn fault(&mut self, at: Addr, write: bool) -> Result<bool, MemError> {
            self.note(format!("fault {at:#x} {write}"));
            Ok(true)
        }
    }

    #[test]
    fn calls_while_the_core_is_busy_are_journaled_and_applied_first_in_order() {
        let log = Log::default();
        let shared = SharedMem::new(Box::new(log.clone()));
        // Free core: applied at once.
        shared.tell(Told::Reserve(Span::new(0x1000, 0x2000)));
        assert_eq!(log.seen(), ["reserve 0x1000"]);

        // The submitting thread holds the core; a title thread says two things meanwhile,
        // without waiting.
        let (held, release) = (mpsc::channel(), mpsc::channel::<()>());
        let s = Arc::clone(&shared);
        let submitter = std::thread::spawn(move || {
            s.with(|m| {
                held.0.send(()).unwrap();
                release.1.recv().unwrap();
                m.submit(&Submission {
                    fence: Fence(1),
                    ..Submission::default()
                })
            })
        });
        held.1.recv().unwrap();
        shared.tell(Told::MapView(Span::new(0x1_0000, 0x2_0000), 1, 0, Protection::READ_WRITE));
        shared.tell(Told::Reserve(Span::new(0x3000, 0x4000)));
        assert!(shared.fault_seen(0x1_0040, true), "the ring takes a fault with the core held");
        assert_eq!(shared.counters().journaled, 2, "neither call waited");
        release.0.send(()).unwrap();
        submitter.join().unwrap().unwrap();

        // The next holder applies the journal, then the faults, then its own call.
        shared.with(|m| m.submit(&Submission { fence: Fence(2), ..Submission::default() }))
            .unwrap();
        assert_eq!(
            log.seen(),
            [
                "reserve 0x1000",
                "submit 1",
                "view 0x10000",
                "reserve 0x3000",
                "fault 0x10040 true",
                "submit 2"
            ]
        );
        let c = shared.counters();
        assert_eq!((c.faults_ring, c.faults_waited), (1, 0));

        // A refusal is counted, not returned.
        shared.tell(Told::Free(Span::new(0, 1)));
        assert_eq!(shared.counters().refused, 1);
        assert!(shared.fault_now(0x5000, false));
        assert_eq!(shared.counters().faults_waited, 1);
    }

    #[test]
    fn a_full_ring_says_so_and_drains_whole() {
        let ring = FaultRing::new(3);
        assert!(ring.push(0x1000, true));
        assert!(ring.push(0x2000, false));
        assert!(ring.push(0x7fff_ffff_f000, true));
        assert!(!ring.push(0x4000, true), "full");
        let mut got = Vec::new();
        ring.drain(|at, w| got.push((at, w)));
        got.sort_unstable();
        assert_eq!(got, [(0x1000, true), (0x2000, false), (0x7fff_ffff_f000, true)]);
        assert_eq!(ring.pending(), 0);
        assert!(ring.push(0x4000, true), "free again");
    }

    #[test]
    fn handles_share_one_mem_and_give_it_back() {
        let shared = SharedMem::new(Box::new(FakeAlwaysCopy::fake()));
        let mut a = shared.handle();
        let mut b = shared.handle();
        a.reserve(Span::new(0x10_0000, 0x20_0000)).unwrap();
        assert!(
            matches!(b.reserve(Span::new(0x10_0000, 0x11_0000)), Err(MemError::Overlap(_))),
            "the second handle sees the first one's reservation"
        );
        assert!(!b.fault(0x10_0000, true).unwrap(), "always copy sets no guard");
        // Submissions retire one by one through a handle, as the back end retires them.
        for n in 1..=3 {
            let sub = Submission {
                fence: Fence(n),
                ..Submission::default()
            };
            a.submit_unnamed_writes(&sub, &[]).unwrap();
        }
        b.retire_one(Fence(2)).unwrap();
        b.retire_one(Fence(1)).unwrap();
        b.retire_one(Fence(3)).unwrap();
        assert_eq!(b.retire_one(Fence(4)), Err(MemError::FenceNotSubmitted(Fence(4))));
        drop((a, b));
        assert!(SharedMem::into_inner(shared).is_some());
    }
}
