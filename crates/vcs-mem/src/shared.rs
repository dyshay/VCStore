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
//! **A retire that lets the core go**: a landing in one hold held the core for hundreds
//! of milliseconds while title threads waited for it. [`SharedMem::retire_handing_off`]
//! lands in parts ([`crate::classed::LandSteps`]) and, between two parts, when callers
//! wait for the core (a count raised around the lock), lets it go and takes it back only
//! once they have had it: a fair hand-off, which `std`'s mutex alone does not give (the
//! thread that lets go can take it again before a waiter wakes).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
use std::time::{Duration, Instant};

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
    /// Times a retire let the core go to callers waiting for it.
    pub hand_offs: u64,
}

/// A retire that let the core go waits at most this long for the callers it saw waiting
/// to have it, then takes it back (it waits for the core as any caller).
const HAND_OFF_MOST: Duration = Duration::from_millis(50);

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
    /// Callers waiting for the core now: raised around the lock in [`hold`](Self::hold).
    waiting: AtomicUsize,
    /// Holds taken through [`hold`](Self::hold), ever: a retire that let the core go
    /// counts the waiters it saw through them.
    served: AtomicU64,
    /// Retires letting the core go now, each waiting on `turn` for the waiters it saw.
    handing: AtomicUsize,
    gate: Mutex<()>,
    turn: Condvar,
    hand_offs: AtomicU64,
}

/// `VCSTORE_LANDER_NO_WAIT=1` (off, being measured): the lander waits for no lock it
/// needs for microseconds, and for no long question. Its retire goes to the shared front
/// without the back end's bridge's lock, which the submitting thread holds through a whole
/// submit (`vcs_gpu_back::MemOver`); its note to `desc` at a retire is left for the next
/// holder of `desc`'s lock when a check holds it (`vcstore/src/descs.rs`); and the long
/// questions other threads ask `mem` (the direct heap's buffers, the fills' records) let
/// the core go to waiting callers between parts ([`SharedMem::with_each`]), as a retire
/// does. Off: as before.
#[must_use]
pub fn lander_no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VCSTORE_LANDER_NO_WAIT").is_some_and(|v| v == "1"))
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

/// The core, held: counted on this thread while it lives. Keeps when it was taken, how
/// long the taker waited for it and where in our code it was taken, for [`holds`].
struct Held<'a> {
    guard: MutexGuard<'a, Box<dyn Mem + Send>>,
    since: std::time::Instant,
    waited: std::time::Duration,
    at: &'static std::panic::Location<'static>,
}

impl<'a> Held<'a> {
    /// `asked`: when the taker began to wait for the lock (`None`: it did not wait).
    #[track_caller]
    fn new(guard: MutexGuard<'a, Box<dyn Mem + Send>>, asked: Option<std::time::Instant>) -> Self {
        HOLDING.set(HOLDING.get() + 1);
        let since = std::time::Instant::now();
        Self {
            guard,
            since,
            waited: asked.map_or(std::time::Duration::ZERO, |a| since - a),
            at: std::panic::Location::caller(),
        }
    }
}

impl Drop for Held<'_> {
    fn drop(&mut self) {
        HOLDING.set(HOLDING.get() - 1);
        holds::held(self.since.elapsed(), self.waited, self.at);
    }
}

/// How long the core is held, by the place in our code that took it: the longest hold
/// since the last [`take`](holds::take), for the run's 5-second line. A few ns a hold.
///
/// Also a ledger per place ([`Ledger`](holds::Ledger)): the holds, the time held, the
/// longest hold and the time waited for the lock, for `mem`'s core ([`CORE`](holds::CORE))
/// and the back end's bridge ([`BRIDGE`](holds::BRIDGE)), and timers inside the two
/// large holds ([`Split`](holds::Split)). A hold costs a table probe and a few relaxed
/// atomic adds; nothing allocates but [`Ledger::take`](holds::Ledger::take).
pub mod holds {
    use std::fmt;
    use std::ops::{Deref, DerefMut};
    use std::panic::Location;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, MutexGuard, PoisonError};
    use std::time::{Duration, Instant};

    static LONGEST_NS: AtomicU64 = AtomicU64::new(0);
    static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
    static WHERE: Mutex<Option<&'static Location<'static>>> = Mutex::new(None);

    /// The ledger of `mem`'s core ([`super::SharedMem`]).
    pub static CORE: Ledger = Ledger::new();
    /// The ledger of the back end's bridge's own lock over `mem`.
    pub static BRIDGE: Ledger = Ledger::new();

    fn ns(d: Duration) -> u64 {
        u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
    }

    pub(super) fn held(took: Duration, waited: Duration, at: &'static Location<'static>) {
        let n = ns(took);
        TOTAL_NS.fetch_add(n, Ordering::Relaxed);
        if n > LONGEST_NS.load(Ordering::Relaxed) && LONGEST_NS.fetch_max(n, Ordering::Relaxed) < n {
            *WHERE.lock().unwrap_or_else(PoisonError::into_inner) = Some(at);
        }
        CORE.note(at, took, waited);
    }

    /// The time the core was held in all, the longest hold and where it was taken, since
    /// the last call.
    #[must_use]
    pub fn take() -> (Duration, Duration, Option<&'static Location<'static>>) {
        let at = WHERE.lock().unwrap_or_else(PoisonError::into_inner).take();
        (
            Duration::from_nanos(TOTAL_NS.swap(0, Ordering::Relaxed)),
            Duration::from_nanos(LONGEST_NS.swap(0, Ordering::Relaxed)),
            at,
        )
    }

    /// Places a ledger keeps apart; more are counted together as "elsewhere".
    pub const SITES: usize = 64;
    const _: () = assert!(SITES.is_power_of_two());

    struct Slot {
        /// The place's `Location` address; 0 is a free slot.
        key: AtomicUsize,
        holds: AtomicU64,
        held_ns: AtomicU64,
        longest_ns: AtomicU64,
        waited_ns: AtomicU64,
    }

    impl Slot {
        const fn new() -> Self {
            Self {
                key: AtomicUsize::new(0),
                holds: AtomicU64::new(0),
                held_ns: AtomicU64::new(0),
                longest_ns: AtomicU64::new(0),
                waited_ns: AtomicU64::new(0),
            }
        }

        fn note(&self, held: u64, waited: u64) {
            self.holds.fetch_add(1, Ordering::Relaxed);
            self.held_ns.fetch_add(held, Ordering::Relaxed);
            if held > self.longest_ns.load(Ordering::Relaxed) {
                self.longest_ns.fetch_max(held, Ordering::Relaxed);
            }
            self.waited_ns.fetch_add(waited, Ordering::Relaxed);
        }
    }

    /// One lock's holds, by the place in our code that took it (its `Location`): a fixed
    /// table probed by the place's address, with no lock and no allocation on a hold.
    pub struct Ledger {
        slots: [Slot; SITES],
        /// Holds from places once the table is full.
        elsewhere: Slot,
        /// The place of each slot, written once when the slot is first taken.
        places: Mutex<[Option<&'static Location<'static>>; SITES]>,
    }

    impl Default for Ledger {
        fn default() -> Self {
            Self::new()
        }
    }

    /// What a place did with a lock since the last [`Ledger::take`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Site {
        /// `None`: the places the table had no room for.
        pub at: Option<&'static Location<'static>>,
        pub holds: u64,
        pub held: Duration,
        pub longest: Duration,
        pub waited: Duration,
    }

    impl fmt::Display for Site {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let ms = |d: Duration| d.as_secs_f64() * 1000.0;
            match self.at {
                Some(at) => write!(f, "{}:{}", at.file(), at.line())?,
                None => f.write_str("elsewhere")?,
            }
            write!(
                f,
                " holds={} held={:.1}ms longest={:.1}ms waited={:.1}ms",
                self.holds,
                ms(self.held),
                ms(self.longest),
                ms(self.waited)
            )
        }
    }

    impl Ledger {
        #[must_use]
        pub const fn new() -> Self {
            Self {
                slots: [const { Slot::new() }; SITES],
                elsewhere: Slot::new(),
                places: Mutex::new([None; SITES]),
            }
        }

        fn slot(&self, at: &'static Location<'static>) -> &Slot {
            let key = std::ptr::from_ref(at).addr();
            // Fibonacci hashing: the product's top bits pick the first slot to look at.
            let start = (key >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as usize)
                >> (usize::BITS - SITES.trailing_zeros());
            for i in 0..SITES {
                let slot = &self.slots[(start + i) % SITES];
                let k = slot.key.load(Ordering::Acquire);
                if k == key {
                    return slot;
                }
                if k == 0 {
                    match slot.key.compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire) {
                        Ok(_) => {
                            self.places.lock().unwrap_or_else(PoisonError::into_inner)
                                [(start + i) % SITES] = Some(at);
                            return slot;
                        }
                        Err(k) if k == key => return slot,
                        Err(_) => {}
                    }
                }
            }
            &self.elsewhere
        }

        /// Notes a hold taken at `at`, held for `held` after waiting `waited` for the lock.
        pub fn note(&self, at: &'static Location<'static>, held: Duration, waited: Duration) {
            self.slot(at).note(ns(held), ns(waited));
        }

        /// Takes `m` and notes the hold, by the caller's place, when the guard goes.
        #[must_use]
        #[track_caller]
        pub fn lock<'a, T>(&'a self, m: &'a Mutex<T>) -> Timed<'a, T> {
            let asked = Instant::now();
            let guard = m.lock().unwrap_or_else(PoisonError::into_inner);
            let since = Instant::now();
            Timed {
                guard,
                ledger: self,
                since,
                waited: since - asked,
                at: Location::caller(),
            }
        }

        /// Every place that held the lock since the last call, most time held first.
        #[must_use]
        pub fn take(&self) -> Vec<Site> {
            let places = *self.places.lock().unwrap_or_else(PoisonError::into_inner);
            let take = |slot: &Slot, at| {
                let holds = slot.holds.swap(0, Ordering::Relaxed);
                let d = |a: &AtomicU64| Duration::from_nanos(a.swap(0, Ordering::Relaxed));
                let site = Site {
                    at,
                    holds,
                    held: d(&slot.held_ns),
                    longest: d(&slot.longest_ns),
                    waited: d(&slot.waited_ns),
                };
                (holds > 0).then_some(site)
            };
            let mut sites: Vec<Site> = self
                .slots
                .iter()
                .zip(places)
                .filter_map(|(slot, at)| at.and_then(|at| take(slot, Some(at))))
                .chain(take(&self.elsewhere, None))
                .collect();
            sites.sort_by_key(|s| std::cmp::Reverse(s.held));
            sites
        }
    }

    /// A lock held through a [`Ledger`]: noted when it goes.
    pub struct Timed<'a, T> {
        guard: MutexGuard<'a, T>,
        ledger: &'a Ledger,
        since: Instant,
        waited: Duration,
        at: &'static Location<'static>,
    }

    impl<T> Timed<'_, T> {
        /// How long the taker waited for the lock.
        #[must_use]
        pub const fn waited(&self) -> Duration {
            self.waited
        }
    }

    impl<T> Deref for Timed<'_, T> {
        type Target = T;
        fn deref(&self) -> &T {
            &self.guard
        }
    }

    impl<T> DerefMut for Timed<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            &mut self.guard
        }
    }

    impl<T> Drop for Timed<'_, T> {
        fn drop(&mut self) {
            self.ledger.note(self.at, self.since.elapsed(), self.waited);
        }
    }

    /// Parts of the two large holds, timed and summed until the next [`Split::take`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Split {
        /// A submission: its spans resolved to pages, labels sized, locks checked.
        SubmitResolve,
        /// A submission: the card told of the views it uses.
        SubmitShown,
        /// A submission: what is known of CPU writes, block by block.
        SubmitBlocks,
        /// A submission: bytes copied into its staging (and the periodic check).
        SubmitCopyIn,
        /// A submission: its staging handed to the card.
        SubmitUpload,
        /// A submission: everything after.
        SubmitRest,
        /// A retire: the card asked which bytes it changed.
        RetireAsk,
        /// A retire: landing, without the asking.
        RetireLand,
        /// A retire: the wait for the card and its stagings let go.
        RetireRest,
        /// A retire: the core let go to waiting callers between parts of its landing,
        /// until they had it.
        RetireHandedOff,
        /// The bridge: spans `mem` does not map left out of a submission.
        BridgeMappedOnly,
        /// Of `RetireAsk`: the card side finding the changed bytes in what came back
        /// (comparing the bytes before and after), without reading what came back.
        RetireFind,
        /// Of `RetireLand`: the bytes to land read from what came back.
        RetireReadBack,
        /// Of `RetireLand`: the bytes written into title memory.
        RetireWrite,
        /// A retire: waiting for `mem`'s core, at its start and after each hand-off.
        RetireCoreWait,
        /// A retire: waiting for the bridge's lock over `mem`.
        RetireBridgeWait,
        /// A long question ([`super::SharedMem::with_each`]): the core let go to waiting
        /// callers between its parts, until they had it.
        QuestionHandedOff,
        /// A retire: the lander waiting for `desc`'s lock to free the tables its
        /// submissions held (`vcstore`'s `DescRun::retire`).
        RetireDescWait,
    }

    const SPLITS: usize = 18;
    const NAMES: [&str; SPLITS] = [
        "submit.resolve",
        "submit.shown",
        "submit.blocks",
        "submit.copy_in",
        "submit.upload",
        "submit.rest",
        "retire.ask",
        "retire.land",
        "retire.rest",
        "retire.handed_off",
        "bridge.mapped_only",
        "retire.find",
        "retire.read_back",
        "retire.write",
        "retire.core_wait",
        "retire.bridge_wait",
        "question.handed_off",
        "retire.desc_wait",
    ];
    static SPLIT_NS: [AtomicU64; SPLITS] = [const { AtomicU64::new(0) }; SPLITS];

    impl Split {
        /// Adds `took` to this part.
        pub fn add(self, took: Duration) {
            SPLIT_NS[self as usize].fetch_add(ns(took), Ordering::Relaxed);
        }

        /// Adds the time since `*from` to this part, and moves `*from` to now.
        pub fn lap(self, from: &mut Instant) {
            let now = Instant::now();
            self.add(now - *from);
            *from = now;
        }

        /// The time summed in this part in all (for a part timed inside another).
        #[must_use]
        pub fn total(self) -> Duration {
            Duration::from_nanos(SPLIT_NS[self as usize].load(Ordering::Relaxed))
        }

        /// Every part's time since the last call, as `name=ms` pairs.
        #[must_use]
        pub fn take() -> Splits {
            Splits(std::array::from_fn(|i| {
                Duration::from_nanos(SPLIT_NS[i].swap(0, Ordering::Relaxed))
            }))
        }
    }

    /// The parts' times since the last [`Split::take`], in [`Split`]'s order.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Splits(pub [Duration; SPLITS]);

    impl fmt::Display for Splits {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            for (i, (name, d)) in NAMES.iter().zip(self.0).enumerate() {
                if i > 0 {
                    f.write_str(" ")?;
                }
                write!(f, "{name}={:.1}ms", d.as_secs_f64() * 1000.0)?;
            }
            // What a retire's landing does besides reading back and writing: the books
            // (range maps, landed-lately, class notes, guards, freshness).
            write!(f, " retire.books={:.1}ms", self.retire_books().as_secs_f64() * 1000.0)
        }
    }

    impl Splits {
        /// `retire.land` without `retire.read_back` and `retire.write`.
        #[must_use]
        pub fn retire_books(&self) -> Duration {
            let at = |s: Split| self.0[s as usize];
            at(Split::RetireLand)
                .saturating_sub(at(Split::RetireReadBack))
                .saturating_sub(at(Split::RetireWrite))
        }
    }
}

impl std::ops::Deref for Held<'_> {
    type Target = Box<dyn Mem + Send>;
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl std::ops::DerefMut for Held<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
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
            waiting: AtomicUsize::new(0),
            served: AtomicU64::new(0),
            handing: AtomicUsize::new(0),
            gate: Mutex::new(()),
            turn: Condvar::new(),
            hand_offs: AtomicU64::new(0),
        })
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
        let asked = std::time::Instant::now();
        self.waiting.fetch_add(1, Ordering::SeqCst);
        let guard = unpoison(self.core.lock());
        self.waiting.fetch_sub(1, Ordering::SeqCst);
        self.served.fetch_add(1, Ordering::SeqCst);
        if self.handing.load(Ordering::SeqCst) > 0 {
            // A retire waits for this caller to have had the core.
            let _gate = unpoison(self.gate.lock());
            self.turn.notify_all();
        }
        let mut core = Held::new(guard, Some(asked));
        self.catch_up(&mut core);
        core
    }

    /// Lets the core go to the callers waiting for it now, and comes back once as many
    /// holds as there were waiters have been taken (or none waits any more, or after
    /// [`HAND_OFF_MOST`]). The caller then takes the core again with [`hold`](Self::hold).
    fn hand_off(&self, core: Held<'_>, part: holds::Split) {
        let waiters = self.waiting.load(Ordering::SeqCst) as u64;
        let served = self.served.load(Ordering::SeqCst);
        self.handing.fetch_add(1, Ordering::SeqCst);
        let since = Instant::now();
        drop(core);
        self.hand_offs.fetch_add(1, Ordering::Relaxed);
        let mut gate = unpoison(self.gate.lock());
        loop {
            let had = self.served.load(Ordering::SeqCst) >= served + waiters;
            let left = HAND_OFF_MOST.saturating_sub(since.elapsed());
            if had || self.waiting.load(Ordering::SeqCst) == 0 || left.is_zero() {
                break;
            }
            // A waiter that took the core notifies; the time out covers one that took it
            // before this wait began.
            gate = unpoison(self.turn.wait_timeout(gate, left.min(Duration::from_millis(1)))).0;
        }
        drop(gate);
        self.handing.fetch_sub(1, Ordering::SeqCst);
        part.add(since.elapsed());
    }

    /// Retires `fence` ([`Mem::retire_one`]), letting the core go to the callers waiting
    /// for it between parts of the landing ([`Mem::retire_one_pausing`]; the core is
    /// whole there). Returns once all of it landed, so the retire's fence and labels,
    /// which the caller tells the title after it returns, follow its last part. A `mem`
    /// that lands in one go (the oracle) retires in one hold.
    #[track_caller]
    pub fn retire_handing_off(&self, fence: Fence) -> Result<(), MemError> {
        let pause = || self.waiting.load(Ordering::Relaxed) > 0;
        let mut core = self.hold();
        holds::Split::RetireCoreWait.add(core.waited);
        let mut more = core.retire_one_pausing(fence, &pause);
        while matches!(more, Ok(true)) {
            self.hand_off(core, holds::Split::RetireHandedOff);
            core = self.hold();
            holds::Split::RetireCoreWait.add(core.waited);
            more = core.land_more(&pause);
        }
        more.map(|_| ())
    }

    /// Runs `f` on the core, after what waits.
    #[track_caller]
    pub fn with<R>(&self, f: impl FnOnce(&mut dyn Mem) -> R) -> R {
        let mut core = self.hold();
        f(&mut **core)
    }

    /// Runs `f` on the core for each of `items`, in order, letting the core go to the
    /// callers waiting for it between two items and taking it back once they have had it
    /// (a retire's hand-off), so a long question of many parts does not keep a retire
    /// waiting for all of them. Each item's answer is given in one hold; the core may
    /// change between two items, as between two calls of [`with`](Self::with). The
    /// answers, in order.
    #[track_caller]
    pub fn with_each<T, R>(&self, items: &[T], mut f: impl FnMut(&mut dyn Mem, &T) -> R) -> Vec<R> {
        let mut out = Vec::with_capacity(items.len());
        let mut core = self.hold();
        for (i, item) in items.iter().enumerate() {
            if i > 0 && self.waiting.load(Ordering::Relaxed) > 0 {
                self.hand_off(core, holds::Split::QuestionHandedOff);
                core = self.hold();
            }
            out.push(f(&mut **core, item));
        }
        out
    }

    /// Says what happened: applied now if the core is free, else journaled for its next
    /// holder. A refusal is logged (the first of each kind as a warning).
    pub fn tell(&self, told: Told) {
        match self.core.try_lock() {
            Ok(core) => {
                let mut core = Held::new(core, None);
                self.catch_up(&mut core);
                self.direct.fetch_add(1, Ordering::Relaxed);
                let kind = told.kind();
                if let Err(e) = told.apply(&mut **core) {
                    self.refused(kind, &e);
                }
            }
            Err(TryLockError::Poisoned(p)) => {
                let mut core = Held::new(p.into_inner(), None);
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
                    self.catch_up(&mut Held::new(core, None));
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
            hand_offs: self.hand_offs.load(Ordering::Relaxed),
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
        self.0.with(|m| m.submit(submission))
    }
    // Every method with a default body is forwarded too: the default here would answer
    // for the core (a refused `retire_one`, unnamed writes taken as named ones).
    fn submit_unnamed_writes(
        &mut self,
        submission: &Submission,
        unnamed: &[Span],
    ) -> Result<(), MemError> {
        self.0.with(|m| m.submit_unnamed_writes(submission, unnamed))
    }
    fn retire(&mut self, fence: Fence) -> Result<(), MemError> {
        self.0.with(|m| m.retire(fence))
    }
    fn retire_one(&mut self, fence: Fence) -> Result<(), MemError> {
        self.0.retire_handing_off(fence)
    }
    fn retire_one_pausing(&mut self, fence: Fence, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        self.0.with(|m| m.retire_one_pausing(fence, pause))
    }
    fn land_more(&mut self, pause: &dyn Fn() -> bool) -> Result<bool, MemError> {
        self.0.with(|m| m.land_more(pause))
    }
    fn front(&self) -> Option<Arc<SharedMem>> {
        Some(Arc::clone(&self.0))
    }
    fn epoch(&mut self) {
        self.0.with(|m| m.epoch());
    }
    fn map_generation(&self) -> Option<u64> {
        self.0.with(|m| m.map_generation())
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
    fn census(&self) -> Option<crate::census::Census> {
        self.0.with(|m| m.census())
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
    fn mapped_run(&self, at: crate::Addr, most: u64) -> Option<Span> {
        self.0.with(|m| m.mapped_run(at, most))
    }
    fn held(&self, span: Span) -> Option<Vec<(Span, std::time::Duration)>> {
        self.0.with(|m| m.held(span))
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

    /// A question over many parts (each held 1 ms) lets the core go to a caller that
    /// waits for it (a retire) between two parts: the caller has the core long before the
    /// question ends, and every part is answered, in order.
    #[test]
    fn a_long_question_hands_the_core_off_to_a_waiting_retire() {
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;

        let shared = SharedMem::new(Box::new(Log::default()));
        let (started, go) = mpsc::channel();
        let asked = Arc::new(AtomicBool::new(false));
        let (front, done) = (Arc::clone(&shared), Arc::clone(&asked));
        let question = std::thread::spawn(move || {
            let parts: Vec<u64> = (0..400).collect();
            let answers = front.with_each(&parts, |_, &n| {
                if n == 0 {
                    started.send(()).unwrap();
                }
                std::thread::sleep(Duration::from_millis(1));
                n * 2
            });
            done.store(true, Ordering::SeqCst);
            answers
        });
        go.recv().unwrap();
        let had = shared.with(|_| asked.load(Ordering::SeqCst));
        let answers = question.join().unwrap();
        assert!(!had, "the waiting caller had the core before the question ended");
        assert!(shared.counters().hand_offs > 0, "the question let the core go");
        assert_eq!(answers, (0..400).map(|n| n * 2).collect::<Vec<u64>>());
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

    #[test]
    fn two_places_holding_the_core_are_told_apart_with_their_waits() {
        use std::time::Duration;
        static LEDGER: holds::Ledger = holds::Ledger::new();
        let from = line!();
        let shared = SharedMem::new(Box::new(Log::default()));
        let (held, release) = (mpsc::channel(), mpsc::channel::<()>());
        let s = Arc::clone(&shared);
        // Place A holds the core 60 ms; place B asks for it meanwhile, then holds it 20 ms.
        let a = std::thread::spawn(move || {
            s.with(|_| {
                held.0.send(()).unwrap();
                release.1.recv().unwrap();
                std::thread::sleep(Duration::from_millis(60));
            });
        });
        held.1.recv().unwrap();
        release.0.send(()).unwrap();
        shared.with(|_| std::thread::sleep(Duration::from_millis(20)));
        a.join().unwrap();
        let to = line!();

        // The places in this test (other tests' places are elsewhere in the file).
        let here = |s: &holds::Site| {
            s.at.is_some_and(|l| l.file().ends_with("shared.rs") && (from..to).contains(&l.line()))
        };
        let sites: Vec<holds::Site> = holds::CORE.take().into_iter().filter(here).collect();
        let [a, b] = sites[..] else {
            panic!("two places: {sites:?}");
        };
        assert!(a.at != b.at && a.at.unwrap().line() < b.at.unwrap().line(), "most held first: A then B");
        assert_eq!((a.holds, b.holds), (1, 1));
        assert!(a.held >= Duration::from_millis(60) && a.longest == a.held, "{a}");
        assert!(b.held >= Duration::from_millis(20) && b.held < a.held, "{b}");
        assert!(a.waited < Duration::from_millis(30), "A found the core free: {a}");
        assert!(b.waited >= Duration::from_millis(40), "B waited for A's hold: {b}");
        assert!(!holds::CORE.take().iter().any(here), "taken once");

        // The bridge's way: any mutex through a ledger of its own.
        let m = Mutex::new(0u32);
        for _ in 0..3 {
            *LEDGER.lock(&m) += 1;
        }
        let sites = LEDGER.take();
        assert_eq!(sites.len(), 1, "{sites:?}");
        assert_eq!((sites[0].holds, *m.lock().unwrap()), (3, 3));
        assert!(sites[0].to_string().contains("shared.rs:"), "{}", sites[0]);

        holds::Split::SubmitShown.add(Duration::from_millis(2));
        let splits = holds::Split::take();
        assert!(splits.0[holds::Split::SubmitShown as usize] >= Duration::from_millis(2));
        assert!(splits.to_string().contains("submit.shown="), "{splits}");
    }

    /// The `mem` behind a test's front, which is a [`FakeClassMem`] (to drive its fakes).
    #[expect(clippy::cast_ptr_alignment, reason = "the data pointer of a trait object made from a FakeClassMem is aligned for it")]
    fn class(m: &mut dyn Mem) -> &mut crate::classed::FakeClassMem {
        // SAFETY: every core this is called on was made from a `FakeClassMem` in the test
        // below, so the trait object's data pointer points at one, borrowed for as long.
        unsafe { &mut *std::ptr::from_mut(m).cast::<crate::classed::FakeClassMem>() }
    }

    /// While a landing of 1,024 runs hands the core off in parts of
    /// two runs, a second thread stores into the bytes the card did not change and maps
    /// and unmaps a view beside them, again and again. The title's bytes are the oracle's,
    /// which retired first and then did what the second thread did, in its order; the
    /// core was let go to it.
    #[test]
    fn a_landing_hands_the_core_off_and_stores_made_meanwhile_stay() {
        use std::sync::atomic::AtomicBool;

        use crate::classed::{Config, FakeClassMem, LandSteps, many_runs};
        use crate::replay::Harness;

        /// The second thread's calls, in its order: a store into the two bytes at an
        /// address (odd runs of two: the card leaves them), or a view beside mapped or
        /// unmapped.
        #[derive(Clone, Copy, Debug)]
        enum Call {
            Store(u64, u64),
            Map,
            Unmap,
        }

        let block = Span::new(0x10 * crate::PAGE_64K, 0x11 * crate::PAGE_64K);
        let beside = Span::new(block.end, block.end + crate::PAGE_64K);
        let mut mem = FakeClassMem::fake(Config { lazy_s: false, ..Config::BY_RUNS });
        mem.set_land_steps(LandSteps { runs: 2, every_point: false }).unwrap();
        mem.card_mut().touch_stride = 2;
        many_runs(&mut mem);
        let shared = SharedMem::new(Box::new(mem));

        let apply = move |x: &mut dyn Harness, call: Call| match call {
            Call::Store(at, seed) => x.cpu_write(Span::new(at, at + 2), seed).unwrap(),
            Call::Map => x.map_view(beside, 2, 0, Protection::READ_WRITE).unwrap(),
            Call::Unmap => x.unmap(beside).unwrap(),
        };
        let landed = Arc::new(AtomicBool::new(false));
        let (started, go) = mpsc::channel();
        let (front, done) = (Arc::clone(&shared), Arc::clone(&landed));
        let second = std::thread::spawn(move || {
            let mut calls = Vec::new();
            let mut count: u64 = 0;
            while !done.load(Ordering::SeqCst) || count < 64 {
                let call = match count % 4 {
                    1 => Call::Map,
                    3 => Call::Unmap,
                    _ => Call::Store(block.start + 2 + 4 * ((count * 37) % 0x400), 1000 + count),
                };
                front.with(|core| apply(class(core), call));
                calls.push(call);
                if count == 0 {
                    started.send(()).unwrap();
                }
                count += 1;
            }
            calls
        });
        go.recv().unwrap();
        shared.retire_handing_off(Fence(1)).unwrap();
        landed.store(true, Ordering::SeqCst);
        let calls = second.join().unwrap();
        assert!(shared.counters().hand_offs > 0, "the landing let the core go");

        let mut oracle = FakeAlwaysCopy::fake();
        oracle.card_mut().touch_stride = 2;
        many_runs(&mut oracle);
        oracle.retire_one(Fence(1)).unwrap();
        for &call in &calls {
            apply(&mut oracle, call);
        }
        let got = shared.with(|core| class(core).peek_all());
        assert_eq!(got, oracle.peek_all(), "after {} calls", calls.len());
        assert_eq!(shared.counters().refused, 0);
    }
}
