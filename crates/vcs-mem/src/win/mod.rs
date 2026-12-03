//! `mem` on Windows: the OS's side of the class mechanisms, and the title's side of a run.
//!
//! - [`guards::WinGuards`]: [`Guards`](crate::Guards) with `VirtualProtect` and
//!   write-watch.
//! - [`handler`]: the one vectored exception handler: gaps of mapping changes waited out,
//!   write faults on read-only guards opened with no lock, faults on bytes left on the
//!   card answered by the core ([`SharedMem`](crate::SharedMem)).
//! - [`gap`]: a change of mapping under way, for the handler (the HLE opens them).
//! - [`title::ProcessTitle`]: [`TitleMemory`](crate::TitleMemory) on the process's own
//!   pages, with copies that fail instead of faulting.
//! - [`table`]: the guard of each page, and its own protection while it is open, read by
//!   the handler with no lock.
//! - [`window`]: the sections' own writable views, registered by the HLE, through which
//!   landings into section bytes go with plain copies.
//! - `safecopy`: a plain copy into title memory that fails instead of faulting (its
//!   faults go to its failing exit, in [`handler`]), for landings with
//!   `VCSTORE_BULK_LANDING=1`.
//! - [`ring`]: the last protection and table changes of ours, dumped for a page when the
//!   handler passes a fault there on.

pub mod gap;
pub mod guards;
pub mod handler;
pub mod ring;
#[cfg(target_arch = "x86_64")]
mod safecopy;
pub mod table;
pub mod title;
pub mod window;

pub use gap::Gap;
pub use guards::{WinGuards, own_protection, stats as guard_stats, title_mapped, title_protected};
pub use handler::{set_opens_block, set_sink};
pub use title::{ProcessTitle, take_write_counts, write_totals};

#[cfg(test)]
mod tests {
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE,
        VirtualAlloc, VirtualFree,
    };

    use super::*;
    use crate::class::ClassCounters;
    use crate::guard::{Guard, Guards};
    use crate::iface::{
        Attrs, Fence, KernelWrite, LockId, Mem, MemError, Protection, SectionId, Submission,
    };
    use crate::shared::SharedMem;
    use crate::span::{Addr, PhysSpan, Span};

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn alloc(len: usize, watch: bool) -> u64 {
        let kind = MEM_RESERVE | MEM_COMMIT | if watch { MEM_WRITE_WATCH } else { 0 };
        // SAFETY: fresh pages of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, kind, PAGE_READWRITE) } as u64;
        assert_ne!(at, 0);
        at
    }

    fn free(at: u64) {
        // SAFETY: pages from `alloc`.
        unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
    }

    /// Keeps the faults it is given.
    #[derive(Clone, Default)]
    struct Faults(Arc<Mutex<Vec<(Addr, bool)>>>);

    macro_rules! ok {
        ($($name:ident($($t:ty),*)),*) => {
            $(fn $name(&mut self, $(_: $t),*) -> Result<(), MemError> { Ok(()) })*
        };
    }

    impl Mem for Faults {
        ok!(reserve(Span), release(Span), section_created(SectionId, u64), section_gone(SectionId),
            map_pages(Addr, &[u64], Protection), pages_freed(&[u64]),
            map_view(Span, SectionId, u64, Protection), unmap(Span), protect(Span, Protection),
            allocate(Span, Attrs), set_attrs(Span, Attrs), free(Span), kernel_write_end(KernelWrite),
            kernel_wrote(Span), kernel_wrote_phys(PhysSpan), unlock(LockId), submit(&Submission),
            retire(Fence), settle(Span));
        fn kernel_write_begin(&mut self, _: Span) -> Result<KernelWrite, MemError> {
            Ok(KernelWrite::new(1))
        }
        fn lock(&mut self, _: Span) -> Result<LockId, MemError> {
            Ok(LockId(1))
        }
        fn counters(&self) -> ClassCounters {
            ClassCounters::default()
        }
        fn fault(&mut self, at: Addr, write: bool) -> Result<bool, MemError> {
            self.0.lock().unwrap().push((at, write));
            Ok(true)
        }
    }

    /// Taken by the tests that fault on a guard: the handler's switch and its sink are the
    /// process's.
    static FAULTING: Mutex<()> = Mutex::new(());

    pub(crate) fn faulting() -> std::sync::MutexGuard<'static, ()> {
        FAULTING.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The only test that sets the process-wide sink.
    #[test]
    fn a_write_on_a_read_only_guard_is_opened_with_the_core_held_elsewhere() {
        let _one = faulting();
        let faults = Faults::default();
        let shared = SharedMem::new(Box::new(faults.clone()));
        assert!(set_sink(Arc::clone(&shared)));
        let base = alloc(0x3000, false);
        let mut os = WinGuards::new();
        os.set_guard(Span::new(base + 0x1000, base + 0x3000), Guard::ReadOnly);
        assert_eq!(guards::protection_now(base + 0x1000), Some(0x02));

        // Another thread (the submitting one) holds the core the whole time.
        let (held, release) = (mpsc::channel(), mpsc::channel::<()>());
        let s = Arc::clone(&shared);
        let holder = std::thread::spawn(move || {
            s.with(|_| {
                held.0.send(()).unwrap();
                release.1.recv().unwrap();
            });
        });
        held.1.recv().unwrap();
        let writer = std::thread::spawn(move || {
            // SAFETY: our own committed page, guarded read-only: the write faults, the
            // handler opens the page, and the write is made again.
            unsafe { ((base + 0x1010) as *mut u32).write_volatile(0xABCD) };
        });
        let done = (0..200).any(|_| {
            std::thread::sleep(Duration::from_millis(10));
            writer.is_finished()
        });
        assert!(done, "the write went through without the core");
        writer.join().unwrap();
        // SAFETY: as above, now open.
        assert_eq!(unsafe { ((base + 0x1010) as *const u32).read_volatile() }, 0xABCD);
        assert_eq!(guards::protection_now(base + 0x1000), Some(PAGE_READWRITE), "opened");
        assert_eq!(guards::protection_now(base + 0x2000), Some(0x02), "the next page stays guarded");
        release.0.send(()).unwrap();
        holder.join().unwrap();

        // The next holder of the core takes the fault from the ring.
        shared.with(|_| ());
        assert_eq!(*faults.0.lock().unwrap(), [(base + 0x1010, true)]);
        assert_eq!(shared.counters().faults_ring, 1);

        // The title changes the protection under a guard: the guard comes back on top.
        assert!(guards::protect(base + 0x2000, 0x1000, PAGE_READWRITE));
        title_protected(base + 0x2000, 0x1000);
        assert_eq!(guards::protection_now(base + 0x2000), Some(0x02));
        os.set_guard(Span::new(base, base + 0x3000), Guard::Open);
        assert_eq!(guards::protection_now(base + 0x2000), Some(PAGE_READWRITE));
        assert_eq!(table::get(base + 0x2000), table::Entry::Open(PAGE_READWRITE), "kept while open");
        os.forget(Span::new(base, base + 0x3000));
        assert_eq!(table::get(base + 0x2000), table::Entry::Free);
        free(base);
    }

    #[test]
    fn a_write_fault_opens_the_rest_of_its_guard_with_the_switch() {
        let _one = faulting();
        set_opens_block(true);
        // A block's two halves guarded by two calls (two guards in one 64 KiB), and a
        // page of the first the title made read-only.
        let base = alloc(0x1_0000, false);
        let mut os = WinGuards::new();
        assert!(guards::protect(base + 0x2000, 0x1000, PAGE_READONLY));
        os.set_guard(Span::new(base, base + 0x8000), Guard::ReadOnly);
        os.set_guard(Span::new(base + 0x8000, base + 0x1_0000), Guard::ReadOnly);
        let write = |at: u64| {
            // SAFETY: our own committed page, guarded read-only: the write faults and the
            // handler opens it.
            unsafe { (at as *mut u32).write_volatile(1) };
        };
        write(base + 0x5010);
        let protection = |page: u64| guards::protection_now(base + page * 0x1000).unwrap();
        let first: Vec<u32> = (0..8).map(protection).collect();
        assert_eq!(first, [4, 4, 2, 4, 4, 4, 4, 4], "the first guard, open, each page as its own");
        assert!((8..16).all(|p| protection(p) == PAGE_READONLY), "the second guard stays");
        assert_eq!(table::get(base + 0x2000), table::Entry::Open(PAGE_READONLY));
        write(base + 0xf000);
        assert!((8..16).all(|p| protection(p) == PAGE_READWRITE));
        set_opens_block(false);

        // Without the switch, only the page written.
        os.set_guard(Span::new(base, base + 0x1_0000), Guard::ReadOnly);
        write(base + 0x5010);
        assert_eq!(protection(5), PAGE_READWRITE);
        assert_eq!((protection(4), protection(6)), (PAGE_READONLY, PAGE_READONLY));
        os.set_guard(Span::new(base, base + 0x1_0000), Guard::Open);
        os.forget(Span::new(base, base + 0x1_0000));
        free(base);
    }

    #[test]
    fn write_watch_where_the_os_gives_it() {
        let mut os = WinGuards::default();
        let plain = alloc(0x4000, false);
        assert!(!os.start_watch(Span::new(plain, plain + 0x4000)));
        let watched = alloc(0x4000, true);
        let va = Span::new(watched, watched + 0x4000);
        assert!(os.start_watch(va));
        os.take_written(va);
        // SAFETY: our own committed pages.
        unsafe {
            ((watched + 0x1008) as *mut u64).write_volatile(1);
            ((watched + 0x2008) as *mut u64).write_volatile(1);
        }
        assert_eq!(os.take_written(va), [Span::new(watched + 0x1000, watched + 0x3000)]);
        assert!(os.take_written(va).is_empty(), "reset");
        free(plain);
        free(watched);
    }

    #[test]
    fn a_fault_in_a_gap_waits_for_the_change_to_end() {
        let base = alloc(0x2000, false);
        let (opened, go) = (mpsc::channel(), mpsc::channel::<()>());
        let changer = std::thread::spawn(move || {
            let gap = Gap::open(vec![(base as usize, 0x1000)]);
            // SAFETY: our own page, taken away for the change.
            unsafe { VirtualFree(base as *mut c_void, 0x1000, MEM_DECOMMIT) };
            opened.0.send(()).unwrap();
            go.1.recv().unwrap();
            std::thread::sleep(Duration::from_millis(30));
            // SAFETY: the same page, back.
            unsafe { VirtualAlloc(base as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE) };
            drop(gap);
        });
        opened.1.recv().unwrap();
        go.0.send(()).unwrap();
        // SAFETY: the page is gone for the change; the handler waits it out.
        unsafe { (base as *mut u32).write_volatile(7) };
        // SAFETY: back now.
        assert_eq!(unsafe { (base as *const u32).read_volatile() }, 7);
        changer.join().unwrap();
        free(base);
    }
}
