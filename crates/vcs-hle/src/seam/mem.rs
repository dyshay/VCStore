//! Title memory, as the HLE tells `mem` about it.
//!
//! New code for VCStore. Every change the HLE makes to title memory (what it allocates,
//! maps, protects and frees, and every write the kernel side makes into it: file reads,
//! `DirectStorage`) is said here, to the [`Mem`] the host installs. The HLE still does
//! the host's side itself (it reserves, maps and commits the pages); `mem` decides what
//! watching or copying that costs. `VIctory`'s write watch, guards, soft and lazy views
//! and landing are not taken: they were its GPU crate's way of doing `mem`'s job.
//!
//! With no [`Mem`] installed every call does nothing: the HLE runs, and its tests pass,
//! with no memory model behind it.
//!
//! # Many threads at once
//!
//! The installed `mem` sits behind `vcs-mem`'s shared front ([`SharedMem`]). Calls that
//! only say what happened (mappings, protections, allocations, kernel writes the HLE made
//! itself) never wait for the submitting thread: when it holds `mem`, they are journaled
//! and applied, in order, before anything else `mem` does next. Calls that need `mem`'s
//! effect before they return (a kernel write beginning, ranges held, a settle) wait for
//! it. The fault handler is `vcs-mem`'s too (`vcs_mem::win`): it waits out the gaps of
//! mapping changes (`xmem`) and answers `mem`'s guards without taking its lock.
//!
//! Still to come: a call taking many views at once, so `mem` settles and reclassifies
//! them in one pass (the title maps thousands of pages in one call; each is said here
//! one by one, [`view_mapped`]).
//!
//! A refused call is logged (the first of each kind as a warning) and otherwise ignored:
//! the host's side is done already and the title must not see a failure it would not see
//! on the console.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use vcs_mem::{
    Attrs, Backing, CpuCaching, GpuAccess, KernelWrite, LockId, Mem, MemError, PhysSpan,
    Protection, SectionId, SharedMem, Span, Told, UseHint,
};

type Boxed = Box<dyn Mem + Send>;

static MEM: RwLock<Option<Arc<SharedMem>>> = RwLock::new(None);

fn shared() -> Option<Arc<SharedMem>> {
    MEM.read().unwrap_or_else(PoisonError::into_inner).clone()
}

/// Puts `mem` behind the HLE's calls (in a shared front of its own); returns the front
/// there before.
pub fn install(mem: Boxed) -> Option<Arc<SharedMem>> {
    install_shared(SharedMem::new(mem))
}

/// Puts a shared front the core also holds (the back end's bridge, the fault handler)
/// behind the HLE's calls; returns the one there before.
pub fn install_shared(mem: Arc<SharedMem>) -> Option<Arc<SharedMem>> {
    MEM.write().unwrap_or_else(PoisonError::into_inner).replace(mem)
}

/// Takes the installed front away (tests, the end of a run). Calls already under way
/// finish on it; `SharedMem::into_inner` gives the `mem` back once they have.
pub fn uninstall() -> Option<Arc<SharedMem>> {
    MEM.write().unwrap_or_else(PoisonError::into_inner).take()
}

/// Runs `f` on the installed [`Mem`], if there is one (after what was journaled).
pub fn with<R>(f: impl FnOnce(&mut dyn Mem) -> R) -> Option<R> {
    shared().map(|m| m.with(f))
}

/// Says what happened, without waiting for the submitting thread.
fn tell(told: Told) {
    if let Some(m) = shared() {
        m.tell(told);
    }
}

/// What kind of call was refused, for the first warning of each (calls that need an
/// answer; the shared front logs the others).
#[derive(Clone, Copy)]
#[repr(u32)]
enum Call {
    Kernel,
    Lock,
    Settle,
}

fn call<R>(what: Call, name: &str, f: impl FnOnce(&mut dyn Mem) -> Result<R, MemError>) -> Option<R> {
    match with(f)? {
        Ok(r) => Some(r),
        Err(error) => {
            static SAID: AtomicU32 = AtomicU32::new(0);
            let bit = 1 << what as u32;
            if SAID.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
                tracing::warn!(%error, "mem refused {name} (further refusals of it at debug)");
            } else {
                tracing::debug!(%error, "mem refused {name}");
            }
            None
        }
    }
}

/// `[at, at + len)` as a span; `None` if empty or past the top of the address space.
pub fn span(at: usize, len: usize) -> Option<Span> {
    Span::at(at as u64, len as u64).filter(|s| !s.is_empty())
}

/// The CPU part of a Windows (and console) page protection.
pub fn protection(protect: u32) -> Protection {
    let (r, w, x) = (Protection::READ.bits(), Protection::WRITE.bits(), Protection::EXECUTE.bits());
    Protection::from_bits(match protect & 0xff {
        0x02 => r,
        0x04 | 0x08 => r | w,
        0x10 => x,
        0x20 => r | x,
        0x40 | 0x80 => r | w | x,
        _ => 0,
    })
}

const PAGE_NOCACHE: u32 = 0x200;
const PAGE_WRITECOMBINE: u32 = 0x400;
const PAGE_GRAPHICS_NOACCESS: u32 = 0x800;
const PAGE_GRAPHICS_READONLY: u32 = 0x1000;
const PAGE_GRAPHICS_READWRITE: u32 = 0x2000;
const PAGE_GRAPHICS_EXECUTE: u32 = 0x4000;
const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x8000;
const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x1_0000;
const PAGE_GRAPHICS_COHERENT: u32 = 0x2_0000;
const PAGE_GRAPHICS_NOCACHE: u32 = 0x4_0000;

/// The attributes a title asks for with a page protection: CPU caching from the
/// `PAGE_NOCACHE`/`PAGE_WRITECOMBINE` bits, GPU access from the graphics bits. A
/// protection with no graphics bits says nothing of the GPU: it may read and write (the
/// title asked for graphics memory, `XMEM_GRAPHICS`, or plain memory the GPU may still
/// be pointed at).
pub fn attrs(protect: u32, hint: UseHint) -> Attrs {
    let writable = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;
    let readable = PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE_READ | PAGE_GRAPHICS_EXECUTE;
    let gpu = if protect & writable != 0 {
        GpuAccess::ReadWrite
    } else if protect & readable != 0 {
        GpuAccess::Read
    } else if protect & PAGE_GRAPHICS_NOACCESS != 0 {
        GpuAccess::None
    } else {
        GpuAccess::ReadWrite
    };
    // Memory the GPU writes coherently past its own caches is how the console makes the
    // fence memory titles poll: labels, unless the title said otherwise.
    let coherent = protect & PAGE_GRAPHICS_COHERENT != 0;
    let gpu_uncached = protect & PAGE_GRAPHICS_NOCACHE != 0;
    let hint = if hint == UseHint::Unknown && coherent && gpu_uncached { UseHint::Labels } else { hint };
    let cpu = if protect & PAGE_WRITECOMBINE != 0 {
        CpuCaching::WriteCombined
    } else if protect & PAGE_NOCACHE != 0 {
        CpuCaching::Uncached
    } else {
        CpuCaching::Cached
    };
    Attrs {
        gpu,
        gpu_execute: protect
            & (PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ | PAGE_GRAPHICS_EXECUTE_READWRITE)
            != 0,
        cpu,
        coherent,
        gpu_uncached,
        hint,
    }
}

// --- Address space ----------------------------------------------------------------------

/// The title reserved a placeholder at `[at, at + len)`: views may fill it later.
pub fn reserved(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        tell(Told::Reserve(s));
    }
}

/// The title released the placeholder at `[at, at + len)` and what was mapped there.
pub fn released(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        tell(Told::Release(s));
    }
}

/// The HLE made a section of `bytes` (physical pages behind it), numbered `section`.
pub fn section_created(section: SectionId, bytes: u64) {
    tell(Told::SectionCreated(section, bytes));
}

/// The section's last owner let it go. Views of it already unmapped.
pub fn section_gone(section: SectionId) {
    tell(Told::SectionGone(section));
}

/// The title's `[at, at + len)` shows the section's bytes from `offset`.
pub fn view_mapped(at: usize, len: usize, section: SectionId, offset: u64, prot: Protection) {
    if let Some(s) = span(at, len) {
        tell(Told::MapView(s, section, offset, prot));
    }
}

/// The title's `[at, at + len)` shows nothing any more (its reservation stays).
pub fn unmapped(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        tell(Told::Unmap(s));
    }
}

/// The title changed the CPU protection of `[at, at + len)`.
pub fn protected(at: usize, len: usize, prot: Protection) {
    if let Some(s) = span(at, len) {
        tell(Told::Protect(s, prot));
        // The host's protection replaced any guard of `mem`'s there: it goes back on top.
        #[cfg(windows)]
        vcs_mem::win::title_protected(s.start, s.len());
    }
}

// --- Allocations ------------------------------------------------------------------------

/// The title has private memory at `[at, at + len)` with these attributes.
pub fn allocated(at: usize, len: usize, attrs: Attrs) {
    if let Some(s) = span(at, len) {
        tell(Told::Allocate(s, attrs));
    }
}

/// The title described `[at, at + len)` again (a new protection or commit of memory it
/// has).
pub fn described(at: usize, len: usize, attrs: Attrs) {
    if let Some(s) = span(at, len) {
        tell(Told::SetAttrs(s, attrs));
    }
}

/// The title freed its private memory at `[at, at + len)`.
pub fn freed(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        tell(Told::Free(s));
    }
}

// --- Kernel writes ----------------------------------------------------------------------

/// A kernel write into title memory under way ([`kernel_writing`]); ended when dropped.
#[must_use = "the write ends when this is dropped"]
pub struct KernelWriting(Option<KernelWrite>);

impl Drop for KernelWriting {
    fn drop(&mut self) {
        if let Some(write) = self.0.take() {
            call(Call::Kernel, "a kernel write's end", |m| m.kernel_write_end(write));
        }
    }
}

/// The kernel side (a file read, a `DirectStorage` request) is about to write
/// `[at, at + len)` of title memory: `mem` makes it writable and lands GPU writes in
/// flight over it first. Keep the result until the bytes are there.
pub fn kernel_writing(at: usize, len: usize) -> KernelWriting {
    KernelWriting(span(at, len).and_then(|s| call(Call::Kernel, "a kernel write", |m| m.kernel_write_begin(s))))
}

/// Bytes reached `[at, at + len)` of title memory from the kernel side, with no
/// [`kernel_writing`] before (they went through a view of our own).
pub fn kernel_wrote(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        tell(Told::KernelWrote(s));
    }
}

/// Bytes reached `[offset, offset + len)` of a section from the kernel side, through no
/// title address (`DirectStorage` writing physical pages).
pub fn kernel_wrote_section(section: SectionId, offset: u64, len: u64) {
    if len == 0 {
        return;
    }
    let phys = PhysSpan::new(Backing::Section(section), Span::new(offset, offset.saturating_add(len)));
    tell(Told::KernelWrotePhys(phys));
}

// --- Ranges the HLE holds ---------------------------------------------------------------

/// Ranges of title memory the HLE holds ([`holding`]); let go when dropped.
#[must_use = "the ranges are let go when this is dropped"]
pub struct Holding(Vec<LockId>);

impl Drop for Holding {
    fn drop(&mut self) {
        for id in self.0.drain(..) {
            call(Call::Lock, "an unlock", |m| m.unlock(id));
        }
    }
}

/// The HLE is about to change the mappings of `ranges` (`(at, len)` each): until the
/// result is dropped `mem` neither lands GPU bytes into them nor lets a submission touch
/// them.
pub fn holding(ranges: &[(usize, usize)]) -> Holding {
    Holding(
        ranges
            .iter()
            .filter_map(|&(at, len)| span(at, len))
            .filter_map(|s| call(Call::Lock, "a lock", |m| m.lock(s)))
            .collect(),
    )
}

/// The HLE is about to read `[at, at + len)` of title memory as a whole: every GPU write
/// in flight over it lands first.
pub fn settle(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        call(Call::Settle, "a settle", |m| m.settle(s));
    }
}

/// For tests: the installed [`Mem`] is process-wide, so tests that install one take this
/// first, and a [`Recorder`] that says what it was told.
#[cfg(test)]
pub(crate) mod testing {
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

    use vcs_mem::{
        Attrs, ClassCounters, Fence, KernelWrite, LockId, Mem, MemError, PhysSpan, Protection,
        SectionId, Span, Submission,
    };

    static SERIAL: Mutex<()> = Mutex::new(());

    /// Taken by every test that installs a [`Mem`].
    pub(crate) fn serial() -> MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// One call, as [`Recorder`] keeps it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Told {
        Reserve(Span),
        Release(Span),
        Section(SectionId, u64),
        SectionGone(SectionId),
        View(Span, SectionId, u64),
        Unmap(Span),
        Protect(Span, Protection),
        Allocate(Span, Attrs),
        Describe(Span, Attrs),
        Free(Span),
        KernelBegin(Span),
        KernelEnd,
        KernelWrote(Span),
        KernelWrotePhys(PhysSpan),
        Lock(Span),
        Unlock,
        Settle(Span),
    }

    /// A [`Mem`] that accepts everything and keeps what it was told.
    #[derive(Clone, Default)]
    pub(crate) struct Recorder(pub(crate) Arc<Mutex<Vec<Told>>>);

    impl Recorder {
        fn note(&self, told: Told) {
            self.0.lock().unwrap_or_else(PoisonError::into_inner).push(told);
        }

        /// What it was told so far.
        pub(crate) fn told(&self) -> Vec<Told> {
            self.0.lock().unwrap_or_else(PoisonError::into_inner).clone()
        }
    }

    impl Mem for Recorder {
        fn reserve(&mut self, span: Span) -> Result<(), MemError> {
            self.note(Told::Reserve(span));
            Ok(())
        }
        fn release(&mut self, span: Span) -> Result<(), MemError> {
            self.note(Told::Release(span));
            Ok(())
        }
        fn section_created(&mut self, section: SectionId, bytes: u64) -> Result<(), MemError> {
            self.note(Told::Section(section, bytes));
            Ok(())
        }
        fn section_gone(&mut self, section: SectionId) -> Result<(), MemError> {
            self.note(Told::SectionGone(section));
            Ok(())
        }
        fn map_pages(&mut self, _: u64, _: &[u64], _: Protection) -> Result<(), MemError> {
            Ok(())
        }
        fn pages_freed(&mut self, _: &[u64]) -> Result<(), MemError> {
            Ok(())
        }
        fn map_view(&mut self, span: Span, section: SectionId, offset: u64, _: Protection) -> Result<(), MemError> {
            self.note(Told::View(span, section, offset));
            Ok(())
        }
        fn unmap(&mut self, span: Span) -> Result<(), MemError> {
            self.note(Told::Unmap(span));
            Ok(())
        }
        fn protect(&mut self, span: Span, prot: Protection) -> Result<(), MemError> {
            self.note(Told::Protect(span, prot));
            Ok(())
        }
        fn allocate(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
            self.note(Told::Allocate(span, attrs));
            Ok(())
        }
        fn set_attrs(&mut self, span: Span, attrs: Attrs) -> Result<(), MemError> {
            self.note(Told::Describe(span, attrs));
            Ok(())
        }
        fn free(&mut self, span: Span) -> Result<(), MemError> {
            self.note(Told::Free(span));
            Ok(())
        }
        fn kernel_write_begin(&mut self, span: Span) -> Result<KernelWrite, MemError> {
            self.note(Told::KernelBegin(span));
            Ok(KernelWrite::new(1))
        }
        fn kernel_write_end(&mut self, _: KernelWrite) -> Result<(), MemError> {
            self.note(Told::KernelEnd);
            Ok(())
        }
        fn kernel_wrote(&mut self, span: Span) -> Result<(), MemError> {
            self.note(Told::KernelWrote(span));
            Ok(())
        }
        fn kernel_wrote_phys(&mut self, phys: PhysSpan) -> Result<(), MemError> {
            self.note(Told::KernelWrotePhys(phys));
            Ok(())
        }
        fn lock(&mut self, span: Span) -> Result<LockId, MemError> {
            self.note(Told::Lock(span));
            Ok(LockId(1))
        }
        fn unlock(&mut self, _: LockId) -> Result<(), MemError> {
            self.note(Told::Unlock);
            Ok(())
        }
        fn submit(&mut self, _: &Submission) -> Result<(), MemError> {
            Ok(())
        }
        fn retire(&mut self, _: Fence) -> Result<(), MemError> {
            Ok(())
        }
        fn settle(&mut self, span: Span) -> Result<(), MemError> {
            self.note(Told::Settle(span));
            Ok(())
        }
        fn counters(&self) -> ClassCounters {
            ClassCounters::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vcs_mem::FakeAlwaysCopy;

    #[test]
    fn calls_reach_the_installed_mem_and_refusals_are_not_fatal() {
        let _serial = testing::serial();
        // Nothing installed: every call is a no-op.
        assert!(uninstall().is_none());
        reserved(0x1_0000_0000, 0x10_0000);
        let w = kernel_writing(0x1_0000_0000, 16);
        assert!(w.0.is_none());
        drop(w);

        assert!(install(Box::new(FakeAlwaysCopy::fake())).is_none());
        let at = 0x2_0000_0000_usize;
        allocated(at, 0x2_0000, attrs(0x04, UseHint::Unknown));
        let w = kernel_writing(at, 0x100);
        assert!(w.0.is_some(), "a kernel write over allocated memory is begun");
        drop(w);
        kernel_wrote(at + 0x100, 0x100);
        let held = holding(&[(at, 0x1_0000)]);
        assert_eq!(held.0.len(), 1);
        drop(held);
        settle(at, 0x2_0000);
        // Refused (nothing mapped there): logged, not fatal.
        kernel_wrote(0x7_0000_0000, 0x100);
        let w = kernel_writing(0x7_0000_0000, 16);
        assert!(w.0.is_none());
        freed(at, 0x2_0000);
        assert!(with(|m| m.counters()).is_some(), "installed");
        assert!(uninstall().is_some());
    }

    #[test]
    fn protections_and_attributes() {
        assert_eq!(protection(0x04), Protection::READ_WRITE);
        assert_eq!(protection(0x02), Protection::READ);
        assert_eq!(protection(0x01), Protection::NONE);
        assert!(protection(0x20).can_read() && !protection(0x20).can_write());
        assert!(protection(0x40).can_write());

        let wc = attrs(0x04 | PAGE_WRITECOMBINE | PAGE_GRAPHICS_READONLY, UseHint::Unknown);
        assert_eq!(wc.cpu, CpuCaching::WriteCombined);
        assert_eq!(wc.gpu, GpuAccess::Read);
        let labels = attrs(PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_COHERENT | PAGE_GRAPHICS_NOCACHE, UseHint::Unknown);
        assert!(labels.coherent && labels.gpu_uncached);
        assert_eq!(labels.hint, UseHint::Labels, "fence memory is a label's");
        assert_eq!(attrs(PAGE_GRAPHICS_COHERENT, UseHint::Unknown).hint, UseHint::Unknown);
        assert_eq!(labels.gpu, GpuAccess::ReadWrite);
        assert_eq!(attrs(PAGE_GRAPHICS_NOACCESS, UseHint::Unknown).gpu, GpuAccess::None);
        assert_eq!(attrs(0x04, UseHint::Unknown).gpu, GpuAccess::ReadWrite);
        assert!(attrs(PAGE_GRAPHICS_EXECUTE_READ, UseHint::Unknown).gpu_execute);
    }
}
