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

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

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
///
/// What was said while another call held the core waits in the front's journal until
/// the next call; the holder does not apply it when it lets go. So the front applies
/// what waits here, before it is handed back.
pub fn uninstall() -> Option<Arc<SharedMem>> {
    let front = MEM.write().unwrap_or_else(PoisonError::into_inner).take();
    if let Some(front) = &front {
        front.with(|_| ());
    }
    front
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

/// `PAGE_READWRITE`: the CPU reads and writes, nothing else said.
const PAGE_READWRITE: u32 = 0x04;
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
    let gpu_execute = protect
        & (PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ | PAGE_GRAPHICS_EXECUTE_READWRITE)
        != 0;
    // Memory the GPU writes coherently past its own caches is how the console makes the
    // fence memory titles poll: labels, unless the title said otherwise. Command-buffer
    // memory is made the same way and the GPU executes it: not labels.
    let coherent = protect & PAGE_GRAPHICS_COHERENT != 0;
    let gpu_uncached = protect & PAGE_GRAPHICS_NOCACHE != 0;
    let hint =
        if hint == UseHint::Unknown && coherent && gpu_uncached && !gpu_execute { UseHint::Labels } else { hint };
    let cpu = if protect & PAGE_WRITECOMBINE != 0 {
        CpuCaching::WriteCombined
    } else if protect & PAGE_NOCACHE != 0 {
        CpuCaching::Uncached
    } else {
        CpuCaching::Cached
    };
    Attrs {
        gpu,
        gpu_execute,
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
        forget(&mut book(), s);
        tell(Told::Reserve(s));
    }
}

/// The title released the placeholder at `[at, at + len)` and what was mapped there.
pub fn released(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        forget(&mut book(), s);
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
        #[cfg(windows)]
        vcs_mem::win::ring::note(vcs_mem::win::ring::Kind::Mapped, s.start, s.len(), section as u32);
        tell(Told::MapView(s, section, offset, prot));
    }
}

/// The title's `[at, at + len)` shows nothing any more (its reservation stays).
pub fn unmapped(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        #[cfg(windows)]
        vcs_mem::win::ring::note(vcs_mem::win::ring::Kind::Unmapped, s.start, s.len(), 0);
        tell(Told::Unmap(s));
    }
}

/// The title changed the CPU protection of `[at, at + len)`.
pub fn protected(at: usize, len: usize, prot: Protection) {
    if let Some(s) = span(at, len) {
        #[cfg(windows)]
        vcs_mem::win::ring::note(vcs_mem::win::ring::Kind::TitleProtect, s.start, s.len(), u32::from(prot.bits()));
        tell(Told::Protect(s, prot));
        // The host's protection replaced any guard of `mem`'s there: it goes back on top.
        #[cfg(windows)]
        vcs_mem::win::title_protected(s.start, s.len());
    }
}

// --- Allocations ------------------------------------------------------------------------

/// What each allocated range is now, by its first address: its end and its attributes.
/// On the console a range's CPU caching (write-combined, uncached) and its coherency are
/// fixed when it is reserved; a later commit or protection asking otherwise keeps them
/// and only changes what the GPU may do. Kept here so that a new protection
/// ([`described`]) or a use the device layer learns ([`hinted`]) is said to `mem` with
/// what the range was allocated as.
type Book = BTreeMap<u64, (u64, Attrs)>;

static BOOK: Mutex<Book> = Mutex::new(BTreeMap::new());

fn book() -> MutexGuard<'static, Book> {
    BOOK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Cuts the record across `at`, if one is, in two at `at`.
fn split(book: &mut Book, at: u64) {
    if let Some((&start, &(end, attrs))) = book.range(..at).next_back()
        && end > at
    {
        book.insert(start, (at, attrs));
        book.insert(at, (end, attrs));
    }
}

/// Drops what is recorded inside `s` (records across its ends keep their outer parts).
fn forget(book: &mut Book, s: Span) {
    split(book, s.start);
    split(book, s.end);
    let inside: Vec<u64> = book.range(s.start..s.end).map(|(&start, _)| start).collect();
    for start in inside {
        book.remove(&start);
    }
}

/// Changes the records inside `s` with `change`; returns `s` in pieces as they are now:
/// recorded pieces as changed, the others (nothing recorded) as `gap`.
fn redescribe(book: &mut Book, s: Span, change: impl Fn(Attrs) -> Attrs, gap: Attrs) -> Vec<(Span, Attrs)> {
    split(book, s.start);
    split(book, s.end);
    let mut pieces = Vec::new();
    let mut at = s.start;
    for (&start, (end, attrs)) in book.range_mut(s.start..s.end) {
        if start > at {
            pieces.push((Span::new(at, start), gap));
        }
        *attrs = change(*attrs);
        pieces.push((Span::new(start, *end), *attrs));
        at = *end;
    }
    if at < s.end {
        pieces.push((Span::new(at, s.end), gap));
    }
    pieces
}

/// The title has private memory at `[at, at + len)` with these attributes (those of
/// its reservation: kept for [`described`] and [`hinted`]).
pub fn allocated(at: usize, len: usize, attrs: Attrs) {
    if let Some(s) = span(at, len) {
        let mut book = book();
        forget(&mut book, s);
        book.insert(s.start, (s.end, attrs));
        tell(Told::Allocate(s, attrs));
    }
}

/// The title described `[at, at + len)` again (a new protection or commit of memory it
/// has). As on the console, only what the GPU may do (its access, whether it executes)
/// is taken from `attrs` where the range was allocated here: the CPU caching, the
/// coherency, the GPU caching and the use hint stay those it was allocated with.
/// Elsewhere `attrs` is said as it is.
pub fn described(at: usize, len: usize, attrs: Attrs) {
    if let Some(s) = span(at, len) {
        let mut book = book();
        let change = |was: Attrs| Attrs { gpu: attrs.gpu, gpu_execute: attrs.gpu_execute, ..was };
        for (piece, now) in redescribe(&mut book, s, change, attrs) {
            tell(Told::SetAttrs(piece, now));
        }
    }
}

/// The device layer learned what `[at, at + len)` is used for (descriptor heaps,
/// indirect arguments): said with that hint and otherwise as recorded (as read-write
/// memory, cached, where nothing is). Kept for later descriptions of the range.
pub fn hinted(at: usize, len: usize, hint: UseHint) {
    if let Some(s) = span(at, len) {
        let mut book = book();
        let gap = attrs(PAGE_READWRITE, hint);
        for (piece, now) in redescribe(&mut book, s, |was| Attrs { hint, ..was }, gap) {
            tell(Told::SetAttrs(piece, now));
        }
    }
}

/// The title freed its private memory at `[at, at + len)` (what is recorded of it goes:
/// a part committed again later is described from its new protection alone).
pub fn freed(at: usize, len: usize) {
    if let Some(s) = span(at, len) {
        forget(&mut book(), s);
        tell(Told::Free(s));
    }
}

// --- Kernel writes ----------------------------------------------------------------------

/// A kernel write into title memory under way ([`kernel_writing`]); ended when dropped.
#[must_use = "the write ends when this is dropped"]
pub struct KernelWriting(Vec<KernelWrite>);

impl Drop for KernelWriting {
    fn drop(&mut self) {
        for write in self.0.drain(..) {
            call(Call::Kernel, "a kernel write's end", |m| m.kernel_write_end(write));
        }
    }
}

/// The kernel side (a file read, a `DirectStorage` request) is about to write
/// `[at, at + len)` of title memory: `mem` makes it writable and lands GPU writes in
/// flight over it first. Keep the result until the bytes are there.
///
/// Only the parts `mem` maps are said ([`begin_mapped`]). The title also reads files
/// into memory it never allocated through us: the data section of its own image (mapped
/// by the loader), the host's heap, a stack. The card never sees those, so nothing has
/// to land or be opened there, and they are not a refusal.
pub fn kernel_writing(at: usize, len: usize) -> KernelWriting {
    let Some(s) = span(at, len) else {
        return KernelWriting(Vec::new());
    };
    let Some((writes, outside)) = call(Call::Kernel, "a kernel write", |m| begin_mapped(m, s)) else {
        return KernelWriting(Vec::new());
    };
    if outside > 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                bytes = outside,
                "a kernel write into memory the card never sees (the title image's data, the host's heap or a stack): nothing to land there (further ones at debug)"
            );
        });
        tracing::debug!(at = format_args!("{at:#x}"), len, outside, "kernel write partly or wholly outside mem's memory");
    }
    KernelWriting(writes)
}

/// Begins kernel writes over the parts of `s` that `m` maps, skipping the parts it does
/// not (`m` names the first such gap in its refusal); returns them and the bytes
/// skipped. Any other refusal ends the writes begun and is returned.
fn begin_mapped(m: &mut dyn Mem, s: Span) -> Result<(Vec<KernelWrite>, u64), MemError> {
    let mut writes = Vec::new();
    let mut outside = 0;
    let mut at = s.start;
    let result = loop {
        if at >= s.end {
            break Ok(());
        }
        match m.kernel_write_begin(Span::new(at, s.end)) {
            Ok(write) => {
                writes.push(write);
                break Ok(());
            }
            Err(MemError::Unmapped(gap)) if gap.start >= at && gap.end > at && gap.start < s.end => {
                if gap.start > at {
                    match m.kernel_write_begin(Span::new(at, gap.start)) {
                        Ok(write) => writes.push(write),
                        Err(e) => break Err(e),
                    }
                }
                let end = gap.end.min(s.end);
                outside += end - gap.start;
                at = end;
            }
            Err(e) => break Err(e),
        }
    };
    match result {
        Ok(()) => Ok((writes, outside)),
        Err(e) => {
            for write in writes {
                let _ = m.kernel_write_end(write);
            }
            Err(e)
        }
    }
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
    fn uninstall_applies_what_was_journaled_while_the_core_was_held() {
        use std::sync::mpsc;
        use testing::{Recorder, Told};
        let _serial = testing::serial();
        let recorder = Recorder::default();
        install(Box::new(recorder.clone()));
        // Another thread holds the core, as another call of the HLE would.
        let front = shared().expect("installed");
        let (held, is_held) = mpsc::channel();
        let (release, released) = mpsc::channel::<()>();
        let holder = std::thread::spawn(move || {
            front.with(|_| {
                held.send(()).unwrap();
                released.recv().unwrap();
            });
        });
        is_held.recv().unwrap();
        // Said while the core is held: it waits in the journal.
        section_created(0x5EC7, 0x3_0000);
        release.send(()).unwrap();
        holder.join().unwrap();
        uninstall();
        assert!(
            recorder.told().contains(&Told::Section(0x5EC7, 0x3_0000)),
            "{:?}",
            recorder.told()
        );
    }

    #[test]
    fn calls_reach_the_installed_mem_and_refusals_are_not_fatal() {
        let _serial = testing::serial();
        // Nothing installed: every call is a no-op.
        assert!(uninstall().is_none());
        reserved(0x1_0000_0000, 0x10_0000);
        let w = kernel_writing(0x1_0000_0000, 16);
        assert!(w.0.is_empty());
        drop(w);

        assert!(install(Box::new(FakeAlwaysCopy::fake())).is_none());
        let at = 0x2_0000_0000_usize;
        allocated(at, 0x2_0000, attrs(0x04, UseHint::Unknown));
        let w = kernel_writing(at, 0x100);
        assert_eq!(w.0.len(), 1, "a kernel write over allocated memory is begun");
        drop(w);
        kernel_wrote(at + 0x100, 0x100);
        let held = holding(&[(at, 0x1_0000)]);
        assert_eq!(held.0.len(), 1);
        drop(held);
        settle(at, 0x2_0000);
        // Refused (nothing mapped there): logged, not fatal.
        kernel_wrote(0x7_0000_0000, 0x100);
        // Not mem's memory (the title image, the host's heap): nothing begun, no refusal.
        let w = kernel_writing(0x7_0000_0000, 16);
        assert!(w.0.is_empty());
        freed(at, 0x2_0000);
        assert!(with(|m| m.counters()).is_some(), "installed");
        assert!(uninstall().is_some());
    }

    /// A kernel write over memory `mem` maps only in part begins over the mapped parts
    /// and skips the rest; one over memory it does not map at all begins nothing and is
    /// not refused.
    #[test]
    fn kernel_writes_skip_memory_mem_does_not_map() {
        let mut m = FakeAlwaysCopy::fake();
        let at = 0x3_0000_0000_u64;
        m.allocate(Span::new(at, at + 0x2000), attrs(0x04, UseHint::Unknown)).expect("allocated");
        m.allocate(Span::new(at + 0x4000, at + 0x5000), attrs(0x04, UseHint::Unknown)).expect("allocated");

        let (writes, outside) = begin_mapped(&mut m, Span::new(at - 0x1000, at + 0x6000)).expect("not refused");
        assert_eq!(writes.len(), 2, "one per mapped part");
        assert_eq!(outside, 0x1000 + 0x2000 + 0x1000);
        for w in writes {
            m.kernel_write_end(w).expect("ended");
        }

        let (writes, outside) = begin_mapped(&mut m, Span::new(at, at + 0x2000)).expect("not refused");
        assert_eq!((writes.len(), outside), (1, 0));
        for w in writes {
            m.kernel_write_end(w).expect("ended");
        }

        let host = Span::new(0x7ff0_0000_0000, 0x7ff0_0000_1000);
        let (writes, outside) = begin_mapped(&mut m, host).expect("not refused");
        assert!(writes.is_empty());
        assert_eq!(outside, 0x1000);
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
        // Command buffers are made like fence memory, but the GPU executes them.
        let commands = attrs(
            PAGE_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE | PAGE_GRAPHICS_NOCACHE | PAGE_GRAPHICS_COHERENT,
            UseHint::Unknown,
        );
        assert_eq!(commands.hint, UseHint::Unknown);
        assert_eq!(vcs_mem::Class::initial(commands), vcs_mem::Class::Interpreted);
    }

    /// A new protection keeps what the range was allocated with (CPU caching,
    /// coherency, GPU caching, hint) and takes the new GPU access, piece by
    /// piece; a hint is kept for later descriptions; what was freed is
    /// described as told.
    #[test]
    fn descriptions_keep_what_the_range_was_allocated_with() {
        use testing::{Recorder, Told as Got};
        let _serial = testing::serial();
        let recorder = Recorder::default();
        install(Box::new(recorder.clone()));
        // Above the user address space: no other test's memory.
        let at = 0x9000_0000_0000_usize;
        let s = |from: usize, len: usize| Span::at(from as u64, len as u64).unwrap();
        let wc_read = attrs(PAGE_READWRITE | PAGE_WRITECOMBINE | PAGE_GRAPHICS_READONLY, UseHint::Unknown);
        allocated(at, 0x2_0000, wc_read);
        // Uncached and GPU-coherent asked later: kept write-combined, made GPU-writable.
        let asked = attrs(
            PAGE_READWRITE | PAGE_NOCACHE | PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_COHERENT | PAGE_GRAPHICS_NOCACHE,
            UseHint::Unknown,
        );
        assert_eq!(asked.hint, UseHint::Labels);
        described(at + 0x1_0000, 0x1_0000, asked);
        let rw = Attrs { gpu: GpuAccess::ReadWrite, ..wc_read };
        // Descriptors across the allocation and past it.
        hinted(at, 0x3_0000, UseHint::Descriptors);
        // A protection over the hinted range keeps the hint.
        described(at, 0x1_0000, attrs(PAGE_READWRITE | PAGE_GRAPHICS_READONLY, UseHint::Unknown));
        freed(at, 0x2_0000);
        described(at, 0x1_0000, asked);
        hinted(at, 0x1_0000, UseHint::IndirectArgs);
        uninstall();

        let mine: Vec<Got> = recorder
            .told()
            .into_iter()
            .filter(|t| matches!(t, Got::Allocate(sp, _) | Got::Describe(sp, _) | Got::Free(sp) if sp.start >= at as u64))
            .collect();
        let d = |sp, a| Got::Describe(sp, a);
        let hint = |a: Attrs, hint| Attrs { hint, ..a };
        assert_eq!(
            mine,
            [
                Got::Allocate(s(at, 0x2_0000), wc_read),
                d(s(at + 0x1_0000, 0x1_0000), rw),
                d(s(at, 0x1_0000), hint(wc_read, UseHint::Descriptors)),
                d(s(at + 0x1_0000, 0x1_0000), hint(rw, UseHint::Descriptors)),
                d(s(at + 0x2_0000, 0x1_0000), attrs(PAGE_READWRITE, UseHint::Descriptors)),
                d(s(at, 0x1_0000), hint(wc_read, UseHint::Descriptors)),
                Got::Free(s(at, 0x2_0000)),
                d(s(at, 0x1_0000), asked),
                d(s(at, 0x1_0000), attrs(PAGE_READWRITE, UseHint::IndirectArgs)),
            ]
        );
        assert_eq!(vcs_mem::Class::initial(attrs(PAGE_READWRITE, UseHint::Descriptors)), vcs_mem::Class::Interpreted);
        assert!(book().range(at as u64..).next().is_none(), "nothing recorded once freed");
    }
}
