//! `mem`: the title's memory, for `VCStore`.
//!
//! New code; `VIctory` is a reference for behaviour only.
//! It is the only crate that will watch title memory or copy it to and from the card.
//! It has:
//!
//! 1. **The interface** ([`Mem`]) the HLE and the work graph call.
//! 2. **"Always copy"** ([`AlwaysCopy`]): the first implementation and the oracle. The
//!    card is behind [`CardMemory`], the title's pages behind [`TitleMemory`]; fakes of
//!    both ([`FakeCard`], [`FakeTitle`]) run everything on the CPU. The card of a run is
//!    `vcs-gpu-back`'s `card::D3d12Card` (the title's addresses mirrored on the device).
//! 3. **The class model as data** ([`class`]): six classes, records per physical range per
//!    epoch, explicit transitions, per-class counters. No mechanism yet.
//! 4. **Traces** ([`trace`]) of the interface calls, with no title bytes, and a **replay**
//!    ([`replay`]) that checks a `mem` against the oracle.
//!
//! And the class mechanisms, each replayed against the oracle:
//!
//! 5. **Classes over time** ([`ranges`]): explicit transitions per epoch.
//! 6. **`ClassMem`** ([`classed`]): C→G cold blocks (armed, asked once more, cold),
//!    C→G hot by copy of the changed slices staged per submission, G→C landing only
//!    what the card wrote and leaving card-only bytes there behind no-access guards, S
//!    watched (write-watch, guards elsewhere) and the safety rule. Faults and protections
//!    go through [`Guards`] ([`FakeOs`] in tests).
//!
//! Then a recorded run of the title replays through both (`bench replay-trace`):
//!
//! 7. **Trace version 2** ([`trace`]): unnamed card writes, accesses through an alias,
//!    reads racing the card; the recorder's **side file** ([`side`]) merged in.
//! 8. **Version sides** ([`versions`]): the fakes keep which write put each range's bytes
//!    there instead of the bytes, so terabytes of copies replay in megabytes.
//!
//! For a run of the title:
//!
//! 9. **The shared front** ([`shared`]): many threads at once. Calls that only say what
//!    happened never wait for the submitting thread (journaled while it holds the core),
//!    and the fault handler takes no lock it holds.
//!    With short holds ([`short`], `VCSTORE_MEM_SHORT_HOLDS`), the lander's read-backs
//!    and a submission's copies run with the core released.
//! 10. **Windows** (`win`): [`Guards`] with `VirtualProtect` and write-watch, the one
//!     fault handler (guards, and the gaps of the HLE's mapping changes), and the title's
//!     side ([`TitleMemory`] on the process's own pages, copies that fail instead of
//!     faulting).
//!
//! # The interface, from `VIctory`'s HLE
//!
//! `VIctory`'s HLE reaches its GPU crate by 105 paths (`docs/import-map.md`). Those that
//! concern memory are grouped below with the [`Mem`] call that stands for them.
//!
//! | Group | [`Mem`] | `VIctory` paths it stands for |
//! |---|---|---|
//! | Address space | [`reserve`](Mem::reserve), [`release`](Mem::release) | `title_placeholder_reserved`, `title_memory_freed` (release), `title_memory_splitting` (split ranges are kept by the range map) |
//! | | [`section_created`](Mem::section_created), [`section_gone`](Mem::section_gone) | `title_memory_section`, `title_memory_section_gone`, `procmem::section_made` |
//! | | [`map_pages`](Mem::map_pages), [`pages_freed`](Mem::pages_freed) | the HLE's physical-page calls, which `VIctory` reports through `title_memory_view` on its host sections |
//! | | [`map_view`](Mem::map_view), [`unmap`](Mem::unmap) | `title_memory_view`, `title_memory_unmapping`, `title_memory_remapped`, `title_memory_made_real` |
//! | | [`protect`](Mem::protect) | `title_memory_protection` |
//! | Allocations | [`allocate`](Mem::allocate), [`free`](Mem::free) | `title_memory_allocated`, `_freeing`, `_freed`, `procmem::heap_block` |
//! | | [`set_attrs`](Mem::set_attrs) | `title_memory_gpu_writable`, `_gpu_readonly`, `_write_combined`, `resource::use_allocator` (a resource placed on a range describes it) |
//! | Kernel writes | [`kernel_write_begin`](Mem::kernel_write_begin) / [`kernel_write_end`](Mem::kernel_write_end) | `kernel_writing` (and its guard), `kernel_will_write` |
//! | | [`kernel_wrote`](Mem::kernel_wrote), [`kernel_wrote_phys`](Mem::kernel_wrote_phys) | `stream_memory_written`, `title_memory_written` (the `pages` case: a write into physical pages with no title address) |
//! | CPU locks | [`lock`](Mem::lock) / [`unlock`](Mem::unlock) | `Remapping`, `title_memory_remapping`, `_remapping_of`, `set_range_lock` |
//! | GPU side | [`submit`](Mem::submit) | what `VIctory` found by watching; here the graph declares reads, writes and labels |
//! | | [`retire`](Mem::retire) | `VIctory`'s landing after a flight's fence (`land.rs`) |
//! | | [`settle`](Mem::settle) | `title_memory_reading`, `_reading_of`, `_reading_of_now` |
//! | Measuring | [`counters`](Mem::counters) | `title_memory_notes_gathered`, `log_defrag_counters` (memory part) |
//!
//! # Console behaviour the model follows
//!
//! - Physical memory is 64 KiB pages a title allocates by number, with no address, and
//!   maps at any page of a reserved range, as often as it likes; mapping over mapped pages
//!   replaces them. So one backing ([`Backing::Pages`]) holds all of them, and aliasing is
//!   per page.
//! - CPU protection and GPU access are per view; CPU caching is per page (all mappings of
//!   a page must agree).
//! - Labels are 4 or 8 aligned bytes written at the bottom of the pipe, before earlier
//!   writes are sure to be visible: landing data first is allowed.
//! - `DirectStorage` may write to physical pages without an address.
//!
//! # Left for later, on purpose
//!
//! - **GPU-only remaps**: the console can change the GPU's page mappings from a queue,
//!   leaving the CPU's as they are, so the GPU and the CPU may see different pages at one
//!   address. [`AddressSpace`] is the CPU's view; a GPU view changed in queue order is
//!   needed before titles that do this can be replayed.
//! - **Labels inside a segment, top-of-pipe writes and clock values**: a label is a
//!   segment's last write here; values the GPU fills with a timestamp need no landing of
//!   a title value but must still land.
//! - **The upload heap and labels landed early**: the upload heap only for ranges the
//!   census proves unaliased and never CPU-read; label→fence is cut from A.
//! - **Soft and lazy views** (`use_soft_views`, `use_lazy_views`, `SoftViews`,
//!   `soft_view_guards`) and `titlewrite::import`: they exist to make guarded views
//!   writable by the kernel; with no guards there is nothing to open. They return with
//!   the guarded classes.
//! - **Descriptor-heap hooks** (`heap_hooks`): `desc` (week 7), fed by the Interpreted
//!   class.
//! - **Upload space and pools** (`reserve_upload_space`, `trim_spare_chunks`,
//!   `resource::use_page_mapper`, `use_many_page_mapper`, `footprint`): card heaps belong
//!   to `gpu-back`; footprints come over with the resource side.
//! - **Process placement and mirrors** (`place_process`, `cpu_mirror_files`,
//!   `title_memory_by_range`): host process policy, not the memory model.
//! - **Several queues**: one in-order fence timeline for now; per-queue
//!   fences come with the graph.

pub mod card;
pub mod class;
pub mod classed;
pub mod copy;
pub mod guard;
pub mod iface;
pub mod landing;
pub mod range_map;
pub mod ranges;
pub mod replay;
pub mod shared;
pub mod short;
pub mod side;
pub mod space;
pub mod span;
pub mod trace;
pub mod traced;
pub mod versions;
#[cfg(windows)]
pub mod win;

pub use card::{
    CardMemory, CardSubmission, Contents, FakeCard, FakeCardSide, FakeTitle, FakeTitleSide, Runs,
    LandSource, SharedTitle, Staging, TitleMemory, TitleRead,
};
pub use class::{Cause, Class, ClassBook, ClassCounters, Counter, Epoch, Record, Transition};
pub use classed::{ClassMem, Config, FakeClassMem, MechStats, Phase};
pub use copy::{AlwaysCopy, CopyStats, FakeAlwaysCopy};
pub use guard::{FakeOs, Guard, Guards};
pub use iface::{
    Attrs, CpuCaching, Fence, GpuAccess, KernelWrite, Label, LockId, Mem, MemError, Protection,
    SectionId, Submission, UseHint, Watcher,
};
pub use range_map::{Piece, RangeMap};
pub use ranges::{Ranges, Seen};
pub use replay::{Checks, Harness, ReplayReport, replay, replay_against_oracle, replay_with};
pub use shared::{FaultRing, SharedCounters, SharedHandle, SharedMem, Told, held_here};
pub use short::{CopyOut, LandOut};
pub use side::{SideReader, SideSummary, WithSide};
pub use space::AddressSpace;
pub use span::{Addr, Backing, PAGE_64K, PhysSpan, Span};
pub use trace::{CpuAccess, Event, Recorder, TraceReader, TraceWriter};
pub use versions::{VersionAlwaysCopy, VersionCard, VersionClassMem, VersionTitle, version_sides};
