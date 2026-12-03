// Taken from VIctory (GPL-3.0), crates/victory-gpu/src/lib.rs at 3126bff1, adapted for VCStore.
//! The resource side: what VCStore takes from VIctory's `victory-gpu` to
//! turn the title's graphics objects into host ones.
//!
//! [`pipeline`] pipeline states (their host pipelines, workers, the
//! compiled-pipeline library and book, refusals), [`root`] root signatures,
//! [`signature`] command signatures, [`sampler`] samplers, [`shader_cache`]
//! translated shaders on disk and the one [`shader_cache::translation_key`],
//! [`gpudetile`] texture detiling on the card, [`compose`] the presented
//! planes composed into one image, [`object`] what all console graphics
//! objects share, [`console`] which console model the title sees.
//!
//! What VIctory did through modules VCStore replaces (submission, frame
//! pacing, residency, descriptor heaps, ray tracing, the bench) goes
//! through the traits of [`seam`]; what it knew of one title through the
//! title profile ([`profile`]), kept outside the repository.

// The COM methods and the draw-time queries here are reached from the
// device's method tables and from draw recording, which come over with the
// HLE's device layer and `gpu-front`. Until then much of the crate has no
// caller inside the workspace.
#![allow(dead_code)]

pub mod ab;
pub mod console;
pub mod object;
pub mod profile;
pub mod roles;
pub mod seam;
mod switch;
pub mod tables;

#[cfg(windows)]
mod compilemem;
#[cfg(windows)]
mod compose;
#[cfg(windows)]
pub mod format;
#[cfg(windows)]
mod gpudetile;
#[cfg(windows)]
mod hlsl;
#[cfg(windows)]
pub mod host;
#[cfg(windows)]
mod memguard;
#[cfg(windows)]
mod pairmiss;
#[cfg(windows)]
pub mod pipeline;
#[cfg(windows)]
pub mod root;
#[cfg(windows)]
mod readback;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
pub mod signature;

/// The device methods the resource side answers, for the device layer's
/// table: (byte offset in the console device's table, method). Offsets as
/// the console's newest device interface lays them out.
#[cfg(windows)]
#[must_use]
pub fn device_methods() -> [(usize, *const ()); 15] {
    [
        (0x50, pipeline::create_graphics as *const ()),
        (0x1b8, pipeline::create_derived_graphics as *const ()),
        (0x1c0, pipeline::serialize::<16> as *const ()),
        (0x1c8, pipeline::deserialize_graphics as *const ()),
        (0x1e0, pipeline::create_graphics_x as *const ()),
        (0x1f8, pipeline::create_derived_compute as *const ()),
        (0x210, pipeline::serialize::<4> as *const ()),
        (0x298, pipeline::create_library as *const ()),
        (0x58, pipeline::create_compute as *const ()),
        (0x80, root::create as *const ()),
        (0x148, signature::create as *const ()),
        (0x1f0, pipeline::create_compute_x as *const ()),
        (0x218, pipeline::deserialize_compute as *const ()),
        (0x2b0, pipeline::create_stream as *const ()),
        (0x228, object::ignore as *const ()),
    ]
}

/// A command signature's record stride and arguments (type, then up to
/// three fields each); `None` for null.
#[cfg(windows)]
#[must_use]
pub fn command_signature(this: object::This) -> Option<(u32, Vec<[u32; 4]>)> {
    signature::layout(this).map(|(s, a)| (s, a.to_vec()))
}

pub use pipeline::pipeline_stages;
#[cfg(windows)]
pub use pipeline::{
    HostAsk, HostLayout, LayoutStage, LayoutView, LayoutWord, WordKind, host_binding_of, host_pipeline_of,
};

/// The name [`LayoutView::own`] gives the buffer of [`pair_misses_address`].
#[cfg(windows)]
pub const OWN_PAIR_MISSES: &str = "pair-meeting notes";

/// The name [`LayoutView::own`] gives the directory of title memory by address (the
/// translation's own root view `SLOT_MEMORY`), and the reason a work is skipped without
/// one.
pub const OWN_MEMORY_DIRECTORY: &str = "title memory by address (its directory)";

/// The name [`LayoutView::own`] gives the buffer where translations note pages of title
/// memory by address that had no copy (the translation's own root view `SLOT_FAULTS`).
pub const OWN_MEMORY_FAULTS: &str = "fault notes";

/// The name [`LayoutView::own`] gives the bitmap where translations note the pages they
/// store to through the directory (the translation's own root view `SLOT_WRITTEN`, with
/// `VCSTORE_DIRECTORY_STORES=1`).
pub const OWN_MEMORY_WRITTEN: &str = "pages stored to by address";

/// The name [`LayoutView::own`] gives the bitmap where translations note the pages they
/// load from through the directory (`SLOT_READ`, with `VCSTORE_DIRECTORY_STORES=1`).
pub const OWN_MEMORY_READ: &str = "pages read by address";

/// The shape of the directory of title memory by address the host keeps for
/// translated shaders (`vcs_shader::emit::SLOT_MEMORY`): its entries (one per 64 KiB
/// page of title addresses, two dwords each), the read-only bit of an entry's first
/// dword, and the dwords of the fault notes.
pub use vcs_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY, WRITTEN_WORDS, directory_stores_on};

/// The name [`LayoutView::own`] gives the heap's table of strides read by programs that
/// pick buffers from the whole view heap (the translation's own root view
/// `SLOT_STRIDES`): such a work may read any buffer view of the heap.
pub const OWN_STRIDES: &str = "the heap's table of strides";

/// The name [`LayoutView::own`] gives the same table read by programs that pick buffers
/// from descriptor tables (`SLOT_TABLE_STRIDES`).
pub const OWN_TABLE_STRIDES: &str = "the heap's table of descriptor strides";

// `vcs_desc::strides` keeps the table the translations read: the same shape.
const _: () = {
    use vcs_shader::emit as e;
    assert!(vcs_desc::strides::STRIDE_SLOTS == e::SLOT_STRIDES_COUNT);
    assert!(vcs_desc::strides::VIEW_STRIDE_BITS == e::VIEW_STRIDE_BITS);
    assert!(vcs_desc::strides::VIEW_INTEGER == e::VIEW_INTEGER);
    assert!(vcs_desc::strides::VIEW_SIGNED == e::VIEW_SIGNED);
};

/// The host address of the buffer where console wave64 programs note the meetings of
/// their two halves that ran out (the translation's own root view `SLOT_PAIR_MISSES`);
/// `None` without a host.
#[cfg(windows)]
#[must_use]
pub fn pair_misses_address() -> Option<u64> {
    pairmiss::address()
}

/// The serial a pipeline's packet carries (dword 5), which names it in a
/// list's stream; 0 for null.
#[cfg(windows)]
#[must_use]
pub fn pipeline_serial(this: object::This) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: one of our pipelines: its packet starts at offset 0x10.
    unsafe { this.cast::<u8>().add(0x10).cast::<[u32; 8]>().read()[5] }
}
