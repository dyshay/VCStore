//! `desc`: the console's descriptors, which live in title memory, on the host's
//! shader-visible view heap.
//!
//! New code; `VIctory`'s descriptor heaps (`descriptor.rs`, `descriptor/host.rs`) are a
//! reference for behaviour and figures only.
//!
//! - [`decode`]: a slot's words to a host-neutral description (buffer, image, sampler),
//!   checked. Tests build descriptors from the documented layout.
//! - [`encode`]: the inverse, from the API's terms: a resource and a view of it (or a
//!   sampler description) to the card's words, as the device and the texture layout
//!   library write them into title memory.
//! - [`formats`]: host (DXGI) formats to the card's format numbers and back.
//! - [`check`]: whether a host view is one D3D12 takes, before it is made (a refused
//!   view removes the device under the debug layer).
//! - [`views`]: decoded words to the host view that reads the same bytes (format,
//!   dimension, ranges, component mapping), and samplers to the host's.
//! - [`interp`]: what `desc` needs from `mem` for the "Interpreted" class: the ranges
//!   written since the last submission, and a read that fails instead of faulting.
//! - [`heap`]: the visible heap's regions (direct, ring, null), the check at submission,
//!   tables in place or in the ring, reuse within three frames, lifetime by fence, the
//!   full-ring stall.
//! - [`cache`]: host views made once per content (words, generation, usage) in a staging
//!   heap, evicted least recently used first, never while in use this frame.
//! - [`ring`]: the ring's runs, freed in order by fence.
//! - [`samplers`]: the title's samplers on the host's sampler heap (2,048): a direct
//!   region, a guard, and tables by content; "ran out" is said, never aliased.
//! - [`strides`]: the heap's table of strides by slot, for shaders that pick buffer views
//!   by an index they compute.
//! - [`host`]: the one trait behind which D3D12 sits ([`host::Host`]), and a fake.
//! - [`d3d12`] (Windows): the heaps on a device and the probe of the view limit.
//!
//! # The view limit
//!
//! The resource side asks for the host's heaps once, at start, before any translation
//! ([`ProbedLimit`]; `vcs-res`'s `seam::Descriptors::probe_view_limit`, which returns
//! [`HostHeaps`]). They enter the translation key, and translated shaders clamp to them:
//! an index into the view heap past its end reads the null slot, and an index a program
//! computes into a whole heap reads at most the guard right after its direct region
//! ([`Layout::guard`], [`SamplerLayout::guard`]), never the tables past it.
//!
//! # What the core must call
//!
//! - At start: probe ([`d3d12::probe_view_limit`]), choose the layouts, give them to
//!   `vcs-res`'s `Descriptors` seam.
//! - Per submission: [`DescHeap::check_at_submission`] and
//!   [`SamplerHeap::check_at_submission`], then tables; [`DescHeap::retire`] and
//!   [`SamplerHeap::retire`] as fences pass.
//! - When a resource is placed again at an address the title's views name: bump the
//!   generation [`Host::generation`] gives for it, then [`DescHeap::resource_moved`].
//!
//! # Left for later
//!
//! - **Content dedup** is cut from milestone A by the design; [`cache`] is here because
//!   staging views must live somewhere, and keying them by content costs nothing more.

pub mod cache;
pub mod census;
pub mod check;
pub mod decode;
pub mod encode;
pub mod formats;
pub mod heap;
pub mod host;
pub mod interp;
pub mod ring;
pub mod samplers;
pub mod strides;
pub mod views;

#[cfg(windows)]
pub mod d3d12;

pub use cache::{CacheCounters, CacheError, ViewCache, ViewKey};
pub use decode::{BufferView, Dim, ImageView, Invalid, Sampler, Sel, View, buffer_address, decode_view};
pub use encode::{
    BufferRange, EncodeError, ResDim, Resource, SamplerDesc, SamplerDescX, Shape, ViewDesc,
};
pub use heap::{
    Bound, CheckReport, Counters, DescError, DescHeap, HeapId, Layout, LayoutError, TitleHeap,
};
pub use host::{FakeHost, Host, HostSlot, MakeError, Staged, Usage};
pub use interp::{FakeTitle, Interpreted};
pub use ring::{Fence, Ring, RingError, RunId};
pub use samplers::{
    HOST_SAMPLERS, HeldTable, SamplerCounters, SamplerError, SamplerHeap, SamplerLayout, TitleSamplerHeap,
};

/// The host's heaps as translations depend on them: the view heap's layout (its size,
/// hence its null slot, and its direct region) and the sampler heap's direct region.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostHeaps {
    /// The view heap.
    pub views: Layout,
    /// The sampler heap.
    pub samplers: SamplerLayout,
}

impl HostHeaps {
    /// The default layouts over a probed view limit.
    ///
    /// # Errors
    /// If the limit leaves no room for the default direct region and a ring.
    pub fn over(limit: ViewLimit) -> Result<Self, LayoutError> {
        Ok(Self {
            views: Layout::with_own(limit.views, Layout::DIRECT_DEFAULT, Layout::OWN_DEFAULT)?,
            samplers: SamplerLayout::default(),
        })
    }

    /// What translated shaders clamp to: `[null slot, view guard, sampler guard]`.
    #[must_use]
    pub const fn clamps(&self) -> [u32; 3] {
        [
            self.views.null_slot(),
            self.views.guard(),
            self.samplers.guard(),
        ]
    }
}

use std::sync::OnceLock;

/// The host's shader-visible view heap size; its last slot is the null slot.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ViewLimit {
    /// Views in the heap.
    pub views: u32,
}

impl ViewLimit {
    /// The slot translated shaders read for any view index at or past it.
    #[must_use]
    pub const fn null_slot(self) -> u32 {
        self.views - 1
    }
}

/// The view limit, probed once per process.
pub struct ProbedLimit(OnceLock<ViewLimit>);

impl ProbedLimit {
    /// Not probed yet.
    #[must_use]
    pub const fn new() -> Self {
        Self(OnceLock::new())
    }

    /// The limit, probing it with `probe` on the first call only.
    pub fn get_or_probe(&self, probe: impl FnOnce() -> ViewLimit) -> ViewLimit {
        *self.0.get_or_init(probe)
    }

    /// The limit, if probed.
    #[must_use]
    pub fn get(&self) -> Option<ViewLimit> {
        self.0.get().copied()
    }
}

impl Default for ProbedLimit {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_is_probed_once() {
        let limit = ProbedLimit::new();
        assert_eq!(limit.get(), None);
        let mut calls = 0;
        let a = limit.get_or_probe(|| {
            calls += 1;
            ViewLimit { views: 1_000_000 }
        });
        let b = limit.get_or_probe(|| ViewLimit { views: 5 });
        assert_eq!(
            (a, b, calls),
            (
                ViewLimit { views: 1_000_000 },
                ViewLimit { views: 1_000_000 },
                1
            )
        );
        assert_eq!(a.null_slot(), 999_999);
    }
}
