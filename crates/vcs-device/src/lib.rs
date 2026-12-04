//! `vcs-device`: the console's Direct3D device layer, the part of `gpu-front` the title
//! holds.
//!
//! New code for `VCStore`. Object layouts, interface ids and the places of methods in the
//! console's tables follow `VIctory` (`crates/victory-gpu/src` at 3126bff1, GPL-3.0), as
//! each module says, checked against the console's interface; the methods are new.
//!
//! - [`device`]: the device and the HLE's GPU side that hands it out.
//! - [`dxgi`]: the DXGI device, adapter and output the device hands out.
//! - [`queue`], [`list`], [`fence`]: submissions, command lists (their calls appended to
//!   `gpu-front`'s stream), fences whose values live in title memory.
//! - [`heap`], [`resource`]: descriptor heaps and descriptor calls; heaps and resources.
//! - [`query`]: query heaps; resolves as the list's own writes.
//! - [`page_pool`]: page pools and the queues' page-mapping copies from them.
//! - [`frame`]: the console's frame pacing (interval, origin, tokens).
//! - [`front`]: the queue calls as frames for the core (`vcs_graph::Front`).
//! - [`registry`]: what the front asks the layer when it decodes a list.
//! - [`rootsig`]: the unordered-access ranges of the title's root signatures' tables.
//! - [`memory`]: memory taken from the title's allocator, with the console's memory
//!   types (`mem`'s class hints).
//!
//! # What is not there yet
//!
//! Views and samplers are the card's own words (`vcs-desc`'s encoder), but unordered-access
//! counters are not carried; descriptor tables name only the unordered-access views of
//! depth buffers with companions ([`registry`]);
//! texture sizes are estimates; query results are stand-ins ([`query`]); predication,
//! texture copies and bundles are not carried; page-mapping copies are made when called,
//! not at their place on the queue ([`page_pool`]). Each method not written logs its table
//! offset once.

// The methods are reached from the tables of objects the title holds and take the title's
// pointers as the console defines them: they check what may be null and trust the rest, as
// the console does. Marking them `unsafe` would change nothing for their only caller.
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::must_use_candidate)]
// Tests call the methods as the title does: through raw pointers to their own locals.
#![cfg_attr(test, allow(clippy::borrow_as_ptr, clippy::cast_ptr_alignment, clippy::items_after_statements))]

pub mod front;
pub mod timing;
pub mod registry;
pub mod rootsig;

#[cfg(windows)]
pub mod device;
#[cfg(windows)]
pub mod dxgi;
#[cfg(windows)]
pub mod fence;
#[cfg(windows)]
pub mod frame;
#[cfg(windows)]
pub mod heap;
#[cfg(windows)]
pub mod list;
#[cfg(windows)]
pub mod memory;
#[cfg(windows)]
pub mod page_pool;
#[cfg(windows)]
pub mod query;
#[cfg(windows)]
pub mod queue;
#[cfg(windows)]
pub mod resource;

use std::sync::{Arc, OnceLock};

pub use front::StreamFront;
pub use registry::Registry;

/// The layer's shared parts.
pub struct Layer {
    pub front: Arc<StreamFront>,
    pub registry: Arc<Registry>,
}

static LAYER: OnceLock<Layer> = OnceLock::new();

/// Sets the layer's front, once, before the title makes its device: `complete_at_once`
/// when no back end runs the frames. False if it was set already.
pub fn init(complete_at_once: bool) -> bool {
    LAYER
        .set(Layer {
            front: Arc::new(StreamFront::new(complete_at_once)),
            registry: Arc::new(Registry::new()),
        })
        .is_ok()
}

/// The layer (one that completes at once if [`init`] was not called: tests).
pub fn layer() -> &'static Layer {
    LAYER.get_or_init(|| Layer {
        front: Arc::new(StreamFront::new(true)),
        registry: Arc::new(Registry::new()),
    })
}

/// The HLE's GPU side.
#[cfg(windows)]
pub static DEVICE_LAYER: device::DeviceLayer = device::DeviceLayer;
