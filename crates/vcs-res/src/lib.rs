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
mod format;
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
