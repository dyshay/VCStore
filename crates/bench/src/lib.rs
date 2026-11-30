//! Measurements of `VCStore`. For now: probe #2 of the design
//! (`docs/plans/2026-11-30-vcstore-design.md`), `bench probe-inplace`.
//!
//! Runs write their output under `%LOCALAPPDATA%\vcstore\runs`, never into
//! the repository.

pub mod probe_inplace;
pub mod rng;
pub mod slices;
pub mod stats;
