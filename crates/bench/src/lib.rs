//! Measurements of `VCStore`: probe #2 of the design
//! (`docs/plans/2026-11-30-vcstore-design.md`), `bench probe-inplace`; and the replay of a
//! recorded run through `vcs-mem`, `bench replay-trace` (CPU only).
//!
//! Runs write their output under `%LOCALAPPDATA%\vcstore\runs`, never into
//! the repository.

pub mod probe_inplace;
pub mod replay_trace;
pub mod rng;
pub mod slices;
pub mod stats;
