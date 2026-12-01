//! Measurements of `VCStore`: probe #2 (hot constants on the card),
//! `bench probe-inplace`; the replay of a recorded run through `vcs-mem`,
//! `bench replay-trace` (CPU only); and what a guard fault, a re-arm and a
//! write-watch ask cost, `bench probe-faults` (CPU only).
//!
//! Runs write their output under `%LOCALAPPDATA%\vcstore\runs`, never into
//! the repository.

pub mod probe_faults;
pub mod probe_inplace;
pub mod replay_trace;
pub mod rng;
pub mod slices;
pub mod stats;
