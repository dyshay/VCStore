//! Measurements of `VCStore`: probe #2 (hot constants on the card),
//! `bench probe-inplace`; the replay of a recorded run through `vcs-mem`,
//! `bench replay-trace` (CPU only); and what a guard fault, a re-arm and a
//! write-watch ask cost, `bench probe-faults` (CPU only); and how fast the
//! submission path is on synthetic frames shaped like the title's, through the real
//! parts on the card, `bench probe-submit`.
//!
//! Runs write their output under `%LOCALAPPDATA%\vcstore\runs`
//! (`probe-submit`: `%LOCALAPPDATA%\vcstore\bench`), never into the repository.

pub mod probe_faults;
pub mod probe_inplace;
#[cfg(windows)]
pub mod probe_submit;
pub mod replay_trace;
pub mod rng;
pub mod slices;
pub mod stats;
