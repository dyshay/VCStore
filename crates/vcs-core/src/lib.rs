// Taken from VIctory (GPL-3.0), crates/victory-core/src/lib.rs at 3126bff1, adapted for VCStore.
//! Shared plumbing for every VCStore crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`pad`]: the keys of the keyboard's stand-in gamepad.

pub mod config;
pub mod logging;
pub mod pad;
pub mod policy;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
