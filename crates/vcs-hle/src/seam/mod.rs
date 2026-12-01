//! Where the HLE meets the crates VCStore writes new.
//!
//! New code for VCStore. `VIctory`'s HLE called its GPU crate by about 105 paths
//! (`docs/import-map.md`); VCStore has no such crate. Each path became one of these seams:
//!
//! | Seam | Who provides it | What it stands for |
//! |---|---|---|
//! | [`mem`] | `vcs-mem` ([`vcs_mem::Mem`]) | every change the HLE makes to title memory: allocations, mappings, protections, kernel writes |
//! | [`gpu`] | the work graph (`vcs-graph`) | device creation, root signatures, shader and pipeline caches, frames, the host GPU's failure |
//! | [`desc`] | `vcs-desc` | hardware descriptors the HLE hands the title (XG's texture view descriptor) |
//! | [`bench`] | `bench` | timeline spans and in-run A/B switches |
//! | [`ui`] | the host's window and F1 menu | whether the settings menu has the keyboard and the pad |
//! | [`title_ui`] | a title profile (outside the repository) | what the title's own screens show (map, menus, vehicles) |
//! | [`host`] | the host process | which processors the process and its helper threads run on |
//!
//! A seam the host has not filled does nothing, or answers as if no feature were there,
//! so the HLE runs and its tests pass on the CPU alone.

pub mod bench;
pub mod desc;
pub mod gpu;
pub mod host;
pub mod mem;
pub mod title_ui;
pub mod ui;
