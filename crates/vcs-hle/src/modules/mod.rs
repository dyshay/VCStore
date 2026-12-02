// Taken from VIctory (GPL-3.0), crates/victory-hle/src/modules/mod.rs at 3126bff1, adapted for VCStore.
//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "system"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.
//! Run `vcstore census` over your titles to see what is still missing.
//!
//! Planned areas (driven by census results, not by completeness):
//! `file` (package paths), `thread` (TLS callbacks for title threads),
//! `xaudio2`, `xstore` stubs.

#[cfg(windows)]
pub mod apu;
pub mod audio;
pub mod bink;
pub mod d3d12x;
pub mod display;
pub mod dsp;
#[cfg(windows)]
pub mod dstorage;
#[cfg(windows)]
pub mod files;
pub mod gameinput;
#[cfg(windows)]
pub mod icon;
pub mod kernel;
#[cfg(windows)]
pub mod lifecycle;
#[cfg(windows)]
pub mod media;
#[cfg(windows)]
pub mod net;
#[cfg(windows)]
pub mod offline;
pub mod rpcrt4;
pub mod speech;
#[cfg(windows)]
pub mod theme;
pub mod storage;
pub mod xasync;
pub mod xg;
#[cfg(windows)]
pub mod xaudio2;
pub mod xcurl;
pub mod xgame;
pub mod xgameruntime;
pub mod xgamesave;
pub mod xgameui;
#[cfg(windows)]
pub mod xmem;
pub mod xnetworking;
pub mod xpackage;
pub mod xstore;
pub mod xsystem;
pub mod xuser;

// Not taken from VIctory: `fidelityfx` (DLSS and FidelityFX through the GPU side, after
// milestone A; without it the title's imports bind to its own FidelityFX DLL), `xboxbvh`
// (the title's ray-tracing builder, on the GPU side's DXR; after milestone A) and
// `xg_oracle` (a test bench that needs a console library we do not ship).

use crate::HleModule;

/// Logs `network blocked: <api>` the first time `api` refuses to reach the
/// network, with the first destination it was asked for (never a payload);
/// later refusals by the same entry point go to the debug level. A
/// destination equal to the PC's own name prints as `<pc>`.
///
/// The title runs offline: there is no switch that lets it out (nothing in
/// this project needs the network), and every entry point that could reach
/// it fails as on a machine without one.
pub(crate) fn network_blocked(api: &'static str, destination: &str) {
    use std::sync::Mutex;
    let own = ["COMPUTERNAME", "USERDOMAIN"]
        .iter()
        .filter_map(|name| std::env::var(name).ok())
        .any(|name| !name.is_empty() && name.eq_ignore_ascii_case(destination));
    let destination = if own { "<pc>" } else { destination };
    static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&api) {
        tracing::debug!(%destination, "network blocked: {api}");
    } else {
        seen.push(api);
        tracing::info!(%destination, "network blocked: {api}");
    }
}

pub(crate) fn all() -> Vec<HleModule> {
    let mut all = vec![
        kernel::module(),
        xgameruntime::module(),
        gameinput::module(),
        d3d12x::module(),
        audio::module(),
        dsp::module(),
        xg::module(),
    ];
    #[cfg(windows)]
    all.push(apu::module());
    #[cfg(windows)]
    all.push(media::module());
    #[cfg(windows)]
    all.push(media::readers());
    #[cfg(windows)]
    all.push(xaudio2::module());
    all.push(xcurl::module());
    #[cfg(windows)]
    all.push(dstorage::module());
    #[cfg(windows)]
    all.push(files::module());
    #[cfg(windows)]
    all.push(lifecycle::module());
    #[cfg(windows)]
    all.push(net::module());
    #[cfg(windows)]
    all.extend(offline::modules());
    all.push(rpcrt4::module());
    #[cfg(windows)]
    all.push(xmem::module());
    #[cfg(windows)]
    all.push(xsystem::module());
    all
}
