//! `vcstore`: the program that runs a title on the parts of `VCStore`.
//!
//! New code (the parts taken from `VIctory`'s `victory run` are in [`title`] and say so).
//!
//! ```text
//! vcstore run [options] <the title's executable, or its folder> [-- <title arguments>]
//! vcstore --version
//! ```
//!
//! `vcstore run` loads the title (`vcs-loader`), installs every seam of the HLE and of the
//! resource side with the parts that exist ([`core`]), starts the work graph and the
//! Direct3D 12 back end, and runs the title's main thread until it ends or its window is
//! closed. The title's own window is the run's only one: the swap chain presents into it
//! ([`window`]). Each run logs to a folder of its own,
//! `%LOCALAPPDATA%\vcstore\runs\<date-time>` (or `VCSTORE_HOME\runs`), never inside the
//! repository ([`runfolder`]).
//!
//! The command translator (`gpu-front`) plugs in at one place, [`plug`].

#[cfg(windows)]
mod capture;
mod cli;
#[cfg(windows)]
mod core;
#[cfg(windows)]
mod desc_gate;
#[cfg(windows)]
mod desc_time;
#[cfg(windows)]
mod descs;
#[cfg(windows)]
mod plug;
mod runfolder;
#[cfg(windows)]
mod stores;
#[cfg(windows)]
mod title;
mod waits;
#[cfg(windows)]
mod window;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match cli::parse(&args) {
        Ok(cli::Command::Version) => {
            println!("vcstore {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(cli::Command::Help) => {
            print!("{}", cli::USAGE);
            ExitCode::SUCCESS
        }
        Ok(cli::Command::Run(run)) => run_title(&run),
        Err(e) => {
            eprintln!("vcstore: {e}\n\n{}", cli::USAGE);
            ExitCode::from(2)
        }
    }
}

fn run_title(run: &cli::Run) -> ExitCode {
    let folder = match runfolder::RunFolder::make(&std::env::args().collect::<Vec<_>>()) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("vcstore: no run folder: {e:#}");
            return ExitCode::from(1);
        }
    };
    // SAFETY: no other thread runs yet; the logger reads it once, just below.
    unsafe { std::env::set_var("VCSTORE_LOG_FILE", folder.log()) };
    // The title runs offline (`vcs_hle::modules::net` and `offline`); this
    // also keeps any `dbghelp` in the process from fetching symbols.
    // SAFETY: no other thread runs yet.
    #[cfg(windows)]
    let symbol_paths = unsafe { vcs_hle::modules::offline::local_symbol_paths_only() };
    vcs_core::logging::init("info");
    tracing::info!(folder = %folder.path().display(), "vcstore {}: run folder", env!("CARGO_PKG_VERSION"));
    #[cfg(windows)]
    if !symbol_paths.is_empty() {
        tracing::info!(variables = ?symbol_paths, "network blocked: symbol servers in the symbol path");
    }
    let result = start(run, &folder);
    let code = match &result {
        Ok(code) => {
            tracing::info!("title exited with {code}");
            ExitCode::from((*code & 0xff) as u8)
        }
        Err(e) => {
            tracing::error!("vcstore run: {e:#}");
            eprintln!("vcstore: {e:#}");
            ExitCode::from(1)
        }
    };
    folder.finish(&result.map_err(|e| format!("{e:#}")));
    // The log thread writes what is queued before the process ends.
    std::thread::sleep(std::time::Duration::from_millis(200));
    code
}

#[cfg(windows)]
fn start(run: &cli::Run, folder: &runfolder::RunFolder) -> anyhow::Result<u32> {
    core::run(run, folder)
}

#[cfg(not(windows))]
fn start(_: &cli::Run, _: &runfolder::RunFolder) -> anyhow::Result<u32> {
    anyhow::bail!("vcstore runs titles on Windows only")
}
