//! `bench <command>`: the measurements of `VCStore`.

use std::process::ExitCode;

const USAGE: &str = "\
usage: bench probe-inplace [--warp] [--draws N] [--region-mb M] [--rewrite-pct K]
                           [--frames F] [--warmup W] [--seed S]
                           [--variants a-map,a-view,a-addr,b-copy,c-gpu-upload] [--out DIR]
  Measures the card reading CPU-written constants in place against a copy
  per submission (design, probe #2). Defaults: 6000 draws, 128 MB, 5 %,
  300 frames after 30. --warp: a short run on WARP (CI-style check).
  Output: %LOCALAPPDATA%\\vcstore\\runs\\probe-inplace-<time>\\";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) != Some("probe-inplace") {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let options = match bench::probe_inplace::Options::parse(&args[1..]) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("bench probe-inplace: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match bench::probe_inplace::run(&options) {
        Ok(report) => {
            println!("{}", report.text);
            println!("run folder: {}", report.dir.display());
            if report.outcomes.iter().any(|o| o.status == "ok") { ExitCode::SUCCESS } else { ExitCode::FAILURE }
        }
        Err(e) => {
            eprintln!("bench probe-inplace: {e}");
            ExitCode::FAILURE
        }
    }
}
