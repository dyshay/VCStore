//! `bench <command>`: the measurements of `VCStore`.

use std::process::ExitCode;

const USAGE: &str = "\
usage: bench probe-inplace [--warp] [--draws N] [--region-mb M] [--rewrite-pct K]
                           [--frames F] [--warmup W] [--seed S]
                           [--variants a-map,a-view,a-addr,b-copy,c-gpu-upload] [--out DIR]
  Measures the card reading CPU-written constants in place against a copy
  per submission (design, probe #2). Defaults: 6000 draws, 128 MB, 5 %,
  300 frames after 30. --warp: a short run on WARP (CI-style check).
  Output: %LOCALAPPDATA%\\vcstore\\runs\\probe-inplace-<time>\\
       bench replay-trace [TRACE] [--side FILE | --no-side] [--first N]
                          [--quiet-epochs E] [--limit R] [--progress R]
                          [--before | --no-interpreted --no-lazy-s --no-keep-hot]
  Replays a recorded memory trace (TRACE, else %VCSTORE_TRACE%) through
  ClassMem and the always-copy oracle, on the CPU, and prints what each
  copied, landed and watched, and the first N differences (default 20).
  --before turns off what the 2026-12-01 follow-up added (interpreted
  copied when changed, S left on the card, hot kept hot); --no-* one each.
  The side file defaults to TRACE with `x` appended. The output holds
  addresses: keep it out of the repository.
       bench probe-faults [--samples N] [--no-4gb] [--quick]
  What one guard fault (vcs-mem's Windows guards and fault handler), one
  re-arm, one write-watch ask and one copy cost on this PC, in µs: median,
  p90, p99, max. CPU only. Defaults: 20000 samples a case; write-watch over
  64 MB, 512 MB and 4 GB.
       bench probe-submit [--preset light|town|outdoor] [--mem copy|classes]
                          [--frames F] [--warmup W] [--workers N] [--out DIR] [--all]
                          [--draws N] [--dispatches N] [--lists N] [--compute-queues N]
                          [--uploads N] [--in-flight N] [--target WxH] [--card lean|ram] [--coalesce]
  The submission path on synthetic frames shaped like the title's: list calls,
  decoding, the work graph's workers and submitting thread, the Direct3D 12
  back end on the card and mem (always copy, or the classes with the Windows
  guards). Per frame: median, p90, p99 of each thread's busy time, translation,
  ExecuteCommandLists, mem staging and landing, the card's busy and idle time,
  counts. Defaults: outdoor, copy, 600 frames after 120. --all: every preset
  with both mems, one child process each, with the other options given on
  top of each preset (not --preset or --mem); fails if any child fails, and
  all.tsv holds only the rows of this sweep's children that succeeded.
  Uses the card: run it alone.
  Output: %LOCALAPPDATA%\\vcstore\\bench\\probe-submit-<preset>-<mem>-<time>\\";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("probe-faults") {
        return probe_faults(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("probe-submit") {
        return probe_submit(&args[1..]);
    }
    if args.first().map(String::as_str) == Some("replay-trace") {
        return replay_trace(&args[1..]);
    }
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

fn replay_trace(args: &[String]) -> ExitCode {
    let options = match bench::replay_trace::Options::parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("bench replay-trace: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match bench::replay_trace::run(&options) {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bench replay-trace: {e}");
            ExitCode::FAILURE
        }
    }
}

fn probe_faults(args: &[String]) -> ExitCode {
    let options = match bench::probe_faults::Options::parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("bench probe-faults: {e}
{USAGE}");
            return ExitCode::from(2);
        }
    };
    match bench::probe_faults::run(&options) {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bench probe-faults: {e}");
            ExitCode::FAILURE
        }
    }
}

fn probe_submit(args: &[String]) -> ExitCode {
    // What the parts log at warning level and above (refusals, errors) goes to stderr.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new("warn"))
        .with_writer(std::io::stderr)
        .try_init();
    let options = match bench::probe_submit::Options::parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("bench probe-submit: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let result = if options.all {
        bench::probe_submit::run_all(&options)
    } else {
        bench::probe_submit::run(&options).map(|o| format!("{}run folder: {}", o.text, o.dir.display()))
    };
    match result {
        Ok(text) => {
            println!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bench probe-submit: {e}");
            ExitCode::FAILURE
        }
    }
}
