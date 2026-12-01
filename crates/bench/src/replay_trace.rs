//! `bench replay-trace`: a recorded run of the title, through `vcs-mem`'s class mechanisms
//! (`ClassMem`) and through the "always copy" oracle, side by side.
//!
//! CPU only: nothing runs on the card and the title is not started; the input is a trace
//! a recorder wrote (`memtrace.vcsmem`, and its side file `memtrace.vcsmemx` when it is
//! beside it). Both `mem`s run on version sides (`vcs_mem::versions`): no byte is kept or
//! copied, only which write put each range's bytes there, so a run whose copies add up to
//! terabytes replays in a few gigabytes at most. The file is read as a stream.
//!
//! What it prints holds addresses (the first differences); keep it out of the repository.
//! Aggregate figures only go into `docs/`.

use std::fmt::Write as _;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

use vcs_mem::class::Cause;
use vcs_mem::side::{SideReader, WithSide};
use vcs_mem::trace::{Record, TraceError, TraceReader};
use vcs_mem::{
    Checks, Class, ClassCounters, Config, Mem, ReplayReport, VersionAlwaysCopy, VersionClassMem,
    replay_with,
};
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows::Win32::System::Threading::GetCurrentProcess;

/// The environment variable that names the trace when no path is given.
pub const TRACE_ENV: &str = "VCSTORE_TRACE";

/// What to replay, and how.
#[derive(Clone, Debug)]
pub struct Options {
    /// The trace (`.vcsmem`).
    pub trace: PathBuf,
    /// The side file; by default the trace's path with `x` appended, if it exists.
    pub side: Option<PathBuf>,
    /// How many differences to print.
    pub first: usize,
    /// `ClassMem`'s settings (`--quiet-epochs`; `--before` and the `--no-*` options turn
    /// the follow-up mechanisms off, to measure against them).
    pub config: Config,
    /// Stop after this many records.
    pub limit: Option<usize>,
    /// Print progress every this many records (0: never).
    pub progress: usize,
}

impl Options {
    /// From the arguments after the subcommand.
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut trace: Option<PathBuf> = None;
        let mut side: Option<Option<PathBuf>> = None;
        let mut first = 20;
        let mut config = Config::default();
        let mut limit = None;
        let mut progress = 1_000_000;
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut value = |name: &str| {
                it.next()
                    .cloned()
                    .ok_or_else(|| format!("{name} needs a value"))
            };
            let number = |name: &str, v: String| {
                v.parse::<u64>()
                    .map_err(|_| format!("{name}: not a number: {v}"))
            };
            match a.as_str() {
                "--side" => side = Some(Some(PathBuf::from(value("--side")?))),
                "--no-side" => side = Some(None),
                "--first" => first = number("--first", value("--first")?)? as usize,
                "--quiet-epochs" => {
                    config.quiet_epochs = number("--quiet-epochs", value("--quiet-epochs")?)?;
                }
                "--before" => {
                    config = Config {
                        quiet_epochs: config.quiet_epochs,
                        ..Config::BEFORE
                    };
                }
                "--no-interpreted" => config.interpreted_changed_only = false,
                "--no-lazy-s" => config.lazy_s = false,
                "--no-keep-hot" => config.keep_hot = false,
                "--limit" => limit = Some(number("--limit", value("--limit")?)? as usize),
                "--progress" => progress = number("--progress", value("--progress")?)? as usize,
                s if s.starts_with("--") => return Err(format!("unknown option {s}")),
                s if trace.is_none() => trace = Some(PathBuf::from(s)),
                s => return Err(format!("one trace only: {s}")),
            }
        }
        let trace = match trace {
            Some(t) => t,
            None => std::env::var_os(TRACE_ENV)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .ok_or_else(|| format!("no trace given and {TRACE_ENV} is not set"))?,
        };
        let side = side.unwrap_or_else(|| {
            let mut name = trace.clone().into_os_string();
            name.push("x");
            let p = PathBuf::from(name);
            p.is_file().then_some(p)
        });
        Ok(Self {
            trace,
            side,
            first,
            config,
            limit,
            progress,
        })
    }
}

/// The process's peak working set and peak commit, in bytes.
fn peaks() -> (u64, u64) {
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process; the structure's size is given.
    match unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &raw mut c, c.cb) } {
        Ok(()) => (c.PeakWorkingSetSize as u64, c.PeakPagefileUsage as u64),
        Err(_) => (0, 0),
    }
}

fn gb(bytes: u64) -> String {
    format!("{:.2} GB", bytes as f64 / 1e9)
}

fn mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1e6)
}

const CLASS_NAMES: [(Class, &str); 6] = [
    (Class::G, "G (card only)"),
    (Class::HotCtoG, "C→G hot"),
    (Class::ColdCtoG, "C→G cold"),
    (Class::GtoC, "G→C"),
    (Class::Interpreted, "interpreted"),
    (Class::S, "S"),
];

/// The per-class table: what each `mem` moved, by the classes each one kept.
fn class_table(out: &mut String, classed: &ClassCounters, oracle: &ClassCounters) {
    let _ = writeln!(
        out,
        "| Class | ClassMem: in class at end | copied up | landed | watched | faults | always copy: copied up | landed |"
    );
    let _ = writeln!(out, "|---|---|---|---|---|---|---|---|");
    let mut total = [0u64; 7];
    for (class, name) in CLASS_NAMES {
        let c = classed.get(class);
        let o = oracle.get(class);
        let row = [
            c.bytes,
            c.bytes_in,
            c.bytes_out,
            c.watched,
            c.faults,
            o.bytes_in,
            o.bytes_out,
        ];
        for (t, v) in total.iter_mut().zip(row) {
            *t += v;
        }
        let _ = writeln!(
            out,
            "| {name} | {} | {} | {} | {} | {} | {} | {} |",
            mb(c.bytes),
            gb(c.bytes_in),
            gb(c.bytes_out),
            gb(c.watched),
            c.faults,
            gb(o.bytes_in),
            gb(o.bytes_out)
        );
    }
    let _ = writeln!(
        out,
        "| **total** | {} | {} | {} | {} | {} | {} | {} |",
        mb(total[0]),
        gb(total[1]),
        gb(total[2]),
        gb(total[3]),
        total[4],
        gb(total[5]),
        gb(total[6])
    );
}

/// Replays the trace and returns the report's text.
pub fn run(o: &Options) -> Result<String, String> {
    let open = |p: &Path| {
        File::open(p)
            .map(|f| BufReader::with_capacity(8 << 20, f))
            .map_err(|e| format!("{}: {e}", p.display()))
    };
    let main = TraceReader::new(open(&o.trace)?).map_err(|e| format!("{e}"))?;
    let version = main.version();
    let side = match &o.side {
        Some(p) => Some(SideReader::new(open(p)?).map_err(|e| format!("side file: {e}"))?),
        None => None,
    };
    let mut merged = WithSide::new(main, side);
    let started = Instant::now();
    let mut classed = VersionClassMem::versions(o.config);
    let mut oracle = VersionAlwaysCopy::versions();
    let limit = o.limit.unwrap_or(usize::MAX);
    let progress = o.progress;
    let mut seen = 0usize;
    let mut last_nanos = 0u64;
    let records = merged
        .by_ref()
        .take(limit)
        .inspect(|r: &Result<Record, TraceError>| {
            seen += 1;
            if let Ok(r) = r {
                last_nanos = r.nanos;
            }
            if progress != 0 && seen.is_multiple_of(progress) {
                let (ws, _) = peaks();
                eprintln!(
                    "replay-trace: {seen} records, {:.0} s, peak working set {}",
                    started.elapsed().as_secs_f64(),
                    gb(ws)
                );
            }
        });
    let report: ReplayReport = replay_with(
        records,
        &mut classed,
        &mut oracle,
        Checks {
            retired_writes: true,
            ..Checks::default()
        },
    )
    .map_err(|e| format!("trace: {e}"))?;
    merged.finish();
    let secs = started.elapsed().as_secs_f64();
    let (peak_ws, peak_commit) = peaks();

    let mut out = String::new();
    let _ = writeln!(out, "# replay-trace\n");
    let _ = writeln!(
        out,
        "trace version {version}, {} records ({} submissions) in {secs:.0} s; peak working set {}, peak commit {}",
        report.records,
        report.submissions,
        gb(peak_ws),
        gb(peak_commit)
    );
    let _ = writeln!(out, "trace time covered: {:.1} s", last_nanos as f64 / 1e9);
    let _ = writeln!(out, "ClassMem settings: {:?}", o.config);
    let (t_pieces, c_pieces) = classed.title().pieces();
    let _ = writeln!(
        out,
        "version ranges held at the end (ClassMem): title {t_pieces}, card {c_pieces}"
    );
    let _ = writeln!(out, "\n## Comparison\n");
    let _ = writeln!(
        out,
        "compared {} (card reads per submission, CPU reads and settles, retired writes); \
         racing CPU reads not compared {}; CPU writes over a card write in flight {} ({} not replayed); \
         refused alike {}; differences {}",
        report.compared,
        report.racing_reads,
        report.racing_writes,
        mb(report.racing_write_bytes),
        report.refused_alike,
        report.divergent
    );
    let _ = writeln!(
        out,
        "\nrefused alike, by record and error: {}\n",
        report
            .refused_kinds
            .iter()
            .map(|(k, n)| format!("{k} {n}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for d in report.divergences.iter().take(o.first) {
        let _ = writeln!(out, "- record {}: {}", d.record, d.what);
    }

    let m = classed.stats();
    let c = oracle.stats();
    let _ = writeln!(out, "\n## Totals\n");
    let _ = writeln!(out, "| | ClassMem | always copy |\n|---|---|---|");
    let _ = writeln!(
        out,
        "| bytes copied up | {} | {} |",
        gb(m.bytes_in),
        gb(c.bytes_in)
    );
    let _ = writeln!(
        out,
        "| bytes landed | {} | {} |",
        gb(m.bytes_out),
        gb(c.bytes_out)
    );
    let _ = writeln!(
        out,
        "| kept on the card (write in flight) | {} | {} |",
        gb(m.kept_on_card),
        gb(c.kept_on_card)
    );
    let _ = writeln!(
        out,
        "| unlandable (no view) | {} | {} |",
        gb(m.unlandable),
        gb(c.unlandable)
    );
    let _ = writeln!(
        out,
        "| dropped by kernel writes | {} | {} |",
        gb(m.dropped_by_kernel),
        gb(c.dropped_by_kernel)
    );
    let _ = writeln!(out, "| bytes watched | {} | 0 |", gb(m.watched()));
    let _ = writeln!(out, "| faults | {} | 0 |", m.faults);
    let _ = writeln!(
        out,
        "| kernel writes | {} | {} |",
        m.kernel_writes, c.kernel_writes
    );
    let _ = writeln!(
        out,
        "\nClassMem mechanisms: write-watch asks {} ({}), guarded {}, armed {} (caught by the last ask {}), cold reopened {}, kernel writes into guards {}, unnamed card writes {}, left on the card {} (S {}), landed on a fault {}, staging peak {} submissions",
        m.watch_asks,
        gb(m.watch_asked_bytes),
        gb(m.guarded_bytes),
        m.armed,
        m.armed_caught,
        m.reopened,
        m.kernel_refused,
        gb(m.unnamed_bytes),
        gb(m.left_on_card),
        gb(m.left_on_card_s),
        gb(m.landed_on_fault),
        m.staged_peak_subs
    );

    let _ = writeln!(out, "\n## Per class\n");
    class_table(&mut out, &classed.counters(), &oracle.counters());

    let transitions = classed.ranges().transitions();
    let first_seen = transitions.iter().filter(|t| t.from.is_none()).count();
    let changes = transitions.len() - first_seen;
    let mut by_cause: Vec<(Cause, usize)> = Vec::new();
    for t in transitions.iter().filter(|t| t.from.is_some()) {
        match by_cause.iter_mut().find(|(c, _)| *c == t.cause) {
            Some((_, n)) => *n += 1,
            None => by_cause.push((t.cause, 1)),
        }
    }
    by_cause.sort_by_key(|c| std::cmp::Reverse(c.1));
    let mut by_pair: Vec<((Class, Class), usize)> = Vec::new();
    for t in transitions {
        if let Some(from) = t.from {
            match by_pair.iter_mut().find(|(p, _)| *p == (from, t.to)) {
                Some((_, n)) => *n += 1,
                None => by_pair.push(((from, t.to), 1)),
            }
        }
    }
    by_pair.sort_by_key(|p| std::cmp::Reverse(p.1));
    let _ = writeln!(
        out,
        "\n## Class transitions (ClassMem)\n\n{changes} changes of class (and {first_seen} first classings); at most {} in one epoch",
        classed.ranges().peak_per_epoch()
    );
    let _ = writeln!(
        out,
        "\nby cause: {}",
        by_cause
            .iter()
            .map(|(c, n)| format!("{c:?} {n}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let _ = writeln!(
        out,
        "\nmost frequent: {}",
        by_pair
            .iter()
            .take(10)
            .map(|((f, t), n)| format!("{f:?}→{t:?} {n}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let refused = classed.ranges().book().refused();
    let _ = writeln!(
        out,
        "\nrefused by the rules: {refused}; held back by keeping hot ranges hot: {}",
        classed.ranges().kept_hot()
    );

    let _ = writeln!(out, "\n## Side file\n");
    match &o.side {
        Some(_) => {
            let _ = writeln!(out, "{}", merged.summary());
        }
        None => {
            let _ = writeln!(out, "none");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn options_parse() {
        let o = Options::parse(&args(&[
            "t.vcsmem",
            "--no-side",
            "--first",
            "5",
            "--quiet-epochs",
            "8",
            "--limit",
            "100",
        ]))
        .unwrap();
        assert_eq!(o.trace, PathBuf::from("t.vcsmem"));
        assert_eq!(
            (o.side, o.first, o.config.quiet_epochs, o.limit),
            (None, 5, 8, Some(100))
        );
        assert_eq!(o.config, Config::quiet(8));
        let o = Options::parse(&args(&["t", "--quiet-epochs", "16", "--before"])).unwrap();
        assert_eq!(
            o.config,
            Config {
                quiet_epochs: 16,
                ..Config::BEFORE
            }
        );
        let o = Options::parse(&args(&["t", "--no-lazy-s"])).unwrap();
        assert!(!o.config.lazy_s && o.config.keep_hot && o.config.interpreted_changed_only);
        let o = Options::parse(&args(&["t.vcsmem", "--side", "s.x"])).unwrap();
        assert_eq!(o.side, Some(PathBuf::from("s.x")));
        assert!(Options::parse(&args(&["a", "b"])).is_err());
        assert!(Options::parse(&args(&["a", "--first"])).is_err());
        assert!(Options::parse(&args(&["a", "--bogus"])).is_err());
    }
}
