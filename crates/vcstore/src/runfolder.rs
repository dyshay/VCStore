//! The run folder: `<VCSTORE_HOME or %LOCALAPPDATA%\vcstore>\runs\<date-time>`.
//!
//! It holds what a run says (`vcstore.log`), how it was started (`settings.txt`: the
//! command line and every `VCSTORE_*` variable), how it ended (`result.txt`) and the
//! crash log of the loader (`crashes.log`). Logs name the title's files, so the folder is
//! refused inside the repository (`docs/asset-policy.md`).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};

pub struct RunFolder {
    path: PathBuf,
}

/// `YYYYMMDD-HHMMSS` (UTC) of `secs` since 1970.
fn stamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Days to a civil date (proleptic Gregorian), H. Hinnant's method.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}{m:02}{d:02}-{:02}{:02}{:02}", rem / 3600, rem / 60 % 60, rem % 60)
}

/// Where runs go.
fn runs_root() -> Result<PathBuf> {
    let home = match vcs_core::config::home_override() {
        Some(home) => home,
        None => std::env::var_os("LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("vcstore"))
            .context("LOCALAPPDATA is not set (or set VCSTORE_HOME)")?,
    };
    Ok(home.join("runs"))
}

impl RunFolder {
    /// Makes a new run folder and writes `settings.txt` there.
    pub fn make(command_line: &[String]) -> Result<Self> {
        let root = runs_root()?;
        let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let base = stamp(secs);
        let path = (1..1000)
            .map(|n| if n == 1 { root.join(&base) } else { root.join(format!("{base}-{n}")) })
            .find(|p| !p.exists())
            .context("no free run folder name")?;
        vcs_core::ensure_outside_repo(&path)?;
        std::fs::create_dir_all(&path).with_context(|| format!("creating {}", path.display()))?;
        let folder = Self { path };
        folder.write("settings.txt", &settings(command_line, std::env::vars()))?;
        Ok(folder)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn log(&self) -> PathBuf {
        self.path.join("vcstore.log")
    }

    pub fn crashes(&self) -> PathBuf {
        self.path.join("crashes.log")
    }

    pub fn write(&self, name: &str, text: &str) -> Result<()> {
        let p = self.path.join(name);
        std::fs::write(&p, text).with_context(|| format!("writing {}", p.display()))
    }

    /// Writes `result.txt`: the title's exit code, or why the run stopped.
    pub fn finish(&self, result: &Result<u32, String>) {
        let text = match result {
            Ok(code) => format!("title exited with {code}\n"),
            Err(e) => format!("stopped: {e}\n"),
        };
        if let Err(e) = self.write("result.txt", &text) {
            eprintln!("vcstore: {e:#}");
        }
    }
}

/// The command line and the `VCSTORE_*` variables of `vars`.
fn settings(command_line: &[String], vars: impl Iterator<Item = (String, String)>) -> String {
    let mut text = format!("vcstore {}\ncommand line: {}\n", env!("CARGO_PKG_VERSION"), command_line.join(" "));
    let mut ours: Vec<(String, String)> = vars.filter(|(k, _)| k.starts_with("VCSTORE_")).collect();
    ours.sort();
    for (k, v) in ours {
        let _ = writeln!(text, "{k}={v}");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamps_are_utc_dates() {
        assert_eq!(stamp(0), "19700101-000000");
        // 2026-12-01 13:45:07 UTC.
        assert_eq!(stamp(1_796_132_707), "20261201-134507");
        assert_eq!(stamp(951_782_400), "20000229-000000", "a leap day");
    }

    #[test]
    fn settings_keep_only_our_switches() {
        let vars = [
            ("PATH".to_owned(), "x".to_owned()),
            ("VCSTORE_LOG".to_owned(), "info".to_owned()),
            ("VCSTORE_AB".to_owned(), "10,X".to_owned()),
        ];
        let s = settings(&["vcstore".into(), "run".into()], vars.into_iter());
        assert!(s.contains("command line: vcstore run\n"));
        assert!(s.contains("VCSTORE_AB=10,X\nVCSTORE_LOG=info\n"), "{s}");
        assert!(!s.contains("PATH"));
    }
}
