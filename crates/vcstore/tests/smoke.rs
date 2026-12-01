//! The program starts and stops with no title: its version, and a run of a file that is
//! no executable, which must end cleanly with its run folder written (never inside the
//! repository). No device, no window, no game.

use std::path::Path;
use std::process::Command;

fn vcstore(home: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_vcstore"));
    c.env("VCSTORE_HOME", home)
        .env_remove("VCSTORE_CONFIG")
        .env_remove("VCSTORE_CACHE_DIR")
        .env_remove("VCSTORE_DATA_DIR")
        .current_dir(home);
    c
}

#[test]
fn version_and_help() {
    let home = tempfile::tempdir().unwrap();
    let out = vcstore(home.path()).arg("--version").output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        format!("vcstore {}", env!("CARGO_PKG_VERSION"))
    );
    let out = vcstore(home.path()).arg("--help").output().unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("vcstore run"));
    let out = vcstore(home.path()).arg("frobnicate").output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(!home.path().join("runs").exists(), "no run, no run folder");
}

#[test]
fn a_run_of_no_executable_ends_cleanly_with_its_run_folder() {
    let home = tempfile::tempdir().unwrap();
    // Made by the test: a file named like an executable that is none.
    let fake = home.path().join("fake-title").join("Fake.exe");
    std::fs::create_dir_all(fake.parent().unwrap()).unwrap();
    std::fs::write(&fake, b"MZ this is not a PE image").unwrap();
    let out = vcstore(home.path())
        .args(["run", "--no-gpu"])
        .arg(&fake)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{}", String::from_utf8_lossy(&out.stderr));
    let runs: Vec<_> = std::fs::read_dir(home.path().join("runs")).unwrap().flatten().collect();
    assert_eq!(runs.len(), 1, "one run folder");
    let folder = runs[0].path();
    let settings = std::fs::read_to_string(folder.join("settings.txt")).unwrap();
    assert!(settings.contains("command line:") && settings.contains("--no-gpu"), "{settings}");
    let result = std::fs::read_to_string(folder.join("result.txt")).unwrap();
    assert!(result.starts_with("stopped: preparing"), "{result}");
    let log = std::fs::read_to_string(folder.join("vcstore.log")).unwrap();
    assert!(log.contains("run folder") && log.contains("mem: always copy"), "{log}");
}
