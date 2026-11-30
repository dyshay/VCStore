//! The full probe on the measuring card, for the runner's queue (feature
//! `card`): `cargo test --locked --release -p bench --features card --test card`.
//! Writes its run folder under `%LOCALAPPDATA%\vcstore\runs` and its table
//! to stderr (outside the test harness's capture) and to `summary.txt`.
#![cfg(feature = "card")]

use std::io::Write as _;

use bench::probe_inplace::{Options, run};

#[test]
fn probe_inplace_on_the_card() {
    let report = run(&Options::card()).expect("probe on the card");
    let text = format!("{}\nrun folder: {}\n", report.text, report.dir.display());
    let _ = std::io::stderr().write_all(text.as_bytes());
    assert!(report.outcomes.iter().any(|o| o.status == "ok"), "{text}");
}
