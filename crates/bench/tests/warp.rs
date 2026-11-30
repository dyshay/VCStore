//! The probe end to end on WARP, briefly: the whole path runs (device,
//! shader, heaps, copies, timestamps, report) without the card.

use bench::probe_inplace::{Options, Variant, run};

#[test]
fn probe_inplace_runs_on_warp() {
    let dir = std::env::temp_dir().join(format!("vcstore-probe-warp-{}", std::process::id()));
    let o = Options { out: Some(dir.clone()), ..Options::warp() };
    let report = run(&o).expect("probe on WARP");
    // The copy path needs nothing special from the device.
    let copy = report.outcomes.iter().find(|x| x.variant == Variant::CopyToVram).unwrap();
    assert_eq!(copy.status, "ok", "{}", report.text);
    for out in report.outcomes.iter().filter(|x| x.status == "ok") {
        assert_eq!(out.frames.len(), o.frames);
        assert!(out.frames.iter().all(|f| f.gpu_ms >= 0.0 && f.changed_bytes > 0));
    }
    for f in ["summary.txt", "summary.csv", "frames.csv"] {
        assert!(dir.join(f).is_file(), "{f}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
