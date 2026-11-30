// Taken from VIctory (GPL-3.0), tests/fixtures/hle-probe/build.rs at 3126bff1, adapted for VCStore.
fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:victory-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}
