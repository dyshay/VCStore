---
name: vcstore-change
description: Use when making any code change in VCStore (a fix, a new part, a measurement): how to scope it, test it (CPU and device tests), gate it behind a switch or not, update the README, and commit it so it can be merged.
---

# Making a change in VCStore

1. **Scope.** One part or one fix per branch and per PR. Small commits, one fix each, rebased on `main` often.
2. **Read first.** `CLAUDE.md`, `docs/asset-policy.md`, the README ("How it works", "Where it stands"), and the lib docs of the crates you touch. Console behaviour you implement must be checked against the console's own documentation available to maintainers; never paste or quote it, and never name it in the repository: restate facts in your own words.
3. **Switch or not** (`CLAUDE.md` rule 5):
   - a correctness fix proven by a test goes in directly;
   - a performance heuristic or risky new path gets one `VCSTORE_*` switch, off by default, documented where it is read; it becomes the default (switch deleted) only after a measured run, otherwise its code is deleted.
4. **Tests.**
   - CPU tests next to the code, with the fakes each crate provides (`FakeHost`, `FakeOs`, `FakeCard`, …).
   - Tests that need a graphics device are gated on `VCSTORE_TEST_DEVICE` (`1`: the default adapter, `warp`: WARP) and return early without it. Run them one at a time (`-- --test-threads=1`): a process gets one device per adapter, and the debug layer's messages leak between tests otherwise.
   - Any test that reproduces a bug must fail without the fix.
5. **Checks before every commit:** `cargo test -p <crates> --locked` and `cargo clippy --workspace --all-targets --locked -- -D warnings`.
6. **README** (`CLAUDE.md` rule 9): a change that adds a part, changes what it can do or brings a measurement updates "Where it stands" and "Next" in the same PR, with the detail in `docs/architecture.md` and `docs/progress.md`; a change of role or data flow updates the "How it works" diagram (both copies); a new or removed switch updates `docs/switches.md`.
7. **Nothing from any game** in code, tests, docs or commit messages: run the `vcstore-no-title-data` checklist before committing.
8. **Commit** with a message that says what changed and why, in plain words. Measurements in a PR description give the machine, the case and the numbers.
