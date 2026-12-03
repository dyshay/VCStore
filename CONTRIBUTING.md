# Contributing to VCStore

Thank you for helping. Please read these rules before you open an issue or a
pull request.

## Never include anything from a game

Do not attach any of these to issues, pull requests or commits:

- executables, code bytes, offsets or disassembly;
- shader binaries or dumps, saves, or captured frames;
- logs that contain a title's data or file names.

Describe what happens in your own words, and give counts and timings instead.
Pull requests that contain game data are closed.

## Licence and sources

VCStore is licensed under GPL-3.0. By contributing, you agree that your
contribution is licensed under GPL-3.0.

- Do not submit code licensed GPL-2.0-only, or code under a licence that is
  not compatible with GPL-3.0.
- If you port code from another project, its licence must allow it. Say where
  it comes from in the file's header.
- Do not submit material from a console SDK. This includes headers,
  documentation text and samples.

## Pull requests

**One change per pull request.**

**Show that it is correct.** A correctness fix comes with a test that fails
without the fix.

**Measure performance changes.**
- Put the change behind one `VCSTORE_*` switch, off by default.
- Post numbers from an A/B run: your card, your CPU, the scene, and the
  settings.

**Run the checks before you open the pull request:**
- `cargo test --workspace --locked`
- `cargo clippy --workspace --all-targets --locked -- -D warnings`

**Keep the repository and CI safe.** Do not add network downloads, build
scripts or workflow changes unless the pull request is about them and says
why.

## Security

Do not report a security problem in a public issue. Use GitHub's private
vulnerability reporting for this repository.

## Known limits and next steps

A pull request's known limits, follow-ups and measurements still to make go in an issue (new or existing) linked from the phase plans (#176, #167), not in the README. Say in the pull request which issue holds them.
