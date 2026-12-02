# Working on VCStore

The design documents and plans are internal and kept outside this repository;
never add plans or design notes here. README.md says where each part stands.

## Rules

1. **Nothing from the game in the repository** (`docs/asset-policy.md`).
   - This covers code bytes, offsets, disassembly and shader dumps.
   - It covers saves, frames, logs that hold title data, and the title's file
     names.
   - Runs and captures live outside the repository, in
     `%LOCALAPPDATA%\vcstore`.
2. **Licence GPL-3.0.**
   - Never take GPL-2.0-only code. VIctory's `console_insn*.rs` is GPL-2.0-only.
   - When you take a file from VIctory, keep its copyright notice and say
     where it came from in its header.
   - Other projects are references: read them, never copy them, unless their
     licence allows it and you add a credit line.
3. **Console SDK material is NDA.**
   - Read it in place only. Never copy it into the repository or an issue,
     and never cite it.
   - Facts may be restated in our own words when the code needs them.
4. **No personal data.**
   - Commits use `35565100+dyshay@users.noreply.github.com`.
   - Never write a personal email, a name or a private repository in code,
     docs or commits.
5. **Switches measure; they don't keep bugs.**
   - A correctness fix proven by a test goes in without a switch.
   - A performance heuristic or a risky new path gets one `VCSTORE_*` switch,
     off by default, described where it is read. If proven, it becomes the
     default and the switch is deleted; if not, its code is deleted.
6. **Measure before claiming.**
   - A claim of "faster" or "fixed" needs a run on the card, with the run
     folder and its settings.
   - Changes under 2 ms are measured with A/B phases inside one run.
7. **One compile at a time, one run at a time** on the measuring PC.
   - Use `%LOCALAPPDATA%\victory\tools\cargo1` instead of `cargo`.
8. **Checks before a commit:**
   - `cargo test --workspace --locked`
   - `cargo clippy --workspace --all-targets --locked -- -D warnings`
9. **Keep the README current.** A PR that adds a part, changes what a part
   can do, or brings new measurements updates the "Where it stands" table
   and the "Next" list of `README.md` in the same PR, and the "How it works"
   diagram when a part changes its role or the data flow. The README stays
   short: the detail goes in `docs/architecture.md` (each part, the full
   diagram), `docs/progress.md` (measurements, boots) and
   `docs/switches.md` (every `VCSTORE_*` switch).

## Skills

`.claude/skills/` holds the ways of working on this repository: `vcstore-change`
(scope, tests, switches, README), `vcstore-take-from-victory` (provenance),
`vcstore-run-triage` (reading a run folder) and `vcstore-no-title-data` (the check
before every commit).
