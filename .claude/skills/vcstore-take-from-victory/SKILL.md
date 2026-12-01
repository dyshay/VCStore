---
name: vcstore-take-from-victory
description: Use when taking or adapting code from VIctory (GPL-3.0) into VCStore: the provenance header, NOTICE credits, renames, and what must never be taken.
---

# Taking code from VIctory

VCStore reuses parts of VIctory (GPL-3.0). Every taken file must say where it came from.

1. **What may be taken:** VIctory's own GPL-3.0 files. Never a file that is GPL-2.0-only (VIctory's `console_insn*.rs` is; do not even open it); never code from other forks unless their licence allows it and a credit line is added.
2. **What must never come along:** anything derived from a title: address or site lists, hashes or digests of title shaders, scene lists, expected outputs computed from a console library, file names of the title's archives. Those stay out (see `docs/import-map.md` for what earlier imports left out and why).
3. **Header.** First line of every taken file, in this exact form:
   `// Taken from VIctory (GPL-3.0), <path in VIctory> at <commit>, adapted for VCStore.`
   (`#` for TOML.) Keep the original copyright notices below it.
4. **NOTICE.** Add each new author's name or handle (never an email) to `NOTICE`, under the file or group taken.
5. **Renames.** `VICTORY_*` switches become `VCSTORE_*`; crate paths become `vcs-*`; program names become VCStore's.
6. **Seams instead of old plumbing.** Calls into VIctory's memory bridge or submission become calls through VCStore's interfaces (`vcs-mem`'s `Mem`, the graph/back end), or a small seam trait documented with what VCStore must provide.
7. **Record it** in `docs/import-map.md` (taken, adapted, left out and why), then follow `vcstore-change`.
