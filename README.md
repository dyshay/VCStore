# VCStore

VCStore runs Xbox Series titles on Windows with Direct3D 12. It is designed
around the cost that limits such layers today: keeping the console's unified
memory in step between the CPU and a PC graphics card.

**Status:** milestone A in progress: the parts exist and are tested on
their own; they do not run a title together yet. Design:
`docs/plans/2026-11-30-vcstore-design.md` and `-design-2.md`.

## Where it stands

| Part | Crate | State |
|---|---|---|
| Loader, executable format | `vcs-loader`, `vcs-pe`, `vcs-core` | Taken from VIctory. AMD-only instructions emulated (clean room). |
| Console APIs (HLE) | `vcs-hle` | Taken from VIctory; every write into title memory goes through `vcs-mem`. |
| Shader translator (RDNA2 to DXIL) | `vcs-shader` | Taken from VIctory: wave64 on 32-lane cards, DXIL writer. |
| Textures, formats, pipelines | `vcs-formats`, `vcs-res`, `vcs-pipeline` | Taken from VIctory; one translation key for preload and game. |
| Memory model | `vcs-mem` | **New.** Six classes per address range over time, each checked against an "always copy" oracle on traces, and the title's recorded 10-minute trace replayed through both with no difference. Trace format v2 (unnamed card writes, aliases, reads racing the card). |
| Work graph and submission | `vcs-graph` | **New.** Segments between memory waits, translated on worker threads; the submit thread only orders. |
| Direct3D 12 back end | `vcs-gpu-back` | **New.** Runs the work graph on direct, compute and copy queues with a fence per submission; enhanced barriers (legacy fallback), lifted to the direct queue when a queue cannot make them; `vcs-mem`'s staged uploads before the segments that read them; labels landed as soon as their fence passes; frame pacing and a flip-model swap chain. Tested with fakes on the CPU and on the RTX 4090 and WARP (debug layer); no encoder of real commands yet. |
| Descriptors | `vcs-desc` | **New.** Console descriptors on the host's capped view heap (NVIDIA: about 1,000,000 views); samplers. |
| Measurement | `bench` | **New.** Probes on the card; `replay-trace` replays a recorded run through `vcs-mem` on the CPU. |

Measured so far (RTX 4090): the census of the title's memory
(`docs/census-2026-11-30.md`), probe #2 for hot constants (design
part 1), and the replay of a 10-minute trace of the title
(`docs/replay-2026-12-01.md`). The class mechanisms copy 21 % of what
"always copy" copies (505 GB against 2,436 GB) and land 81 % (661 GB
against 815 GB), with no difference. Most of what is left is
descriptors copied at every use (446 GB) and class S landed in full.

**Next:** copy only the changed descriptors and narrow class S; then the
first boot of a title on VCStore.

**Cards:** NVIDIA first (RTX 4090 for measurements); correctness checked on
WARP and by AMD testers. Hardware ray tracing and DLSS come after
milestone A.

**Licence:** GPL-3.0 (`LICENSE`). The loader and the emulation of the
console's APIs come from VIctory (GPL-3.0). Their files keep their copyright
notices, and the source of each one is named.

**Rule #1:** nothing from any game is ever stored in this repository
(`docs/asset-policy.md`). You supply your own legally obtained copy of the
title.
