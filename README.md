# VCStore

VCStore runs Xbox Series titles on Windows with Direct3D 12. It is built
around the cost that limits such layers today: keeping the console's unified
memory in step between the CPU and a PC graphics card. You supply your own
legally obtained copy of the title.

## Where it stands

Milestone A, in progress. Measured on an RTX 4090 ([progress](docs/progress.md)):

- A title boots: its menu ran at about 420 presents a second unpaced (now held
  to the interval the title asks for, as on the console), and its
  intro movie plays (120 s with no crash as Series X; past startup as
  Series S).
- The memory model is checked byte for byte: 43 GB of a run's reads
  matched title memory, and a recorded 10-minute trace replays with no
  difference against an "always copy" oracle while copying 5.7 % of it.
- On the submission bench, a synthetic outdoor frame (8,000 draws,
  1,000 dispatches) takes 22.9 ms, down from 59.5 ms.

| Part | Crate | What it does |
|---|---|---|
| Loader | `vcs-loader`, `vcs-pe`, `vcs-core` | Loads the executable; emulates AMD-only instructions, rewrites their hot places so they stop trapping |
| Console APIs | `vcs-hle` | The system libraries; every write to title memory goes through `vcs-mem` |
| Device layer | `vcs-device` | The title's device, queues, lists, fences, heaps and resources |
| Command lists | `vcs-gpu-front` | Decodes list calls into per-subresource works, including depth/stencil planes; Direct3D 12 encoder |
| Work graph | `vcs-graph` | Segments between memory waits, built on worker threads |
| Memory model | `vcs-mem` | Six classes per address range; moves only what each needs |
| Descriptors | `vcs-desc` | Console descriptors and samplers on the host's heaps |
| Shaders | `vcs-shader` | RDNA2 programs to DXIL, wave64 on 32-lane cards |
| Resources | `vcs-formats`, `vcs-res`, `vcs-pipeline` | Textures, formats and a translator-versioned host-pipeline cache |
| Back end | `vcs-gpu-back` | Direct3D 12 queues, barriers, landing, pacing, presentation |
| Program | `vcstore` | `vcstore run`: wires the parts, one window, offline |
| Measurement | `bench` | Trace replay and probes on the card |

Each part in detail: [docs/architecture.md](docs/architecture.md).

**Next:**

- A boot with frame pacing: presents a second on the loading screen and menu (the
  title asks for 30), and the boot stall before the intro movie (#116) over repeated boots.
- Measure the read-only textures' check on its worker in a longer boot.
- A boot with the title's own samplers (filters, addressing, anisotropy, LOD, border) in place of the default one: presents/s, and the `samplers:` counts.
- Verify stencil-plane clears in a debug-layer loading run.
- A boot with the title's own memory figures (#138): the `the title asks how much memory it uses` line, its use against its 13,312 MiB beside our process's commit.
- Measure the directory of title memory by address and the heap's table of strides in a boot; then read the fault notes back.
- Measure `VCSTORE_BULK_LANDING` (landings with plain stores, not a system call per run, #152) in the heavy scene: frames, mem's lock, `landing in the last 5 s`.
- On the submission path: decode lists off the title's thread, copy
  stagings with wide stores, split large segments across workers.
- Dispatches past 65,535 groups in a dimension now run as several (direct ones, and
  indirect records the normalise pass cuts): a boot with the 5-second line's count of
  cut records and the picture they fill.
- Measure `VCSTORE_FAULT_OPENS_BLOCK` in a run.
- Measure `VCSTORE_VIEW_IDLE` and `VCSTORE_VIEW_LRU` in a world-loading boot.
- A world-loading boot with pipelines loaded from the library: images sampled as when made
  (no posterized light), and which pipelines are still made on a warm boot (6 in the opening).
- Indirect execution on the host (command signatures are made; every record is bounded on the card before it runs): a boot that shows the 3D scene with no device hang, the clamp counts by reason, and the signatures refused by reason. Mesh dispatches (indirect ones made safe by a pass on the card, direct ones): a census boot, then one with `VCSTORE_MESH_INDIRECT=1`.
- Measure `VCSTORE_CARD_DIFF` (writes compared on the card) in the opening sequence.
- Measure `VCSTORE_CARD_PIECES` (writes hashed by 64 KiB pieces on the card; only changed pieces come back) against it and the copies out, in the opening sequence.

## Build and run

Windows, Rust (version in `rust-toolchain.toml`), a Direct3D 12 card.

```sh
cargo build --release -p vcstore
target\release\vcstore run <the title's executable or folder>
cargo test --workspace --locked
```

`vcstore run` takes `--series-s`, `--warp`, `--debug-layer`, `--size WxH`,
`--no-gpu` and `--mem-oracle` (`vcstore` with no arguments lists them).
Paths go in `vcstore.toml` (see `vcstore.example.toml`); each run logs to
`%LOCALAPPDATA%\vcstore\runs\<date-time>`. Switches and diagnostics:
[docs/switches.md](docs/switches.md).

Titles that compress textures with BCPack need the format's tables, which
VCStore does not ship. It reads them from
`%LOCALAPPDATA%\vcstore\local\bcpack-tables.bin`, or from the file
`VCSTORE_BCPACK_TABLES` names; without them, world loading stops.

## How it works

```mermaid
flowchart LR
    T["Title executable"] --> L["vcs-loader"]
    L --> HLE["vcs-hle<br/>console APIs"]
    HLE -- "device creation" --> DEV["vcs-device"]
    DEV -- "list calls" --> F["vcs-gpu-front"]
    HLE -- "memory changes" --> M
    DEV -- "page-mapping copies" --> HLE
    F --> G["vcs-graph"]
    DEV -- "queue calls" --> G
    DEV -- "frame events, presents" --> B
    DEV -- "memory hints" --> M
    G -- "reads, writes" --> M["vcs-mem<br/>classes per range"]
    S["vcs-shader"] --> R["vcs-res / vcs-pipeline"]
    DEV -- "pipeline creation" --> R
    R -- "host pipelines" --> B
    D["vcs-desc"] -- "view and sampler heaps" --> B
    DEV -- "views, samplers" --> D
    M -- "heap blocks written" --> D
    G --> B["vcs-gpu-back<br/>Direct3D 12"]
    M -- "staged uploads" --> B
    HLE -- "the title's window" --> B
    B --> C[("Graphics card")]
    C -- "landings" --> M
    B -- "labels" --> M
```

The title's calls go through the HLE and the device layer; list calls
become works, cut into segments at memory waits. Before each segment runs,
`vcs-mem` uploads only the ranges its class says changed; afterwards only
the bytes the card changed land back in title memory. The full diagram,
with what each arrow carries, is in [docs/architecture.md](docs/architecture.md).

**Cards:** NVIDIA first (RTX 4090 for measurements); correctness checked on
WARP and by AMD testers. Hardware ray tracing and DLSS come after
milestone A.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [CLAUDE.md](CLAUDE.md).
**Rule #1:** nothing from any game is ever stored in this repository
([docs/asset-policy.md](docs/asset-policy.md)).

## Licence and credits

GPL-3.0 ([LICENSE](LICENSE)). The loader and the console API emulation come
from VIctory (GPL-3.0); their files keep their copyright notices and name
their source. Credits: [NOTICE](NOTICE).
