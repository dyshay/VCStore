# VCStore

VCStore runs Xbox Series titles on Windows with Direct3D 12. It is designed
around the cost that limits such layers today: keeping the console's unified
memory in step between the CPU and a PC graphics card.

**Status:** milestone A in progress: the parts exist and are tested on
their own, and `vcstore run` wires them together; no title has run on them
yet. Design:
`docs/plans/2026-11-30-vcstore-design.md` and `-design-2.md`.

## How it works

```mermaid
flowchart LR
    T["Title executable<br/>(your own copy)"] --> L["vcs-loader<br/>loads and binds it"]
    L --> HLE["vcs-hle<br/>the console's APIs"]
    HLE -- "command list calls" --> F["vcs-gpu-front<br/>decodes calls into works"]
    HLE -- "memory changes<br/>(allocations, files, DirectStorage)" --> M
    F --> G["vcs-graph<br/>segments between memory waits"]
    HLE -- "queue calls: executes (lists run<br/>before they close), signals, waits" --> G
    HLE -- "frame events, presents<br/>(tokens, period)" --> B
    G -- "each segment: reads, writes,<br/>unnamed writes" --> M["vcs-mem<br/>classes per range over time"]
    S["vcs-shader<br/>RDNA2 → DXIL"] --> R["vcs-res / vcs-pipeline<br/>pipelines, textures, samplers"]
    R --> B
    D["vcs-desc<br/>console descriptors → host heap"] --> B
    G --> B["vcs-gpu-back<br/>Direct3D 12 queues, barriers,<br/>pacing, presentation"]
    M -- "staged uploads<br/>(only what changed)" --> B
    B --> C[("Graphics card")]
    C -- "landings, each queue's as it passes them<br/>(only what the card changed)" --> M
    B -- "labels that set bits, add or read<br/>the clock: performed as they pass" --> M
```

1. **Load.** `vcs-loader` maps the title's executable; `vcs-hle` answers its
   calls to the console's system libraries.
2. **Memory.** The console shares one memory between the CPU and the graphics
   chip; a PC has two. `vcs-mem` gives every address range a class that can
   change over time (card only, CPU→card hot or cold, card→CPU, read by us,
   or shared) and moves only what each class needs: it copies changed pages
   up before the work that reads them, and lands only the bytes the card
   changed. Every write the HLE makes into title memory goes through it.
3. **Commands.** The title records command lists; `vcs-gpu-front` decodes
   them into works that say what they read and write, and `vcs-graph` cuts
   them into segments at memory waits, translated on worker threads.
4. **Shaders and resources.** `vcs-shader` translates the console's GPU
   programs to DXIL once (cached, same key for preload and game);
   `vcs-res` builds pipelines and detiles textures; `vcs-desc` maps the
   descriptors the title writes in its memory onto the host's view heap.
5. **Card.** `vcs-gpu-back` runs the segments on Direct3D 12 queues, in
   order, with the barriers they need, lands labels and fences as their own
   queue passes them (queues are ordered only by fences and labels, as on
   the console), and presents frames in the title's token order.
6. **Measure.** `bench` replays recorded traces against an "always copy"
   oracle and runs probes on the card.

## Where it stands

| Part | Crate | State |
|---|---|---|
| Loader, executable format | `vcs-loader`, `vcs-pe`, `vcs-core` | Taken from VIctory. AMD-only instructions emulated (clean room). |
| Console APIs (HLE) | `vcs-hle` | Taken from VIctory; every write into title memory goes through `vcs-mem`. |
| Shader translator (RDNA2 to DXIL) | `vcs-shader` | Taken from VIctory: wave64 on 32-lane cards, DXIL writer. |
| Textures, formats, pipelines | `vcs-formats`, `vcs-res`, `vcs-pipeline` | Taken from VIctory; one translation key for preload and game. |
| Memory model | `vcs-mem` | **New.** Six classes per address range over time, each checked against an "always copy" oracle on traces, and the title's recorded 10-minute trace replayed through both with no difference. Trace format v2 (unnamed card writes, aliases, reads racing the card, submissions retired alone). A submission retires on its own queue (`retire_one`): what it wrote lands then, except bytes a later submission also wrote. Lands only the bytes a card write changed; interpreted ranges copied where written, and told to `vcs-desc` (`interpreted_written`, a read that never faults); S a named card write leaves waits on the card for its first reader; hot ranges the card also writes stay hot. For a run: a front many threads call at once (what the HLE says never waits for the submitting thread), and on Windows the guards (`VirtualProtect`, write-watch), one fault handler (guards answered without taking the submitting thread's lock; the gaps of the HLE's mapping changes waited out) and the title's side (copies that fail instead of faulting). |
| Work graph and submission | `vcs-graph` | **New.** Segments between memory waits, translated on worker threads; the submit thread only orders. Calls taken a few at a time, so the title can wait on the CPU mid-frame; lists run before they are closed (kickoffs), later work held behind an open list. An unmet wait stays unmet (a watchdog logs and dumps what holds each queue); comparison codes outside 1-8 are refused. One graphics queue; compute queues on the console's pipe and slot; wait engines, flush flags, frame tokens and DMA operations carried, those with no host path reported. |
| Direct3D 12 back end | `vcs-gpu-back` | **New.** Runs the work graph on direct, compute and copy queues with a fence per submission; enhanced barriers (legacy fallback), lifted to the direct queue when a queue cannot make them; `vcs-mem`'s staged uploads before the segments that read them; labels and title memory landed when their own queue passes them (no deadlock when an earlier queue waits for the CPU); set-bits, clear-bits and add labels performed on the value in memory and timestamps read from the host's GPU clock as they pass; compute queues the console runs ahead get the host's high priority; frames in flight from the title's period (0-3 ahead), at most two planes, presents in token order and "still drawing" for do-not-wait; title memory on the card in one state inside a list (shader access only, a barrier between a write and a later access of its bytes); frame pacing and a flip-model swap chain. Tested with fakes on the CPU and on the RTX 4090 and WARP (debug layer); records real commands through `vcs-gpu-front`'s encoder; unnamed card writes reach `mem` apart (class S). |
| Command lists to the graph | `vcs-gpu-front` | **New.** List calls appended to a stream and decoded on the workers into segments: draws, dispatches, indirect execution (count capped at its maximum and 65,535; a CPU check of records, not yet called at submission), copies, fills, clears, memory waits (with their engine; a wait the console cannot run stops the list on a wait never met, counted), value writes (labels; clock readings name their clock), cache actions. Each work carries its state and what it reads, writes and writes unnamed. Encoder for Direct3D 12 (dispatch, draw, indexed draw, indirect, copies, fill, clears); copies and fills inside title memory run as compute passes; tested with fakes on the CPU, and on the RTX 4090 and WARP (debug layer). |
| Descriptors | `vcs-desc` | **New.** Console descriptors on the host's capped view heap (NVIDIA: about 1,000,000 views); samplers. `vcs-mem`'s `ClassMem` answers what it asks of the Interpreted class; one fence type with `vcs-mem`. |
| Program | `vcstore` | **New.** `vcstore run <title>` loads the title, installs every seam (each one nothing fills yet is named in the run's log), starts the work graph and the Direct3D 12 back end with a window and a flip-model swap chain, and runs the title; each run logs to `%LOCALAPPDATA%\vcstore\runs\<date-time>`. `mem` is "always copy" on the title's own pages (`VCSTORE_MEM_CLASSES=1`: the classes with the Windows guards, being measured). The command translator plugs in at one place (`crates/vcstore/src/plug.rs`); until it exists the title's queue calls are counted and dropped and its Direct3D device is refused. The card's side of `mem` is kept in RAM until the Direct3D 12 one exists. Tested on the CPU only; not run on a title yet. |
| Measurement | `bench` | **New.** Probes on the card; `replay-trace` replays a recorded run through `vcs-mem` on the CPU. |

Measured so far (RTX 4090): the census of the title's memory
(`docs/census-2026-11-30.md`), probe #2 for hot constants (design
part 1), and the replay of a 10-minute trace of the title
(`docs/replay-2026-12-01.md`). The class mechanisms now copy 5.7 % of
what "always copy" copies (139 GB against 2,436 GB; 505 GB before the
follow-up) and land 46 % (373 GB against 815 GB; 661 GB before), with
no difference, for twice the faults (603,000 against 302,000 in 606 s).

**Next:** NEXT_PLACEHOLDER

**Cards:** NVIDIA first (RTX 4090 for measurements); correctness checked on
WARP and by AMD testers. Hardware ray tracing and DLSS come after
milestone A.

**Licence:** GPL-3.0 (`LICENSE`). The loader and the emulation of the
console's APIs come from VIctory (GPL-3.0). Their files keep their copyright
notices, and the source of each one is named.

**Rule #1:** nothing from any game is ever stored in this repository
(`docs/asset-policy.md`). You supply your own legally obtained copy of the
title.
