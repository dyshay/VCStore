# VCStore

VCStore runs Xbox Series titles on Windows with Direct3D 12. It is designed
around the cost that limits such layers today: keeping the console's unified
memory in step between the CPU and a PC graphics card.

**Status:** milestone A in progress: the parts exist and are tested on
their own, and `vcstore run` wires them together; no title has run on them
yet.

## How it works

```mermaid
flowchart LR
    T["Title executable<br/>(your own copy)"] --> L["vcs-loader<br/>loads and binds it"]
    L --> HLE["vcs-hle<br/>the console's APIs"]
    HLE -- "device creation" --> DEV["vcs-device<br/>the title's device, queues,<br/>lists, fences, heaps, resources"]
    DEV -- "list calls<br/>(a stream per list)" --> F["vcs-gpu-front<br/>decodes calls into works"]
    HLE -- "memory changes<br/>(allocations, files, DirectStorage)" --> M
    DEV -- "page-mapping copies<br/>from registered pools" --> HLE
    F --> G["vcs-graph<br/>segments between memory waits"]
    DEV -- "queue calls: executes (lists run<br/>before they close), signals, waits" --> G
    DEV -- "frame events, presents<br/>(tokens, period, admission)" --> B
    DEV -- "memory types, descriptor and<br/>indirect-argument hints" --> M
    G -- "each segment: reads, writes,<br/>unnamed writes" --> M["vcs-mem<br/>classes per range over time"]
    S["vcs-shader<br/>RDNA2 → DXIL"] --> R["vcs-res / vcs-pipeline<br/>pipelines, textures, samplers"]
    DEV -- "pipeline creation<br/>(console programs, state)" --> R
    R -- "host pipelines on the device, made by workers<br/>on first ask, with where each takes<br/>the title's root arguments" --> B
    D["vcs-desc<br/>console descriptors → host heap"] -- "the title's view heap on the host's,<br/>checked before each submission" --> B
    DEV -- "views and samplers as the card's words;<br/>view heaps made and released" --> D
    M -- "the view heap's 64 KiB blocks<br/>written since the last check" --> D
    G --> B["vcs-gpu-back<br/>Direct3D 12 queues, barriers,<br/>pacing, presentation"]
    M -- "staged uploads (only what changed) into<br/>one buffer over the title's window<br/>(64 KiB tiles mapped as used)" --> B
    HLE -- "the title's window, the only one<br/>(presents go into it; input; its close ends the title)" --> B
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
3. **Commands.** The title makes its device, queues and lists through
   `vcs-device`, laid out as its inlined code expects; each list call is
   appended to the list's stream, and `vcs-gpu-front` decodes
   them into works that say what they read and write, and `vcs-graph` cuts
   them into segments at memory waits, translated on worker threads.
4. **Shaders and resources.** `vcs-shader` translates the console's GPU
   programs to DXIL once (cached, same key for preload and game);
   `vcs-res` builds pipelines and detiles textures; `vcs-desc` maps the
   descriptors the title writes in its memory onto the host's view heap.
5. **Card.** The card's copy of title memory is one reserved buffer over the
   title's graphics window, so a title address is a fixed offset in it; its
   64 KiB tiles are mapped as submissions reach pages, one tile per physical
   page at every address that shows it. `vcs-gpu-back` runs the segments on
   Direct3D 12 queues, in
   order, with the barriers they need, lands labels and fences as their own
   queue passes them (queues are ordered only by fences and labels, as on
   the console), and presents frames in the title's token order.
6. **Measure.** `bench` replays recorded traces against an "always copy"
   oracle and runs probes on the card.

## Where it stands

| Part | Crate | State |
|---|---|---|
| Loader, executable format | `vcs-loader`, `vcs-pe`, `vcs-core` | Taken from VIctory. AMD-only instructions emulated (clean room): a `CLZERO` clearing loop in one exception, with no region walk per line; `MWAITX` waits for its monitored line to change (or its timer); `MONITORX`/`MWAITX` places are rewritten as no-ops at their first fault, so a spin-wait runs without exceptions. `VCSTORE_WATCH_WAITED=1` (a diagnostic, off by default) logs who writes the place a spin-wait waits on. |
| Console APIs (HLE) | `vcs-hle` | Taken from VIctory; every write into title memory goes through `vcs-mem`, with the console's memory types as class hints (command buffers, write-combined GPU-read-only, GPU-uncached fence memory) and caching fixed at reservation. Kernel writes into memory `mem` does not map (the title image's own data, the host's heap) are skipped, not refused. Graphics addresses as the console gives them: the 32-bit window at 2-4 GB (1-4 GB with the legacy flag), the rest above 4 GB up to the page tables' end (159 GB by default). |
| Shader translator (RDNA2 to DXIL) | `vcs-shader` | Taken from VIctory: wave64 on 32-lane cards, DXIL writer. Constant buffers are read as raw bytes (a table's from its own slot where the heap has no room for raw twins, a root one as a root SRV). |
| Textures, formats, pipelines | `vcs-formats`, `vcs-res`, `vcs-pipeline` | Taken from VIctory; one translation key for preload and game. Each pipeline object carries the console's 8-dword packet at 0x10 (header, context hash with the tessellation and geometry bits, wave32 bit of compute pipelines, the object's address and a serial), which the title's inlined code copies and reads. Every pipeline creation of the console's device is answered: plain and extended graphics and compute descriptions (with their graphics state), streams (the console's own subobjects and the later standard ones included), derived pipelines (sharing their source's shaders, holding it), compute pipelines serialized by the console (`VCSTORE_DESERIALIZE_COMPUTE=1`, off: refused, the title makes them from its containers); serialized graphics pipelines are refused (their layouts are not decoded yet; `VCSTORE_DESERIALIZE_DUMP` saves them), serializing and the title's pipeline library are unsupported, as on a retail console. Host pipelines are made on the run's device by workers on first ask (`host_pipeline_of`, by the packet's serial; never waited for there), with the translated-shader cache and the pipeline library on disk; a build put off for memory backs off (1 s doubling to 32 s), and one the driver refuses for memory 8 times is refused for the run. |
| Memory model | `vcs-mem` | **New.** Six classes per address range over time, each checked against an "always copy" oracle on traces, and the title's recorded 10-minute trace replayed through both with no difference. Trace format v2 (unnamed card writes, aliases, reads racing the card, submissions retired alone). A submission retires on its own queue (`retire_one`): what it wrote lands then, except bytes a later submission also wrote. Lands only the bytes a card write changed; interpreted ranges copied where written, and told to `vcs-desc` (`interpreted_written`, a read that never faults); S a named card write leaves waits on the card for its first reader; hot ranges the card also writes stay hot. A diagnostic, `VCSTORE_MEM_CHECK_EVERY=N` (off): every N submissions (the first from there that names title memory), the bytes it reads that the classes hold fresh on the card (so did not stage) are read back from the card and compared with the title's, up to 128 MiB a check, each check going on from where the last stopped; the first that differ are logged with their class and block. For a run: a front many threads call at once (what the HLE says never waits for the submitting thread), and on Windows the guards (`VirtualProtect`, write-watch), one fault handler (guards answered without taking the submitting thread's lock; the gaps of the HLE's mapping changes waited out) and the title's side (copies that fail instead of faulting). |
| Work graph and submission | `vcs-graph` | **New.** Segments between memory waits, translated on worker threads; the submit thread only orders. Calls taken a few at a time, so the title can wait on the CPU mid-frame; lists run before they are closed (kickoffs), later work held behind an open list. An unmet wait stays unmet (a watchdog logs and dumps what holds each queue); comparison codes outside 1-8 are refused. One graphics queue; compute queues on the console's pipe and slot; wait engines, flush flags, frame tokens and DMA operations carried, those with no host path reported. |
| Direct3D 12 back end | `vcs-gpu-back` | **New.** Runs the work graph on direct, compute and copy queues with a fence per submission; enhanced barriers (legacy fallback), lifted to the direct queue when a queue cannot make them; `vcs-mem`'s staged uploads before the segments that read them (each segment's spans sorted and merged before `mem` takes them; a staging larger than the 64 MiB upload ring streams through it in calls of their own); labels and title memory landed when their own queue passes them (no deadlock when an earlier queue waits for the CPU); set-bits, clear-bits and add labels performed on the value in title memory through `vcs-mem` (any mode) and timestamps read from the host's GPU clock as they pass; host copies of the title's textures the card writes (render targets, depth, unordered access; back buffers among them), made when the title creates them, castable to every colour format of their size where the card allows it, as the console views them (a depth buffer's copy is a depth buffer alone; a use the host refuses for a format is left out and logged); host copies of the textures the card only reads, made when a view first names one and filled before the next submission on its queue (title bytes detiled on the PC with the console's layout), filled again when their bytes changed: a worker thread hashes them in turn (eight-lane hash, a pass at most every 200 ms) off the submitting thread, which reads again and fills only those it hands over; compute queues the console runs ahead get the host's high priority; frames in flight from the title's period (0-3 ahead), at most two planes, presents in token order and "still drawing" for do-not-wait; title memory on the card in one state inside a list (shader access only, a barrier between a write and a later access of its bytes); `vcs-mem`'s card side (`card`): one reserved buffer over the title's 255 GiB window, 64 KiB tiles from 64 MiB heaps mapped only for pages submissions reach (one per physical page, at every address showing it; on a queue of its own the segment's queue waits for), what a submission writes copied out before and after it so only changed bytes land, card MiB mapped logged every 5 s; views and copies past the window's first 2 GiB through view buffers (reserved buffers of 3 GiB, one every GiB, on the same card tiles): a buffer view or a copy must lie within 4 GiB of its resource's start (past it the debug layer removes the device, and the RTX 4090 drops a copy's bytes); a removed device is reported once, at the first host call that fails, with its reason, DRED's breadcrumbs and page fault, and the debug layer's last errors; frame pacing and a flip-model swap chain. Tested with fakes on the CPU and on the RTX 4090 and WARP (debug layer); records real commands through `vcs-gpu-front`'s encoder; unnamed card writes reach `mem` apart (class S). |
| Command lists to the graph | `vcs-gpu-front` | **New.** List calls appended to a stream and decoded on the workers into segments: draws, dispatches, indirect execution (count capped at its maximum and 65,535; a CPU check of records, not yet called at submission), copies, fills, clears, memory waits (with their engine; a wait the console cannot run stops the list on a wait never met, counted), value writes (labels; clock readings name their clock), cache actions. Each work carries its state and what it reads, writes and writes unnamed. Encoder for Direct3D 12 (dispatch, draw, indexed draw, indirect, copies, fill, clears); draws and dispatches take the resource side's host pipeline (never waited for) with its own root signature, and the title's root arguments where the translated shaders read them (each stage's user data: root constants, a table's offset in its heap, root view addresses; root views as root descriptors or one-view tables), rectangles as triangle lists under their pipeline's rectangle stage; texture targets are drawn in their host copies and name no title memory; a present's planes composed into the presenter's output (cleared, each plane's source part scaled bilinearly over its placement, upper planes blended by alpha); each work it cannot record is skipped and counted by kind and reason (in the run's 5-second line); copies and fills inside title memory run as compute passes; tested with fakes on the CPU, and on the RTX 4090 and WARP (debug layer). |
| Device layer | `vcs-device` | **New.** The device the title makes, its queues (one graphics, compute on the console's pipe and slot, one copy), command lists (put limits zero so every call comes to the table; the pipeline shadow, root header tables and CPU state where the inlined code writes them), copy lists as the console's DMA lists, fences whose values live in GPU-uncached title memory, descriptor heaps in the 32-bit window (hinted Interpreted), constant-buffer views as the console writes them, committed resources (every version: with a protected session, in an initial layout, with the formats their views may be cast to), placed ones (in a heap, at an address, or by their component addresses, every version) and reserved ones (given memory of their own until tile mappings are answered), heaps at the alignment they ask (also over an allocation the title made), allocation infos (all three versions: textures at the size of the console's tiled layout, whole swizzle blocks and mip tails, the same on Series X and Series S; by the console's placement rules: 64 KiB pages, 4 MiB multi-sampled, the small placements, laid out as a C structure) and copyable footprints (256-byte pitch and placement, depth and stencil planes), shader-resource, unordered-access and sampler views (also placed and raw) as the card's own words from `vcs-desc`'s encoder, so the title's copies of them stay valid, top- and bottom-of-pipe syncs as flushes, the DXGI device with one adapter and one output (one 3840x2160 60 Hz mode), the custom heap properties of the standard heap types (one coherent pool), frame events and presents on the back end's pacer, query heaps whose resolves are the list's own writes into the buffer (timestamps the GPU clock as the queue passes the resolve, occlusion "visible", statistics zeros: no host query yet); page pools (64 KiB or 2 MiB pages) and the queues' page-mapping copies from them, checked as the console checks them and made with the HLE's page aliasing, so `mem` sees each destination page as a view of the pool page's physical memory (made when called, not yet at their place on the queue); lists answer to the console's own ids of the later list versions. List calls go to `vcs-gpu-front`'s stream; lists executed before their close go as open lists with their kickoffs and close. Not yet: unordered-access counters, descriptor tables, counted occlusion and per-query timestamps, texture copies, bundles. A method not written or an interface not answered to is logged once (with its name when a local names file, kept outside the repository, gives it), counted, and listed with its count at the end of the run, however it ends. Tested on the CPU. |
| Descriptors | `vcs-desc` | **New.** Console descriptors on the host's capped view heap (NVIDIA: about 1,000,000 views); samplers. An encoder of the card's words (16-byte buffer views, 32-byte image views, 16-byte samplers; RDNA2 layout and format numbers) from the API's view and sampler descriptions, the inverse of the decoder, used by the device and by the texture layout library (`GetTextureViewDescriptor`); host views and samplers made from the words at submission, each checked first against its resource as D3D12 checks it (format family, dimension, mips, layers, flags, format support, a buffer view's reach), a view it would refuse left null and counted by reason instead of removing the device (`ViewMaker`: the resource side only says which host resource holds an address; in a run, the card's window buffer for title memory and the host's copies of the title's textures). In a run, the title's largest shader-visible view heap takes the direct region, checked before each submission (write-watch over its pages; a heap the system cannot watch, such as one in pages of physical memory: `mem`'s classes say which of its 64 KiB blocks were written since the last check, from the guards and the one fault handler their copies to the card use, so only those are read; read whole with the oracle, which keeps no such bookkeeping); the encoder binds descriptor tables at their offset in it. Border colours other than the three constants go through a border colour table. Tested on the CPU (round trips through the decoder); device tests read a texture, a raw buffer and a sampler written this way in a dispatch. `vcs-mem`'s `ClassMem` answers what it asks of the Interpreted class; one fence type with `vcs-mem`.  The direct region's buffer slots are raw views (translated shaders read buffers as bytes); a slot a program writes through (its translation says so) becomes a read-write view; an image view with no texture resource behind it gets a host texture of its own description. |
| Program | `vcstore` | **New.** `vcstore run <title>` loads the title, installs every seam (each one nothing fills yet is named in the run's log), starts the work graph and the Direct3D 12 back end, and runs the title; one window, the title's own (made by the HLE, fitted to the screen, its close suspending the title and logging the run's summaries), into which the flip-model swap chain presents, made at the first present after the title has made the window; each run logs to `%LOCALAPPDATA%\vcstore\runs\<date-time>`. `mem` is the classes with the Windows guards on the title's own pages (`--mem-oracle`: "always copy", a diagnostic). The command translator plugs in at one place (`crates/vcstore/src/plug.rs`): `vcs-device`'s device layer and front, `vcs-gpu-front`'s Direct3D 12 encoder over the resource side's host pipelines, title memory on the card (root views, vertex, index and constant buffers at their title address in the window buffer) and `vcs-desc`'s heaps on the host (descriptor tables in the title's view heap); works that need something missing (host command signatures, the title's samplers) are skipped and counted by reason, every 5 s in the log, with card memory mapped and `desc`'s counts; the frame thread takes the title's calls a few at a time and declares its queues. `mem`'s card is the device's (`--no-gpu`: kept in RAM). Frame captures for sharing progress: the first presented frame and the last image, and one every `VCSTORE_CAPTURE_EVERY_S` seconds (off by default), at most 200, as PNGs in the run folder's `frames\` (read back from our own swap chain). Its caption is always "VCStore", whatever the title names it. The title runs offline: its network calls (sockets beyond loopback, name lookups, HTTP, XCurl, certificate downloads, ICMP, network shares, symbol servers, remote COM and registry) fail as on a machine with no network, each logged once as `network blocked: <api>`; there is no switch to turn the network on. Tested on the CPU (the no-title smoke test); first booted on a title, which stopped at its first command list (fixed since). |
| Measurement | `bench` | **New.** Probes on the card; `replay-trace` replays a recorded run through `vcs-mem` on the CPU; `probe-faults` times a guard fault, a re-arm, a write-watch ask and a copy through `vcs-mem`'s Windows guards; `probe-submit` drives the submission path (list calls, decoding, the work graph's workers and submitting thread, the Direct3D 12 back end on the card, `mem` in both modes) on synthetic frames shaped like the title's, with `vcs-gpu-back`'s timers (time in `ExecuteCommandLists`, GPU timestamps around each list, only when the bench asks). |

Measured so far (RTX 4090): the census of the title's memory
(`docs/census-2026-11-30.md`), probe #2 for hot constants (design
part 1), and the replay of a 10-minute trace of the title
(`docs/replay-2026-12-01.md`). The class mechanisms now copy 5.7 % of
what "always copy" copies (139 GB against 2,436 GB; 505 GB before the
follow-up) and land 46 % (373 GB against 815 GB; 661 GB before), with
no difference, for twice the faults (603,000 against 302,000 in 606 s).
On the CPU (`docs/faults-2026-12-01.md`, `bench probe-faults`), one fault
through `vcs-mem`'s Windows guards costs 1.5 to 2.0 µs (p99 under 130 µs
with 16 threads faulting at once), against the 33 to 48 µs at which the
copies saved would pay for it. Re-arming a block costs 1.0 µs (3.1 ms
before the guard table kept each page's own protection while it is open);
with `VCSTORE_FAULT_OPENS_BLOCK` (off, being measured) a block written in
full faults once, for 6.3 µs instead of 23.5 µs.
In the game, the classes are now the default: the menu runs at 6.5
presents a second against 3.2 with "always copy" (0.5 before the
`clzero` loop was emulated whole), with about 100 times fewer bytes
staged, and 43 GB of a run's reads compared byte for byte against title
memory (`VCSTORE_MEM_CHECK_EVERY=20`, 322 checks) showed no difference.
The captures alternate between the menu and black in both modes: the
title's own cycle of about 250 frames.
The submission path (`docs/submit-2026-12-01.md`, `bench probe-submit`,
600 frames, `ClassMem`, before and after measured alternately in one
session): with each segment's spans merged before `mem` (now the
default), the outdoor frame (8,000 draws, 1,000 dispatches) takes 22.9 ms
instead of 59.5 ms, town 19.2 instead of 44.9, light 9.7 instead of 16.4;
outdoors the submitting thread is busy 16.4 ms instead of 55.3 (`mem`'s
staging 13.2 instead of 52.6, now mostly its 30 MB of copies), landing
1.4 ms instead of 15.7, and the card waits for the CPU 5.0 ms instead of
40.3; VIctory takes 51 ms (with the title's shading, which the probe has
not). The next costs are decoding lists at execute on the title's thread
(13.6 ms), the copies in staging, and the busiest worker (7.5 ms, 14 at
p90).
In the title, across one night's boots: 0.5 presents a second before the
`CLZERO`/`MWAITX` work (#59), about 3.2 after it; the first picture came
with #58. With the classes (the default now) the title runs twice as fast (6.5
presents a second, about 100 times fewer bytes staged) and shows the same
menu; both modes alternate the menu with black stretches about every 250
title frames (the title's own cycle, likely an idle state showing the
still-paused movie). 43 GB of a run's reads compared byte for byte against
title memory: no difference.

**Next:** with textures sized as the console's tiled layout, both startup checks pass (Series X boot: the intro movie plays, 120 s with no crash; Series S boot: past startup, about 20 s); then a boot to measure the read-only textures' change check moved to a worker (the `desc:` line's fill counters: `checked_bytes` on the submitting thread was about 6.8 GB every 5 s; now `passes`, `worker_bytes`, `worker_ns` for the worker, and `checked_bytes` only for what it hands over and the hot set). the view heap's check reads only the blocks `mem` saw written (it was the whole heap, 1.2 million slots, at every submission: about 3 s of every 5 s; a boot after: about 14 presents a second instead of 6). The classes are `mem`'s default in a run (boot 43: no byte of 43 GB of reads differed from title memory). The intro movie still pauses: the title's main thread waits on a word the card writes, and no CPU thread writes it (`VCSTORE_WATCH_WAITED=1`): the card's write has to land; `VCSTORE_TRACE_ADDR=<address>:<bytes>` follows every GPU-side write of those bytes from its list call to what a CPU load sees, and a label a later write in flight covered now lands when its queue passes it. Then descriptor tables past the direct region. Diagnostics, off by default: `VCSTORE_SAMPLE=1` (the main thread sampled every millisecond), `VCSTORE_TRACE_IMPORTS=1` (5 s of the title's imports from a movie's pause), `VCSTORE_WATCH_WAITED=1`. Also: measure `VCSTORE_FAULT_OPENS_BLOCK` in a run; on the submission path, decode lists off the title's thread, copy `mem`'s stagings with wide stores, and split large segments across workers (`docs/submit-2026-12-01.md`).

**Cards:** NVIDIA first (RTX 4090 for measurements); correctness checked on
WARP and by AMD testers. Hardware ray tracing and DLSS come after
milestone A.

**Licence:** GPL-3.0 (`LICENSE`). The loader and the emulation of the
console's APIs come from VIctory (GPL-3.0). Their files keep their copyright
notices, and the source of each one is named.

**Rule #1:** nothing from any game is ever stored in this repository
(`docs/asset-policy.md`). You supply your own legally obtained copy of the
title.
