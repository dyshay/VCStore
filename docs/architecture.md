# Architecture

How VCStore's parts fit together, and what each crate does today, in
detail. The README keeps the short version; a PR that changes what a part
can do updates its section here (and the README's one-line row), and a PR
that changes a part's role or the data flow updates both diagrams.

## Data flow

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
    D["vcs-desc<br/>console descriptors → host heaps"] -- "the title's view and sampler heaps on the host's,<br/>checked before each submission" --> B
    DEV -- "views and samplers as the card's words;<br/>view and sampler heaps made and released" --> D
    M -- "the heaps' 64 KiB blocks<br/>written since the last check" --> D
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

## Loader, executable format (`vcs-loader`, `vcs-pe`, `vcs-core`)

Taken from VIctory (GPL-3.0); the source of each file is named in its header.

AMD-only instructions emulated (clean room): a `CLZERO` clearing loop in one exception, with no region walk per line; `MWAITX` waits for its monitored line to change (or its timer); `MONITORX`/`MWAITX` places are rewritten as no-ops at their first fault, so a spin-wait runs without exceptions; a `CLZERO` clearing loop is rewritten at its first fault as a jump to a copy of the loop that clears the line with plain stores, so unrolled clearing code stops trapping on hosts without `CLZERO` (#116). An `EXTRQ`/`INSERTQ` place (SSE4a, absent on Intel) is rewritten at its first fault as a jump to SSE2 code of ours that computes the same result, runs the instructions the jump covered (moved by an x86-64 length decoder, `RIP`-relative operands kept on their targets) and jumps back (#135). Places that cannot be rewritten (a lone `CLZERO`, a jump that would cross a quadword or cover a branch or an instruction the decoder does not move) stay emulated; the run's 5-second exceptions line counts the places patched (`clzero_loop`, `sse4a`, `wait`) and skipped by reason (`sites=`: `no_short_form`, `crosses_quadword`, `no_room_in_reach`, `neighbour_branch`, `neighbour_unknown`, `not_writable`, `bytes_changed`). `VCSTORE_WATCH_WAITED=1` (a diagnostic, off by default) logs who writes the place a spin-wait waits on.

## Console APIs (HLE) (`vcs-hle`)

Taken from VIctory (GPL-3.0); the source of each file is named in its header.

Every write into title memory goes through `vcs-mem`, with the console's memory types as class hints (command buffers, write-combined GPU-read-only, GPU-uncached fence memory) and caching fixed at reservation. Kernel writes into memory `mem` does not map (the title image's own data, the host's heap) are skipped, not refused. Graphics addresses as the console gives them: the 32-bit window at 2-4 GB (1-4 GB with the legacy flag), the rest above 4 GB up to the page tables' end (159 GB by default).

The title's memory figures (`XMemGetWorkingSetStatistics`, `GlobalMemoryStatusEx`) are its own memory against the console's budget in the advanced configuration (Series X 13,312 MiB, 10 GiB of it GPU-optimal; Series S 8,572 MiB, 8,032 MiB GPU-optimal), less what it handed the system: what it committed through XMem, its physical pages, `XMemAlloc`'s heap blocks and its images, each in the bandwidth class its flags ask for (graphics memory GPU-optimal by default), standard memory past its range spilling into GPU-optimal memory. Our own memory (the card's copies, the host driver's) is not counted. Not yet counted: the title's own `VirtualAlloc`, its Win32 heaps and its thread stacks.

DirectStorage (`dstorage.rs`) unpacks BCPack with tables read from the user's own file (`VCSTORE_BCPACK_TABLES`, else `%LOCALAPPDATA%\vcstore\local\bcpack-tables.bin`), never shipped; without one, BCPack requests fail. Every 5 s, while the title has reads in flight or pending, the log has a `dstorage in the last 5 s` line: reads enqueued, finished, failed and still pending, MiB, and the inflates and unpacks with their total and longest time.

## Shader translator (RDNA2 to DXIL) (`vcs-shader`)

Taken from VIctory (GPL-3.0); the source of each file is named in its header.

Wave64 on 32-lane cards, DXIL writer. Constant buffers are read as raw bytes (a table's from its own slot where the heap has no room for raw twins, a root one as a root SRV).

A console wave64 first-lane read (`v_readfirstlane_b32`) reads the first active lane of all 64, which on a 32-lane card may be in the other host wave. Where its operand may differ between lanes the program crosses halves (the two host waves exchange it, or a form where they can is taken), and the local form (each host wave on its own) refuses it as not the allocation idiom; a first-lane read of a value every lane holds alike stays a plain host read (#172).

## Textures, formats, pipelines (`vcs-formats`, `vcs-res`, `vcs-pipeline`)

Taken from VIctory (GPL-3.0); in `vcs-res`, the files that name VIctory on their first line.

- One translation key for preload and game.
- Each pipeline object carries the console's 8-dword packet at 0x10 (header, context hash with the tessellation and geometry bits, wave32 bit of compute pipelines, the object's address and a serial), which the title's inlined code copies and reads.
- Every pipeline creation of the console's device is answered: plain and extended graphics and compute descriptions (with their graphics state), streams (the console's own subobjects and the later standard ones included), derived pipelines (sharing their source's shaders, holding it), compute pipelines serialized by the console (`VCSTORE_DESERIALIZE_COMPUTE=1`, off: refused, the title makes them from its containers)
- The depth bounds test is on in a graphics pipeline whose depth-stencil description (1 or 2) enables it, unless the console's depth-stencil options turn it off (stream or derived); it is part of the library name, and the pipeline is made as a stream with `DepthBoundsTestEnable` (a host without the test makes it without, logged) (#191).
- Serialized graphics pipelines are refused (their layouts are not decoded yet; `VCSTORE_DESERIALIZE_DUMP` saves them), serializing and the title's pipeline library are unsupported, as on a retail console.
- Host pipelines are made on the run's device by workers on first ask (`host_pipeline_of`, by the packet's serial; never waited for there), with translated shaders cached on disk and compiled pipelines in an adapter-specific D3D12 library under the cache directory. Library names include the translator/settings fingerprint, translated shader bytes, root signature and graphics state, so a translator change cannot reuse an old pipeline. Pipelines with static samplers are stored only when their sampler positions were primed: the samplers of the cache's list are made first, in its order, when the host is installed. A build put off for memory backs off (1 s doubling to 32 s), and one the driver refuses for memory 8 times is refused for the run.

## Memory model (`vcs-mem`)

New in VCStore.

- Six classes per address range over time, each checked against an "always copy" oracle on traces, and the title's recorded 10-minute trace replayed through both with no difference.
- Trace format v2 (unnamed card writes, aliases, reads racing the card, submissions retired alone).
- A submission retires on its own queue (`retire_one`): what its card changed lands then, also under a later submission still in flight that declared the same range (the title is told of the first one then; before, those bytes were left to the later one, which landed them at its own retire if they lay between its copies out, and never otherwise). A landing leaves out the bytes an earlier landing brought while it was in flight and that are still those, so another submission's stores between its copies do not land twice, the second time over what the title stored since. The 5-second line counts both, and the write bytes changing hands in flight.
- Landings write only the bytes the card changed, run by run (the card side's diff compares 32 bytes at a time and gives byte-exact runs). The runs go into title memory with plain stores that fail instead of faulting (`win/safecopy.rs`; a fault goes to the copy's failing exit in the handler, then the OS's copy takes the rest), not one system call each; the 5-second line `landing in the last 5 s` counts runs, pages, bytes, system calls and ms.
- Follows the title's GPU page protection past a range's first class (#139): a card write is cut where the title maps its view GPU-read-only or not GPU-visible (the console's card faults there), so those bytes are never declared written and never land. Where the title said nothing of the GPU it may write. With `VCSTORE_MEM_SKIP_UNCACHED_COMPARE` a landing also does not read the title's bytes back to compare through a write-combined or uncached view. Both counted in the run log (whole run).
- Lands only the bytes a card write changed; interpreted ranges copied where written, and told to `vcs-desc` (`interpreted_written`, a read that never faults); class S: a named card write leaves waits on the card for its first reader; hot ranges the card also writes stay hot.
- A card write makes stale (#140) only the bytes the card changed, when it lands, not all it declares when it is submitted. A declared write names what the card may write, often a whole buffer; made stale whole, it was staged again at its next use though neither side had changed most of it. A byte that was fresh when the write was submitted stays fresh unless the card changed it or a CPU write to it was seen, as for any other byte. All of a write still goes stale where the card could not bring it back (the card side says so: `changes_known`), where an earlier submission is still in flight over the same bytes (submissions retired out of order), and where no write in flight covers the bytes any more at its retire. While it was behind a switch it was replayed against the same runs without it and against the oracle: every submission read the same bytes on the card. The 5-second line `staging in the last 5 s` counts the bytes staged, those kept fresh by the rule, and those made stale with no look at what was written.
- What is staged goes to the card in few pieces (#171). With only changed bytes going stale, a range a program stores a few bytes into at every record holds millions of stale runs of a few bytes. Runs within 64 KiB of one another are read from title memory with one read and booked once; runs within 64 bytes of one another go to the card as one piece, with the fresh bytes between them (not where something between them is in flight or left on the card), since the host makes one copy on the card for each piece; a landing's runs are made fresh in one pass. Measured on an RTX 4090 in one scene: 0.48 frames a second against 0.42 before these and #192, and 0.35 with views declared whole but one piece a run. The 5-second line `copies to the card` counts stale parts, reads of title memory, pieces staged and the fresh bytes sent between joined parts.
- A diagnostic, `VCSTORE_MEM_CHECK_EVERY=N` (off): every N submissions (the first from there that names title memory), the bytes it reads that the classes hold fresh on the card (so did not stage) are read back from the card and compared with the title's, up to 128 MiB a check, each check going on from where the last stopped; the first that differ are logged with their class and block.
- For a run: a front many threads call at once (what the HLE says never waits for the submitting thread), and on Windows the guards (`VirtualProtect`, write-watch), one fault handler (guards answered without taking the submitting thread's lock; the gaps of the HLE's mapping changes waited out) and the title's side (copies that fail instead of faulting).

## Work graph and submission (`vcs-graph`)

New in VCStore.

Segments between memory waits, translated on worker threads; the submit thread only orders. Calls taken a few at a time, so the title can wait on the CPU mid-frame; lists run before they are closed (kickoffs), later work held behind an open list. An unmet wait stays unmet (a watchdog logs and dumps what holds each queue); comparison codes outside 1-8 are refused. One graphics queue; compute queues on the console's pipe and slot; wait engines, flush flags, frame tokens and DMA operations carried, those with no host path reported.

## Direct3D 12 back end (`vcs-gpu-back`)

New in VCStore.

- Runs the work graph on direct, compute and copy queues with a fence per submission
- Enhanced barriers (legacy fallback), lifted to the direct queue when a queue cannot make them
- `vcs-mem`'s staged uploads before the segments that read them, all on one upload queue that takes no title wait, in the order `mem` staged them; every segment's queue waits on the card for the copies run so far, its own or not (a segment that staged nothing reads bytes another one staged), so what `mem` holds fresh is on the card for every queue after it (each segment's spans sorted and merged before `mem` takes them; a staging larger than the 64 MiB upload ring streams through it in calls of their own)
- Labels and title memory landed when their own queue passes them (no deadlock when an earlier queue waits for the CPU)
- Set-bits, clear-bits and add labels performed on the value in title memory through `vcs-mem` (any mode) and timestamps read as they pass from the clock the title is given for its queues (the performance counter: its timestamp frequency and both halves of its clock calibration; before, the card's own timestamp, at another frequency and origin)
- Host copies of the title's textures the card writes (render targets, depth, unordered access; back buffers among them), made when the title creates them, castable to every colour format of their size where the card allows it, as the console views them (a depth buffer's copy is a depth buffer alone; a use the host refuses for a format is left out and logged)
- Render targets and unordered-access textures in a format the card does not both draw to and write through typed unordered access (B5G5R5A1 and B4G4R4A4 by 8-bit RGBA, R9G9B9E5 by 16-bit float RGBA, which the console renders to) are made in the stand-in, only where `CheckFeatureSupport` refuses the format; pipelines (`vcs-res`), target views (`vcs-gpu-front`) and shader views (`vcs-desc`) ask the same `vcs_desc::d3d12::target_stand_in`, so they agree. Copies between a stood-in texture and its own format are refused with a reason of their own (counted; a conversion pass waits for a run that needs one). Target views the card refuses for their format are counted by format on the desc line.
- Host copies of the textures the card only reads, made when a view first names one and filled before the next submission on its queue (title bytes detiled on the PC with the console's layout), filled again when their bytes changed: a worker thread hashes them in turn (eight-lane hash, a pass at most every 200 ms) off the submitting thread, which reads again and fills only those it hands over (with `VCSTORE_FILL_WRITTEN`, only the copies `mem` saw written since its last pass; `VCSTORE_FILL_HASH_MBPS` caps its bytes; the submitting thread does not read again a copy `mem` saw unwritten since a read that matched its fill); fills are detiled into one 256 MiB upload ring
- Host copies for image views the title makes from memory with no resource behind them (a pool it streams textures through): one per description, released when a new description overlaps another texture's bytes and no direct slot names it any more (two used together are kept together), when `mem` no longer maps it, or when the title creates a texture over it; a released copy's address gets another view generation, the direct slots naming it are made null, and its texture is kept until every list opened before the release has run and every queue has passed it. Copies no draw table named lately are idle (`VCSTORE_VIEW_IDLE`), still checked and filled again; idle copies over the card's local budget are released, least recently named first (`VCSTORE_VIEW_LRU`)
- Compute queues the console runs ahead get the host's high priority
- Frames in flight from the title's period (0-3 ahead), at most two planes, presents in token order and "still drawing" for do-not-wait
- Title memory on the card in one state inside a list (shader access only, a barrier between a write and a later access of its bytes)
- `vcs-mem`'s card side (`card`): one reserved buffer over the title's 255 GiB window, 64 KiB tiles from 64 MiB heaps mapped only for pages submissions reach (one per physical page, at every address showing it; on a queue of its own every queue waits for before running more: fresh mappings at once, unmappings and changes after the work every queue has in flight, up to a fence wait not met yet; a dropped tile is given out again only once its unmapping is sent), what a submission writes copied out before and after it so only changed bytes land (with `VCSTORE_CARD_DIFF`, compared on the card instead: a baseline copy on the card and a compute pass that brings back only the changed 64-byte chunks with a byte mask, and a hash of each unchanged one for `mem`'s compare with the title); with `VCSTORE_CARD_PIECES`, hashed by 64 KiB tiles on the card before and after instead: only tiles whose hash changed come back, compared on the CPU, their bytes before from the CPU's copy of the tile when the card's hash confirms it, else from a copy on the card; a large write (16 MiB or more through one range, or more in all than is copied out: a program's buffer declared whole) always goes that way, in batches of 4,096 tiles up to 1 GiB a submission; card MiB mapped and remaps that waited (or were bounded by a fence wait) logged every 5 s
- Views and copies past the window's first 2 GiB through view buffers (reserved buffers of 3 GiB, one every GiB, on the same card tiles): a buffer view or a copy must lie within 4 GiB of its resource's start (past it the debug layer removes the device, and the RTX 4090 drops a copy's bytes)
- The directory of title memory by address (`directory`), for translated shaders that read or write through a raw pointer (the ray-tracing structure builder and the programs that walk its structures): one entry per 64 KiB page of the 256 GiB the shaders reach, naming the copy that holds it and the page's first byte there; copy 1 is the window buffer's first 3 GiB (pages of the window's first 2 GiB), copy `k` is view buffer `k` (pages of the window's `k`-th GiB); the copies' raw views sit in the view heap's own slots after a null view; entries are sent only when a copy appears (the card makes a view buffer), on the card's queue with that submission's mappings, so a work never reads a stale entry, only zeros where a copy is new; fault notes bound but not read back yet
- A diagnostic of the programs that reach title memory by address (#171): what they read and store at addresses they compute is named by no submission. Every 5 seconds in which such works ran, the run's log counts them, with their root read-write views and the title addresses their root constants hold by 16 MiB of title addresses (`vcs-gpu-front`'s `byaddr`), and the pages they reached that the card has no copy of, read back from the directory's fault notes (`CardShared::fault_notes`).
- The heap's table of strides (`tables`), for translated shaders that pick a buffer view from the heap or a table by an index they compute: a dword per view-heap slot, the stride of the buffer view it holds (a raw view, stride 0, takes 1 so it still reads as a buffer; integer formats marked for 16-bit typed stores; 0 for anything else) and, in bits 24 to 27, the view's bias: a raw view starts on 16 bytes of its buffer, so a buffer slot's raw view starts at the 16-byte line holding the title's address and translated shaders add the bytes past that line to every raw byte offset through a slot they take from the heap or a table (#188), kept by `vcs-desc` as it places each slot; only the 4 KiB blocks that changed are copied in, on the card's queue at the submission's mapping (a few lists and upload buffers in turn), which the submission's queue waits for
- A removed device is reported once, at the first host call that fails, with its reason, DRED's breadcrumbs and page fault, and the debug layer's last errors
- Frame pacing and a flip-model swap chain. The console's cadence (`pacing::Cadence`, used by `vcs-device`'s frame events and presents): origins on the title's interval at its scheduled offset (a late title takes the latest one at once, missed ones are not handed out), a token taken on a timed-out wait begins its frame early and its present waits for that origin, presents without a token return at most once an interval, an immediate present signals the next origin; the title runs at the interval it asked for (`VCSTORE_UNPACED=1` lifts it, for measuring).
- Tested with fakes on the CPU and on the RTX 4090 and WARP (debug layer); records real commands through `vcs-gpu-front`'s encoder; unnamed card writes reach `mem` apart (class S).

## Command lists to the graph (`vcs-gpu-front`)

New in VCStore.

- List calls appended to a stream and decoded on the workers into segments: draws, dispatches, indirect execution (count capped at its maximum and 65,535; every record copied and bounded on the card before it runs, by a compute pass shared by a segment's executions whose records no earlier work of it writes: a dispatch past 65,535 groups in a dimension runs as several, each told the group it starts at (a group offset in its user data that every translated compute program adds to its group id; direct dispatches cut on the CPU, indirect records cut by the pass into up to 32 pieces run by a second execution right after; under a program of the host's own, or past that room, it runs nothing), one past 2^28 groups in all runs nothing, an indexed draw stays within its bound index buffer, a draw past 2^30 vertices times instances draws nothing: only what no frame runs; each counted on the card by reason, with the last dispatch and draw zeroed; mesh dispatches behind `VCSTORE_MESH_INDIRECT`: indirect ones read their records from a copy a compute pass made safe on the card (X past 65,535 zeroed, Y and Z 1, counted on the card; one pass for a segment's executions whose records no earlier work of it writes), direct ones (`DispatchMesh`, and `DispatchMeshX` as a plain launch of the mesh program; a payload or an amplification launch is refused with its reason); a census of each signature's first 64 records in the log), copies, fills, clears, memory waits (with their engine; a wait the console cannot run stops the list on a wait never met, counted), value writes (labels; clock readings name their clock), cache actions.
- Each work carries its state and what it reads, writes and writes unnamed; depth/stencil clears name only the aspects selected, and DSV draws track the stencil plane separately.
- List calls appended to a stream and decoded on the workers into segments: draws, dispatches, indirect execution (count capped at its maximum and 65,535; a CPU check of records, not yet called at submission), copies, fills, clears, memory waits (with their engine; a wait the console cannot run stops the list on a wait never met, counted), value writes (labels; clock readings name their clock), cache actions.
- A work reads the buffer views of every entry of its descriptor tables that its pipeline's programs load a descriptor from, write through or pick by a root constant (32 entries of each table at least); before, the first 32 entries alone, so a program that loads the descriptor at entry 86 of its table ran on whatever the card last held of that buffer.
- Each work carries its state and what it reads, writes and writes unnamed; a work whose programs pick buffers from the whole view heap reads every buffer view the direct region holds (cut to the resources holding them, kept until the heap or the resources change).
- Encoder for Direct3D 12 (dispatch, draw, indexed draw, indirect, copies, fill, clears)
- Draws and dispatches take the resource side's host pipeline (never waited for) with its own root signature, and the title's root arguments where the translated shaders read them (each stage's user data: root constants, a table's offset in its heap, root view addresses, the title address of a buffer view in a table entry (read from the descriptor the heap holds at recording; 0, counted, when the entry is no buffer view), the slot of the views of title memory by address; root views as root descriptors or one-view tables; the directory of title memory by address, its fault notes and the heap's table of strides as root descriptors), rectangles as triangle lists under their pipeline's rectangle stage
- Every card write is declared (#171). A buffer view a program writes through a descriptor-table entry is declared whole, as an unnamed write: to its end within the title resource that holds it (not its first 16 MiB: a store past that never landed), and by its address range, as far as `mem` maps it from its address, when no title resource holds it (it was not taken). A program that reaches title memory by address (the ray-tracing structure builder) declares what its root read-write views name; those writes stay on the card, but for its size outputs. The 5-second line `card writes in the last 5 s` counts the works and bytes of each case, and the bytes left out of a declaration.
- Texture targets are drawn in their host copies and name no title memory
- Depth bounds are list state (0 to 1 until set), carried by each draw and set on the host list (`OMSetDepthBounds`) for draws with a depth target, where the host has the test (#191)
- A present's planes composed into the presenter's output (cleared, each plane's source part scaled bilinearly over its placement, upper planes blended by alpha)
- Each work it cannot record is skipped and counted by kind and reason (in the run's 5-second line)
- Copies and fills inside title memory run as compute passes
- A census of the GPU events `mem` does not model yet (#175), for the run's log only: value writes by timing (bottom-of-pipe, top-of-pipe, end-of-stage), clock readings (GPU, system), labels with more work after them in their segment (landed at the segment's end, later than the console writes them), and, from `vcs-device`, the queues' page-mapping copies, batches and clears (ranges, 64 KiB pages changed, refusals), tile-mapping updates and copies, timestamp queries ended and resolved; each with its count and first time, in the 5-second line when it changed (`gpu events (whole run)`) and at the end of the run. Labels are counted per list built, which is at each submission.
- Tested with fakes on the CPU, and on the RTX 4090 and WARP (debug layer).

## Device layer (`vcs-device`)

New in VCStore.

- The device the title makes, its queues (one graphics, compute on the console's pipe and slot, one copy), command lists (put limits zero so every call comes to the table; the pipeline shadow, root header tables and CPU state where the inlined code writes them), copy lists as the console's DMA lists, fences whose values live in GPU-uncached title memory, descriptor heaps in the 32-bit window (hinted Interpreted), constant-buffer views as the console writes them, committed resources (every version: with a protected session, in an initial layout, with the formats their views may be cast to), placed ones (in a heap, at an address, or by their component addresses, every version) and reserved ones (given memory of their own until tile mappings are answered), heaps at the alignment they ask (also over an allocation the title made), allocation infos (all three versions: textures at the size of the console's tiled layout, whole swizzle blocks and mip tails, the same on Series X and Series S; by the console's placement rules: 64 KiB pages, 4 MiB multi-sampled, the small placements, laid out as a C structure) and copyable footprints (256-byte pitch and placement, depth and stencil planes), shader-resource, unordered-access and sampler views (also placed and raw) as the card's own words from `vcs-desc`'s encoder, so the title's copies of them stay valid, top- and bottom-of-pipe syncs as flushes, the DXGI device with one adapter and one output (one 3840x2160 60 Hz mode), the custom heap properties of the standard heap types (one coherent pool), frame events and presents on the back end's pacer, query heaps whose resolves are the list's own writes into the buffer (timestamps the GPU clock as the queue passes the resolve, occlusion "visible", statistics zeros: no host query yet)
- Page pools (64 KiB or 2 MiB pages) and the queues' page-mapping copies from them, checked as the console checks them and made with the HLE's page aliasing, so `mem` sees each destination page as a view of the pool page's physical memory (made when called, not yet at their place on the queue)
- Lists answer to the console's own ids of the later list versions.
- The queues' tile-mapping updates and copies of reserved resources are answered with nothing done, and counted with the page-mapping copies and timestamp queries in `vcs-gpu-front`'s GPU-event census (#175).
- List calls go to `vcs-gpu-front`'s stream; lists executed before their close go as open lists with their kickoffs and close.
- The console's depth bounds setter (min, max; a NaN bound taken as 0) goes to the stream as list state; it was answered quietly before (#191).
- Texture-region copies (the console's form with copy flags, which its plain one calls): a texture side as its subresource, a placed side at its title address with the bytes its rows cover; the host copies between its textures and the card's copy of title memory, and skips (with the reason) a side it keeps no texture for, a footprint at the console's 256-byte placement where D3D12 asks 512, or a region D3D12 would refuse. Between textures whose formats D3D12 does not copy between but whose elements (texels, or blocks of a compressed format) have one size, the copy goes through rows of a buffer of the list's own, element for element; other pairs are refused and counted by format pair in the log (#177). With `VCSTORE_TEXCOPY_LAND` (off while measured: an opening boot with it crashed in loading), a copy into a texture the card only reads also writes its elements into the texture's title memory on the card, in its console layout (linear, pattern and XOR modes), by a compute pass, and declares that slice's bytes read and written, so they land in title memory and its fills read them there (#177); where it cannot (a list that runs no shader, elements under 4 bytes, a layout the pass does not take) it stays in the host copy alone, counted by reason.
- Not yet: unordered-access counters, descriptor tables, counted occlusion and per-query timestamps, bundles, and (by default) texture-region copies into textures the card only reads landing in title memory.
- A method not written or an interface not answered to is logged once (with its name when a local names file, kept outside the repository, gives it), counted, and listed with its count at the end of the run, however it ends. Methods answered quietly (success, nothing done: markers, hints, shading rates) are counted too and listed after them. Each method's line gives its first and last call, in seconds from the run's start (#173).
- Tested on the CPU.

## Descriptors (`vcs-desc`)

New in VCStore.

- Console descriptors on the host's capped view heap (NVIDIA: about 1,000,000 views); samplers.
- An encoder of the card's words (16-byte buffer views, 32-byte image views, 16-byte samplers; RDNA2 layout and format numbers) from the API's view and sampler descriptions, the inverse of the decoder, used by the device and by the texture layout library (`GetTextureViewDescriptor`)
- Host views and samplers made from the words at submission, each checked first against its resource as D3D12 checks it (format family, dimension, mips, layers, flags, format support, a buffer view's reach), a view it would refuse left null and counted by reason instead of removing the device (`ViewMaker`: the resource side only says which host resource holds an address; in a run, the card's window buffer for title memory and the host's copies of the title's textures).
- In a run, the title's largest shader-visible view heap takes the direct region, checked before each submission (write-watch over its pages; a heap the system cannot watch, such as one in pages of physical memory: `mem`'s classes say which of its 64 KiB blocks were written since the last check, from the guards and the one fault handler their copies to the card use, so only those are read; read whole with the oracle, which keeps no such bookkeeping)
- The encoder binds descriptor tables at their offset in it.
- A table past the direct region (the title's heap holds 1,245,184 slots, the direct region about 720,896) is made in the host heap's ring when the encoder records the work: its entries read from title memory at recording (after the title's own submission), checked and made as the direct ones are, as many as the work's programs read (their ranges' declared registers; 64 when a range is undeclared or unbounded, counted as capped), reused by content within the last half of the ring. Root views the host binds as one-view tables get a raw view of the title resource that holds them, in the same ring; one the title points into memory of its own (no resource holds its address) reaches as far as `mem` maps title memory from its address without a gap, 2 GiB at most (`mem`'s `mapped_run`, `vcs-gpu-front`'s `view_end`), the same reach the front declares for the work, so the card reads zeros past what `mem` brought to it (#169).
- A list is recorded before its submission's fence exists, so its ring tables are held: the segment carries the holds, the submission gives them its fence, and the landed prefix frees them; a held run is never freed, and a full ring skips the work, counted, rather than overwrite a table in use.
- Device tests: a table outside the direct region read through the ring, and a one-view table bounding a shader's writes. Boot 82 (Series X): skipped works from thousands to 1; 644,968 ring tables (548,479 made, none capped) and 37,693 one-view tables, at most 419 of the ring's 279,102 slots in use, no wrap, never full.
- The title's samplers: the device layer tells of each shader-visible sampler heap (bounded or unbounded); the largest takes the host sampler heap's direct region (1,024 slots, at their own index), checked before each submission as the view heap is. Each slot's 4 words become a host sampler (`views::host_sampler`): mag, min, mip filters, minimum and maximum reductions, comparison (a real test only), anisotropy ratio, address modes per axis, LOD range and bias, border colour (constant or from the table), texel coordinates (`CreateSampler2` where the card has them). What D3D12 has no equivalent for takes the nearest (half-border modes, mirror once to the border, a separate depth filter, anisotropic point, point mips under anisotropy without the host's filter for it, anisotropy threshold and bias, truncation, degamma) and is logged once per kind. Every slot holds the default sampler until the title's words take it.
- Sampler tables: the user-data value is the table's byte offset in the host sampler heap (16 bytes a slot). In place in the direct region; past it, a table of the cache (1,023 slots) made from the entries read at recording, as many as the programs' sampler ranges declare (16 when unknown), found again by content and held until its list's submission has passed; a cache full of tables in use skips the work, counted.
- Each host slot's word in the heap's table of strides is written as the slot is placed (direct slots at the check, ring tables when made); the direct region's buffer views are listed with a version for works that pick buffers from the whole heap.
- The view heap keeps its last 256 slots before the null slot for the host's own views (the copies of title memory by address), off the ring's end: translated shaders' clamp to the null slot leaves them reachable.
- Border colours other than the three constants go through a border colour table.
- Tested on the CPU (round trips through the decoder, the word-to-sampler mapping field by field); device tests read a texture, a raw buffer and a sampler written this way in a dispatch, and sample with point, linear, clamped and wrapped title samplers from the direct region and from the cache.
- `vcs-mem`'s `ClassMem` answers what it asks of the Interpreted class; one fence type with `vcs-mem`.
- The direct region's buffer slots are raw views (translated shaders read buffers as bytes); a slot a program writes through (its translation says so) becomes a read-write view; an image view with no texture resource behind it gets a host texture of its own description.
- View generations: host views are cached by the title's words and the generation of the resource they name, which is the number of the title resource holding the address (never given twice). A texture placed where a released one was (an interface's images on a new screen) therefore gets a view of its own, never the released one's (whose host copy goes once the card is done with it). The device layer's registry keeps the spans where textures were added or removed, and each check passes them to `resource_moved`, so direct slots whose words did not change are made again. Before this, the same words found the old view, and an NVIDIA card hung on the first frames of each new screen (boots 82 to 95; boot 97 went through every setup screen with no removal).
- Views refused are counted by reason and by the kind of resource (depth, render target, unordered access, neither), and the most refused by view format, on the desc line.
- Typed nulls: a view that cannot be made (no host copy, refused) reads a null of the kind its host view would have had (image dimension, raw buffer, read-only or read-write); words that are no view get a 2D null. A null read through a view of another kind is undefined, and an NVIDIA card hung on a 2D null read as an array.

## Program (`vcstore`)

New in VCStore.

- `vcstore run <title>` loads the title, installs every seam (each one nothing fills yet is named in the run's log), starts the work graph and the Direct3D 12 back end, and runs the title
- One window, the title's own (made by the HLE, fitted to the screen, its close suspending the title and logging the run's summaries), into which the flip-model swap chain presents, made at the first present after the title has made the window
- Each run logs to `%LOCALAPPDATA%\vcstore\runs\<date-time>`.
- `mem` is the classes with the Windows guards on the title's own pages (`--mem-oracle`: "always copy", a diagnostic).
- The command translator plugs in at one place (`crates/vcstore/src/plug.rs`): `vcs-device`'s device layer and front, `vcs-gpu-front`'s Direct3D 12 encoder over the resource side's host pipelines, title memory on the card (root views, vertex, index and constant buffers at their title address in the window buffer) and `vcs-desc`'s heaps on the host (descriptor tables in the title's view heap)
- Host command signatures made on first use from the one the title made through the device layer (no root arguments: the host's root parameters are the translated shaders'); a signature the host cannot run as the title meant (root arguments, a pipeline or descriptor table set per record, bytes before the work, mesh or ray dispatches, dispatches counted in threads) is refused once, counted by reason every 5 s in the log
- Works that need something missing (room for a table, a signature the host cannot run) are skipped and counted by reason, every 5 s in the log, with card memory mapped and `desc`'s counts
- The frame thread takes the title's calls a few at a time and declares its queues.
- `mem`'s card is the device's (`--no-gpu`: kept in RAM).
- Frame captures for sharing progress: the first presented frame and the last image, and one every `VCSTORE_CAPTURE_EVERY_S` seconds (off by default), at most 200, as PNGs in the run folder's `frames\` (read back from our own swap chain).
- Its caption is always "VCStore", whatever the title names it.
- The title runs offline: its network calls (sockets beyond loopback, name lookups, HTTP, XCurl, certificate downloads, ICMP, network shares, symbol servers, remote COM and registry) fail as on a machine with no network, each logged once as `network blocked: <api>`; there is no switch to turn the network on.
- Tested on the CPU (the no-title smoke test); first booted on a title, which stopped at its first command list (fixed since).

## Measurement (`bench`)

New in VCStore.

Probes on the card; `replay-trace` replays a recorded run through `vcs-mem` on the CPU; `probe-faults` times a guard fault, a re-arm, a write-watch ask and a copy through `vcs-mem`'s Windows guards; `probe-submit` drives the submission path (list calls, decoding, the work graph's workers and submitting thread, the Direct3D 12 back end on the card, `mem` in both modes) on synthetic frames shaped like the title's, with `vcs-gpu-back`'s timers (time in `ExecuteCommandLists`, GPU timestamps around each list, only when the bench asks).
