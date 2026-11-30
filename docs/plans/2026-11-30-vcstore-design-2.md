# VCStore — design, part 2: shader, GPU, descriptors, bench

Follows `2026-11-30-vcstore-design.md` (sections 1-2: decisions, crates,
`mem`). Every figure below was measured on VIctory, by the file or commit
named; "VIctory" is the GPL-3 tree VCStore takes its loader and HLE from.

## 3. `shader`

### 3.1 Pipeline: RDNA2 words → IR → DXIL

Decode by table (tested against the public ISA encoding), then an SSA IR
with **two kinds of value**: uniform (SGPRs, SCC, M0, EXEC, VCC) and
per-lane (VGPRs). Every lane mask is a 64-bit uniform value. Then DXIL.

| DXIL writer | For | Against |
|---|---|---|
| **Our own** (start from VIctory's `emit/bitcode.rs`, GPL-3) | No LLVM; writes LLVM 3.7 records and its own container hash, so `dxil.dll` is not needed at run time (`emit/validator.rs`) | We own every DXIL rule |
| HLSL text through `dxcompiler` at run time | The compiler checks everything | Two compiles per shader; no control of wave operations; DXC's memory on top of the driver's |
| A modern LLVM (`inkwell`, `llvm-sys`) | Mature IR | DXIL is frozen at LLVM 3.7 bitcode; a large native dependency |

Decision: our own writer; **validation by `dxil.dll` (`IDxcValidator`) in
tests only**. VIctory's clean-up passes over bitcode grew to 359 KB
(`emit/bitcode/opt.rs`): VCStore cleans up on the IR and the writer stays
dumb.

### 3.2 The scalar/vector model

VIctory turns lane masks into per-lane booleans and wave-wide tests into
per-lane branches (`structure.rs`, `emit/lower.rs`, 665 KB). Three classes
of bug came from that model:

- **Mask read as a number.** A mask rebuilt by a ballot has no bit for lanes
  outside a partial group; on the console the SGPR pair keeps all 64 bits.
  `s_bcnt1` of a complemented compare gave 32 instead of 64 (VIctory
  `c513eeac`).
- **Divergent paths race on NVIDIA.** Per-lane branches let NVIDIA run a
  wave's two paths at different times: LDS exchanged between them raced, and
  a group barrier inside a lane branch kept only its fence. Lights went dark
  in the opening cutscene until such branches were taken wave-wide
  (`docs/wave64-folded.md`).
- **Thread ids.** NVIDIA fills 2-D groups from 16 x 2 tiles, so a wave's first
  flat id is not its base: a 32 x 2 group wrote 32 of 64 words
  (`VICTORY_THREAD_TICKET`).

VCStore keeps the console's model: branches are scalar (uniform), divergence
is EXEC. A vector write keeps the old value where its EXEC bit is clear;
stores, atomics and LDS writes are guarded per lane. Host groups are
one-dimensional and the prologue rebuilds the console's ids. This costs what
the console pays (both sides of a divergent branch run), and the three bugs
above cannot be written.

**Addresses follow the console.** Dword and wider scalar and buffer accesses
drop the two low address bits on the console (RDNA2 ISA, sections 7 and
8.1.7); NVIDIA does not, and VIctory read the wrong dword at offsets 4k+2
(`844200e9`). The IR's memory operations carry the console's rule, so the
lowering cannot forget it.

### 3.3 Wave64 on 32-lane NVIDIA, decided up front

The title runs most compute programs as wave64. D3D12 refuses `WaveSize(64)`
on NVIDIA.

| Form | Exact | Cost (VIctory) |
|---|---|---|
| Exact wave32, when cross-lane code needs ≤ 32 lanes | yes | none |
| Local waves: each half is its own wave | **no**: ballots and counts over 32 | blocky character shadows (`docs/wave64-folded.md`) |
| Folding: two console lanes per host lane | yes | 2x ALU and registers; one compute pair 52-79 ms of card time against ~18 ms on an RTX 3080 Ti; 21.5 → 25.3 fps on a 5070 with it off (`197b0287`) |
| Paired: two host waves per console wave, halves exchanged through LDS at each cross-lane operation | yes | a group barrier per cross-lane operation; VIctory's plain wave64 lowering (`exchange_halves`), its default since `197b0287` |
| Native wave64 | yes | AMD hosts only |

Decision:

1. **The form is chosen per program at translation, from the IR**: the count
   of cross-lane operations, LDS use, register pressure. Exact wave32 when it
   applies, else paired, else folded. Never local waves.
2. **The choice is a function of the program**, so it is part of the
   translation, not a switch.
3. `bench` times each wave64 program in each form on the card (per-pipeline
   timestamps) and the thresholds are set from that table, not guessed.

### 3.4 Translation key

VIctory's key is the BLAKE3 of the translator's sources, 47 named switches,
and about ten switches added by hand when set (`shader_cache.rs`). Two
failures:

- **Any edit to the translator voids every cached translation.**
- **Preload and game computed different keys.** A launcher set fewer switches
  than the preload filled in. The preload translated under one key and the
  game under another. After a 47-minute preload the game found none of it
  (hits = 0) and compiled 645 pipelines while playing, frames of 0.6-6.6 s
  (`a5f5974b`, `3126bff1`).

VCStore:

- **Key = hash(program bytes and metadata) + output version + host facts
  (wave size, view-heap limit) + the switches declared `affects_output` in
  one registry.** A golden test hashes the translations of a synthetic
  corpus and fails until the output version is raised; an `xtask` check
  fails if `shader` reads a switch missing from the registry.
- **One function, `shader::translation_key(&Program, &Settings)`**, called by
  preload, game and replay. `Settings` is built in one place, with no
  defaults filled in by a caller. A test builds it by the preload's path and
  by the game's for the same launcher and asserts equal keys.
- The log prints the key's parts at start; `bench` fails a run whose preload
  and game keys differ.

### 3.5 Pipeline cache sized for 12-32 GB PCs

VIctory keeps one D3D12 pipeline library file (`pipeline/library.rs`).
Read into memory it was 1,352 MB private; mapped whole it reached 4.78 GB on
an RTX run, a save took seconds, and saves pushed the title's pages out on a
32 GB PC. Replacing the file while mapped made pages read as zeros and lost
the device (runs 72, 73, 82). The driver's compiler is a second budget: a
dozen NVIDIA compiles at once ran out of memory and ended the process
(`compilemem.rs`).

| Rule | Why |
|---|---|
| **Shards**: one library per 1/64 of the key space, capped (start: 128 MB) | A library loads whole; a shard is small |
| Open only the shards the area's pipeline list names | Memory follows the scene, not the history |
| **Append-only**: new pipelines go into a new shard; compaction offline, never in a run | No file is replaced while mapped |
| Concurrent compiles bounded by a learned commit cost | VIctory's `compilemem.rs`, from the start |
| Preload in child processes, a few dozen pipelines each | VIctory `warm.rs`: a compiler crash costs one pipeline |

### 3.6 Differential bench against console semantics

Two oracles, both in tests:

1. **A CPU reference interpreter** of the RDNA2 subset the tests use (SALU,
   VALU, EXEC/VCC, lane operations, LDS, buffer and scalar loads; 64 lanes;
   the console's addressing). It runs machine words, not our IR, so it does
   not share the lowering's mistakes. Tests compare it bit for bit with the
   translated DXIL on the card (WARP refused `WaveSize(32)`, `c513eeac`).
2. **The console compiler's output**, as VIctory's Xbox-DXC bench: one HLSL
   source compiled for the console (then translated) and for PC, dispatched
   on the same card. Its outputs are cached in `%LOCALAPPDATA%\vcstore` only.

The interpreter needs nothing under NDA; the second oracle catches what we
did not think to test.

## 4. `gpu-front` / `gpu-back`

### 4.1 Where VIctory's frame goes

- The submitting thread is busy 35.2 ms of a 36.3 ms frame, and the card
  waits for it 14.7 ms (RTX 4090, design part 1).
- That thread also *waits*: 6 ms of a 48 ms preparation for descriptor
  records on the 7900 XTX (`docs/findings.md`); its fork-join refresh costs
  6.6 ms of critical path for 4.7 ms of work (sampling profile, RTX 4090,
  2026-11-30), with "2 to 4 ms a frame of woken, not running yet"
  (`unified-memory-audit.md`, item 7).
- The title makes 45,000-60,000 list calls a frame. Translated inside each
  call, they cost 160-190 ms of processor time, and recording took 55 of
  65 ms (`list/thin.rs`).
- Before a submit line of its own, 58 ms of a 77-79 ms frame was spent inside
  the title's submit calls (`queue/behind.rs`).

### 4.2 The work graph

`gpu-front` builds it; nothing in it is D3D12.

| Node | Made from |
|---|---|
| **List** | One console command list, translated |
| **Wait on memory** | A console wait for a value at an address (its compare, its value) |
| **Label** | A GPU write of a value into title memory at the end of a list (fences, bottom-of-pipe writes) |
| **Queue signal / wait** | The title's fence calls |
| **Present** | The title's present |

Edges: queue order (the title's call order, per queue), a wait to the label
or CPU write that meets it, and a present to the lists before it on its
queue.

### 4.3 Translation on workers

- A list call only appends its arguments to the list's word stream, as on the
  console. VIctory proved it (`VICTORY_THIN`, 75 → 68 ms on the 7900 XTX).
- Workers translate streams in chunks while the title still records, one list
  per worker at a time.
- **Barriers are resolved per list.** A worker records, per resource, the state
  a list needs on entry and the state it leaves. The title's own barriers are
  kept: leaving them out gained nothing to 0.1 ms (`findings.md`).
- **At submit, a stitcher** compares each list's entry needs with the previous
  exit states and inserts a small fix-up list only where they differ.
- Descriptor tables are resolved on the workers too (section 5): two thirds of
  outdoor list translation was descriptor tables (`unified-memory-audit.md`).

### 4.4 The submitting thread only orders

It takes finished nodes in graph order, calls `ExecuteCommandLists`, signals
and waits. No copies, hashing or write-watch queries, and no fork-join over
helpers: that work moves to the workers (per list) or to `mem` (per range).

### 4.5 Memory waits and labels, with `mem`

- A **label** is a G→C write the graph names. `mem` lands it after its fence,
  only its bytes, to every view of the range. Each label lands at its own
  fence, not after a batch.
- A **wait met by a label** in the graph becomes a D3D12 fence wait: card
  order, no CPU.
- A **wait met by the CPU** (the title writes the value): `mem` tells
  `gpu-back` when the watched range is written. A poll every millisecond, as
  VIctory's line does, is the fallback (`queue/behind.rs`).
- A fence the title polls in memory is a label landed early.
- A GPU write the graph cannot name turns its range into class S (part 1,
  safety rule).

### 4.6 Presentation and pacing

- A flip-model swap chain with a waitable object, and at most two frames in
  flight.
- The title's own pacing (its fences and present interval) is obeyed; we add
  no sleep of our own.
- Measured per window: present intervals, the count over 33.3 ms and over
  16.7 ms, refused presents (VIctory `host/pacing.rs`).

### 4.7 What to measure

| Measure | Target for milestone A |
|---|---|
| Submitting thread busy / waiting, per frame | waiting < 1 ms |
| Card idle behind the submitting thread | < 2 ms |
| Worker time per list call | well under 3.5 µs, VIctory's in-call cost |
| Fix-up lists per frame, and their barriers | counted |
| Memory waits met by CPU write vs label | counted |

## 5. `desc`

### 5.1 The numbers

| Fact (VIctory, `descriptor/host.rs`) | Value |
|---|---|
| The title's view heap | a little over 1,000,000 views |
| NVIDIA's shader-visible view heap | 1,000,000 (null slot 999,999) |
| Highest title slot seen in use | about 720,000 |
| Tables asked for in one frame | up to 16,000, while the frame before still holds its own |
| 2^17 dynamic slots | ran out in the opening cutscene |
| 2^18 dynamic slots | ran out as an area streamed in: 1,900 draws dropped in 5 s |
| Slots held until 16 submissions later | 262,144 exhausted, draws dropped (`bug-journal.md`) |
| Slots looked at / mirrored per frame | 400,000 / 40,000, most of them empty (`findings.md`) |

### 5.2 Layout of the host heap

| Region | Holds |
|---|---|
| **Direct** `[0, T)` | Title slots that shaders index by a computed value, at their own index. T is the highest such slot seen (start: 720,896); measured by the census. |
| **Ring** `[T, 1,000,000)` | Tables made per frame, three frames deep |

### 5.3 Rules

- **Descriptors are class "Interpreted" in `mem`.** `mem` tells `desc` which
  64 KiB ranges of the title's heaps were written since the last submission.
  No scan of 400,000 slots.
- **Content-hashed dedup.** One host view per distinct record content,
  reference-counted.
- **Tables by hash.** A table is keyed by the hash of its records. A table
  made in the last three frames with the same hash is reused; otherwise it
  goes into the ring.
- **Lifetime by fence, not by list.** Ring space is freed when the fence of
  the frame that used it passes, never when a list is reset. This is the
  fix for the 16-submission leak.
- **Eviction.** The dedup cache drops the least recently used views once it
  passes its budget. A full ring stalls on the oldest frame's fence and
  counts it; it never drops a draw.
- An index at or past the heap's end reads the null slot, as in VIctory.

### 5.4 Indirect arguments

- Bounded on the card by a small compute pass before the indirect call, with
  no read-back (this changes part 1, which checked them on the CPU).
- A dispatch over 65,535 groups in one dimension is split, not cut. VIctory
  cut it, and the picture showed blocky patches (`findings.md`).
- An out-of-range record is zeroed alone. In VIctory one oversized record
  zeroed every draw after it (`VICTORY_INDIRECT_REST`, `bug-journal.md`).

## 6. `bench`

### 6.1 Tools

| Tool | What | From VIctory |
|---|---|---|
| **In-run A/B** | `VCSTORE_AB=<seconds>,<switch>...`: switches change at a present; all combinations cycle in one run; the first second of each phase is dropped | `ab.rs` |
| **Unattended runs** | Start, load a kept save, run N minutes, stop; run folder in `%LOCALAPPDATA%\vcstore\runs` with settings, log, frame times | `soak.ps1` |
| **Probes** | Synthetic loads on the card (probe #2 is the first) | new |
| **Census** | Per 64 KiB block: writers, readers, aliases, class changes | new (part 1, step 1) |
| **"Always copy" oracle** | `mem` copies everything both ways; reference picture and memory | new |
| **Picture compare** | Frames at fixed presents against the oracle's: per-tile error, threshold | new |
| **Profiles** | Timeline spans per thread, card timestamps per list | `timeline.rs`, `cardmeter.rs` |
| **Shader bench** | Interpreter and console-compiler differentials (3.6); per-program wave64 form timings (3.3) | `xdxc*.rs` |

All outputs stay outside the repository.

### 6.2 Milestone A, in order

The loader and HLE are taken from VIctory, so the title can start from week 1.

| Week | Build | Checkpoint |
|---|---|---|
| 1 | Census on an instrumented VIctory; import `loader` and `hle` with their notices | Class table for 10 min of open world; the title reaches its first D3D12 call in VCStore |
| 2 | `shader`: decoder, IR, bitcode writer, CPU interpreter | 50 interpreter-vs-card tests pass (wave32) |
| 3 | `shader`: scalar model, wave64 forms, translation key, sharded cache | Wave64 tests bit-exact; the preload-equals-game key test passes |
| 4 | `gpu-front`, `gpu-back`: graph, workers, stitched barriers, present | Synthetic lists run on WARP and on the 4090 |
| 5 | `desc`; `mem` in "always copy" mode only | Title menu drawn; oracle pictures recorded |
| 6 | `mem`: G, C→G hot in a GPU upload heap, G→C labels | Picture compare against the oracle passes; watched bytes per frame logged |
| 7 | `mem`: C→G cold, S, budgets | A 16 GB PC profile runs without running out of commit |
| 8 | Open world; fixes | **Milestone A**: 10 minutes, no crash, recognisable picture, frame time read |

Each week's closing commit names its run folder or test log.

## Open questions

1. **Direct region size.** Does the title write view slots past about 720,000
   that shaders index by a computed value? If it does, the direct region and
   the ring no longer fit in 1,000,000 views together.
2. **Wave64 thresholds.** Where does paired stop beating folded? Only the
   per-program timings on the 4090 and a 32-lane mid-range card can tell.
3. **Scalar control flow on NVIDIA.** Predicated programs are longer. Does the
   driver compile them well? The time per compile and the card time are
   measured on the shader bench before week 3 ends.
4. **Shard size.** 128 MB is a guess. Is load time better with fewer, larger
   shards? This is measured with 2,300 pipelines, the count VIctory loaded in
   its opening cutscene.
5. **Memory waits met by the CPU.** How often does that happen, and how far
   is the 1 ms poll from the console's latency?
6. **Dedup key.** Do two descriptor records with the same bytes ever need
   different host views (by the resource's state)? If yes, the key must
   include it.
