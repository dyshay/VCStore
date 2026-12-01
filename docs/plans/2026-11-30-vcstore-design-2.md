# VCStore — design, part 2: shader, GPU, descriptors, bench

Follows `2026-11-30-vcstore-design.md` (decisions, crates, `mem`). Each
figure names where it comes from: a VIctory file, line or commit, a run, or
a profile kept outside the repository; figures from testers' profiles on an
upstream issue say so **(R11)**. "VIctory" is the GPL-3 tree VCStore takes
its loader, HLE, shader translator and resource side from **(D)**.

Changed points are marked **(D)** for the user's decision of 2026-11-30 and
**(R1)**-**(R12)** for the review corrections.

## 3. `shader` **(D)**

### 3.1 What is taken, what is added

The translator is **taken from VIctory**, with its notices and origin named
per file: decode, the IR and lowering (`structure.rs`, `emit/lower.rs`),
exact wave32 and the wave64 paired and local forms, the bitcode writer
(`emit/bitcode.rs`) and its container hash, so `dxil.dll` is not needed at
run time (`emit/validator.rs`). It is not rewritten for milestone A.

VCStore adds three things over it:

1. **One translation-key function**, used by preload and game, with a test
   (3.4).
2. **Invariants as tests**: lane masks are 64-bit values (VIctory
   `c513eeac`: `s_bcnt1` of a complemented compare gave 32, not 64), and
   dword and wider scalar and buffer accesses drop the two low address bits
   as on the console (RDNA2 ISA, sections 7 and 8.1.7; VIctory `844200e9`).
3. **DXIL validation in preload children too**, not only in tests: a child
   that writes an invalid container reports it and the pipeline is not kept.

### 3.2 The scalar/vector model: an option after A **(R6)**

Draft 2 proposed the console's model (branches uniform, divergence in EXEC)
instead of VIctory's per-lane lowering. Corrections:

- It holds **for compute only**. The pixel stage needs per-lane lowering
  (helper lanes, derivatives), which is VIctory's.
- Each scalar branch on a mask costs, in paired form, an exchange of halves
  with a group barrier (`victory-shader/src/emit/lower.rs:5415`).
- Draft 2's claim that "the three bugs cannot be written" under this model is
  dropped. The bugs it named (mask read as a number, divergent paths racing
  on NVIDIA, thread ids from 16 x 2 tiles) are covered by tests (3.1, item 2)
  and by VIctory's fixes, which come with the translator.

It is reconsidered after milestone A, for compute programs, if the shader
bench shows a gain.

### 3.3 Wave64 on 32-lane NVIDIA

D3D12 refuses `WaveSize(64)` on NVIDIA. For milestone A: **exact wave32
where cross-lane code needs ≤ 32 lanes, else paired**, as taken. Folding is
cut from A (VIctory: 2x ALU and registers, `197b0287`). Local waves are not
used (ballots and counts over 32: `docs/wave64-folded.md`).

**Paired assumes** that two host waves of a group are the two halves of one
console wave **(R6)**. D3D12 does not guarantee how threads are packed into
waves (NVIDIA fills 2-D groups from 16 x 2 tiles: `VICTORY_THREAD_TICKET`).
So:

- a **startup probe** dispatches a test group and checks the packing the
  paired form needs;
- its result is a host fact **in the translation key** (3.4);
- if the probe fails, the run says so and stops paired programs from being
  used, rather than drawing wrong.

### 3.4 Translation key **(R7)**

VIctory's key is the BLAKE3 of the translator's sources, 47 named switches,
and about ten switches added by hand when set (`shader_cache.rs`). After a
47-minute preload the game found none of it (hits = 0): a launcher set fewer
switches than the preload filled in, and the game compiled 645 pipelines
while playing, frames of 0.6-6.6 s (`a5f5974b`, `3126bff1`).

VCStore:

- **One function, `shader::translation_key(&Program, &Settings)`**, called
  by preload, game and replay. `Settings` is built in one place, with no
  defaults filled in by a caller. A test builds it by the preload's path and
  by the game's for the same launcher and asserts equal keys.
- **Key = hash(program bytes and metadata) + output version + host facts +
  the switches declared `affects_output` in one registry.** An `xtask` check
  fails if `shader` reads a switch missing from the registry.
- **Host facts are probed once, at start, and written down.** VIctory probes
  some lazily, on first use (`victory-gpu/src/shader_cache.rs:118-127`), so a
  preload without a device would compute another key. Preload children read
  the facts their parent probed with a device. Facts: wave size, view-heap
  limit, the paired-packing probe (3.3), and any card-dependent shape
  threshold the lowering uses.
- **Output version.** A golden test over a synthetic corpus misses opcodes
  the corpus does not hold. So, besides it: a **local corpus of the title's
  programs**, kept in `%LOCALAPPDATA%\vcstore` (never in the repository),
  re-translated and hashed before a commit that touches `shader`; and in
  development builds the translator's source hash is part of the key.
- The log prints the key's parts at start; `bench` fails a run whose preload
  and game keys differ.

### 3.5 Pipeline cache sized for 12-32 GB PCs **(R4)**

VIctory keeps one D3D12 pipeline library file (`pipeline/library.rs`). Read
into memory it was 1,352 MB private; mapped whole it reached 4.78 GB on an
RTX run, and saves pushed the title's pages out on a 32 GB PC. Replacing the
file while mapped made pages read as zeros and lost the device (runs 72, 73,
82). A dozen NVIDIA compiles at once ran out of memory and ended the process
(`compilemem.rs`).

| Rule | For milestone A |
|---|---|
| **Never map the whole library**; never replace a file while mapped | kept |
| Concurrent compiles bounded by a learned commit cost (`compilemem.rs`) | kept (taken) |
| Preload in child processes, a few dozen pipelines each (`warm.rs`); DXIL validated there (3.1) | kept |
| **Shards by cohort** (zone, or the moment pipelines first appear), with a key→shard index; open the shards the area needs. Not by hash: a hash spreads one scene over every shard | **cut from A** |

### 3.6 Differential tests

- The **taken translator brings VIctory's Xbox-DXC bench** (`emit/xdxc*.rs`)
  as it is; its outputs stay in `%LOCALAPPDATA%\vcstore`. Building a second
  oracle on top of it is cut from A.
- A **CPU reference interpreter** of the RDNA2 subset (SALU, VALU, EXEC/VCC,
  lane operations, LDS, buffer and scalar loads; 64 lanes; the console's
  addressing) is **optional** now that the translator is taken: it is worth
  writing only if the invariant tests (3.1) and the census of failing
  programs show gaps.

## 4. `gpu-front` / `gpu-back`

### 4.1 Where VIctory's frame goes

- The submitting thread is busy 35.2 ms of a 36.3 ms frame, and the card
  waits for it 14.7 ms (one sampling profile, RTX 4090, 2026-11-30, outside
  the repository). Testers' profiles on upstream issue #2415 show the same
  thread at about 63 % of the frame in CPU time **(R11)**.
- That thread also *waits*: 6 ms of a 48 ms preparation for descriptor
  records on the 7900 XTX (`docs/findings.md`); its fork-join refresh costs
  6.6 ms of critical path for 4.7 ms of work (same profile), with "2 to 4 ms
  a frame of woken, not running yet" (`unified-memory-audit.md`, item 7).
- The title makes 45,000-60,000 list calls a frame. Translated inside each
  call, they cost 160-190 ms of processor time, and recording took 55 of
  65 ms (`list/thin.rs`).
- Before a submit line of its own, 58 ms of a 77-79 ms frame was spent inside
  the title's submit calls (`queue/behind.rs`).

### 4.2 The work graph **(R1)**

`gpu-front` builds it; nothing in it is D3D12. **The unit is a segment**:
the part of a console list between two memory waits, not the list. VIctory
cuts lists at their waits for the same reason (`victory-gpu/src/queue.rs:147-152`):
the title's lists are chains of jobs, each behind a wait for a value
another queue writes in the middle of its own chain. And one list can be
named twice in a submission (`list.rs:627`), so a segment is identified by
(submission, position), not by the list.

| Node | Made from |
|---|---|
| **Segment** | The words of one list between two waits, translated |
| **Wait on memory** | A console wait for a value at an address (its compare, its value) |
| **Label** | A GPU write of a value into title memory (bottom-of-pipe writes, fences) |
| **Queue signal / wait** | The title's fence calls |
| **Present** | The title's present (4.6) |

Edges: queue order (the title's call order, per queue), a wait to the label
or CPU write that meets it, and a present to the segments before it.

### 4.3 Translation on workers, barriers at submit **(R2)**

- A list call only appends its arguments to the list's word stream, as on
  the console (`VICTORY_THIN`, 75 → 68 ms on the 7900 XTX).
- Workers translate streams in chunks while the title still records.
- Descriptor tables are resolved on the workers too (section 5): two thirds
  of outdoor list translation was descriptor tables
  (`unified-memory-audit.md`).

**Barriers.** Draft 2's "entry needs / exit states per list, compared at
submit" is not enough:

- **Host state is not the title's state.** The title's "before" state is
  what the console had; the host resource may be in another state. VIctory
  tracks its own "before" per whole resource and fixes the state with
  `legal_state` (`list.rs:1056-1073`). Split barriers' first half is
  ignored; buffers have no host resource of their own.
- **Cross-queue order exists only at execution.** Compute waits for a value
  graphics writes bottom-of-pipe (`list.rs:3283-3288`), so which segment
  touches a shared resource first is known only once the graph's waits are
  resolved, at submit, not while recording.

So `gpu-back` specifies:

1. A **total order per shared resource**: the order in which its segments
   run, fixed at submit from the graph (waits and labels included).
2. **The queue that carries a stitch list** is the queue of the segment that
   needs the new state, placed after that segment's waits.
3. **Sub-resource granularity**: state per sub-resource; a whole-resource
   barrier only when all sub-resources agree.
4. Workers record per segment the state each sub-resource needs on entry
   and leaves on exit, in host terms.
5. **Console barrier actions with no PC equivalent** (cache and metadata
   actions) may need real passes, not barriers; each is listed and counted.

### 4.4 The submitting thread only orders

It takes finished segments in graph order, calls `ExecuteCommandLists`,
signals and waits. No copies, hashing or write-watch queries, and no
fork-join over helpers: that work moves to the workers or to `mem`.

### 4.5 Memory waits and labels, with `mem`

- A **label** is a G→C write the graph names. `mem` lands it after its
  fence, only its bytes, to every view of the range. Each label lands at its
  own fence.
- **Labels are not monotonic fences** **(R3)**. The title writes labels that
  set or clear bits, and waits compare (equal, greater, masked). A wait met
  by a label becomes a D3D12 fence wait **only when the graph can evaluate
  the compare write by write** (it knows every write to that address before
  the wait, in order). Otherwise the wait goes the CPU path below.
  **label→fence is cut from milestone A**: every wait goes the CPU path in A.
- A **wait met by the CPU**: `mem` tells `gpu-back` when the watched range is
  written. **(R9)** VIctory's line is not a pure 1 ms poll: it sleeps until
  woken by a call of ours, and only for values the CPU may write without a
  call does it wake every millisecond (`queue/behind.rs:34-35, 300-306`).
  To check: Windows' timer granularity (a 1 ms timeout may sleep up to the
  default tick unless the period is raised). And guarding the page of a
  fence costs one fault per write to it, so a range the CPU writes often is
  watched by the timed wake, not by a guard.
- A fence the title polls in memory is a label landed early.
- A GPU write the graph cannot name turns its range into class S (part 1,
  safety rule).

### 4.6 Presentation and pacing **(R10)**

- The console paces by scheduled frame events and presents **several planes
  with scaling**. The Present node therefore **composes** the planes into
  the swap chain's back buffer (as VIctory's `compose.rs`) before presenting.
- The HLE emulates the frame events, so it waits on our side: draft 2's "no
  sleep of our own" was wrong. The rule is: the title's pacing (its frame
  events, fences and present interval) is obeyed, and VCStore adds no wait
  beyond what emulating them needs.
- A flip-model swap chain with a waitable object, and at most two frames in
  flight.
- Measured per window: present intervals, the count over 33.3 ms and over
  16.7 ms, refused presents (VIctory `host/pacing.rs`).

### 4.7 What to measure

| Measure | Target for milestone A |
|---|---|
| Submitting thread busy / waiting, per frame | waiting < 1 ms |
| Card idle behind the submitting thread | < 2 ms |
| Worker time per list call | well under 3.5 µs, VIctory's in-call cost |
| Segments per frame; stitch lists and their barriers | counted |
| Memory waits met by CPU write, and their latency | counted |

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
| Slots held until 16 submissions later | 262,144 exhausted, draws dropped (`descriptor/host.rs:3218-3231`) |
| Slots looked at / mirrored per frame | 400,000 / 40,000, most of them empty (`findings.md`) |

### 5.2 Layout of the host heap **(R8)**

| Region | Holds |
|---|---|
| **Direct** `[0, T)` | Title slots that shaders index by a computed value, at their own index |
| **Guard** `T` | A null view: an index a shader computes is clamped to T, so it can never read the ring |
| **Ring** `[T + 1, null)` | Tables made per frame, three frames deep |
| **Null** (last slot) | The null view other out-of-range indices read |

**The ring is too small at T = 720,896**: it leaves 279,104 views, about
93,000 per frame over three frames, while VIctory exhausted 262,144 (with
the 16-submission leak, but the per-frame need is not known without it).
Before the layout is fixed the census measures views per frame in tables
and the highest computed-index slot. If they do not fit: two frames deep,
or a direct region holding only the slots actually indexed by a computed
value. Open question 1.

### 5.3 Rules

- **Descriptors are class "Interpreted" in `mem`.** `mem` tells `desc` which
  64 KiB ranges of the title's heaps were written since the last submission.
  No scan of 400,000 slots.
- **Content dedup saves creation only** **(R8)**. One host view per distinct
  record saves `Create*View` calls, but the visible heap still needs one
  slot per table entry, so it saves no heap space.
- **The dedup key includes the resource's generation and usage** **(R8)**,
  answering draft 2's open question 6: yes, the same bytes can need
  different host views. A depth surface read as UAV uses its colour twin
  (`list.rs:1091-1098`), and a reused address can point to another resource.
- **Tables by hash.** A table made in the last three frames with the same
  hash (records, generations and usage) is reused; otherwise it goes into
  the ring.
- **Lifetime by fence, not by list.** Ring space is freed when the fence of
  the frame that used it passes, never when a list is reset (the fix for the
  16-submission leak).
- **A full ring stalls** on the oldest frame's fence and counts it; it never
  drops a draw.
- An index at or past the heap's end reads the null slot, as in VIctory.

### 5.4 Indirect arguments **(R8)**

- **Checked on the CPU at submission**, as in part 1. Bounding them on the
  card with a compute pass is cut from milestone A.
- A dispatch over 65,535 groups in one dimension is split, not cut (VIctory
  cut it, and the picture showed blocky patches: `findings.md`).
- An out-of-range record is zeroed alone (in VIctory one oversized record
  zeroed every draw after it: `VICTORY_INDIRECT_REST`, `bug-journal.md`).

## 6. `bench`

### 6.1 Tools

| Tool | What | From VIctory |
|---|---|---|
| **In-run A/B** | `VCSTORE_AB=<seconds>,<switch>...`: switches change at a present; all combinations cycle in one run; the first second of each phase is dropped | `ab.rs` |
| **Unattended runs** | Start, load a kept save, run N minutes, stop; run folder in `%LOCALAPPDATA%\vcstore\runs` with settings, log, frame times | `soak.ps1` |
| **Probes** | Synthetic loads on the card (probe #2 is the first) | new |
| **Census** | Per 64 KiB block: writers, readers, aliases, class changes; views per frame in tables | new |
| **"Always copy" oracle** | `mem` copies everything both ways; reference picture and memory | new (milestone A's first `mem`) |
| **Trace replay** | `mem` classes replayed on a recorded trace against the oracle (part 1, step 3) | new |
| **Picture compare** | Frames at fixed presents against the oracle's: per-tile error, threshold | new |
| **Profiles** | Timeline spans per thread, card timestamps per segment | `timeline.rs`, `cardmeter.rs` |
| **Shader bench** | Xbox-DXC differential, taken with the translator | `xdxc*.rs` |

All outputs stay outside the repository.

### 6.2 Milestone A, in order **(R12)**

Taking the loader, HLE, translator and resource side means the title can
reach its menu early, on a naive `mem`. That first build is also the
"always copy" oracle every later step is checked against.

| Weeks | Build | Checkpoint |
|---|---|---|
| 1-2 | Take `loader`, `hle`, `shader`, `res` from VIctory into VCStore crates, notices and origin per file. `mem` in "always copy" mode; a plain in-order submission (one host list per segment, every wait on the CPU). The single `translation_key` function and its preload-equals-game test. Census on an instrumented VIctory, in parallel | Builds; title menu drawn; oracle pictures and a trace recorded; class table for 10 min of open world |
| 3-4 | `mem` classes one by one over the trace replay and the census: G; C→G hot by copy per submission; G→C labels after their fence; C→G cold; S | Each class passes the replay and picture compare against the oracle; watched bytes per frame logged |
| 5-6 | `gpu-front` / `gpu-back`: segment graph, thin list calls, workers, barriers stitched at submit (4.3), submitting thread only orders, present composes planes | Same pictures as weeks 1-2; submitting thread busy / waiting logged |
| 7 | `desc`: direct region and ring sized by the census, tables by hash, lifetime by fence | No draw dropped in 10 minutes; ring stalls counted |
| 8 | Open world; fixes | **Milestone A**: 10 minutes, no crash, recognisable picture, frame time read |

**Cut from A**: the folded wave64 form (exact wave32 and paired only, as
taken); cache sharding; content dedup; indirect bounds on the card; a second
shader oracle; the 16 GB PC profile; label→fence.

**Kept in A**: thin segments; workers; the single key function; the CPU
interpreter only if the invariant tests show a gap (3.6).

Each closing commit names its run folder or test log.

## Open questions

1. **Ring size** **(R8)**. Views per frame in tables and the highest slot
   indexed by a computed value, from the census: do direct + three frames
   fit in 1,000,000 views?
2. **Paired packing** **(R6)**. Does the startup probe pass on the 4090 and
   on a 32-lane mid-range card for every group shape the title uses?
3. **Labels as fences** **(R3)**. Which share of the title's waits can the
   graph evaluate write by write? This decides whether label→fence is worth
   building after A.
4. **CPU-met waits** **(R9)**. How often, and with what latency against the
   console once the timer period is known?
5. **Upload heap** **(R5)**. Which hot ranges does the census prove
   unaliased and never CPU-read; do UAV writes into upload-heap resources
   work and run fast; how large is the gain over the copy (0.05 ms card in
   probe #2)?
6. **Barrier actions without a PC equivalent** **(R2)**. Which does the
   title use, and how many real passes do they cost per frame?
7. **Cache cohorts** **(R4)**. After A: what cohort (zone or first
   appearance) keeps load time and memory low, measured with the 2,300
   pipelines VIctory loaded in its opening cutscene?
