# Progress and measurements

What has been measured and how far a title has got, by date. Numbers come
from runs on the measuring PC (RTX 4090) unless a line says otherwise; the
detailed write-ups are the dated files in `docs/`. Runs and captures live
outside the repository (`docs/asset-policy.md`). A PR that brings new
measurements adds them here and updates the README's short status.

## Milestone A

The parts exist and are tested on their own, and `vcstore run` wires them
together. A title boots on them: its menu runs and its intro movie plays
(see the boot history below).

## Measurements

### The memory model, on recorded traces (2026-11-30 to 2026-12-01)

- The census of a title's memory: `docs/census-2026-11-30.md`. Probe #2
  measured hot constants on the card.
- The replay of a 10-minute trace of the title (`docs/replay-2026-12-01.md`):
  the class mechanisms now copy 5.7 % of what "always copy" copies (139 GB
  against 2,436 GB; 505 GB before the follow-up) and land 46 % (373 GB
  against 815 GB; 661 GB before), with no difference, for twice the faults
  (603,000 against 302,000 in 606 s).
- What a fault costs, on the CPU (`docs/faults-2026-12-01.md`,
  `bench probe-faults`): one fault through `vcs-mem`'s Windows guards costs
  1.5 to 2.0 µs (p99 under 130 µs with 16 threads faulting at once), against
  the 33 to 48 µs at which the copies saved would pay for it. Re-arming a
  block costs 1.0 µs (3.1 ms before the guard table kept each page's own
  protection while it is open). With `VCSTORE_FAULT_OPENS_BLOCK` (off, being
  measured) a block written in full faults once, for 6.3 µs instead of
  23.5 µs.

### The submission path (2026-12-01 to 2026-12-02)

`docs/submit-2026-12-01.md`, `bench probe-submit`, 600 frames, `ClassMem`,
before and after measured alternately in one session. With each segment's
spans merged before `mem` (now the default, #57):

- the outdoor frame (8,000 draws, 1,000 dispatches) takes 22.9 ms instead
  of 59.5 ms, town 19.2 instead of 44.9, light 9.7 instead of 16.4;
- outdoors the submitting thread is busy 16.4 ms instead of 55.3 (`mem`'s
  staging 13.2 instead of 52.6, now mostly its 30 MB of copies), landing
  1.4 ms instead of 15.7, and the card waits for the CPU 5.0 ms instead of
  40.3;
- VIctory takes 51 ms (with the title's shading, which the probe has not).

The next costs are decoding lists at execute on the title's thread
(13.6 ms), the copies in staging, and the busiest worker (7.5 ms, 14 at
p90).

### In a title (2026-12-02)

- 0.5 presents a second before the `CLZERO`/`MWAITX` work (#59), about 3.2
  after it; the first picture came with #58.
- With the classes (the default since #61) the menu runs at 6.5 presents a
  second against 3.2 with "always copy", with about 100 times fewer bytes
  staged, and shows the same menu.
- 43 GB of a run's reads compared byte for byte against title memory
  (`VCSTORE_MEM_CHECK_EVERY=20`, 322 checks, boot 43): no difference.
- The captures alternate between the menu and black in both memory modes:
  black stretches about every 250 title frames, the title's own cycle
  (likely an idle state showing the still-paused movie).
- The view heap's check reads only the blocks `mem` saw written (#63): it
  read the whole heap, 1.2 million slots, at every submission, about 3 s
  of every 5 s; the boot after ran at about 14 presents a second instead
  of 6.
- The read-only textures' change check moved to a worker thread with an
  eight-lane hash (#65): the menu went from about 15 to about 420 presents
  a second. The hash runs at 19.0 GB/s against 10.5 for the one it replaces
  from RAM (64 MiB), 46.2 against 11.4 GB/s in cache (1 MiB). Before, the
  check read about 6.8 GB every 5 s on the submitting thread.
- The probes of copies last filled all zero run once a frame instead of
  before every submission (2026-12-03, RTX 4090, presents counted from 100
  to 230 s): 0.83 presents a second against 0.64 before every submission
  (0.68 on the main branch before #107). A
  60 s boot through the 4K intro and the next movie, a capture every
  0.15 s (200): no green frame.

### Compiled host-pipeline cache (2026-12-03)

Repeated boots of the same startup, with the same adapter and translation settings:

- The cold run created 407 pipelines; all 407 compile starts were logged within 38 s.
  The prior 5.4 MB library loaded, but none of its entries matched the new names.
- The first warm repeat loaded 244 pipelines and created 163, a 60% reduction in compile
  starts. The library was 10.6 MB and the translation-settings fingerprint matched.
- Two later repeats, one with a 10 s capture interval, again started 163 compiles. Pipelines
  with unprimed static samplers bypass the library; these are a candidate for the remaining
  misses, but have not been attributed individually.
- Cold-run FPS was 28.8 average (1% low 8.4, 0.1% low 1.3) over 28.5 min. The two-minute
  warm run averaged 20.3 FPS (1% low 0.7, 0.1% low 0.1); these unequal-duration runs are not
  an FPS A/B comparison. The no-input runs stopped at an interactive prompt; a scripted
  pad-A press at T+56.4 showed intro frames, but no world scene was reached within 180 s.
- The static samplers were never primed (`samplers::prime` had no caller), so no pipeline
  with static samplers went into the library. Primed when the host is installed (RTX 3090 Ti,
  opening sequence to about 150 s, A pressed at 20 s): the first boot made 1,699 pipelines and
  loaded 95 (every name with static samplers was new); the next boot made 6 and loaded 1,797
  (runs `20261203-100744`, `-101026`). The two boots before the change, same opening, made
  1,104 and 1,096 and loaded 681 and 691 (`20261203-092953`, `-093149`). The library grew from
  27 MB to 214 MB.

### The list's sample mask (2026-12-04)

The console sets a draw's sample mask as list state (`OMSetSampleMaskX`, 0x470). It now
reaches the host pipeline's sample mask, so each mask the title draws under gets a host
pipeline of its own, and a draw whose mask keeps none of its target's samples is skipped
with its own reason (#200).

- A 300 s driven boot on the RTX 4090 (input every 20 s, mesh dispatches on) set four
  masks: all ones, none, the upper sixteen bits and the lower sixteen bits. 856 indirect
  and 451 mesh works were skipped for keeping no sample; the draws under all ones and the
  lower sixteen bits ran (both keep sample 0 of a one-sample target).
- The run made 40 host pipelines and loaded 2,740 (4 ms each way); the mask variants are
  among the made ones (a 90 s boot without mesh dispatches made none), and 64 works waited
  for a host pipeline being made. Frame captures show the scene rendering.
- A 480 s driven boot without mesh dispatches crashed at about 250 s in the title's own
  code (an unmapped write, "not a guard of ours"), the stock crash seen before; no masked
  draw had been recorded by then.

### DirectStorage reads and decoding (2026-12-03)

The `dstorage in the last 5 s` line (#77), RTX 3090 Ti, i9-12900KS, 24 workers,
opening sequence to 155 s, A pressed at 20 s (run `20261203-102749`):

- 708 to 19,410 reads enqueued per 5 s, up to 1,396 MiB. Every one finished; none failed.
- Inflating and unpacking took at most 4.9 s of worker time per 5 s, about one worker
  of 24; the longest single decode was 114 ms.
- Pending was 0 at 22 of 26 lines, and at most 560 reads (cleared by the next line).
  The workers keep up with the title's reads, so decoding in parallel (step 2 of #77)
  has nothing to gain here.

### Views the host did not make (2026-12-03)

`VCSTORE_VIEW_CENSUS=1` (#79), opening sequence to 150 s, A pressed at 20 s (run
`20261203-112009`). Attempts by reason (a view not made is asked for again at each use):

- No host resource holds the address: 168,678. The samples have address 0, and their
  words read as four floats (0, 0, 1 or -1, 0): data in slots no descriptor was written
  to. The slot reads null, which is right.
- Raw buffer not 4-byte aligned: 43,117; raw buffer view not starting on 16 bytes: 11,696.
  Consecutive slots hold the same descriptor with the address one byte further on each
  slot, all inside one 3 GiB buffer the title made with unordered access.
- An image view of a buffer: 13,154; image inside a resource: 421. Block-compressed
  textures with mips placed inside that same 3 GiB buffer; we made the range as a
  buffer, so the image views are not made.
- Buffer view of no elements: 1,411. The first refused lies in the 3 GiB buffer; the
  census samples read as small integers (data, not a descriptor).
- Unordered access to a resource made without it: 765. Among them a compute write to a
  texture array inside the 3 GiB buffer, whose host copy was made without unordered
  access; that write is dropped.
- Also: a format outside the texture's family 480, unordered access in a format the card
  does not take 51, mips past the texture's 4.

Then render targets the title made without unordered access are made with it where the
card takes the format so (compute programs write them on the console). In a boot after
(run `20261203-115133`), no render-target format is left among the refused unordered
accesses. The ones left are depth buffers, block-compressed textures and an sRGB one,
which the host never writes that way.

### Barriers on resources the host does not know (2026-12-03)

The `desc:` line now counts these by why (#81). In the opening sequence to 150 s, A pressed
at 20 s (run `20261203-121011`), all 3,195 were on title buffers. Title buffers live in
`mem`'s card copy, which has its own barrier between the works that write and then use
it (`barrier::title_memory_between`), so these are dropped as expected and no longer
warned of. No barrier named a texture that was released, refused or never told.

### Card writes and the title's GPU page protection (2026-12-03)

Card writes are now cut where the title maps a view GPU-read-only or not GPU-visible
(#139). In the opening sequence to 150 s, A pressed at 20 s (run `20261203-135043`), no
declared write reached such a view (`gpu_barred_bytes=0`), so the cut changes nothing
there yet. With `VCSTORE_MEM_SKIP_UNCACHED_COMPARE=1` in the same run, 1,724 landings were
not read back to compare. With the switch off (run `20261203-140612`) nothing was cut or
left uncompared either. Slow landings were 24 with the switch and 19 without, so they are
not the switch's doing. The boot without the switch and a boot of main (run
`20261203-134622`) both ended when the title crashed, at 131 s and 112 s (#132), so
frame counts are not compared. The switch stays off until measured with A/B phases.

### Landings with plain stores (2026-12-03, #152)

- A landing wrote each changed run into title memory with one system call
  (runs average about three bytes). Now each page's runs are plain stores
  that fail instead of faulting. Heavy scene, two pairs, fixed window
  100-230 s: 0.394 / 0.407 fps before, 0.488 / 0.492 fps after (+22 %);
  system calls per 5 s 6.6 M -> 35 k; landing time per 5 s 2.6 s -> 1.2 s;
  7.5 M runs written with plain stores, no crash and no device loss.

### Read-only texture checks left out where nothing wrote (2026-12-03)

Before each submission, the submitting thread used to read and hash every hot read-only
texture copy and every copy the fills' worker handed over. In a heavy scene that was about
a seventh of the frames thread. Now it first asks `mem` which of their bytes were written
(#153), and does not read a copy that nobody wrote since a read that matched its fill. Two
A/B pairs on an RTX 4090, heavy scene, window 100 to 230 s: 0.385 and 0.386 fps without,
0.433 and 0.409 fps with (+12 % and +6 %); no crash, no device loss. 204 GB of re-reads
were left out per 5 minutes. The questions to `mem` cost about 15.5 s per 5 minutes
(`ask_ns`), more than the 11 s of reads left: `mem` asks write-watch block by block. The
skip is the default; its switch is gone.

### Descriptor checks ask `mem` once (2026-12-03, #158)

The frames thread waited on `mem`'s lock inside the descriptor check: once per heap
the system does not watch, once per image view made, and once per sweep of the view
copies (about 22 % of the thread in a heavy scene). Now a check takes the lock once
before its work and once for the image views it is about to place, and keeps the
answers for the rest of the check. Two A/B pairs on an RTX 4090, heavy scene, window
100 to 230 s: 0.488 and 0.496 fps before, 0.504 and 0.535 fps after (+5.6 % on
average, faster in both pairs); no crash, no device loss. The batch is the default;
its switch is gone. The `desc` line counts it (`batch: ...`, check time `ask`).

### The class census (2026-12-03, #159)

`VCSTORE_MEM_CENSUS=30` logs, every 30 s and at the end, each class's bytes, how many of
them the title shows at more than one address, how many kept their class for 1,000
submissions, and what `mem` counted under each since the last line. Two 300 s opening
boots on the RTX 3090 Ti / i9-12900KS with A pressed at 20 s, and one without the census.
Ends of run, in MiB:

| Class | Bytes | Aliased | Stable (one address) | Faults | Copied in | Watched |
|---|---|---|---|---|---|---|
| S | 10,915 / 11,020 | 3,391 / 2,771 | 10,865 (7,509) / 10,981 (8,233) | 103,544 / 104,612 | 61,464 / 65,100 | 118,843 / 121,329 |
| Interpreted | 459 / 458 | 148 / 148 | 459 (311) / 458 (311) | 53,430 / 40,891 | 4,476 / 3,656 | 32,418 / 32,171 |
| C→G cold | 542 / 435 | 208 / 179 | 525 (322) / 427 (252) | 10,218 / 10,477 | 296 / 300 | 3,738 / 3,617 |
| C→G hot | 35 / 32 | 27 / 24 | 34 (8) / 31 (8) | 0 / 0 | 385 / 302 | 101 / 91 |
| G | 37 / 42 | 37 / 42 | 37 (0) / 37 (0) | 0 / 0 | 6,691 / 6,925 | 0 / 0 |

- Runs `20261203-181550` and `20261203-182115` (census), `20261203-182634` (off):
  4.2 / 0.3 / 0.2, 3.8 / 0.3 / 0.2 and 3.9 / 0.2 / 0.2 fps (average, 1 % and 0.1 %
  lows). A census takes 10–28 ms under `mem`'s lock (one each of 70 and 109 ms).
- An upload heap (#160) could take at most 330 / 260 MiB: stable C→G bytes at one
  address. `mem` does not see the CPU read C→G memory, so this is a ceiling.
- Card pools (#166) could take 37 MiB, all of it shown at two addresses or more.
- Almost all of the title's memory (about 10.7 GiB of 11.7 GiB) is S, stable, and watched
  again and again: 117 GiB watched and 62 GiB copied in over 300 s. Moving S to a class
  that is not watched is worth more than either fast class.

### Texture-region copies (2026-12-03)

The command list's 0x2a8, the console's texture-region copy with flags (its plain
`CopyTextureRegion` calls it with flags 0), is answered now (#151); before, every such
copy was dropped (1,455 calls in a 300 s opening boot of main, run `20261203-154015`).
In the opening the copies are all between textures: blocks a card compressed, written as
64- or 128-bit texels, copied into BC1 and BC3 textures, which D3D12 copies one texel a
block. With the branch (run `20261203-155635`, same scene and timing), 96 copies were
still refused for their formats and none named a texture with no host copy; the title
did not crash. One boot each, 3.7 and 3.3 fps average (0.2 at the 1% and 0.1% lows), so
frames are not compared. A copy into a texture the card only reads lands in its host
copy, not in title memory: the copy stays until the title writes those bytes and a fill
reads them again (#156).

Follow-ups (#177): such a copy now also lands in title memory (written by a compute pass in
the texture's console layout on the card, declared written, landed as card writes are),
and copies between formats of one element size go through a buffer; the copies still
refused are counted by format pair in the log (`texture-region copies refused for their
format pair`). An opening boot with the landing on crashed in loading (run
`20261204-034220`) where main at the same base ran 300 s (0.43 fps), so the landing is
behind `VCSTORE_TEXCOPY_LAND` (off) while it is measured; its first 64 landings are logged.

Splitting it (2026-12-04, opening boots of 300 s on the RTX 4090): declaring the copied bytes
without the pass, and the pass without declaring them, each ran 300 s; landing both
crashed. Declaring only the copied mip instead of the whole chain, and leaving out the
mip tail, still crashed. Landing only into linear textures ran 300 s, only into tiled ones
crashed; landing only the first 120 copies ran 300 s. Landing only copies of whole
subresources ran 300 s (0.4 fps as main): the crash needs copies of part of a
subresource, pages of 66 x 66 blocks copied into 5808 x 5808 single-mip BC1 textures
(placed back to back, the console's default 4 KiB standard swizzle). So by default only
whole subresources land; why the pages crash the title is still open.

### Methods we don't answer, and those we answer quietly (2026-12-03, #173)

The end-of-run report gives each method's first and last call, and lists the methods
answered quietly (success, nothing done) after those refused. Three boots on the RTX
3090 Ti / i9-12900KS: two of the opening (300 s and 600 s) and one of 1,200 s with A
pressed every 20 s, which reaches the world after the intro (its picture is still far
from right). In all three every call is answered. Seven methods are answered quietly,
each from the first seconds to the end; in the 1,200 s boot:

| Object | Method | Calls | First call (s) |
|---|---|---|---|
| command list | 0x100 | 150,393 | 3.0 |
| command list | 0x230 | 77,424 | 3.5 |
| command allocator | 0x48 | 48,423 | 3.0 |
| command list | 0x470 | 46,700 | 3.5 |
| command list | 0x258 | 34,022 | 3.5 |
| command list | 0x3f0 (shading rate) | 33,458 | 3.5 |
| command list | 0x328 | 4,122 | 54.6 |

Runs `20261203-191451` (300 s, 4.3 / 0.2 / 0.2 fps), `20261203-192017` (600 s, 2.0 /
0.2 / 0.1) and `20261203-193447` (1,200 s, 1.5 / 0.2 / 0.1); last calls at the end of
each run.

### Root views outside a title resource (2026-12-03, #169)

Root SRVs and UAVs are bound as one-view tables. A root view whose address no title
resource holds was skipped with its work; it now reaches the memory `mem` maps without a
gap from its address (2 GiB at most). Two boots on the RTX 3090 Ti / i9-12900KS with
`VCSTORE_MESH_INDIRECT=1` and A pressed every 20 s, both reaching the world after the
intro, compared at the same point (about 5 min in):

| | Before (`20261203-202745`, at 314 s) | After (`20261203-213220`, at 257 s) |
|---|---|---|
| Works recorded | 607,870 | 357,166 |
| Works skipped | 199,046 (24.7 %) | 827 (0.2 %) |
| of them, a root view in no title resource | 197,251 | 0 |
| of them, title memory mapped at a root view's address | (new reason) | 0 |

No device loss and no pipeline failure in either. The second boot was closed at 268 s
(4.9 / 0.2 / 0.1 fps over the run; the first ran 1,200 s, 1.6 / 0.3 / 0.2, so the
averages are not comparable).

The report now keeps the arguments of three quiet methods, by distinct set (64 sets at
most). In a 420 s boot reaching the world (run `20261203-215726`, mesh dispatches on,
3.4 / 0.3 / 0.2 fps):

- Heap selection (0x100): 36,615 calls, one set: the same two heaps every time.
- Sample mask (0x470): 12,226 calls, four masks: all ones 9,660, upper 16 bits 1,177,
  lower 16 bits 1,162, none 227. The 1,404 that clear the first sample turn the draws
  after them off on single-sample targets; the host draws them.
- Allocator callback (0x48): 11,308 calls, 11 sets of (function, context) from two
  functions; the host never calls them.

### Ranges the HLE holds while it remaps them (2026-12-04, #207)

A submission naming title memory the HLE held while it remapped it ([`Mem::lock`]) was
refused whole: nothing it read was staged, and its other writes and labels never landed.
The held parts are now cut out before `mem` takes the submission (`Mem::held` names
them), and its labels there are left out; the remap marks what was seen there stale, so
the next submission reads the new mapping. Boots on the RTX 3090 Ti / i9-12900KS on main
`bdd6d57`, 420 s, `VCSTORE_MESH_INDIRECT=1`, A pressed every 20 s, all reaching the
world:

| Run | Refused | Cut (ranges, bytes) | Labels left out | Longest held at a cut | fps (avg / 1 % / 0.1 %) |
|---|---|---|---|---|---|
| `20261204-070950` (before, `0b39339`) | 9 | - | - | - | 3.0 / 0.1 / 0.1 |
| `20261204-080032` (before) | 6 | - | - | - | 3.2 / 0.2 / 0.1 |
| `20261204-083817` (after) | 0 | 16, 1 MiB | 0 | 109 ms | 3.3 / 0.2 / 0.1 |

No error line in the run after (6 and 10 before).

### Depth planes copied into 32-bit textures (2026-12-04)

Most works skipped in a boot to the world were one texture copy: the depth plane of a
depth-stencil texture (32-bit depth, 8-bit stencil) into a 32-bit typeless one, as host
depth textures are. D3D12 copies no texture of one format into one of the other, and the
copy through a buffer refused both formats ("a format with no layout"). It now copies the
depth plane through 32-bit rows, a whole subresource at a time as D3D12 requires of
depth-stencil textures. The refusal is now counted by format pair too. Boots on the RTX
3090 Ti / i9-12900KS, 420 s, `VCSTORE_MESH_INDIRECT=1`, A pressed every 20 s, both
reaching the world:

| Run | Works skipped | of them, a format with no layout | fps (avg / 1 % / 0.1 %) |
|---|---|---|---|
| `20261204-092956` (before; the pair counted: depth-stencil into 32-bit typeless, 142) | 161 | 142 | 3.6 / 0.2 / 0.1 |
| `20261204-095413` (after, on `7d0fa0f`) | 3 (host pipelines being made) | 0 | 3.7 / 0.2 / 0.1 |

A copy D3D12 takes as it is, into a texture the card only reads, that the buffer refuses
(with `VCSTORE_TEXCOPY_LAND` on) is made as it is, its rows not landed, rather than
skipped.

### The lander hands `mem`'s lock off while it lands (2026-12-04)

The lock ledger (the 5-second line `mem's lock ledger in the last 5 s`) showed, on the
heavy scene, retires holding `mem`'s lock 1.7 to 2.5 s in 5 s in holds of up to 730 ms,
the title's memory calls from the HLE (`vcs-hle/src/seam/mem.rs`, 12,000 to 27,000 short
holds) waiting 2.7 to 7.3 s for it, and the submitting thread waiting about 1 s on it and
on the bridge's lock, held through the whole retire. A retire now lands in parts and
lets the lock go to waiting callers between them, and the bridge no longer holds its own
lock through it. Two pairs of 300 s runs on the RTX 4090, same scene, back to back,
hand-off off then on (a switch while measured; now the only path):

| Pair | fps (off / on) | HLE's wait for the lock (s in 5 s) | Longest retire hold | `mem` refused |
|---|---|---|---|---|
| 1 | 0.504 / 0.667 | 6.7 / 2.3 | 676 / 86 ms | 2 / 0 |
| 2 | 0.453 / 0.714 | | | |

No crash in either pair. Tests: the oracle and replay suites give the same title and
card bytes with landings in one go, in parts of 4,096 runs, and in parts of two runs
stopping at every point; a test has a second thread store and remap beside a landing
while it hands off.

### Labels wait behind landings; retires land by piece; one synchronisation per epoch (2026-12-04)

The 5-second line `landing latency in the last 5 s` (per host queue: from a submission's
fence seen passed to its labels and fence reaching the title, and the passed submissions
waiting when each retire began) showed, on the heavy scene, the graphics queue's labels
waiting a median of 3 to 12 ms and up to 470 ms behind a backlog of up to 87 retires,
and the retire's split (`retire.find` 881 ms, the landing's books 957 ms per 5 s) that
the landing's work per run of changed bytes (about 23 million runs of 6 bytes per 5 s)
was most of it. A retire now lands a write by 64 KiB piece in one pass, and `mem`
synchronises once per epoch of the work graph instead of once per submission. Pairs of
300 s runs on the RTX 4090, same scene, back to back (each a switch while measured; now
the only path):

| What | Pair 1 (off / on) | Pair 2 (off / on) |
|---|---|---|
| Landing by piece (epoch sync on both sides) | 0.787 / 0.870 fps (+10 %) | 0.675 / 0.959 fps (+42 %) |
| Epoch sync (landing by piece on both sides) | 0.894 / 0.984 fps (+10 %) | 0.730 / 0.968 fps (+33 %) |

Landing by piece, pair 1: `retire.find` 634 to 139 ms and the books 886 to 607 ms per
5 s; the graphics queue retired 1,115 submissions per 5 s instead of 875; 80,383 pieces
landed whole against 7,657 by runs (an earlier landing's bytes kept over them, or bytes
that stay on the card). No crash in any run. Tests: random runs replayed with landing by
piece against landing by runs give the same card reads and title bytes, and landings
stopped at every piece, with stores, kernel writes and a later submission between, give
the oracle's bytes.

### The lander waits for no lock it needs only briefly (2026-12-04)

The lock ledger showed the lander, the bottleneck (86 % occupied, 12.6 passed
submissions waiting on average when a retire began), spending 30 % of its time waiting
for locks: 435 to 475 ms per 5 s for the bridge's lock, which it held 0.1 ms in all
(to ask `mem` for its shared front, behind the submitting thread holding it through
each submit); about 260 ms for `desc`'s lock at retire, behind the checks; and behind
the direct heap's buffer views asked of `mem` in one hold of up to 49 ms. Now the bridge
keeps the front when it is made and a retire takes no bridge lock; the retire's note to
`desc` is applied at once if its lock is free, else by the lock's next holder; and long
questions to `mem` (the heap's buffer views, the fills' records of what was written)
let its lock go to waiting callers between spans (`SharedMem::with_each`). Two pairs of
300 s runs on the RTX 4090, same scene, back to back (a switch while measured; now the
only path):

| Pair | fps (off / on) |
|---|---|
| 1 | 0.800 / 1.031 (+29 %) |
| 2 | 0.798 / 1.000 (+25 %) |

No crash in either pair. Tests: a retire completes while another thread holds the
bridge's lock; a question of 400 parts hands `mem`'s lock to a waiting caller long
before it ends, every part answered in order. The ledger now also gives
`retire.desc_wait` and `question.handed_off`.

### Memory that did not change costs nothing (2026-12-05)

A census of the submitting thread's memory work, by why each part was needed (the
5-second line `unchanged memory`), found that about 70 % of the time spent looking at
64 KiB blocks went to looks that changed nothing (0.9 to 1.3 million blocks per 5 s,
312 to 419 ms), and that nearly every span resolved, view shown and range cut to mapped
memory was unchanged since it was last seen (54,000 to 62,000 views shown again per 5 s
against fewer than 700 new or changed). The map generation behind the bridge's memo
moved 2,500 to 35,000 times per 5 s, mostly for locks. Now a steady block is not looked
at again, a view shown stays shown until its mapping changes or the card's tile shows
other memory, and the bridge forgets only the ranges `mem`'s change log names. Two pairs
of 300 s runs on the RTX 4090, same scene, back to back (a switch while measured; now
the only path):

| Pair | fps (off / on) |
|---|---|
| 1 | 0.723 / 0.984 (+36 %) |
| 2 | 0.879 / 0.984 (+12 %) |

In pair 1, block looks fell from 490 to 177 ms per 5 s, views shown again from 59,000 to
42, the submitting thread's busy time from 3.9 to 3.2 s per 5 s, and a frame's release
to its last submit from 1.39 to 0.96 s. No crash or device loss. A run with
`VCSTORE_MEM_CHECK_EVERY=20` found fewer differences than the same check without the
change (5 retires and 0.37 MB on the title's side, none on the card's, against 7 retires,
0.76 MB and 649 bytes). Tests: the class mechanisms' oracle suite replays every script
with both parts on and off and must copy and land the same bytes; a script covers a span
ending inside a block with a CPU write past its end, a longer span reaching blocks never
looked at, and a card write in flight under a span the next submission reads.

### Reads of title memory with no system call (2026-12-05)

A census of who reads title memory and how (the 5-second line `reads of title memory`)
found every read made with the OS's copy, one system call each. Per 5 s, in three
windows of one run: `mem`'s copy-in 9,000 to 15,000 reads (418 to 904 MiB, 57 to 122 ms),
the rest of the submitting thread 45,000 to 80,000 (1.1 to 2.1 GiB, 162 to 284 ms), and
the fills' checker 454,000 to 692,000 (32 to 40 GiB, 3.4 to 3.7 s). Reads are now made
with the plain copy landings already use, which fails instead of faulting; a page under
a no-access guard of `mem`'s is still opened for the OS's copy and never touched by a
plain load, and a page where a load faults is read by the OS's copy as before. Two pairs
of 300 s runs on the RTX 4090, same scene (a switch while measured; now the only path):

| Pair | fps (before / after) |
|---|---|
| 1 | 0.882 / 0.951 (+8 %) |
| 2 | 0.911 / 1.070 (+17 %) |

The OS's copy's time per 5 s went from 77 to 1 ms in copy-in, from 247 to 17 ms in the
rest of the submitting thread, and from 3,498 to 291 ms in the fills' checker. No crash
or device loss. A run with `VCSTORE_MEM_CHECK_EVERY=20` found fewer differences than the
same check before (3 retires, 39 KB on the title's side and 53 bytes on the card's,
against 7 retires, 0.76 MB and 649 bytes). The same census found 123 to 168 MiB per 5 s
of 64 KiB blocks copied whole at a use with no look at what was written, of which 5 to
91 MiB held the same bytes as their last copy: under half, so guarding them is not done.

## Boot history

Each boot of a title stopped somewhere; the PR that fixed it is named.

- **2026-12-01, first boot (#25):** stopped at its first command list;
  unanswered calls are now logged once, counted and listed at the end of
  every run.
- **Second boot (#27):** list sync actions, newer committed-resource
  creation, raw views, the DXGI device, the window reservation.
- **Fourth boot (#31):** stopped at query heap creation, then at page-pool
  registration; both answered.
- **Fifth boot (#32):** stopped at the title's check after resource
  allocation infos; allocation infos and copyable footprints now computed
  as the console does.
- **Sixth boot (#36):** the title waited on the CPU for its first
  submissions: retires never reached `mem`, so nothing a submission wrote
  landed; fixed, with read-modify-write labels in every memory mode.
- **Seventh boot (#39):** no host copy of 317 title textures (depth buffers
  also written as unordered access, and a few colour formats); draws and
  dispatches now bound through the host pipelines.
- **Boots 8-9 (#48):** device lost at the descriptors' first check (views
  past 4 GiB of the window), then 2 s in (a view format the resource does
  not allow); views and copies past 4 GiB through view buffers, format
  checks before each view, a DRED report on device loss.
- **2026-12-02, boots 17-33 (#58):** from black to a picture: stagings
  larger than the upload ring stream through it, texture targets drawn in
  their host copies, presents compose their planes.
- **#59-#60:** `CLZERO` clearing loops in one exception, `MWAITX` places
  patched at their first fault: 0.5 to about 3.2 presents a second.
- **Boots 42-43 (#61):** the memory classes become the default (above).
- **#62-#65:** labels covered by a later write in flight land when their
  queue passes them; the view-heap and texture checks above; the title runs
  offline by design (#64).
- **#66:** textures sized as the console's tiled layout: both startup
  checks pass. Series X boot: the intro movie plays, 120 s with no crash;
  Series S boot: past startup, about 20 s.

## Open work (2026-12-02)

The README's "Next" in full, as it stood when the README was shortened:

- With textures sized as the console's tiled layout, both startup checks
  pass (Series X boot: the intro movie plays, 120 s with no crash; Series S
  boot: past startup, about 20 s).
- Then a boot to measure the read-only textures' change check moved to a
  worker (the `desc:` line's fill counters: `checked_bytes` on the
  submitting thread was about 6.8 GB every 5 s; now `passes`,
  `worker_bytes`, `worker_ns` for the worker, and `checked_bytes` only for
  what it hands over and the hot set).
- The view heap's check reads only the blocks `mem` saw written (it was
  the whole heap, 1.2 million slots, at every submission: about 3 s of
  every 5 s; a boot after: about 14 presents a second instead of 6).
- The classes are `mem`'s default in a run (boot 43: no byte of 43 GB of
  reads differed from title memory).
- Before #66 the intro movie stayed paused: the title's main thread waited
  on a word the card writes, and no CPU thread writes it
  (`VCSTORE_WATCH_WAITED=1`): the card's write had to land.
  `VCSTORE_TRACE_ADDR=<address>:<bytes>` follows every GPU-side write of
  those bytes from its list call to what a CPU load sees, and a label a
  later write in flight covered now lands when its queue passes it.
- Then descriptor tables past the direct region.
- Diagnostics, off by default: `VCSTORE_SAMPLE=1` (the main thread sampled
  every millisecond), `VCSTORE_TRACE_IMPORTS=1` (5 s of the title's imports
  from a movie's pause), `VCSTORE_WATCH_WAITED=1`. All switches:
  `docs/switches.md`.
- Also: measure `VCSTORE_FAULT_OPENS_BLOCK` in a run; on the submission
  path, decode lists off the title's thread, copy `mem`'s stagings with
  wide stores, and split large segments across workers
  (`docs/submit-2026-12-01.md`).
