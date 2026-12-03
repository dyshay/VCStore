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
