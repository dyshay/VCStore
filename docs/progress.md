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
