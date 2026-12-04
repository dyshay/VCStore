# Switches and diagnostics

Every `VCSTORE_*` environment variable the code reads, one line each: its
default, what it does and where it is read (paths under `crates/`). The
comment where a switch is read is the full description and wins over this
page. Unless a line says otherwise, an on/off switch is turned on with `1`
(off by default) or off with `0` (on by default).

Rule 5 of `CLAUDE.md` applies: a performance heuristic or risky path gets a
switch, off by default, while it is measured; once proven it becomes the
default and its switch is deleted. Many switches below came with the code
taken from VIctory and keep their old behaviour one value away. A PR that
adds, removes or changes a switch updates this page.

To list what the code reads today:

```sh
grep -rhoE '"VCSTORE_[A-Z0-9_]+"' crates --include=*.rs | sort -u
```

## Paths, configuration and logs

- `VCSTORE_CONFIG` — `./vcstore.toml`. The config file to read (`vcs-core/src/config.rs`; see `vcstore.example.toml`).
- `VCSTORE_HOME` — `%LOCALAPPDATA%\vcstore`. Root of runs, profile and local names file (`vcs-core/src/config.rs`, `vcstore/src/main.rs`, `vcs-res/src/object.rs`).
- `VCSTORE_GAME_DIR` — from the config file. Your own copy of the title (`vcs-core/src/config.rs`).
- `VCSTORE_CACHE_DIR` — `%LOCALAPPDATA%\vcstore\cache`. Derived data (`vcs-core/src/config.rs`).
- `VCSTORE_DATA_DIR` — `%LOCALAPPDATA%\vcstore\data`. What titles save (`vcs-core/src/config.rs`).
- `VCSTORE_FILE_BACKED_PAGES` — off. Wine: `1` backs physical-page pools with sparse files in the cache, `0` disables a configured folder (`vcs-core/src/config.rs`).
- `VCSTORE_TEST_TITLES` — none. Other titles for platform tests, `;`-separated (`vcs-core/src/config.rs`).
- `VCSTORE_TITLE_PROFILE` — `<home>\title-profile.toml`. The out-of-repository per-title profile; a path inside the repository is refused (`vcs-res/src/profile.rs`).
- `VCSTORE_LOG` — `info` (falls back to `RUST_LOG`). Log filter (`vcs-core/src/logging.rs`).
- `VCSTORE_LOG_FILE` — set by `vcstore run` to the run folder's log. Also write every line to this file (`vcs-core/src/logging.rs`).
- `VCSTORE_LOG_SYNC` — off. `1`: write log lines where they are logged instead of on a writer thread (`vcs-core/src/logging.rs`).

## The run (`vcstore`)

- `VCSTORE_CAPTURE_EVERY_S` — off. Save a frame capture every N seconds into the run's `frames\`, at most 200 (`vcstore/src/capture.rs`).
- `VCSTORE_MEM_CHECK_EVERY` — off. Every N submissions, read back what the card holds fresh and compare it with title memory, logging the first difference; the bytes a retired card write kept fresh are also compared then, three ways (the title's, the card's now, the card's as the submission left it), and a difference is logged on the side that changed (`title_side`, `card_side`); the periodic findings name the retire that last kept their bytes fresh (`kept_at_retire_of`) (`vcstore/src/core.rs`, `vcs-mem/src/classed.rs`).
- `VCSTORE_MEM_SKIP_UNCACHED_COMPARE` — off. `1`: a landing of many runs does not read the title's bytes back to compare through a write-combined or uncached view (#139); one insert per run there instead (`vcstore/src/core.rs`).
- `VCSTORE_MEM_CENSUS` — off. `N`: every N seconds (at the next 5 s line) and at the end of the run, log the class census (#159): bytes, aliased and stable bytes per class, and faults, copies, landings and watched bytes under each since the last census; with what an upload heap and card pools could take (`vcs-mem/src/census.rs`, `vcstore/src/core.rs`).

## Memory model, graph and back end

- `VCSTORE_FAULT_OPENS_BLOCK` — off, being measured. A guard fault opens the rest of its 64 KiB block, so a block written in full faults once (`vcs-mem/src/win/handler.rs`).
- `VCSTORE_TRACE_ADDR` — off. `<address>:<bytes>`: follow every GPU-side write of those bytes from its list call to what a CPU load sees (while it is on, `mem` also logs its landing census: the write bytes a retiring submission leaves to a later one, and the earlier submissions whose bytes a landing carries, `vcs-mem/src/classed.rs`; its totals are in the 5-second line whatever the switch); an encoded work's line names the declared spans that reach them (named, unnamed, and the buffers of table entries its programs write through) (`vcs-mem/src/traced.rs`, `vcs-gpu-front/src/build.rs`, `vcs-gpu-back/src/lander.rs`).
- `VCSTORE_TRACE` — none. A recorded memory trace for `bench replay-trace` and the ignored replay test (`bench/src/replay_trace.rs`, `vcs-mem/tests/versions.rs`).
- `VCSTORE_LABEL_FENCE` — off. The graph follows label waits it can evaluate instead of the CPU path (`vcs-graph/src/runner.rs`).
- `VCSTORE_FILL_WRITTEN` — off, being measured. The fills' worker hashes only the read-only textures' copies whose title bytes `mem` says may have been written since its last pass (`Mem::written_for`, the fills' own record), instead of every copy every pass (`vcs-gpu-back/src/d3d12/fill.rs`, `vcstore/src/descs.rs`).
- `VCSTORE_FILL_HASH_MBPS` — unset. `<n>`: the fills' worker hashes at most `n` MB a second, copies a draw's table named in the last 2 s first, the rest in turn (`vcs-gpu-back/src/d3d12/fill.rs`).
- `VCSTORE_VIEW_IDLE` — off, being measured. Host copies of image views made from memory that no draw's table named for 2 s are idle: candidates for `VCSTORE_VIEW_LRU` (they are still checked and filled again) (`vcs-gpu-back/src/d3d12/views.rs`, `vcstore/src/descs.rs`).
- `VCSTORE_VIEW_LRU` — off, being measured; needs `VCSTORE_VIEW_IDLE=1`. Idle view copies are released, least recently named first, while the copies take more than the card's local budget less the rest of its use and 1 GiB (`vcs-gpu-back/src/d3d12/views.rs`).
- `VCSTORE_DESC_EPOCH` — off, being measured. `desc` checks the title's view heaps once per epoch (the graph begins one at each push of the title's calls and at each memory wait met on the CPU path) instead of before every submission with work (`vcstore/src/desc_gate.rs`, `vcs-graph/src/runner.rs`).
- `VCSTORE_EPOCH_SYNC` — off, being measured. One memory synchronisation per epoch of the work graph (the graph begins one at each push of the title's calls and at each memory wait met on the CPU path) instead of one per submission: `mem` tells the card of a view and brings a 64 KiB block up to date (write-watch asked, guard set, or made stale whole) at the first submission of the epoch that names it, and the back end's bridge asks whether a range is mapped and not held by the HLE once per epoch; later submissions of the epoch reuse those answers and still copy in what is not fresh and book their own writes in flight. A submission with labels alone books its 4 or 8 bytes in flight and nothing else (the classes' clock does not move for it). A change of mapping, protection, attributes or locks, or memory forgotten, drops what the epoch found at once. What it gives up: a CPU write between two submissions of one epoch that only write-watch would tell (no guard fault, no kernel write) is seen at the next epoch. The 5-second line `mem synchronisations in the last 5 s` (whatever the switch) counts submissions with work and labels alone with their time under `mem`'s lock and in the bridge, and the blocks looked at, found written, made stale unread and left to their epoch's look (`vcstore/src/core.rs`, `vcs-mem/src/classed.rs`, `vcs-mem/src/sync_count.rs`, `vcs-gpu-back/src/mem_bridge.rs`).
- `VCSTORE_LAND_PIECES` — off, being measured. A retire lands a write by 64 KiB piece: the card's copies of the piece before and after the submission are compared in one pass that stores the changed bytes into title memory (through the section's window where there is one, with plain stores; elsewhere by runs through the title's view), with no list of runs, no books per run and the block's guard looked at once. A piece goes by runs as before where the card cannot give its two copies (labels, writes compared on the card by chunks), where bytes of it stay on the card (class G, lazy S, bytes left there), where another submission in flight writes it too or an earlier landing's bytes are kept over it, or where no view shows all of it. The data still lands before the fence and labels, a byte lands at most once, and the landing may stop between pieces. What it gives up: freshness is not booked per run; a landed piece's bytes keep the freshness they had, so bytes that were stale stay stale and are staged again at their next use (staging may rise). The 5-second line `pieces landed whole` counts pieces landed whole and those that went by runs, by why (`vcstore/src/core.rs`, `vcs-mem/src/classed.rs`, `vcs-mem/src/merge.rs`, `vcs-gpu-back/src/card.rs`).
- `VCSTORE_ECL_BATCH` — off, being measured. One `ExecuteCommandLists` per fence for a queue's lists (`vcs-gpu-back/src/backend.rs`).
- `VCSTORE_CARD_DIFF` — off, being measured. What a submission may write is compared with its bytes before it on the card (a baseline copy on the card, a compute pass after it), and only the changed 64-byte chunks, with a byte mask, are brought back to land, with a 64-bit hash of each unchanged chunk (so `mem` still holds the bytes the title and the card agree on fresh in a few inserts), instead of copying every byte out twice and comparing on the CPU; lists on a copy queue still copy out (`vcs-gpu-back/src/card.rs`, `card/diff.rs`).
- `VCSTORE_CARD_PIECES` — off, being measured; over `VCSTORE_CARD_DIFF`. Each 64 KiB tile holding bytes a submission may write is hashed (128 bits) on the card before it and after it; only tiles whose hash changed come back and are compared on the CPU as without it (the same bytes land). The bytes before come from the CPU's copy of the tile kept from an earlier landing (up to 256 MiB, checked by the card's hash every time), else from a copy on the card made by the same pass, sent up only if the tile changed. The 5-second line counts pieces hashed, changed, MiB read and CPU ms; lists on a copy queue still copy out. Whatever the switch, a submission with a large write (16 MiB or more through one range) is hashed this way (`vcs-gpu-back/src/card.rs`, `card/pieces.rs`).
- `VCSTORE_DRAW_MARKERS` — off. A diagnostic: each recorded draw, dispatch and indirect execution is described (segment, counts, pipeline and shaders, where its tables were bound, each table entry decoded with the title resource behind it and that resource's host copy and fills) in a marker before the call and in the device-removed report, under the unfinished list it was recorded in, with the work the list stopped in (`vcs-gpu-front/src/marker.rs`, `vcs-gpu-back/src/removed.rs`, `vcstore/src/descs.rs`).
- `VCSTORE_VIEW_CENSUS` — off. A diagnostic: views the host did not make, counted by reason, and the first 4 of each logged once with where they were asked for (a direct slot or a table entry), the usage, the descriptor's words and their decoded fields (`vcs-desc/src/census.rs`, `vcstore/src/descs.rs`).
- `VCSTORE_UNPACED` — off, for measuring. Frame origins are signalled at once and presents never wait, so the title runs as fast as it can instead of at the frame interval it asked for (`vcs-device/src/frame.rs`, `vcs-gpu-back/src/pacing/cadence.rs`).
- `VCSTORE_TEXCOPY_LAND` — whole subresources (unset). A texture-region copy into a texture the card only reads also writes its elements into the texture's title memory on the card, in its console layout, by a compute pass, and declares the copied mip read and written so the bytes land; by default only copies of a whole subresource land (boots that also landed copies of part of one, pages into large single-mip textures, crashed in loading), the others change the host copy alone (counted). While that crash is investigated: `0`, no landing, as before; `1`, partial copies land too. The first 64 landings and the first landing into each texture (512 textures at most) are logged (texture, subresource, mip and slice, host and layout mip counts, span, whole or part, other read-only textures the span reaches), a copy whose host mip count differs from the layout's is not landed (counted), the first 64 releases by the title of a texture a copy landed in are logged with the time since its last landing, and the first 64 fills of a landed texture say which of its mips changed in title memory since its last fill and which of those no landing wrote (`vcs-gpu-front/src/d3d12/texcopy.rs`, `vcs-gpu-back/src/d3d12/fill.rs`).
- `VCSTORE_MESH_INDIRECT` — off, being measured (a risky new path). Indirect executions of the console's 12-byte mesh dispatch argument run on the host as mesh dispatches under the bound mesh pipeline (bound as graphics, no vertex or index buffers); records the card may have written are made safe on the card first: a compute pass copies them into a buffer of the list's own as (X if X <= 65,535 else 0, 1, 1), one pass for a segment's executions whose records no earlier work of the segment may write, and counts the records it changed (the 5-second line). Direct mesh dispatches run too (`DispatchMesh`, `DispatchMeshX` with flags 0 and no payload; the others are skipped with their reason). Off: such signatures are refused, as before. The census of indirect executions (the first 64 records of each signature, each pipeline's stages) is logged either way (`vcs-gpu-front/src/indirect.rs`, `vcs-gpu-front/src/d3d12.rs`).

## Loader and CPU diagnostics (`vcs-loader`)

- `VCSTORE_WATCH_WAITED` — off. A hardware watchpoint on the place the first emulated spin-wait waits on; logs which CPU thread writes it (`vcs-loader/src/write_watch.rs`).
- `VCSTORE_STACKS` — off. `<seconds>,<seconds>,...`: every thread's stack, as `module+rva`, to stderr at each time (seconds from the run's start) (`vcs-loader/src/stacks.rs`, started in `vcstore/src/core.rs`).
- `VCSTORE_STACKS_AT_KILL` — off. Every thread's stack on the first write to address 0 (`vcs-loader/src/crash.rs`).
- `VCSTORE_PROFILE` — off. `<from>,<to>,<ms>,<file>`: sample the 28 busiest threads every `<ms>` between two times (seconds from the run's start) and write their counted stacks, as `module+rva`, to `<file>`, written every 10 s and at the end (`vcs-loader/src/profile.rs`, started in `vcstore/src/core.rs`).
- `VCSTORE_WRITE_SITES` — off. `<file>`: log the instructions that write watched places (`vcs-loader/src/write_sites.rs`).
- `VCSTORE_TRAP_LOG` — none. Where the trap test's child writes its crash log (`vcs-loader/src/thunks.rs`).

## HLE: threads, timing and tracing (`vcs-hle`)

- `VCSTORE_TITLE_AFFINITY` — `fast`. How title affinities map onto host cores: `fast`, `free` or `keep` (`modules/kernel.rs`).
- `VCSTORE_TITLE_PRIORITIES` — on. `0`: title threads get back the priorities they asked for after the startup window (`modules/kernel.rs`).
- `VCSTORE_STARTUP_PRIORITIES` — off. `<seconds>`: raise title threads only for the first seconds of the run (`modules/kernel.rs`).
- `VCSTORE_TITLE_SLOW_SPREAD` — off. A pool of title processors on slow cores may run on any slow core (`modules/kernel.rs`).
- `VCSTORE_PROCESS_PRIORITY` — above normal. `normal` or `0`: leave the process as it was started (`runtime.rs`).
- `VCSTORE_EFFICIENCY_MODE` — off. `1`: leave Windows its choice of power throttling (`runtime.rs`).
- `VCSTORE_KEEP_AWAKE` — on. `0`: let the power plan sleep the display and system (`awake.rs`).
- `VCSTORE_SAMPLE` — off. Sample the main thread every millisecond and time its message calls (`sample.rs`).
- `VCSTORE_TRACE_IMPORTS` — off. Trace the title's imports for 5 s from a movie's pause (`trace.rs`).
- `VCSTORE_IMAGE_WATCH` — off. Log listed words of the title's image once a second (`image_watch.rs`).
- `VCSTORE_IMAGE_HOLD` — off. Write listed words back ten times a second, to hold a value still for comparisons (`image_watch.rs`).
- `VCSTORE_ASYNC_LOG` — off. A line per async call as it begins, completes and runs its routine (`modules/xasync.rs`).
- `VCSTORE_ASYNC_LOG_MS` — 5000. How long an async call waits before it is logged as late (`modules/xasync.rs`).

## HLE: memory (`vcs-hle/src/modules/xmem.rs`)

- `VCSTORE_TITLE_SPARE_MB` — 8192. Address space reserved at start and given back when the title's large heap is refused.
- `VCSTORE_XMEM_OWN_SEARCH` — on. `0`: let the system search for free address space (slow with large placeholders).
- `VCSTORE_WATCH_LARGE_XMEM` — on. `0`: keep large blocks on the host heap.
- `VCSTORE_XMEM_SECTIONS` — off. Trace backing-section lifetimes.
- `VCSTORE_SECTION_WINDOW` — on. The HLE keeps one writable view of each section, for streamed writes and for card writes landed into section bytes (plain copies, no system call). `0`: a view for each streamed write and landings through the title's views, as before.
- `VCSTORE_MAP_LEAN` — on. `0`: map and commit every time, as before.
- `VCSTORE_MAP_ONCE` — off. Map a whole range at once.
- `VCSTORE_MAP_RUNS` — off. One view per run of pages instead of one per page.
- `VCSTORE_MAP_THREADS` — off. Page-mapping copies over several threads.
- `VCSTORE_REMAP_SAME` — on. `0`: remap pages that already show the right page.
- `VCSTORE_REMAP_TIMING` — off. Time page-mapping copies.
- `VCSTORE_STREAM_PRIORITY` — on. `0`: leave streaming threads at the title's priority.
- `VCSTORE_TEST_REFUSE_MB` — none (tests). Act as if Windows refused the title's first reservation of that size.

## HLE: files and streaming (`vcs-hle/src/modules/`)

- `VCSTORE_FILE_BUFFERED` — on. `0`: keep the title's unbuffered opens unbuffered (`files.rs`).
- `VCSTORE_READ_BOUNCE` — off. Large reads go through a buffer of ours (`files.rs`).
- `VCSTORE_DSTORAGE_IO` — ours. `windows`: use the host's DirectStorage DLLs (`dstorage.rs`).
- `VCSTORE_DSTORAGE_WORKERS` — one per core. Unpacking workers (`dstorage.rs`).
- `VCSTORE_DSTORAGE_PRIORITY` — below normal (`-1`). Workers' priority, `-2..2` (`dstorage.rs`).
- `VCSTORE_DSTORAGE_BUFFERS` — on. `0`: no buffers kept between requests (`dstorage.rs`).
- `VCSTORE_DSTORAGE_BUFFER_BUDGET` — 256 MB. Bound on kept buffers; `0` none (`dstorage.rs`).
- `VCSTORE_DSTORAGE_STAGING_MB` — 256. Staging for the workers (`dstorage.rs`).
- `VCSTORE_DSTORAGE_STAGING_NEXT` — off. A head read that does not fit lets the next lane start (`dstorage.rs`).
- `VCSTORE_DSTORAGE_HALF` — off. Queue full at half its size, as the PC's DirectStorage does (`dstorage.rs`).
- `VCSTORE_DSTORAGE_POLL_WAIT_US` — 0. A poll waits up to this long for an entry (max 2000) (`dstorage.rs`).
- `VCSTORE_DSTORAGE_RETRIES` — 12. Retries before a read fails (`dstorage.rs`).
- `VCSTORE_DSTORAGE_STUCK_MS` — off. Name every command older than this, once a second (`dstorage.rs`).
- `VCSTORE_DSTORAGE_LOG` — off. `<file>`: a line for every request and status write (`dstorage.rs`).
- `VCSTORE_DSTORAGE_TRACE` — 0. `1`: batches and suspicious requests; `2`: every request (`dstorage.rs`).
- `VCSTORE_WALLS_TRACE` — 0. `1`: failed reads with their file; `2`: every read (`dstorage.rs`).
- `VCSTORE_BCPACK_TABLES` — `<home>\local\bcpack-tables.bin` if it exists (home: `VCSTORE_HOME`, else `%LOCALAPPDATA%\vcstore`). The BCPack table file to read: VCStore ships none. Without one, a warning names the paths looked at: every BCPack-compressed load will fail, and the title's loading will stall. The file is the user's own, kept outside the repository: never commit or distribute it. The log names the file used and its size, never its content (`dstorage.rs`).
- `VCSTORE_BENCH_FILE`, `VCSTORE_BENCH_CHUNKS` — none (ignored benches). A file and a folder of packed chunks to time reads and unpacking (`dstorage.rs`).
- `VCSTORE_DS_EXPECT_LIMITS` — off (test). Check the limits a test run was given (`dstorage.rs`).

## HLE: audio, movies, saves (`vcs-hle/src/modules/`)

- `VCSTORE_AUDIO_CAPTURE` — off. `<file.wav>`: record what the title plays, through process loopback (`audio/capture.rs`).
- `VCSTORE_AUDIO_CAPTURE_OF` — set internally. Names the process the recorder records (`audio/capture.rs`).
- `VCSTORE_DSP_CONVOLVE` — on. `0`: convolutions output zeros (`dsp.rs`).
- `VCSTORE_DSP_GAIN` — 2. Scale of computed convolutions (`dsp.rs`).
- `VCSTORE_VOICE_LOG` — off. `<ms>`: a line per enabled voice every so often (`audio.rs`).
- `VCSTORE_XMA_DUMP` — off. `<dir>`: save the first voices' context words and input (`audio.rs`).
- `VCSTORE_XMA_PRIORITY` — above normal. Decoder priority, `-2..2` (`audio.rs`).
- `VCSTORE_SKIP_BINK` — off. Skip the title's movies (`bink.rs`).
- `VCSTORE_SAVE_STOP` — off (tests). Stop a save at a given step (`xgamesave.rs`).
- `VCSTORE_SAVE_CHILD`, `VCSTORE_SAVE_OP` — set internally by the save crash test (`xgamesave.rs`).

## HLE: window (`vcs-hle/src/modules/`)

- `VCSTORE_FULLSCREEN` — off. `1` borderless fullscreen, `stretch` without aspect fit (`lifecycle.rs`).
- `VCSTORE_FULLSCREEN_RES` — the screen's. `WxH` for fullscreen (`lifecycle.rs`).
- `VCSTORE_FULLSCREEN_BARS` — on. `0`: no black backdrop around an aspect-fitted window (`lifecycle.rs`).
- `VCSTORE_WINDOW_MAX` — none. `WxH` limit on the window size (`lifecycle.rs`).
- `VCSTORE_WINDOW_OFFSCREEN` — off. Window off screen, never activated: for background test runs (`lifecycle.rs`).
- `VCSTORE_DPI_AWARE` — on. `0`: leave DPI virtualization on (`lifecycle.rs`).
- `VCSTORE_IME_ENGLISH` — off. Switch the keyboard layout to English (`lifecycle.rs`).
- `VCSTORE_DARK_TITLE` — `auto`. Dark caption: `auto`, `1`, `0` (`theme.rs`).
- `VCSTORE_ICON` — the title's logo. `0` the system's, or a path to `.ico`/`.png` (`icon.rs`).
- `VCSTORE_RELAUNCHED_FROM` — set internally on a relaunch (`lifecycle.rs`).
- `VCSTORE_MENU_PAD` — off. `menu`: the pad drives an open F1 menu; `1`: and opens it (`seam/ui.rs`).

## HLE: input (`vcs-hle/src/modules/gameinput.rs` unless named)

- `VCSTORE_CONTROLS` — `auto`. `keyboard`, `gamepad` or `dualsense`.
- `VCSTORE_DUALSENSE` — off. PlayStation pads also fill the slots XInput leaves empty (`gameinput/playstation.rs`).
- `VCSTORE_GENERIC_PADS` — on. `0`: ignore other HID gamepads (`gameinput/generic.rs`).
- `VCSTORE_HID_PADS` — on. `0`: do not look for other HID pads (`gameinput/stadia.rs`).
- `VCSTORE_ONE_PAD` — on. `0`: each host pad is a device of its own.
- `VCSTORE_PAD_BUTTONS` — none. Button numbering for a generic pad (`gameinput/generic.rs`).
- `VCSTORE_PAD_LOG` — off. Log raw HID button changes (`gameinput/stadia.rs`).
- `VCSTORE_PAD_SECONDS` — 20. Duration of the ignored pad test (`gameinput/playstation.rs`).
- `VCSTORE_GAMEPAD_LOG` — off. Say which path answered each slot.
- `VCSTORE_GAMEPAD_SHIM` — off. Use the installed GameInput's XInput.
- `VCSTORE_MNK` — off. Mouse and keyboard input (also from the F1 menu).
- `VCSTORE_MNK_BINDINGS` — none. A bindings file (`mnk.rs`).
- `VCSTORE_NATIVE_MOUSE` — on with `VCSTORE_MNK`. `0`: no native mouse path.
- `VCSTORE_MENU_MOUSE` — on. `0`: the mouse does not drive menus.
- `VCSTORE_MOUSE_CAPTURE` — off. Capture the mouse (`lifecycle.rs`).
- `VCSTORE_MOUSE_STICK` — on. `0`: the captured mouse does not move the right stick.
- `VCSTORE_MOUSE_SENS` — 0.06. Stick per pixel moved.
- `VCSTORE_MOUSE_FLOOR` — 0.25. Least stick push once the mouse moves.
- `VCSTORE_MOUSE_INVERT_Y` — off. Invert up and down.
- `VCSTORE_MOUSE_WARP` — off. Warp the cursor back when the F1 menu closes (`lifecycle.rs`).
- `VCSTORE_WHEEL_SENS`, `VCSTORE_WHEEL_SCROLL_INVERT` — built-in, off. Wheel sensitivity and direction.
- `VCSTORE_MAP_DRAG_SENS`, `VCSTORE_MAP_DRAG_INVERT` — built-in, off. Map drag sensitivity and direction.
- `VCSTORE_KEYS` — off. `<seconds>:<key>,...`: scripted key presses.
- `VCSTORE_KEYS_FILE` — off. `<file>`: keys appended while the title runs.
- `VCSTORE_KEYS_FROM` — input start. `world`: scripted keys count from the first large frame.
- `VCSTORE_INPUT_RECORD` — off. `<file>`: record pad readings with their times.
- `VCSTORE_INPUT_REPLAY` — off. `<file>`: replay recorded readings instead of the pads.

## Formats (`vcs-formats`, `vcs-res`)

- `VCSTORE_GPU_DETILE` — off. `1`: detile textures on the card; `alt`: 20 s with, 20 s without (`vcs-res/src/gpudetile.rs`).
- `VCSTORE_BCPACK_CASES` — none (ignored test). Packed cases, unpacked with the table file `VCSTORE_BCPACK_TABLES` names (above, under files and streaming) (`vcs-formats/src/bcpack.rs`).
- `VCSTORE_XMA_STREAMS`, `VCSTORE_XMA_REFERENCE` — none (ignored tests). Saved audio streams and reference decodes (`vcs-formats/src/xma.rs`).

## Resources and host objects (`vcs-res/src/`)

- `VCSTORE_ADAPTER` — the card with a monitor. Pick an adapter by name (`vcs-shader/src/emit/host.rs`).
- `VCSTORE_D3D12_DEBUG` — off. The Direct3D 12 debug layer for translation checks (`vcs-shader/src/emit/host.rs`).
- `VCSTORE_DXC` — searched. Where `dxcompiler.dll` is (`hlsl.rs`).
- `VCSTORE_KEEP_FREED` — on. `0`: release freed host objects at once (`host.rs`).
- `VCSTORE_TRAIL` — on. `0`: keep no trail of host-object actions for device-loss reports (`host.rs`).
- `VCSTORE_COMPOSE_NAN` — on. `0`: plain `saturate` in the composition (`compose.rs`).
- `VCSTORE_SHADOW_LIFT` — 0. Lift of dark pixels before the interface is blended, at most 0.3 (`compose.rs`).
- `VCSTORE_COMMIT_FLOOR_MB` — 4096. Commit that must remain before a compile starts; `0` off (`memguard.rs`).
- `VCSTORE_MEMORY_FLOOR_MB` — 1024. Free memory under which compiles start one at a time; `0` off (`memguard.rs`).
- `VCSTORE_COMPILE_MEMORY` — on. `0`: no admission of compiles by memory (`compilemem.rs`).
- `VCSTORE_SHADER_CACHE_DAYS` — off. Remove cache entries unused for N days (`shader_cache.rs`).
- `VCSTORE_TRANSLATE_JOBS` — all workers. `n` or `auto`: translations at once (`shader_cache.rs`).
- `VCSTORE_SHADER_SAVE` — off. `<dir>`: each shader as given and as translated (`pipeline.rs`).
- `VCSTORE_SHADER_CAPS` — off. Retry a refused pipeline from the driver and log it (`pipeline/refused.rs`).
- `VCSTORE_ROOT_CACHE` — on. `0`: no root-signature cache (`pipeline/host.rs`).
- `VCSTORE_ROOT_SRV_DIRECT` — off. `1`: root descriptors instead of tables for root views (`pipeline/host.rs`).
- `VCSTORE_SAMPLER_ORDER` — on. `0`: samplers in the order each process makes them (`pipeline/samplers.rs`).
- `VCSTORE_DESERIALIZE_COMPUTE` — off. Load compute pipelines the console serialized (`pipeline.rs`).
- `VCSTORE_DESERIALIZE_DUMP` — off. `<dir>`: save serialized pipelines' parts (`pipeline.rs`).
- `VCSTORE_LOOSE_COMPUTE` — off. Answer loose compute pipeline creation (`pipeline.rs`).
- `VCSTORE_LOOSE_PSO_TRACE`, `VCSTORE_LOOSE_PSO_TRACE_LIMIT` — off. Trace pipeline creations by kind, up to a limit (`pipeline/loose_trace.rs`).
- `VCSTORE_LEAVE_OUT` — none. `<hash>,...`: programs left out (`pipeline/make.rs`).
- `VCSTORE_SKIP_PIPELINES` — none (diagnostics builds). The same as `VCSTORE_LEAVE_OUT` (`pipeline.rs`).
- `VCSTORE_FFX_DLL`, `VCSTORE_TEST_PSO_DIR` — none (ignored tests). An upscaler DLL; a folder of dumped descriptions (`pipeline.rs`).
- `VCSTORE_TEST_DRIVER_PSO_OOM`, `VCSTORE_TEST_IDLE_DRIVER_RETRY`, `VCSTORE_CACHE_KEY_CHILD`, `VCSTORE_CACHE_BVH_NO_HIT_KEY_CHILD` — set internally by tests that run a child process (`pipeline/make.rs`, `shader_cache.rs`).

## Making pipelines (`vcs-res/src/pipeline/make.rs` unless named)

- `VCSTORE_PIPELINE_WORKERS` — ¾ of logical processors, 2–24. Pipeline workers.
- `VCSTORE_PIPELINE_ASKED_WORKERS` — 0. Extra workers only for what a draw waits on.
- `VCSTORE_PIPELINE_KEEP_FREE` — 0. Workers kept free of unrequested pipelines.
- `VCSTORE_PIPELINE_WAIT_MS` — built-in. How long a draw waits for its pipeline within a frame.
- `VCSTORE_PIPELINE_WAIT_SHARED` — on. `0`: count waits as before.
- `VCSTORE_PIPELINE_WAIT_FREE` — off. A draw waits only for a pipeline a worker can make now.
- `VCSTORE_PIPELINE_LOWEST` — on. `0`: workers not below every title thread.
- `VCSTORE_PIPELINE_BOOST` — on. `0`: a worker a draw waits on is not raised to the title's priority.
- `VCSTORE_PIPELINE_PREFETCH` — on. `0`: the early list starts only when the title creates them.
- `VCSTORE_PIPELINE_SLOW` — on. `0`: the slow list in creation order.
- `VCSTORE_PIPELINE_SLOW_FIRST` — off. Longest of the slow list first.
- `VCSTORE_PIPELINE_SLOW_QUIET` — a quarter. Workers for the slow list: `all`, `3/4`.
- `VCSTORE_PIPELINE_HITS_FIRST` — off. Shortest of the slow list first.
- `VCSTORE_PIPELINE_NOW_FIRST` — off. Pipelines asked this frame or the last first.
- `VCSTORE_PIPELINE_MOST_DROPPED` — off. The pipeline most draws were dropped for first.
- `VCSTORE_PIPELINE_QUICK_FIRST` — off. The quickest requested compute pipeline first.
- `VCSTORE_PIPELINE_COMPUTE_WAIT` — on. `0`: dispatches wait only within the frame's budget.
- `VCSTORE_PIPELINE_COMPUTE_WAIT_MS` — 3000. Longer wait for early dispatches.
- `VCSTORE_PIPELINE_DROP_LOG` — on. `0`: no lines for dropped draws.
- `VCSTORE_PIPELINE_BOOK` — off. The book of known pipelines (`pipeline/known.rs`).
- `VCSTORE_COMPUTE_FIRST` — off. Requested compute pipelines ahead of graphics.
- `VCSTORE_COMPUTE_AHEAD` — none. Only while fewer than N compute pipelines are being made.
- `VCSTORE_COMPUTE_KEEP` — 0. Workers kept for compute pipelines a dispatch waits on.
- `VCSTORE_SCREEN_EARLY` — off. Full-screen passes queued when created.
- `VCSTORE_SCREEN_WAIT_MS` — 10000. Wait budget for full-screen passes; `0` like the others.
- `VCSTORE_SCREEN_WAIT_ONCE` — off. A full-screen pass whose wait ran out once is not waited for again.
- `VCSTORE_CHARACTER_WAIT` — off. Skinned-mesh draws wait like full-screen passes.
- `VCSTORE_HELD_FRAME_MS` — off. How long the title may go without a present before pipeline waits stop.
- `VCSTORE_EARLY_ALL` — off. Make every early pipeline (`pipeline/library.rs`).
- `VCSTORE_ACTIVATE_RAYS` — on. `0`: leave out the screen probes' ray activation while the structure builder is off.
- `VCSTORE_RT_RESOLVE` — off. Make the long ray-tracing resolves.
- `VCSTORE_RT_SKIP_DEAD`, `VCSTORE_RT_SKIP_GATHER_COPY` — off. Skip ray-tracing passes while the structure builder is off.
- `VCSTORE_WATER_LIGHT` — off. Run the programs the title profile leaves out on 32-lane hosts.
- `VCSTORE_BVH_BUILDER` — off. Run the title's structure builder (the F1 menu's ray tracing) (`pipeline.rs`, `make.rs`).
- `VCSTORE_BVH_QUARANTINE` — off. What the builder stores stays in host copies (`pipeline.rs`).

## Pipeline library (`vcs-res/src/pipeline/library.rs` unless named)

- `VCSTORE_LIBRARY_DIR` — the cache folder. Where the library file lives, shareable between runs.
- `VCSTORE_LIBRARY_HANDLE` — on. `0`: file closed between uses.
- `VCSTORE_LIBRARY_MAP` — on. `0`: read the file into memory instead of mapping it.
- `VCSTORE_LIBRARY_TRIM` — on. `0`: leave pages to Windows.
- `VCSTORE_LIBRARY_KEEP_MB` — 1024. Size past which the library is rebuilt at the end of a run; `0` never.
- `VCSTORE_LIBRARY_LOADS` — loads. `never`: load nothing, make and store everything.
- `VCSTORE_LIBRARY_LOAD_HOLD` — off. A load waits while a save serialises.
- `VCSTORE_LIBRARY_LOCK` — off. One lock held by every library call, as before.
- `VCSTORE_LIBRARY_SHARDS` — 1. Spread loads over 2–16 libraries.
- `VCSTORE_LIBRARY_STATIC_SAMPLERS` — primed ones. `1` all, `0` none of the pipelines with static samplers.
- `VCSTORE_LIBRARY_STORE_LATER` — on. `0`: a worker waits for the save.
- `VCSTORE_LIBRARY_SAVE_S` — by size (20 s up to 256 MB, longer above). Seconds between saves.
- `VCSTORE_LIBRARY_SAVE_BUSY_S` — 180. Seconds between saves in a burst.
- `VCSTORE_LIBRARY_SAVE_MADE` — 0. Save a small library after N additions.
- `VCSTORE_LIBRARY_SAVE_QUIET` — 0. A timed save waits for N ms without loads.
- `VCSTORE_LIBRARY_SAVE_AFTER_LOADS` — off. A busy save waits for a moment with no load.
- `VCSTORE_LIBRARY_SAVE_TIMER_S` — off. Also save every N seconds, 5–3600 (`pipeline/make.rs`).

## Shader translator (`vcs-shader`)

Most of these are part of the translation: the shader cache keys on them
(the list is in `vcs-res/src/shader_cache.rs`), so changing one translates
again. Paths are under `vcs-shader/src/`.

Wave64 on 32-lane hosts:

- `VCSTORE_WAVE_WIDE` — off. `1`: the wave-wide form for a console wave run as two host waves; `0` also turns the pair form off (`emit/mod.rs`).
- `VCSTORE_WAVE_WIDE_FALLBACK` — on. `0`: drop a program no other form lowers (`emit/mod.rs`).
- `VCSTORE_WAVE_WIDE_FALLBACK_SKIP` — built-in list. Hash prefixes with no wave-wide last resort (`emit/lower/analysis.rs`).
- `VCSTORE_WAVE_PAIR` — on. `0`: no pair form (`emit/lower/pair.rs`).
- `VCSTORE_WAVE_PAIR_NOT` — none. Hashes that skip the pair form (`emit/lower/pair.rs`).
- `VCSTORE_WAVE_DEEP_SKIPS` — on. `0`: no deep skips (`emit/mod.rs`).
- `VCSTORE_WAVE_LOCAL` — on. `0` off; `idiom` refuses instead (`emit/mod.rs`).
- `VCSTORE_WAVE_OWN_BITS` — on. `0`: a wave OR where not every lane runs is refused (`emit/lower.rs`).
- `VCSTORE_WAVE_FOLDED` — last resort only. `1`: fold every program that needs it; `0`: never (`fold.rs`).
- `VCSTORE_WAVE_FOLDED_ONLY`, `VCSTORE_WAVE_FOLDED_SKIP` — none / built-in list. Fold only, or never, containers holding given texts (`emit/mod.rs`).
- `VCSTORE_LOOPS_WAVE` — wave64 on 32-lane hosts. `2` every compute program, `0` none (`emit/mod.rs`).
- `VCSTORE_SAFE_SINGLE_WAVE` — on. `0`: older forms for single-wave groups (`emit/mod.rs`).
- `VCSTORE_FIRST_HALF` — on. `0`: refuse first-half pairs again (`emit/lower.rs`).
- `VCSTORE_FIRSTLANE_OWN` — off. Read-first-lane takes the host wave's own lane (`emit/lower.rs`).
- `VCSTORE_HELPER_OWN` — on. `0`: helper lanes do not take their own value (`emit/mod.rs`).
- `VCSTORE_THREAD_TICKET` — on. `0`: the old rounding of group tickets (`emit/lower.rs`).
- `VCSTORE_UNIFORM_LOADS` — off. Loads from uniform addresses count as uniform (`emit/lower/analysis.rs`).
- `VCSTORE_QUAD_DIVERGENT` — on. `0`: refuse quad reads in divergent flow (`emit/lower.rs`).
- `VCSTORE_GROUP_SYNC` — `2`. Which barriers wait: `2` all, `1` uniform blocks only, `0` none (`emit/mod.rs`).

Group-shared memory (LDS):

- `VCSTORE_LDS_BOUNDS` — on. `0`: no bounds on LDS addresses (`emit/lower/analysis.rs`).
- `VCSTORE_LDS_BOUNDS_EXEMPT` — none. Program hashes (or `all`) exempt from the bounds (`emit/lower/analysis.rs`).
- `VCSTORE_LDS_MESH_FREE` — off. Mesh programs take every LDS dword as inside (`emit/lower/analysis.rs`).
- `VCSTORE_LDS_FIRST_INIT` — on. `0`: set-up only if its lane runs, as the console (`emit/lower.rs`).
- `VCSTORE_LDS_INIT_HOIST` — on. `0`: no hoisting of LDS initialisation (`emit/lower/analysis.rs`).
- `VCSTORE_LDS_LAST_RESORT` — none. `1` every refused program, or a hash list (`emit/lower/analysis.rs`).
- `VCSTORE_LDS_LOOP_ATOMICS` — on. `0`: loop atomics meet as before (`emit/lower.rs`).
- `VCSTORE_LDS_WRITE_ONLY_OK` — off. The legacy write-only shortcut on 32-lane hosts (`emit/lds.rs`).

Floats and outputs:

- `VCSTORE_RDNA_FLOAT` — all bits. Bit set of the console-hardware float rewrites (`emit/mod.rs`).
- `VCSTORE_MINMAX_NONZERO`, `VCSTORE_MED3_CLAMP` — on. `0`: the exact rewrite is not applied (`emit/cost.rs`).
- `VCSTORE_F16_NEAREST` — off. Round 16-bit float results to nearest, as the console (`emit/lower.rs`).
- `VCSTORE_HDR_CLAMP` — on. `0`: float colour outputs not held to the 16-bit range (`emit/lower.rs`).
- `VCSTORE_NAN_SCRUB` — off. NaN and infinities in outputs become 0 (`emit/lower.rs`).
- `VCSTORE_EARLY_DEPTH` — off. Pixel programs that test depth before they run get the host's early depth-stencil test too (`emit/mod.rs`).
- `VCSTORE_FILTER_3D` — off. Some 3D-texture samples filtered in the shader (`emit/lower.rs`).
- `VCSTORE_VMEM_ALIGN4` — on. `0`: dword memory accesses not aligned down (`emit/lower.rs`).
- `VCSTORE_PARTICLE_KNEE` — off. Highlight knee for a small-particle material (`emit/mod.rs`).

Memory, resources, mesh:

- `VCSTORE_MEMORY_NEAR` — on. `0`: every load looks for its resource (`emit/mod.rs`).
- `VCSTORE_RAW_HIGH` — off. Untraced high address halves taken as they stand (`resource.rs`).
- `VCSTORE_CODE_TABLE_AFTER` — off. Code table placed after the lowest named offset (`emit/lower.rs`).
- `VCSTORE_SAMPLED_MARKS` — off. Mark which heap slots shaders sample (`emit/lower.rs`).
- `VCSTORE_MESH_LINK` — off. Link oversized mesh shaders (`emit/mesh_link.rs`).
- `VCSTORE_MESH_OUTPUT_STRICT` — off. Refuse mesh outputs that do not fit (`emit/lower.rs`).
- `VCSTORE_STRICT_JOINS` — off. Refuse programs with approximate joins (`emit/lower.rs`).
- `VCSTORE_SHADER_OPT` — every pass but `WIDE`. Bit set of optimisation passes; `0` none (`emit/mod.rs`).
- `VCSTORE_SHADER_LOOP_LIMIT` — built-in. A diagnostic: one iteration limit for every translated loop, to see whether loops make a frame slow or hang the card; translates every program again (`emit/mod.rs`).

Ray tracing:

- `VCSTORE_HW_RT_LIFT` — on. `0`: no traversal loop lifted to `RayQuery` (`emit/mod.rs`).
- `VCSTORE_BVH_BOUNDS` — on. `0`: no bounds checks on structure reads (`emit/mod.rs`).
- `VCSTORE_BVH_FENCES` — on. `0`: no fences around structure reads (`emit/mod.rs`).
- `VCSTORE_BVH_MISS` — off. Node tests miss every node while the builder is off (`emit/intersect.rs`).
- `VCSTORE_BVH_NO_HIT` — off. Node tests answer "no hit" and read nothing (`emit/mod.rs`).
- `VCSTORE_SHADOW_RAYS_LIT` — off. Shadow rays miss as other rays do (`emit/intersect.rs`).

Diagnostics (log only):

- `VCSTORE_WAVE_WHY` — off. Why a wave64 program took its form (`emit/lower.rs`).
- `VCSTORE_FOLD_DUMP` — off. `<folder>` with `VCSTORE_WAVE_WHY`: the folded code as text (`emit/mod.rs`).
- `VCSTORE_HW_RT_WHY` — off. `1` or `2`: why loops were or were not lifted (`emit/rayquery.rs`).
- `VCSTORE_DESC_WHY` — off. Why a descriptor value was not traced (`emit/descriptor_data.rs`).
- `VCSTORE_SHADER_CENSUS` — off. Count instructions of each module written (`emit/bitcode/census.rs`).
- `VCSTORE_DXIL` — searched. Where `dxil.dll` is; set, a validator that fails to load is an error (`emit/validator.rs`, `emit/mod.rs`).

## Tests and benches

- `VCSTORE_TEST_DEVICE` — off. `1` the default adapter, `warp` WARP: run the tests that need a graphics device, one at a time (`vcs-desc`, `vcs-gpu-back`, `vcs-gpu-front`, `vcs-res`, `vcstore`).
- `VCSTORE_WARP` — off. Translator tests draw on WARP (`vcs-shader/src/emit/*_tests.rs`).
- `VCSTORE_REQUIRE_HW_GPU` — off. Fail instead of skipping when no card is found (`vcs-shader/src/emit/bitcode/opt.rs`, `wave64_tests.rs`).
- `VCSTORE_CONSOLE_DXC`, `VCSTORE_PC_DXC` — none / newest Windows SDK. Compilers for the differential bench; the first is maintainers-only and the bench is skipped without it (`vcs-shader/src/emit/diff_tests.rs`, `vcs-res/src/pipeline/host.rs`).
- `VCSTORE_DIFF_ONLY`, `VCSTORE_EMIT_DUMP` — none. Run one differential case; dump what it emitted (`vcs-shader/src/emit/diff_tests.rs`).
- `VCSTORE_PROBE` — none. `<folder>` of `.dxil` probes to run on the card (`vcs-shader/src/emit/probe_tests.rs`).
- `VCSTORE_REF_PS`, `VCSTORE_REF_VS` — none. Reference shaders for a draw test (`vcs-shader/src/emit/mod.rs`).
- `VCSTORE_KNOWN_SHADERS` — none. A local list of programs (never in the repository) for the lifting census (`vcs-shader/src/emit/rayquery_tests.rs`).
- `VCSTORE_EXIT_CHILD`, `VCSTORE_HOST_LOCK_CHILD` — set internally by tests that run a child process (`vcs-loader/src/threads.rs`, `vcs-hle/src/host.rs`).

## Set by the build, not by you

- `VCSTORE_SHADER_SOURCE_HASH`, `VCSTORE_SHADER_SWITCHES` — `vcs-shader/build.rs`: the translator's source hash and the switches it reads, both in the cache key.
- `VCSTORE_TRANSLATOR` — `vcs-res/build.rs`: the translator's fingerprint in the cache key.
