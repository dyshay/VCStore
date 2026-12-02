# Import map: what VCStore takes from VIctory

Milestone A, step 1. Source: VIctory at `3126bff1555b668f78034e4438c8354130f39493`
(GPL-3.0-or-later). VCStore takes the loader, the HLE, the shader translator and the
resource side; it writes new the memory model (`mem`), the submission graph
(`gpu-front`/`gpu-back`), `desc` and `bench`.

## Taken in this step

| VCStore crate | From | Notes |
|---|---|---|
| `vcs-core` | `crates/victory-core` | root marker renamed `.vcstore-root`; `victory.example.toml` taken for its test, as `vcstore.example.toml` |
| `vcs-pe` | `crates/victory-pe` | as is |
| `vcs-loader` | `crates/victory-loader` | without the modules listed below; `console_insn` is a stub |
| `vcs-formats` | `crates/victory-formats` | without the BCPack tables; `Tables::builtin` fails |
| `vcs-shader` | `crates/victory-shader` | without one title's shader digests, hashes and names |
| `tests/fixtures/hle-probe` | same path | synthetic stand-in title for the loader's tests |

Each file starts with `// Taken from VIctory (GPL-3.0), <path> at 3126bff1, adapted for
VCStore.`; authors and third-party credits are in `NOTICE`. Crate names went from
`victory-*` to `vcs-*`; modules keep their structure. The program's own names were
renamed as well, with no fallback to the old ones: `VICTORY_*` switches are `VCSTORE_*`,
the data folder is `%LOCALAPPDATA%\vcstore` (`VCSTORE_HOME`), the settings file is
`vcstore.toml`. Comments that name VIctory, its crates (`victory-gpu`, `victory-hle`) or
its forks say where code came from and keep those names.

## Step 3: `vcs-hle`

`vcs-hle` is `crates/victory-hle` (same origin line, same renames), plus two files of
`victory-gpu`: `console.rs` whole, and the COM ids and result codes of `object.rs` as
`com.rs`. `bindings.ini` (the default mouse and keyboard bindings) comes with it.

Its 105 `victory_gpu::` paths are gone. Each became a call into a **seam**
(`crates/vcs-hle/src/seam/`), new code whose doc comments say what the other side must
provide:

| Seam | Provided by | Stands for |
|---|---|---|
| `seam::mem` | `vcs-mem` (`Mem`, installed by the host) | every write and change to title memory: `title_memory_*`, `title_placeholder_reserved`, `kernel_writing`, `kernel_will_write`, `stream_memory_written`, `Remapping`/`title_memory_remapping*`, `set_range_lock`, `procmem::*` |
| `seam::gpu` | the work graph (`vcs-graph`) | device creation and `D3D12ConfigureVirtualMemoryX`, root signature entry points, shader and pipeline caches, `note_runtime_build`, `on_failure` and the resource allocator hooks, screenshots, movie notes, frame counters, `trim_spare_chunks`, wrapped host imports (`titlewrite`, `heap_hooks`, `timeline::import`) |
| `seam::desc` | `vcs-desc` | hardware descriptors handed to the title (XG's `GetTextureViewDescriptor`): real RDNA2 image descriptors, where VIctory refused because its heaps held tagged records |
| `seam::bench` | `bench` | `timeline::span`, `ab_pick`, `ab_on_change`, `switched` |
| `seam::ui` | the host's F1 menu | `SETTINGS_MENU_OPEN`, `MNK_BINDINGS_CHANGED`, `settings_pad_*`, `push_settings_menu_wheel` |
| `seam::host` | the host process (`cores.rs` when taken) | `place_process`, `keep_off_the_frames_cores`, `off_the_frames_cores` |
| `seam::title_ui` | a title profile outside the repository | what `mousehook.rs` read from the title's code |

A seam nothing installed does nothing, so the HLE runs and its tests pass on the CPU. The
HLE stops at `d3d12_xs.dll`'s entry points: command lists and submissions go from the
title to the device the graph made, never through the HLE.

What `vcs-mem` lacks, kept behind `seam::mem` for now: a shared front (the HLE holds the
`Mem` behind one mutex) and a batch call for many views at once.

Not taken from `victory-hle`, and why:

| Path | Reason |
|---|---|
| `src/mousehook.rs` | hooks one title's code at fixed image addresses and checks its bytes: title data. Its readers are `seam::title_ui`, answering "no such screen". |
| `src/modules/xg_oracle.rs` | a test bench that needs a console texture library we do not ship. |
| `src/modules/fidelityfx.rs`, `fidelityfx/pc.rs` | DLSS, frame generation and host FidelityFX through `victory-gpu`'s Streamline: GPU side, after milestone A. Without it the title's FidelityFX imports bind to its own DLL. |
| `src/modules/xboxbvh.rs` | the title's ray-tracing builder on `victory-gpu`'s DXR: after milestone A. |
| in `xmem.rs`: lazy views (`VICTORY_LAZY_VIEWS`), soft views (`VICTORY_SOFT_VIEWS`), renderer port 1 (`VICTORY_PORT_CONSTANTS`, `arrange`), `VICTORY_RANGE_LOCK`, `VICTORY_STREAM_NOTICE`/`VICTORY_PAGE_WRITES`, the `VirtualQuery` override | parts of `victory-gpu`'s memory bridge (fault handler, guards, in-place heaps, write notes); all were off by default or only chose between its watch modes. `mem` replaces them. |
| title file names in comments and tests (archive names) | title metadata: replaced by neutral names. |

## Not taken, and why

| Path in VIctory | Reason | In VCStore |
|---|---|---|
| `victory-loader/src/console_insn.rs`, `console_insn_decode.rs` | GPL-2.0-only (ported from XCL) | `console_insn.rs` stub: `emulate` returns "not emulated"; TODO: clean-room rewrite from AMD's public manuals by someone who has not read the GPL-2 files. The two `rel32` helpers its callers also used (`jump`, `near`) are written new in `code_place.rs`, from the call sites only. |
| `victory-loader/src/heap_sites.rs`, `heap_sites/**` | generated from the title's executable: image offsets, window digests, recipes; heap hooks belong to `desc`/`mem` | left out |
| `victory-loader/src/descriptor_sites.rs` | title image offsets and digests | left out |
| `victory-loader/src/scenes.rs` | title image offsets and code bytes | left out |
| `victory-loader/src/frame_rate.rs` | title image offsets | left out |
| `victory-formats/src/bcpack-tables.bin` | binary (76 KiB). VIctory: "the BCPack format's constant tables: nothing decodes without them and they cannot be derived" (a policy exception, owner's decision of 2026-11-23); its notes say the research included inspecting the developer implementation. Not derivable and not clearly redistributable. | `Tables::builtin()` returns an error; `Tables::parse` takes a table file a caller supplies; the DirectStorage module reads the user's own (`VCSTORE_BCPACK_TABLES`, docs/switches.md). Tests run on synthetic tables. |
| `victory-formats/src/bcpack_goldens.rs`, `bcpack_goldens/**` | expected outputs hashed from the console SDK's decompressor (an NDA oracle), and they need the tables above | left out |
| `victory-shader/src/emit/water_tile_append.rs`, `water_tiles_tests.rs` | a byte patch of one title program at fixed offsets, keyed on its digest and hash | left out |
| digest and hash lists in `victory-shader` (`emit/mod.rs` `known_write_only_kernel`, `wide_by_default`, the water-portal and defrag digests; `emit/lower.rs` `DUST`; `emit/lower/analysis.rs` `FACE_PROGRAMS`, `WIDE_SKIP_DEFAULT`, `LAST_RESORT_DEFAULT`; `emit/intersect.rs` the shadow program's name; `emit/lds_loop_tests.rs` a digest) | one title's shader digests, program hashes and shader names | emptied: the lists are empty, the checks false; such lists belong in a per-title profile kept outside the repository. Tests that asserted them now assert the empty default. |
| title shader names, pipeline hashes and the title's build number in comments (57 comment lines in `vcs-shader`, one in `vcs-loader/src/crash.rs`) | title metadata | replaced by "a title program", `<hash>`, "the title's build" |

## Checks

- VIctory's asset-policy check (`xtask/src/policy.rs`), ported as a script and run over the
  tree with no exceptions: 0 violations. No hex or base64 run over 200 characters; no
  the title's executable name; `.exe` only in `dxc.exe`; "generated from" only in the Mesa opcode table.
- Build: `cargo build -p <crate> --locked` for the five crates. `Cargo.lock` is VIctory's,
  trimmed by `cargo update --workspace` (no external version changed).
- Tests: `vcs-core` 24, `vcs-pe` 36, `vcs-loader` 52 + 4 integration, `vcs-formats` 84
  (7 ignored, as in VIctory: benchmarks and SDK cases), `vcs-shader --lib` CPU tests pass.
  The translator's GPU tests (they run on the card and on WARP) are not conclusive here:
  run while the title was running on the card; 11 of them failed creating pipelines on the
  card ("invalid parameter"). To be re-run with the card free.
- `cargo clippy -p <the five> --all-targets --locked -- -D warnings`: clean.

## victory-hle: what it needs from victory-gpu

`victory-hle` uses 105 distinct `victory_gpu::` paths. They are the interface the new
crates must offer before `hle` can come over:

- **`mem`** (xmem, files, dstorage): `title_memory_allocated`, `_freed`, `_freeing`,
  `_protection`, `_remapping`, `_remapping_of`, `_remapped`, `_splitting`, `_section`,
  `_section_gone`, `_made_real`, `_unmapping`, `_by_range`, `_view`, `_written`,
  `_write_combined`, `_reading`, `_reading_of`, `_reading_of_now`, `_gpu_writable`,
  `_gpu_readonly`, `_notes_gathered`; `title_placeholder_reserved`, `stream_memory_written`,
  `kernel_writing`, `kernel_will_write`, `set_range_lock`, `Remapping`, `use_soft_views`,
  `use_lazy_views`, `SoftViews::{runs, read}`, `soft_view_guards`, `titlewrite::import`,
  `heap_hooks` (+ `import`), `procmem::{heap_block, section_made}`, `reserve_upload_space`,
  `trim_spare_chunks`, `place_process`, `cpu_mirror_files`,
  `resource::{use_allocator, use_page_mapper, use_many_page_mapper, footprint}`.
- **Device and objects** (d3d12x, xg, kernel): `device` (+ `note_runtime_build`),
  `object::{Object, HRESULT, S_OK, Iid, guid, guid_text}`,
  `root::{serialize, serialize_versioned, create_deserializer, create_versioned_deserializer,
  create_blob}`, `pipeline::{use_pipeline_cache, save_pipeline_cache, known}`,
  `shader_cache::{use_shader_cache, precompile}`, `console::{current, Console}`, `dxr`.
- **Frames and threads** (lifecycle, xsystem, runtime): `frames_begun`, `frame_phase`,
  `frame::decline_coupled_interval`, `world_since`, `input_clock_started`,
  `off_the_frames_cores`, `keep_off_the_frames_cores`, `switched`, `on_failure`,
  `log_defrag_counters`.
- **Ray tracing** (xboxbvh): `hwrt::{XboxBuildDesc, XboxBatchedBuildDesc2, XboxBuildInputs,
  XboxPostbuildDesc, XboxPrebuildInfo, build_single, build_batched2, rehydrate_batched2,
  prebuild_info, copy_as, requested}`.
- **Upscaling and movies** (fidelityfx, bink): `streamline::{Taken, Upscale, plan::Camera,
  note_bink_movie, bink_movie_opened, bink_movie_closed}`, `upscale_fallback::upscale`.
- **Interface** (gameinput, mnk, display, mousehook): `SETTINGS_MENU_OPEN`,
  `settings_pad_key`, `settings_pad_mode`, `settings_pad_capture`, `SettingsPadMode`,
  `push_settings_menu_wheel`, `MNK_BINDINGS_CHANGED`, `save_share`, `screenshot::request`,
  `start_notice`.
- **Diagnostics**: `timeline::{span, import}`, `replay`, `ab_pick`, `ab_on_change`.

The `mem` group is the contract `mem` must provide first; most of the rest comes over with
the TAKE modules below.

## victory-gpu, module by module

For the next step: **TAKE** = import as is (renamed, with its origin line), behind the new
interfaces; **REPLACE** = not imported, the new crate named does this job (read it for
what it learned); **SPLIT** = mixed, the line says which part is taken. Sizes are of the
file alone. Before importing a TAKE module, run the same checks as above: no title digests,
program hashes, shader names or image offsets, no GPL-2.0-only code, no binary file
(`pipeline/known.rs`, `pipeline/samplers.rs` and `ambient.rs` first).

| Verdict | Files | Lines | KiB |
|---|---:|---:|---:|
| TAKE | 56 | 52,688 | 2,193 |
| SPLIT | 8 | 47,771 | 2,084 |
| REPLACE | 86 | 100,674 | 4,063 |

### TAKE

| Module | Lines | KiB | What it is / which part |
|---|---:|---:|---|
| `ambient.rs` | 1,918 | 83 | stand-in indirect light while the RT builder is off (render side; after milestone A) |
| `capture.rs` | 1,389 | 56 | presented frames to PNG (diagnostics; writes outside the repository) |
| `compilemem.rs` | 622 | 26 | driver compiler memory and concurrent compiles: pipeline glue |
| `compose.rs` | 818 | 35 | presented planes composed into one image: present |
| `console.rs` | 59 | 2 | which console (X/S) the title runs on |
| `cores.rs` | 834 | 41 | thread placement on hybrid/dual-cache CPUs |
| `dxgi.rs` | 398 | 13 | DXGI adapter/output objects |
| `external.rs` | 51 | 2 | host libraries recording into a title list (DLSS in place of FidelityFX): after milestone A |
| `gpudetile.rs` | 727 | 31 | texture detiling on the card |
| `hlsl.rs` | 349 | 14 | our own compute shaders compiled at run time |
| `host/font.rs` | 81 | 5 | dot font for the panel and the F1 menu |
| `host/frame_log.rs` | 77 | 2 | frame log line |
| `host/indirects.rs` | 156 | 6 | what indirect executions ran, for device-loss reports |
| `host/menu.rs` | 3,250 | 150 | F1 settings menu |
| `host/panel.rs` | 1,150 | 47 | stats panel on the picture (its numbers then come from `bench`) |
| `hwrt.rs` | 5,517 | 228 | DXR 1.1 BLAS/TLAS builds and RayQuery (after milestone A; hle's xboxbvh uses it) |
| `indirect.rs` | 4,714 | 216 | indirect arguments bounded before the card reads them |
| `indirect/batch.rs` | 390 | 14 | clamps of many executions in one pass |
| `indirect/merge.rs` | 388 | 16 | joined indirect executions |
| `memguard.rs` | 285 | 12 | floors for driver shader compiles |
| `mesh_rest.rs` | 220 | 8 | mesh pipeline never left bound (Intel hang workaround) |
| `mirror.rs` | 387 | 16 | mirror light without rays (render side; after milestone A) |
| `object.rs` | 698 | 25 | console graphics object header, IUnknown tables |
| `pairmiss.rs` | 113 | 4 | wave64 pair meetings that ran out (translator glue) |
| `pipeline.rs` | 1,836 | 67 | pipeline state descriptions |
| `pipeline/host.rs` | 3,509 | 144 | host pipelines from title pipelines and translated shaders |
| `pipeline/known.rs` | 1,195 | 48 | pipeline book and warm-up |
| `pipeline/library.rs` | 2,226 | 94 | compiled-pipeline library on disk |
| `pipeline/loose_trace.rs` | 377 | 12 | loose pipeline correlation (diagnostics) |
| `pipeline/make.rs` | 2,794 | 119 | pipeline workers |
| `pipeline/refused.rs` | 436 | 16 | report of refused pipelines |
| `pipeline/samplers.rs` | 349 | 14 | static sampler order for the driver |
| `popwatch.rs` | 451 | 17 | texture pop detection (diagnostics) |
| `primitive.rs` | 447 | 17 | console primitive types the host lacks (rectangle lists) |
| `query.rs` | 422 | 14 | query heaps and occlusion |
| `root.rs` | 664 | 24 | root signatures (serialize/deserialize) |
| `safecopy.rs` | 883 | 36 | copies to/from title memory that fail instead of faulting (into `mem`) |
| `sampler.rs` | 366 | 13 | console sampler description to host sampler |
| `save_share.rs` | 855 | 37 | save export/import from the F1 menu |
| `screenshot.rs` | 284 | 10 | screenshots the title asks for |
| `shader_cache.rs` | 1,198 | 46 | translated shaders on disk |
| `signature.rs` | 297 | 9 | command signatures (indirect record layout) |
| `start_notice.rs` | 17 | 1 | start notice lines |
| `streamline.rs` | 3,999 | 178 | DLSS SR/FG through Streamline (after milestone A) |
| `streamline/abi.rs` | 695 | 24 | Streamline C ABI, written from the public SDK headers |
| `streamline/fg_rect.rs` | 688 | 29 | FSR 3 FG rectangle |
| `streamline/fsr.rs` | 1,347 | 56 | FSR 3 frame generation |
| `streamline/fsr/camera.rs` | 272 | 9 | camera inputs for FG |
| `streamline/plan.rs` | 653 | 29 | upscaler plan without the library |
| `streamline/probe.rs` | 345 | 11 | synthetic SR fixture |
| `streamline/probe/combined.rs` | 348 | 14 | SR+FG synthetic check |
| `streamline/probe/fg.rs` | 367 | 22 | FG synthetic check |
| `streamline/probe/io.rs` | 211 | 7 | probe uploads/readbacks |
| `switch.rs` | 98 | 3 | on/off switches (to become `VCSTORE_*`) |
| `tdr.rs` | 145 | 5 | Windows TDR settings, read once |
| `upscale_fallback.rs` | 323 | 14 | bilinear upscale when neither DLSS nor FidelityFX can |

### SPLIT

| Module | Lines | KiB | What it is / which part |
|---|---:|---:|---|
| `device.rs` | 1,361 | 55 | TAKE the device object layout and the methods that only describe or create state objects (formats, sizes, footprints, pipelines, root signatures, samplers); REPLACE the methods that place or commit memory (heaps, placed/committed resources) by calls into `mem` |
| `draw.rs` | 9,962 | 444 | TAKE the translation of draw state (pipeline, root arguments, vertex/index buffers, targets, viewports) into `gpu-front`; REPLACE the recording onto the host list and the shadow-copy and heap passes |
| `dxr.rs` | 714 | 27 | TAKE the acceleration-structure size answers; REPLACE the watching of the builder's memory |
| `host.rs` | 20,639 | 925 | TAKE device and queue creation, the window, swap chain and present, debug layer/DRED setup; REPLACE submission (send, settle, flights, waits), the shadow and land plumbing and the host heaps |
| `lib.rs` | 365 | 12 | crate root and re-exports: keep only what the TAKE modules need |
| `resource.rs` | 8,844 | 359 | TAKE resource sizes, footprints, format and layout queries; REPLACE heaps, committed/placed resources and GPU addresses in title memory (`mem`) |
| `texture.rs` | 4,289 | 190 | TAKE detiling, format conversion and upload of title-written textures; REPLACE the tracking of which texture memory the title wrote (watch-based) |
| `tiles.rs` | 1,597 | 72 | TAKE the level/tile layout arithmetic; REPLACE level-on-demand residency (`mem`) |

### REPLACE

| Module | Lines | KiB | What it is / which part |
|---|---:|---:|---|
| `ab.rs` | 150 | 6 | in-run A/B phases: `bench` is new |
| `ahead.rs` | 393 | 15 | 64 KiB host copies made ahead of title buffers: memory bridging |
| `alias_rt.rs` | 1,250 | 49 | physical-page aliasing of transient targets: `gpu-back` heaps |
| `barstat.rs` | 343 | 12 | barrier statistics: `bench`; barriers are `gpu-back`'s |
| `book.rs` | 760 | 29 | who holds card memory, for device-loss reports: memory diagnostics |
| `cardmeter.rs` | 413 | 16 | card time by list kind: `bench` |
| `copystat.rs` | 2,203 | 92 | statistics of submission copies of title memory |
| `descriptor.rs` | 3,900 | 154 | console descriptor heaps as plain-address memory: `desc` |
| `descriptor/host.rs` | 12,090 | 517 | host heaps behind the title's view heaps: `desc` |
| `descriptor/slots.rs` | 1,103 | 40 | dynamic-slot bitmap allocator: `desc` (the allocator is worth reading) |
| `facewatch.rs` | 358 | 12 | diagnostics of host copies of some buffers |
| `faultbook.rs` | 117 | 4 | write faults on guarded memory: the watch model |
| `fence.rs` | 498 | 18 | fences and their events: submission graph |
| `fetchmem.rs` | 171 | 7 | fetch buffers of shader writes back to title memory |
| `fileback.rs` | 91 | 3 | file-backed CPU sides of two-sided buffers |
| `frame.rs` | 556 | 21 | frame interval and pacing: `gpu-back` |
| `heap_hooks.rs` | 1,270 | 47 | descriptor-heap store hooks: `desc`/`mem` |
| `heap_marks.rs` | 190 | 8 | heap records synced at submit |
| `host/aside.rs` | 109 | 4 | heap pass of a list on a side thread |
| `host/awake.rs` | 348 | 14 | keeping card clocks up between submissions |
| `host/bus.rs` | 323 | 14 | bus speed by buffer placement: memory-model measurement |
| `host/card_steps.rs` | 3,278 | 148 | submission steps reading in-flight title memory, on the card |
| `host/fill_wait.rs` | 81 | 3 | fill-vs-flight wait check |
| `host/gaps.rs` | 182 | 5 | fence observer idle partition: `bench` |
| `host/lazy.rs` | 313 | 11 | fewer compares of big copies |
| `host/membench.rs` | 899 | 34 | memory bench without the game: `bench` is new |
| `host/pacing.rs` | 71 | 2 | present interval meter: `gpu-back` pacing |
| `host/place.rs` | 990 | 42 | title buffer copies at their place in the list |
| `host/recycle.rs` | 153 | 5 | per-list buffer pool |
| `host/send.rs` | 1,162 | 46 | sending host copies up as at preparation |
| `host/spans.rs` | 313 | 12 | card timestamps of submissions: `bench` |
| `host/stamps.rs` | 190 | 7 | submission timestamps for the timeline: `bench` |
| `host/torn.rs` | 333 | 13 | torn card copies across flights |
| `host/traffic.rs` | 73 | 3 | bus traffic per host copy |
| `host/two_queues.rs` | 631 | 26 | async compute queue plan: submission graph |
| `host/uav_pool.rs` | 658 | 26 | pooled device-local scratch buffers: `gpu-back` heaps |
| `host/upcheck.rs` | 1,342 | 59 | stale up-copy check |
| `host/upq.rs` | 330 | 13 | copy-queue uploads |
| `hot.rs` | 256 | 9 | file-driven in-run switches: `bench` |
| `indirect/bench.rs` | 502 | 19 | indirect-draw micro-bench: `bench` |
| `inplace.rs` | 2,417 | 115 | title memory as card memory (heap opened on title pages): `mem` |
| `land.rs` | 768 | 32 | landing shader writes into title memory |
| `land/leave.rs` | 97 | 3 | ranges never landed |
| `land/reads.rs` | 332 | 14 | read census of landings |
| `land/tests.rs` | 470 | 21 | tests of land |
| `list.rs` | 5,062 | 199 | command allocators and lists, packet recording: `gpu-front` |
| `list/thin.rs` | 1,680 | 62 | thin list calls worked out by our threads: `gpu-front` |
| `memory.rs` | 1,811 | 73 | title memory by 40-bit address for translated shaders: `mem` |
| `memprobe.rs` | 100 | 4 | CPU speed on shared memory |
| `picked.rs` | 389 | 15 | buffers written through computed heap indices |
| `pool.rs` | 2,312 | 97 | host memory blocks for textures and staging: `mem`/`gpu-back` heaps |
| `port.rs` | 482 | 23 | renderer port #1: 32-bit heap as card memory |
| `port_cbv.rs` | 105 | 4 | renderer port #5: constant buffers in place |
| `procmem.rs` | 345 | 14 | what holds process memory (hle calls heap_block/section_made): `mem` |
| `queue.rs` | 2,318 | 91 | command queues, execute and signal: submission graph |
| `queue/behind.rs` | 1,405 | 57 | submissions sent by our thread: submission graph |
| `rangelock.rs` | 356 | 13 | range lock of watch.rs |
| `replay/edit.rs` | 895 | 30 | frame replay: `bench` (the replay tool is new) |
| `replay/gpu.rs` | 478 | 15 | replay helpers |
| `replay/hook.rs` | 349 | 11 | COM method shims for the recorder |
| `replay/mod.rs` | 17 | 1 | replay root |
| `replay/play.rs` | 3,692 | 145 | replayer |
| `replay/play/diverge.rs` | 1,384 | 53 | replay divergence |
| `replay/play/look.rs` | 455 | 19 | replay flow/images |
| `replay/play/merge.rs` | 312 | 12 | replay CPU/card write merge |
| `replay/play/pixel.rs` | 885 | 33 | replay pixel history |
| `replay/play/upcopies.rs` | 414 | 15 | replay up-copy check |
| `replay/pso.rs` | 512 | 18 | pipeline descriptions as stream parts (worth reading for `bench`) |
| `replay/record.rs` | 2,846 | 86 | recorder |
| `replay/snap.rs` | 1,375 | 48 | one frame written down |
| `replay/states.rs` | 263 | 8 | texture states from barriers |
| `replay/wire.rs` | 1,001 | 29 | capture format |
| `residency.rs` | 924 | 37 | host-memory admission and placement ledger: `mem` |
| `sampled.rs` | 473 | 20 | sampled-slot marks: `desc` diagnostics |
| `shadow.rs` | 11,578 | 500 | host copies of title buffers: memory bridging |
| `shadow/file_backing_tests.rs` | 154 | 7 | tests of shadow |
| `texback.rs` | 1,177 | 49 | shader-written textures read back for the CPU, readback pool |
| `texture/ahead.rs` | 694 | 27 | first uploads on a copy queue of their own: `gpu-back` |
| `timeline.rs` | 69 | 3 | frame timeline: `bench` |
| `timeline/hooks.rs` | 322 | 14 | wait/wake wrappers for the timeline |
| `timeline/record.rs` | 736 | 24 | timeline recording |
| `timeline/report.rs` | 1,073 | 46 | timeline report |
| `titlewrite.rs` | 386 | 16 | title writes into guarded view memory |
| `titlewrite/decode.rs` | 697 | 27 | x86 store decoding for titlewrite |
| `upload.rs` | 551 | 22 | allocate_upload memory shared by CPU and shaders: `mem` |
| `watch.rs` | 8,120 | 346 | write watching of title memory: replaced by `mem`'s classes |

## Step 2: the resource side (`vcs-res`, `vcs-pipeline`)

Branch `res-1`. Taken from `crates/victory-gpu` at the same commit, with the same rules
(origin line per file, `VCSTORE_*`, `vcstore` program names, authors in `NOTICE`).

| VCStore file | From | Notes |
|---|---|---|
| `vcs-pipeline` (crate) | `crates/victory-pipeline` | content-addressed cache the shader cache stores into; as is |
| `vcs-res/src/pipeline.rs`, `pipeline/*.rs` | same | pipeline states, host pipelines, workers, library, book, refusals, static sampler order |
| `root.rs`, `signature.rs`, `sampler.rs` | same | root signatures, command signatures, samplers |
| `shader_cache.rs`, `pairmiss.rs`, `hlsl.rs`, `compilemem.rs`, `memguard.rs` | same | translation glue; the key is rewritten (below) |
| `gpudetile.rs`, `compose.rs` | same | detiling on the card; presented planes composed |
| `object.rs`, `console.rs`, `switch.rs`, `build.rs` | same | `build.rs` keeps only the translator fingerprint |
| `host.rs` | `host.rs` (SPLIT) | device-side helpers only: view rings, capabilities, debug messages, barriers, names, trail, clocks |
| `format.rs` | `resource.rs` (SPLIT) | interface ids, element sizes, host formats for console ones |
| `tables.rs` | `draw.rs` (SPLIT) | the descriptor-table plan of a translation |
| `readback.rs` | `screenshot.rs` | texture read back, for tests and captures |
| `seam.rs`, `profile.rs`, `roles.rs`, `ab.rs` | new | below |

**Seams** (`seam.rs`): every call into a REPLACE module goes through one small trait,
installed by the new core; each says what VIctory did and what VCStore needs, and has a
default (what a run without that part does). `Submission` (lists we record and run:
VIctory's `HostList`, `execute`, `settle`), `Descriptors` (view-heap limit probe:
`descriptor/host.rs`), `FrameClock` (`frame.rs`), `RayTracing` (`hwrt.rs`), `HostMemory`
(`residency.rs`, `shadow.rs`/`texture.rs` byte counts, reading title memory), `Cores`
(`cores.rs`), `Bench` (`ab.rs`, `timeline.rs`, `copystat.rs`, `capture.rs`,
`indirect::early`), `ConsoleDevice` (`device.rs`, `fence.rs`, `dxgi.rs`). Fake for tests:
`seam::fake::OwnQueue` (a queue of its own, each run waited for). The device itself is
handed over with `host::install`.

**Translation key**: `shader_cache::translation_key(program,
&Settings)` is the only key function; `Settings::gather(env, HostFacts)` the only way to
build settings. It keys every switch the translator reads (its build script's registry)
except those listed as changing no output (`NOT_OUTPUT`, VIctory's list), plus VIctory's
hand-kept list, by presence and value (so `=0` and unset are two keys: a translation more,
never a wrong hit); the derived settings; and the host facts
(`HostFacts`: wave, view limit, raw views, RDNA forms, hardware ray tracing), probed once
and written down for preload children (`to_line`/`parse`). Test:
`preload_and_game_compute_the_same_translation_key`.

**Title data left out** (now read from the per-title profile, `profile.rs`, outside the
repository; empty without one):

| In VIctory | What | Profile role |
|---|---|---|
| `pipeline/make.rs` `scene_input` | six program hashes and the head blend-shape map hash | `hashes.scene-input` |
| `draw.rs` `BAKE_PIXEL_SHADERS` (used by `make.rs`) | seven pixel program hashes | `hashes.scene-input` |
| `pipeline/make.rs` `WATER_LIGHT` | two program hashes | `hashes.wave32-left-out` |
| `pipeline/make.rs` `long_compute`, `left_out` | three program names | `names.long-compute`, `rt-resolve`, `rt-activate` |
| `pipeline/make.rs` `dead_rt_kind` | ray-tracing pass names | `names.rt-skin`, `rt-hair`, `rt-probe-trace`, `rt-vbuffer`, `rt-gather-copy` |
| `ambient.rs` `role` (not taken) | four program names | `names.ambient-*` |
| `mirror.rs` `part` (not taken) | two program names | `names.mirror-*` |
| comments in `make.rs`, `library.rs` | the title's name and build, program names and hashes, run and issue names of other forks | rewritten |

`pipeline/known.rs` and `pipeline/samplers.rs` hold no title data: they write the title's
pipelines and samplers to the cache folder at run time (outside the repository).

Tests dropped: those that needed modules not taken (`draw::State`, `descriptor`, title
resources, `fence`, `dxgi`, VIctory's WARP harness): `depth_bounds_pipeline_loads_and_filters_draws`,
`shared_root_signatures_load_from_library_and_execute_across_pso_switches`,
`every_object_answers_for_iunknown`, `shadow_lift_preserves_highlights_and_opaque_ui_on_warp`.
Tests that need a device run on WARP with `VCSTORE_TEST_DEVICE=warp` and skip otherwise.
