# VCStore — design (draft 2, after review)

VCStore runs an Xbox Series title on Windows with Direct3D 12. It is a new
project, with a new core. It takes the loader and the high-level emulation
(HLE) of the console's APIs from VIctory (GPL-3), keeping their copyright
notices and naming their origin.

## Decisions

| Topic | Decision |
|---|---|
| Starting point | New repository. The core is new: memory model, submission, shader translator. The loader and HLE are taken from VIctory and adapted. |
| Licence | GPL-3.0. Nothing GPL-2.0-only (VIctory's `console_insn.rs` is never taken). |
| Language and API | Rust, Direct3D 12 (Agility SDK), Windows only. |
| Cards | NVIDIA first: one RTX 4090 to measure on. Correctness checked on WARP and by AMD testers. Floor: 12-16 GB of video memory. |
| Milestone A | The title reaches the open world and runs 10 minutes without a crash, with a recognisable picture (defects allowed; no ray tracing, no DLSS). Frame time is read, and the memory model shows it does not watch everything. |
| Milestone B | Speed: Series X at 30 fps or more. |
| Rules | Nothing from the game in the repository (`docs/asset-policy.md`). The console SDK's documentation is NDA material: read in place, never copied, never cited. |

## Why a new core

These figures were measured on VIctory with an RTX 4090 and an i9-13900KF.

- **The submitting thread is the only limit.** It is busy 35.2 ms of a 36.3 ms
  frame. The card waits for it 14.7 ms per frame.
- **Watching for writes is the largest cost.** VIctory checks about 8.8 GB per
  frame for writes, and 99.4 % of it has not changed.
- **Outdoors it is worse.** An open outdoor scene with 7,900 draws takes
  51 ms per frame: 36.7 ms preparing on the CPU, 29 ms on the card.
- **Smaller PCs pay more.** On an RTX 3070 Ti, watching for writes costs
  36 ms per frame.

## Crates

| Crate | Role |
|---|---|
| `loader` | Loads the title's executable. **Taken from VIctory.** |
| `hle` | The console's APIs. **Taken from VIctory.** Every write it makes into title memory (files, DirectStorage, video, XG) goes through `mem`'s interface. |
| `mem` | **New.** The title's address space and the classes of memory (below). It is the only crate that watches title memory or copies it to and from the card. |
| `gpu-front` | **New.** Turns the console's command lists into a work graph independent of D3D12, built in parallel on worker threads. Waits on memory values, and labels the GPU writes into memory, are part of the graph. |
| `gpu-back` | **New.** Runs the graph on D3D12: heaps, barriers, queues, presentation and frame pacing. The submitting thread only puts submissions in order. |
| `desc` | **New.** Console descriptors, which live in title memory, mapped onto NVIDIA's heap of about 1,000,000 views. The title goes past that limit, and creates up to 16,000 tables a frame. |
| `shader` | **New.** RDNA2 code to an IR, then to DXIL. Wave64 on 32-lane cards is handled from the start. Pipelines are cached by their content. The memory used by the driver's compiler has a budget. |
| `bench` | Unattended runs, A/B within one run, profiles, captures, and differential tests: shader results against the console's, and the memory model against an "always copy" oracle. |

## Memory model (`mem`)

1. **Classes belong to address ranges over time, not to pages at allocation.**
   The title maps the same physical pages at several addresses, with different
   protections. One 174 MB buffer holds both the constant ring and the
   skinning passes' output. So `mem` keeps, for each range, a class and the
   moment it changed. Mapping, creating a resource, a protection the title
   asks for, or an observed access can each change the class, explicitly.

2. **There are six classes.**

   | Class | Mechanism |
   |---|---|
   | **G**: card only | Lives in video memory. A CPU access to it is a reclassification, never a silent read. |
   | **C→G hot**: constants, dynamic rings | Read in place by the card or copied once per submission. Which one is measured on the 4090 (step 2 below), not assumed. |
   | **C→G cold**: textures, streamed meshes | Guarded or write-watched. Copied when it changes. |
   | **G→C**: fences, labels, readbacks | The graph knows each GPU write into memory, so `mem` lands it after the fence: only what was written, and to every view of it. Fences the title polls are labels landed early. |
   | **Interpreted**: descriptors, indirect arguments | Read and checked by us (indirect arguments are bounded so the driver is not reset), at submission. |
   | **S**: unknown | Write-watch, asked for at allocation wherever possible. Guards elsewhere. Measured. |

3. **The safety rule.** Any write by the card that the graph cannot name
   (no explicit target) makes the range S, and lands it back to the CPU in
   full. An **"always copy" mode** gives the reference picture and memory
   contents, and `bench` compares each class rule against it. There is no
   promise of "never wrong": correctness is tested, not assumed.

4. **Faults.** The handler takes no lock that the submitting thread holds.
   Kernel paths (`ReadFile` into guarded pages) go through `hle`, which opens
   the range before the call. Pages are 64 KiB.

5. **Budgets.** The title's commit (about 17 GB), the card's DXGI budget
   (class G is evicted least recently used first), and the memory of the
   driver's compiler.

## Measured: probe #2 (hot constants), RTX 4090, 2026-11-30

`bench probe-inplace` ran on synthetic data, not the title. The load: 6,000
dispatches per frame reading constants from a 128 MB region (12.5 MB read per
frame), with 5 % of the slices rewritten by the CPU each frame.

| Variant | Card ms/frame | CPU ms/frame | Opening |
|---|---|---|---|
| In place, section view (`OpenExistingHeapFromFileMapping`) | 1.14 | 1.19 | 46 ms, +128 MB working set |
| In place, `OpenExistingHeapFromAddress1` | 1.15 | 1.18 | 45 ms |
| In place, `VirtualAlloc` block | 1.00 | 1.18 | 16 ms |
| Copy the changed slices to video memory each frame | 0.34 | 1.60 | 43 ms |
| **GPU upload heap (CPU writes video memory through BAR)** | **0.29** | **1.13** | 40 ms |

- **In place costs the card 3 to 4 times more** than reading from video
  memory, so it is not the path for hot constants.
- **The GPU upload heap is best.** The card reads its own memory, nothing is
  copied or watched, and the CPU pays nothing more.
- **Consequence for `mem`.** The "C→G hot" class should live in a GPU upload
  heap, which the CPU writes directly. `mem` answers the title's allocations,
  so it can place that class there.
- **Caveat.** CPU reads of upload-heap memory are uncached and slow, so a hot
  range that the title also reads must not go there. The census (step 1)
  will tell how often that happens.
- **Caveat.** CPU times were taken at low priority on the E-cores. Compare
  them between variants only; the card times are exact.

## First weeks (before writing `mem`)

1. **Census.** On an instrumented VIctory, record for each 64 KiB block over
   10 minutes of open world: who writes it, who reads it, how many aliases,
   and its class transitions. This tests whether the classes hold.
2. **4090 probe.** Measure in-place reads on a section view against a copy
   per submission, for constants read about 6,000 times a frame.
3. **`mem` prototype replayed on a recorded trace**, checked against the
   "always copy" oracle.

## Still to design

- The shader translator.
- `gpu-front` and `gpu-back` in detail.
- `bench`.
