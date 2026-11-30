# VCStore — design (draft 3, after the second review)

VCStore runs an Xbox Series title on Windows with Direct3D 12. It takes from
VIctory (GPL-3), keeping their copyright notices and naming the origin in
each file: the loader, the high-level emulation (HLE) of the console's APIs,
the shader translator and the resource side. Its new core is the memory
model, the work graph and submission, the descriptors and the bench.

Changed points are marked **(D)** for the user's decision of 2026-11-30
(what is taken from VIctory) and **(R1)**-**(R12)** for the review
corrections, numbered as in part 2.

## Decisions

| Topic | Decision |
|---|---|
| Starting point **(D)** | New repository. **Taken from VIctory** and adapted: `loader`, `hle`, `shader` (decode, lowering with wave64 paired and local forms, DXIL bitcode writer and container), `res` (texture detiling and formats, pipeline states, root signatures, samplers). **New:** `mem`, `gpu-front`, `gpu-back`, `desc`, `bench`. |
| Licence | GPL-3.0. Nothing GPL-2.0-only (VIctory's `console_insn*.rs` is never taken). |
| Language and API | Rust, Direct3D 12 (Agility SDK), Windows only. |
| Cards | NVIDIA first: one RTX 4090 to measure on. Correctness checked on WARP and by AMD testers. Floor: 12-16 GB of video memory. |
| Milestone A | The title reaches the open world and runs 10 minutes without a crash, with a recognisable picture (defects allowed; no ray tracing, no DLSS). Frame time is read, and the memory model shows it does not watch everything. Plan: part 2, 6.2 **(R12)**. |
| Milestone B | Speed: Series X at 30 fps or more. |
| Rules | Nothing from the game in the repository (`docs/asset-policy.md`). The console SDK's documentation is NDA material: read in place, never copied, never cited. |

## Why a new core

These figures were measured on VIctory with an RTX 4090 and an i9-13900KF,
from one sampling profile kept outside the repository **(R11)**.

- **The submitting thread is the only limit.** It is busy 35.2 ms of a 36.3 ms
  frame. The card waits for it 14.7 ms per frame. That this thread holds a
  large share of the frame on other PCs too comes from testers' profiles on
  upstream issue #2415 (CPU time about 63 % of the frame), not from files in
  the repository **(R11)**.
- **Watching for writes is the largest cost.** VIctory checks about 8.8 GB per
  frame for writes, and 99.4 % of it has not changed.
- **Outdoors it is worse.** An open outdoor scene with 7,900 draws takes
  51 ms per frame: 36.7 ms preparing on the CPU, 29 ms on the card.
- **Smaller PCs pay more.** On an RTX 3070 Ti, watching for writes costs
  36 ms per frame.

None of these costs is in the translator or the resource side, which is why
those are taken as they are **(D)**.

## Crates

| Crate | Role |
|---|---|
| `loader` | Loads the title's executable. **Taken from VIctory.** |
| `hle` | The console's APIs. **Taken from VIctory.** Every write it makes into title memory (files, DirectStorage, video, XG) goes through `mem`'s interface. |
| `shader` **(D)** | RDNA2 code to DXIL. **Taken from VIctory**: decode, lowering (exact wave32, wave64 paired and local), bitcode writer and container. VCStore adds: one translation-key function used by preload and game, with a test (part 2, 3.4); the 64-bit lane-mask and console address rules as tests; DXIL validation in preload children too. |
| `res` **(D)** | Texture detiling and formats, pipeline states, root signatures, samplers. **Taken from VIctory.** |
| `mem` | **New.** The title's address space and the classes of memory (below). It is the only crate that watches title memory or copies it to and from the card. |
| `gpu-front` | **New.** Turns the console's command lists into a work graph of **segments** between memory waits **(R1)**, independent of D3D12, built on worker threads. |
| `gpu-back` | **New.** Runs the graph on D3D12: heaps, barriers, queues, presentation and frame pacing. The submitting thread only puts submissions in order. |
| `desc` | **New.** Console descriptors, which live in title memory, mapped onto NVIDIA's heap of about 1,000,000 views. |
| `bench` | **New.** Unattended runs, A/B within one run, profiles, captures, the "always copy" oracle and picture compare. |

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
   | **C→G hot**: constants, dynamic rings **(R5)** | **Copied per submission** (the changed slices) by default: it works with aliases and class changes (0.34 ms card in probe #2). The GPU upload heap only for ranges proven unaliased and never read by the CPU. |
   | **C→G cold**: textures, streamed meshes | Guarded or write-watched. Copied when it changes. |
   | **G→C**: fences, labels, readbacks | The graph knows each GPU write into memory, so `mem` lands it after the fence: only what was written, and to every view of it. Fences the title polls are labels landed early. Labels are not monotonic fences (part 2, 4.5) **(R3)**. |
   | **Interpreted**: descriptors, indirect arguments | Read and checked by us at submission. Indirect arguments are checked on the CPU, as in draft 2; the card-side bound is cut from milestone A **(R8)**. |
   | **S**: unknown | Write-watch, asked for at allocation wherever possible. Guards elsewhere. Measured. |

3. **The safety rule.** Any write by the card that the graph cannot name
   (no explicit target) makes the range S, and lands it back to the CPU in
   full. An **"always copy" mode** gives the reference picture and memory
   contents, and `bench` compares each class rule against it. There is no
   promise of "never wrong": correctness is tested, not assumed. "Always
   copy" is also milestone A's first `mem` **(R12)**.

4. **Faults.** The handler takes no lock that the submitting thread holds.
   Kernel paths (`ReadFile` into guarded pages) go through `hle`, which opens
   the range before the call. Pages are 64 KiB. Guarding a page costs one
   fault per write to it, so a fence or label the CPU writes often is not
   guarded (part 2, 4.5) **(R9)**.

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
- **The upload heap is fastest, but it does not fit `mem`'s model** **(R5)**.
  It gives one CPU pointer from `Map`: no aliasing at the title's other
  addresses, no protection, and no way to move a range in or out while the
  title holds pointers into it. Part 1 says pages are aliased and classes
  change over time.
- **Consequence for `mem`** **(R5)**. The copy per submission (0.34 ms card,
  0.05 ms more than the upload heap) is the first-class path for "C→G hot".
  The upload heap is used only for ranges the census proves unaliased and
  never read by the CPU (CPU reads of it are uncached and slow).
- **To check before the upload heap is used** **(R5)**: a fallback for PCs
  without resizable BAR (copy per submission), and whether the card's UAV
  writes into an upload-heap resource work and are fast (the 174 MB buffer
  above is also written by skinning passes).
- **Caveat.** CPU times were taken at low priority on the E-cores. Compare
  them between variants only; the card times are exact.

## First weeks (before writing `mem`'s classes)

1. **Census.** On an instrumented VIctory, record for each 64 KiB block over
   10 minutes of open world: who writes it, who reads it, how many aliases,
   and its class transitions. This tests whether the classes hold, and which
   hot ranges are unaliased and never CPU-read **(R5)**.
2. **4090 probe.** Done: probe #2 above.
3. **`mem` classes replayed on a recorded trace**, one by one, checked against
   the "always copy" oracle (milestone A weeks 3-4, part 2) **(R12)**.

## Still to design

- `gpu-front` and `gpu-back` in detail: part 2, section 4.
- `desc`: part 2, section 5.
- `bench`: part 2, section 6.
