---
name: vcstore-run-triage
description: Use when a run of a title on VCStore stopped, hung or misbehaved and you have its run folder: how to read it, find the first real cause, and turn it into a fix without copying any title data.
---

# Triage of a VCStore run

A run writes `%LOCALAPPDATA%\vcstore\runs\<date-time>\`: `settings.txt`, `vcstore.log`, `crashes.log`, `frames\`. **It holds the title's data. Read it; never copy any of it (addresses, names, identifiers, URLs, bytes) into the repository, tests, issues or commit messages.**

1. **Where it ended.** `crashes.log` gives the exception and where. An `0x80000003` breakpoint inside the title's image is usually the title's own assertion: one of our answers was wrong, not missing.
2. **What was not answered.** The end of `vcstore.log` lists every unanswered graphics call (object, table offset, interface id) with counts, most frequent first. Names appear only with an optional local names file. Fix those first, most frequent first.
3. **Answered but wrong.** If every call was answered and the title still asserts, look at the last calls before the crash and check each value we returned (return codes, out values, sizes, alignments, addresses, descriptor sizes) against the console's documented behaviour and against what VIctory returns for the same call.
4. **Memory refusals** (`mem refused …`) say which range `vcs-mem` did not know; find why the HLE did not report it.
5. **Fix** each cause in its own commit with a synthetic test that reproduces it (no title data), following `vcstore-change`.
6. **Next run.** Note what you expect it to hit next; the following run checks that.
