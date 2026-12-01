---
name: vcstore-no-title-data
description: Use before every commit, PR or issue comment in VCStore: the checklist that keeps game material, console-documentation text and personal data out of the public repository.
---

# Nothing from the game, nothing private

Run this before committing (and before posting on an issue or PR).

1. **Game material** (`docs/asset-policy.md`): no code bytes, offsets or addresses taken from a title, no disassembly, no shader dumps or shader hashes, no saves, frames, captures or logs with title data, no title file names or identifiers. Per-title data lives outside the repository (the title profile, `VCSTORE_TITLE_PROFILE`).
2. **Console documentation:** never copied, quoted or named in code, comments, docs or commits. Restate facts in your own words; generated tables of names from it stay local, never committed.
3. **Personal data:** commits use the GitHub noreply address; no personal email, name or private repository name anywhere.
4. **Internal plans:** design documents and plans are internal; never add them, and do not point to them from comments.
5. **Check the diff, not just the files:** `git diff origin/main` for hex addresses, hashes, URLs and names before you push; `.gitignore` already blocks executables, dumps, archives and run folders.
6. If something slipped into a commit, rewrite the branch before pushing; if it reached `main`, tell a maintainer at once: history has to be rewritten.
