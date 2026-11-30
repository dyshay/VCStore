# VCStore

VCStore runs Xbox Series titles on Windows with Direct3D 12. It is designed
around the cost that limits such layers today: keeping the console's unified
memory in step between the CPU and a PC graphics card.

**Status:** design. See `docs/plans/2026-11-30-vcstore-design.md`.

**Licence:** GPL-3.0 (`LICENSE`). The loader and the emulation of the
console's APIs come from VIctory (GPL-3.0). Their files keep their copyright
notices, and the source of each one is named.

**Rule #1:** nothing from any game is ever stored in this repository
(`docs/asset-policy.md`). You supply your own legally obtained copy of the
title.
