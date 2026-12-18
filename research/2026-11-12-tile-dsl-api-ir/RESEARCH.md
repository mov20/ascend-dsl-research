# Tile DSL APIs and IR layers

## Objectives

Compare how cuTile, CANNBot-DSL, pyAsc and TileLang-Ascend express tile operations. Map their responsibilities to AscendC and identify which decisions a compiler for Ascend A5 could defer to successive IR layers.

## Scope and status

Archived snapshot from **2026-11-12**. The report was condensed on **2026-12-08** using the same [source revisions](evidence/tile-dsl-source-baseline.json). The investigation covered source code and sample usage. Kernel execution, performance measurements and implementation of the proposed IR remain outside this snapshot.

Read the [report](REPORT.md) for the comparison and proposed design. The [findings](FINDINGS.md) link to the evidence and reviews.

## If resumed

Refresh the pinned revisions and repeat the sample audit before updating the comparison. Check accumulator initialization, numerical behavior and memory limits on the target hardware.
