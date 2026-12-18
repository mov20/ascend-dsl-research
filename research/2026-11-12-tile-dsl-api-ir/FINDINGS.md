# Tile DSL findings and evidence

[Research scope](RESEARCH.md) · [Full report](REPORT.md)

## What the sources establish

The key API distinction is who owns the destination. cuTile returns tile values. CANNBot and TileLang expose writable buffers or views. AscTile combines expressions with explicit accumulators. This distinction affects which writes and aliases a compiler must preserve. [[1]](#ref-1) [[2]](#ref-2)

The CANNBot audit counts calls in sample source. It cannot establish whether a kernel compiled, executed correctly or reached a performance target. [[3]](#ref-3)

## Design implications

The [report](REPORT.md) proposes separate Vector and Cube lowering with shared memory and effect analysis. The A5 and compiler reviews identify assumptions to revisit before implementation, including precision, accumulator initialization and asynchronous completion. [[4]](#ref-4) [[5]](#ref-5)

## Sources

<a id="ref-1"></a>**[1]** [cuTile and TileLang](evidence/tile-dsl-evidence-tiles.md)

<a id="ref-2"></a>**[2]** [PyAsc and CANNBot](evidence/tile-dsl-evidence-ascend.md) and [AscendC counterparts](evidence/tile-dsl-evidence-ascendc.md)

<a id="ref-3"></a>**[3]** [Sample audit and reproduction instructions](evidence/tile-dsl-evidence-cannbot-samples.md) · [Counts](evidence/cannbot-sample-usage.json) · [Audit script](evidence/audit_cannbot_samples.py)

<a id="ref-4"></a>**[4]** [A5 review](evidence/tile-dsl-review-a5.md)

<a id="ref-5"></a>**[5]** [Compiler review](evidence/tile-dsl-review-compiler.md)
