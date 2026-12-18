# AI Compiler Trends

## Objectives

Identify recent advances in compiling heterogeneous MegaKernels for low-latency AI inference and assess which are worth prototyping for Ascend 950 and future generations. Use **September 10–December 8, 2026, inclusive** as the initial 90-day window. Date each change by its first public technical artifact. Keep this investigation’s evidence and conclusions in this directory. Focus on industry and academia. Don't analyze Ascend Ecosystem as it is target for research and not it's source.

## Current pass — two-year reference trace

Requested by Oleg on December 14, 2026: analyze MegaKernel developments during **December 14, 2024–December 14, 2026**, starting from Together AI’s [Road to Together Compiler](https://www.together.ai/blog/road-to-together-compiler). Follow relevant references in the article, then their references, initially up to two reference steps from the starting article. Include hyperlinks and explicitly named works or systems; exact-title lookups may resolve the latter to their original artifacts. Record each parent-to-source path. Exclude navigation and related-post recommendations. Use older foundations only as dated background. Do not run a broad topic search or add unrelated sources from the earlier investigation. Keep the original 90-day pass as historical evidence.

## Research directions

| Priority | Area | Focus |
|---|---|---|
| Zero | Compiling heterogeneous MegaKernels for low-latency AI inference | When does combining inference operators into a MegaKernel reduce end-to-end latency? How should the compiler schedule Cube, Vector, communication, and scalar work? |

## Primary sources

Verified starting points for the investigation. Follow each lead to a dated artifact.

1. <a id="ref-1"></a>[LLVM repository](https://github.com/llvm/llvm-project) and [MLIR project](https://mlir.llvm.org/) — dialect definitions, design discussions, and landed changes.
2. <a id="ref-2"></a>[PyTorch engineering blog](https://pytorch.org/blog/) — compiler design and implementation notes.
4. <a id="ref-4"></a>[MLSys proceedings](https://proceedings.mlsys.org/) — peer-reviewed systems papers and author-linked artifacts.
6. <a id="ref-6"></a>[vLLM documentation](https://docs.vllm.ai/en/latest/) — inference runtime and serving configuration.
7. <a id="ref-7"></a>[PyTorch Conference](https://events.linuxfoundation.org/pytorch-conference/) — compiler and runtime talks.
9. <a id="ref-9"></a>[LLVM Developers’ Meetings](https://llvm.org/devmtg/) — compiler design talks and slides.
10. <a id="ref-10"></a>[Triton community meetups](https://github.com/triton-lang/triton/tree/main/docs/meetups) — meeting notes and technical discussions.
11. <a id="ref-11"></a>[arXiv](https://arxiv.org/) — research papers on MegaKernels, persistent kernels, fusion, heterogeneous scheduling, and compute/communication overlap. Record the first submission date and inspected version, follow linked implementations, and check experimental baselines and limitations.

## Selection criteria

Include a candidate when it introduces an identifiable technical change, has a dated primary source, and could alter a compiler or deployment decision. Pin the revision or paper version. For performance claims, record hardware, workload, baseline, correctness checks, and measurement boundary. Label author-reported and independently reproduced results. Treat announcements as leads. Call a change a trend only when independent evidence supports the same direction.
