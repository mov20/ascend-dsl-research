# AI Compiler Trends

## Objectives

Identify recent changes in AI compiler technology and assess which are worth prototyping for Ascend 950 and future generations. Use **September 10–December 8, 2026, inclusive** as the initial 90-day window. Date each change by its first public technical artifact. Keep this investigation’s evidence and conclusions in this directory.

## Research directions

| Priority | Area | Focus |
|---|---|---|
| Zero | Compiling heterogeneous MegaKernels for low-latency AI inference | When does combining inference operators into a MegaKernel reduce end-to-end latency? How should the compiler schedule Cube, Vector, communication, and scalar work? |
| First | AI-generated kernels and agentic compilation | Generation, correctness checking, profiler feedback, and tuning cost. |
| First | Recursive self-improvement (RSI) for compilation and performance on AI ASICs | Can a compiler use feedback from one iteration to improve its own optimization strategy, and how should performance gains be measured across iterations? |
| Second | Unified IR across DSL frontends and hardware generations | Which operations can share a representation, and which require target-specific lowering? |

## Primary sources

Verified starting points for the investigation. Follow each lead to a dated artifact.

1. <a id="ref-1"></a>[LLVM repository](https://github.com/llvm/llvm-project) and [MLIR project](https://mlir.llvm.org/) — dialect definitions, design discussions, and landed changes.
2. <a id="ref-2"></a>[PyTorch engineering blog](https://pytorch.org/blog/) — compiler design and implementation notes.
3. <a id="ref-3"></a>[Stanford Scaling Intelligence Lab, KernelBench](https://scalingintelligence.stanford.edu/blogs/kernelbench/) — evaluation methods for generated kernels.
4. <a id="ref-4"></a>[MLSys proceedings](https://proceedings.mlsys.org/) — peer-reviewed systems papers and author-linked artifacts.
5. <a id="ref-5"></a>[CANNBench](https://cannbench.com/) — benchmarks for Ascend operators.
6. <a id="ref-6"></a>[vLLM documentation](https://docs.vllm.ai/en/latest/) — inference runtime and serving configuration.
7. <a id="ref-7"></a>[PyTorch Conference](https://events.linuxfoundation.org/pytorch-conference/) — compiler and runtime talks.
8. <a id="ref-8"></a>[Google DeepMind’s AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) — an example of using a coding agent to search for algorithms.
9. <a id="ref-9"></a>[LLVM Developers’ Meetings](https://llvm.org/devmtg/) — compiler design talks and slides.
10. <a id="ref-10"></a>[Triton community meetups](https://github.com/triton-lang/triton/tree/main/docs/meetups) — meeting notes and technical discussions.

## Selection criteria

Include a candidate when it introduces an identifiable technical change, has a dated primary source, and could alter a compiler or deployment decision. Pin the revision or paper version. For performance claims, record hardware, workload, baseline, correctness checks, and measurement boundary. Label author-reported and independently reproduced results. Treat announcements as leads. Call a change a trend only when independent evidence supports the same direction.
