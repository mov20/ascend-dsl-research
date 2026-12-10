# Deferred AI compiler research directions

Resume these directions separately from the active MegaKernel investigation. Use the [original research window and source policy](../RESEARCH.md#objectives) and [selection criteria](../RESEARCH.md#selection-criteria).

## Research directions

| Priority | Area | Focus |
|---|---|---|
| First | AI-generated kernels and agentic compilation | Generation, correctness checking, profiler feedback, and tuning cost. |
| First | Recursive self-improvement (RSI) for compilation and performance on AI ASICs | Can a compiler use feedback from one iteration to improve its own optimization strategy, and how should performance gains be measured across iterations? |
| Second | Unified IR across DSL frontends and hardware generations | Which operations can share a representation, and which require target-specific lowering? |

## Primary sources

The original direction-specific leads are listed below. Apply the source policy when selecting evidence. See also the [shared compiler and systems sources](../RESEARCH.md#primary-sources).

3. <a id="ref-3"></a>[Stanford Scaling Intelligence Lab, KernelBench](https://scalingintelligence.stanford.edu/blogs/kernelbench/) — evaluation methods for generated kernels.
5. <a id="ref-5"></a>[CANNBench](https://cannbench.com/) — benchmarks for Ascend operators.
8. <a id="ref-8"></a>[Google DeepMind’s AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) — an example of using a coding agent to search for algorithms.
