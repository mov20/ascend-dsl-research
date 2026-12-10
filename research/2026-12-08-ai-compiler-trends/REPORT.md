# MegaKernels for low-latency inference

## Working definition and investigation scope

A **MegaKernel** is a single device-kernel invocation that executes a substantial computation spanning several distinct stages, which a conventional implementation would execute as separate kernels.

For this investigation, the scope is **an inference layer or larger region**, coordinating its applicable matrix, vector, scalar, memory-transfer, and communication stages within **one invocation per accelerator**.

## Executive summary

**Interpretation.** A compiler should choose how far to fuse and when each tile can start, accounting for compute, communication and synchronization costs. The reviewed experiments support testing several schedules. Their gains depend on workload shape, routing and the baseline. [[5]](#ref-5) [[7]](#ref-7) [[9]](#ref-9) [[30]](#ref-30)

For Ascend 950, the next research step is one mixture-of-experts (MoE) layer with three candidates: tuned separate kernels, a fixed fused kernel, and a fused schedule selected after routing. Measure correctness and time per output token under identical real requests. This is a proposed experiment derived from external results.

**Scope.** September 10–December 8, 2026, with searches through December 9. Evidence comprises seven papers across NVIDIA GPUs, AMD GPUs and TPU. All results are author-reported. The two Weave papers share a research origin and overlap in authorship with OverlapAdvisor. Detailed evidence, dates and conditions are in [FINDINGS.md](FINDINGS.md). [[7]](#ref-7) [[30]](#ref-30) [[31]](#ref-31)

## What the evidence establishes

| Compiler decision | Measured result | Limit on the conclusion |
|---|---|---|
| Keep a persistent kernel or use dependent launches | On H100, a reconstruction using the original operator code made separate kernels 5.7% faster in one decode-step comparison and approximately matched another. [F006](FINDINGS.md#f006) [[5]](#ref-5) | Applies to those operators, schedules and memory-ordering conditions. |
| Fuse the decode path | ForgeMegakernel reported 1.21× kernel speedup and 1.11× latency-per-decoded-token speedup inside SGLang. [F007](FINDINGS.md#f007) [[6]](#ref-6) | One H100 architecture, different workload populations at the two measurement boundaries. |
| Choose communication granularity | OverlapAdvisor improved one implementation with finer groups and another with coarser signals. Average serving throughput gain over fixed MegaMoE was 1.78%. [F008](FINDINGS.md#f008) [[7]](#ref-7) | The best granularity changes with workload and implementation. |
| Balance work within a chip | A TPU MoE changed expert placement across two compute devices per chip, reducing decode-operator latency by up to 21.3%. [F009](FINDINGS.md#f009) [[8]](#ref-8) | The larger serving-throughput figure includes other stack changes. |
| Preserve a kernel boundary | A planner selected the measured winner in 13/13 held-out cases. Splitting prefill and decode avoided register spills in one model. [F010](FINDINGS.md#f010) [[9]](#ref-9) | Candidate pools were bounded and evaluated on H100 NVL. |
| Select worker roles after routing | Weave reported 1.30×/1.24× MoE-layer gains over fused MegaMoE on NVIDIA SM103/SM90. AMD CDNA3 gained 1.44× over serialized RCCL+AITER. [F028–F029](FINDINGS.md#f028) [[30]](#ref-30) | Fixed-configuration SM90 decode gained 1.08×. Serving tail latency remains unmeasured. |

## Why a larger fusion can lose

**Fact.** A persistent schedule can pay extra signaling costs, reserve resources the producer needs, or spill registers. Weave provides another counterexample: expert replication lowered the maximum-to-mean load ratio from 1.37 to 1.27 but increased average operator latency by 12.9%. Smaller expert tiles and extra weight traffic contributed. [F006](FINDINGS.md#f006) · [F010](FINDINGS.md#f010) · [F028](FINDINGS.md#f028) [[5]](#ref-5) [[9]](#ref-9) [[30]](#ref-30)

**Interpretation.** The scheduler must minimize completion time across the whole dependency chain. An improvement in load balance or communication overlap needs to outweigh added signaling, memory traffic and compute inefficiency.

## Hypothesis and experiment for Ascend 950

**Hypothesis.** Routing counts and estimates of tile occupancy, weight traffic and communication can help the runtime choose a schedule for Cube, Vector and scalar work. This transfer from GPU/TPU evidence requires device measurement. [[7]](#ref-7) [[8]](#ref-8) [[30]](#ref-30)

Compare the three candidates on the same weights, precision, routing, graph mode and completion rules. Include small decode batches, larger prefill batches, and balanced and skewed expert loads. Validate outputs and synchronization before timing. Measure layer latency on the slowest rank, selector overhead, memory use, and median/p95/p99 time per output token at matched concurrency. Adopt a schedule only where its gain survives the serving experiment.

## Confidence and remaining gaps

The evidence gives moderate support for adaptive fusion and scheduling as a research direction. It gives limited support for predicting the gain on Ascend 950. Seven papers cover six research lines with some shared authors. The targeted searches provide no estimate of the fraction of relevant literature covered. Weave omits exact board SKUs and numerical tolerances, and its AMD comparison includes replacing serialized stages with fusion. Independent reproduction, real-serving tail latency and hardware-specific crossover points remain open. [[5]](#ref-5) [[7]](#ref-7) [[8]](#ref-8) [[30]](#ref-30) [[31]](#ref-31)

## Sources

<a id="ref-5"></a>[5] Xinwei Qiang et al.. [Understanding GPU Megakernels: Why Residency Can Mislead](https://arxiv.org/html/2611.00495v1). [Submission history](https://arxiv.org/abs/2611.00495). 2026-10-31. §§3–6.

<a id="ref-6"></a>[6] Leshan Li et al.. [ForgeMegakernel](https://arxiv.org/html/2609.12379v1). [Submission history](https://arxiv.org/abs/2609.12379). 2026-09-11. §§4–6, Fig. 3 and Table 2.

<a id="ref-7"></a>[7] Chutong Ding et al.. [OverlapAdvisor](https://arxiv.org/html/2611.11857v1). [Submission history](https://arxiv.org/abs/2611.11857). 2026-11-09. §§6.1–6.5, Figs. 9–12.

<a id="ref-8"></a>[8] Rupeng Liu et al.. [Fuse-All MoE Inference Kernel with Load Balancing on TPUs](https://arxiv.org/html/2611.17857v1). [Submission history](https://arxiv.org/abs/2611.17857). 2026-11-13. §§2.4, 3.4 and 5.

<a id="ref-9"></a>[9] Aditya Chatterjee et al.. [One Megakernel is Not Enough](https://arxiv.org/html/2610.35336v1). [Submission history](https://arxiv.org/abs/2610.35336). 2026-10-26. §§V–VI, Fig. 4.

<a id="ref-30"></a>[30] Ziyu Huang et al. [Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels](https://arxiv.org/html/2611.27765v1). [Submission history](https://arxiv.org/abs/2611.27765). v1 submitted 2026-11-20. §§II-B, III-A–III-D, IV-A–IV-F and V, Tables I and III–V, Figs. 3 and 7–9.

<a id="ref-31"></a>[31] Ziyu Huang et al. [Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap](https://arxiv.org/html/2609.21483v3). [Submission history](https://arxiv.org/abs/2609.21483). [v1](https://arxiv.org/html/2609.21483v1) submitted 2026-09-18, v3 dated 2026-09-25. §§1, 3–4 and 5.1–5.6, Table 1 and Fig. 10.
