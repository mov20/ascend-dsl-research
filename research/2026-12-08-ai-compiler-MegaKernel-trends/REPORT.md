# How much performance do inference MegaKernels gain?

<a id="oleg-idea-compiler-feedback"></a>
## IDEA proposal — agent harnesses with a compiler feedback loop

**Proposed by Oleg · Reviewed by Oleg · December 10, 2026**

This bookmark records Oleg's reviewed idea and framing for this section.

ForgeMegakernel discusses three approaches to producing kernels: hand-written MegaKernels, compiled MegaKernels, and agent harnesses for kernels. [[6]](#ref-6)

| Approach | How the implementation is produced |
|---|---|
| 1. Hand-written MegaKernels | A human designs the fused stages, resource allocation and synchronization. |
| 2. Compiled MegaKernels | A compiler derives the fused execution plan from a model or computation graph. |
| 3. Agent harnesses for kernels | An agent writes and revises code using tests, diagnostics, profiling and measured performance. |
| **4. Oleg's IDEA — agent harnesses with a compiler feedback loop** | The agent and compiler jointly refine the implementation using structured compiler feedback and device measurements. |

**Proposal.** Have the compiler expose applied and rejected transformations with reasons, register pressure and spills, memory allocation, dependency chains, inserted barriers, overlap opportunities, and lowered IR linked to source code. The agent uses that information to choose its next revision.

**Loop.** Agent proposes → compiler lowers and explains → agent revises → device tests correctness and performance → results guide the next proposal.

**Research question.** Does structured compiler feedback help the same agent harness reach a correct, faster MegaKernel with fewer hardware trials? Compare against a harness using ordinary compilation diagnostics and profiling, under matched budgets. Novelty and benefit remain to be investigated.

## Performance summary

**Fact.** ForgeMegakernel reports a **1.11× speedup in time per decoded token** inside SGLang on H100. Mirage MPK reports **14.5 → 12.5 ms per token** for batch-one Qwen3-8B on A100, a **13.8% latency reduction**. MPK’s headline **up to 1.7×** measures *offline throughput* across model/GPU combinations. A reconstruction that kept ThunderKittens’ operator code and enforced the required memory ordering on both paths found **5.7% lower decode-step latency with separate launches**. [F007](FINDINGS.md#f007) · [F030](FINDINGS.md#f030) · [F006](FINDINGS.md#f006) [[6]](#ref-6) [[32]](#ref-32) [[5]](#ref-5)

**Interpretation.** Use the serving-stack and offline decode results to size an experiment. A layer benchmark can identify where time is saved. Estimating the contribution of fusion itself requires a split baseline with equally efficient operators, overlap and synchronization. The studies change different parts of the implementation, so a pooled speedup would have no common denominator. [[5]](#ref-5) [[6]](#ref-6) [[30]](#ref-30) [[34]](#ref-34) [[37]](#ref-37)

## What problems do MegaKernels solve?

### 1. Too many small kernels between large matrix operations

**Problem.** ForgeMegakernel reports a decode configuration with **280 kernel launches per token**. Of these, **158** perform small operations such as normalization, rotary position encoding and KV-cache writes. Even with CUDA Graph replay, the GPU still starts and finishes each kernel. [[6]](#ref-6)

**Solution.** Forge puts the decode step in one running kernel and performs those small operations inside it. This removes repeated kernel transitions and some intermediate writes to GPU memory. See [ForgeMegakernel, §5.2.3](https://arxiv.org/html/2609.12379v1). [[6]](#ref-6)

### 2. Waiting for an entire matrix operation before using its results

**Problem.** A matrix multiplication produces its output in pieces. If the following all-reduce waits for the entire matrix, completed pieces cannot start communication early. [[32]](#ref-32)

**Solution.** MPK records dependencies between smaller tasks. Communication for a completed piece can start while other pieces are still being computed. This overlaps matrix computation and communication. See [MPK, introduction and §4.1](https://arxiv.org/html/2512.22219v2). [[32]](#ref-32)

### 3. Waiting for the next task's data

**Problem.** Finishing one task and then loading the next task's inputs leaves computation waiting on memory. [[32]](#ref-32)

**Solution.** MPK loads the next task's data into available shared memory while the current task computes. Its Qwen3-8B final-linear-layer experiment on B200 reports **1.2–1.3× speedup** from this pipelining. That result applies to this layer experiment. Prefetching hides transfer time; it does not eliminate the transferred bytes. See [MPK, §§5.3 and 6.6, Figure 12](https://arxiv.org/html/2512.22219v2). [[32]](#ref-32)

### 4. A fixed split between communication and computation wastes GPU resources

**Problem.** In a mixture-of-experts layer, token routing changes each GPU's workload. A fixed allocation can leave communication workers idle while computation is unfinished, or the reverse. [[30]](#ref-30)

**Solution.** Weave uses routing counts to choose how many thread groups perform communication versus computation. It also changes their roles during the layer. Its baseline already uses a MegaKernel: the problem is scheduling work *inside* the kernel. See [Weave, §§II-B and III](https://arxiv.org/html/2611.27765v1). [[30]](#ref-30)

### Does this require one kernel?

Not always. Qiang et al. reused ThunderKittens' operator code in separate kernels on H100. Overlapping startup and input loading made that version **5.7% faster** than the MegaKernel with the required memory ordering. This shows why we must compare against tuned separate kernels before attributing a gain to fusion. See [Understanding GPU Megakernels, §§3–4](https://arxiv.org/html/2611.00495v1). [[5]](#ref-5)

## Working definition and investigation scope

A **MegaKernel** is a single device-kernel invocation that executes a substantial computation spanning several distinct stages, which a conventional implementation would execute as separate kernels.

For this investigation, the scope is **an inference layer or larger region**, coordinating its applicable matrix, vector, scalar, memory-transfer, and communication stages within **one invocation per accelerator**.

The investigation window is September 10–December 8, 2026. The December 10 related-publication search adds MegaOps within that window and dated background on MPK, ThunderKittens, FlashMoE, VDCores and NanoFlow. All measurements are author-reported. Independent reproduction, matched-precision FlashMoE results and serving-tail measurements under matched load remain open. [Evidence and search record](FINDINGS.md) [[32]](#ref-32) [[33]](#ref-33) [[34]](#ref-34) [[35]](#ref-35) [[36]](#ref-36) [[37]](#ref-37) [[38]](#ref-38)

### Device execution and host orchestration

**Classification rule.** Count device invocations across the stated model region. A host runtime may submit the initial MegaKernel and still manage requests or sampling around it. Within the invocation, stage transitions and dependencies are handled by device code, through a static instruction schedule or dynamic task dispatch. A host API call or CUDA Graph replay can submit several device kernels, so the host-call count alone cannot establish the boundary. MPK explicitly places a runtime inside its MegaKernel; MegaOps uses a runtime to launch separate kernels. [[32]](#ref-32) [[37]](#ref-37)

| System | Fused scope | Execution inside the device invocation | Remaining host/runtime work | Classification |
|---|---|---|---|---|
| Mirage MPK | Compiled model-forward task graph per GPU | Resident workers execute tasks released by device event queues. Compute and communication tasks share the graph. The serving extension also updates request and KV metadata on device. | Host setup, compilation and submission. Device scheduling covers the compiled graph and supported serving loop; surrounding application work depends on integration. | **Model-level MegaKernel with an in-kernel runtime.** [[32]](#ref-32) |
| ForgeMegakernel | Decoder forward, including the layer stack and LM head | Per-SM interpreters execute instruction streams, counters enforce dependencies, and shared buffers stage operands. Its structural gate checks one persistent launch and absence of external operator calls. | Host prepares instruction streams and launches the decoder. SGLang still supplies its request scheduler, sampler, memory manager and detokenizer. | **Model-forward/decode MegaKernel.** Coverage of the forward pass must be distinguished from the outer token-generation loop. [[6]](#ref-6) |
| ThunderKittens Llama implementations | Model forward/decode computation, including tensor-parallel communication in the 70B implementation | Device instructions and work queues coordinate operator tasks within the persistent program. | Host prepares work and invokes the kernel; Tokasaurus supplies the 70B serving integration. A full forward pass does not establish that all request management and repeated token generation stay in that invocation. | **Model-forward MegaKernels.** [[33]](#ref-33) [[38]](#ref-38) |
| VDCores | Compiled model computation expressed as memory and compute instruction streams | Persistent virtual cores interpret micro-operations and resolve dependencies. The inspected `fd75b8d` launcher submits both streams in one CUDA executor invocation. | Runtime constructs and supplies instruction streams and requests. | **Single-invocation persistent executor for the compiled region**, qualified by the inspected revision. [[35]](#ref-35) |
| Weave and FlashMoE | MoE expert-parallel execution after routing: dispatch, expert computation and result combination | Device workers coordinate communication, GEMMs, activation and reduction. Weave adapts worker allocation and roles using routing counts. | Runtime supplies routing metadata and invokes the layer; attention and other model layers execute outside this region. | **MoE-layer MegaKernels with a post-routing boundary.** [[30]](#ref-30) [[31]](#ref-31) [[34]](#ref-34) |
| TPU Fuse-All MoE | Expert compute-and-return pipeline | Each device gathers token rows, computes both projections and activation, and writes results to local or remote token-slot destinations. | Routing, upstream activation exchange and the router-weighted sum remain outside the fused pipeline. Their exact host/device launch boundaries require compiled-trace confirmation. | **Partial-layer fused expert pipeline.** The paper's stated boundary is narrower than the complete MoE layer required by our working scope. [[8]](#ref-8) |
| NanoFlow | Model execution distributed across nano-batches and operator kernels | Separate kernels perform compute, transfers and communication with overlap. | Runtime constructs and submits the multi-kernel schedule. | **Host/runtime-orchestrated multi-kernel execution.** [[36]](#ref-36) |
| MegaOps | Model graph of separately launched operators or subkernels | Kernels exchange tile-readiness signals and overlap across streams. | AsyncStream dispatches kernels to CUDA streams; CUDA Graphs reduce submission overhead. | **Host/runtime-orchestrated multi-kernel execution with device-side dependencies.** [[37]](#ref-37) |
| OverlapAdvisor | Selectable MoE backend within a serving engine | Execution follows the selected implementation, which can use fused or separate kernels. | Serving integration applies the strategy through backend selection and launch configuration. | **Strategy-selection framework.** Classify each selected backend separately. [[7]](#ref-7) |

**Analysis.** Attribute a model-level MegaKernel result to its complete implementation, then use controlled comparisons to estimate the benefit of the invocation boundary. Attribute a layer MegaKernel result to the stated post-routing region. Keep partial-layer pipelines and multi-kernel runtimes visible as narrower evidence and alternative execution strategies. The boundary-selection paper also evaluates compositions of several MegaKernels, where each component has its own invocation. [[5]](#ref-5) [[8]](#ref-8) [[9]](#ref-9) [[37]](#ref-37)

## Performance by measurement boundary

| System and workload | Baseline | Measured result |
|---|---|---|
| ForgeMegakernel, H100. Serving test used 200 ragged GSM8K prompts. | SGLang | **1.21× kernel speedup**, **1.11× per decoded token** in serving, both geometric means across their respective configurations. [F007](FINDINGS.md#f007) [[6]](#ref-6) |
| Mirage MPK, BF16 batch-one decode on A100/H100/B200, 64 input and 1,024 output tokens | Faster of SGLang and vLLM | **1.0–1.7× offline throughput**, depending on model and GPU. Includes device-side request management and prefetch. [F030](FINDINGS.md#f030) [[32]](#ref-32) |
| ThunderKittens, Llama-1B on one H100 and Llama-70B on eight H100s | vLLM/SGLang for 1B, SGLang for 70B | **Over 1.5×** on batch-one 1B decode (32 input, 128 output). Tokasaurus with the 70B MegaKernel delivered **9,043 vs 7,387 output tokens/s** on ShareGPT (**1.224× aggregate throughput**). The serving engine also changed. [F031](FINDINGS.md#f031) [[33]](#ref-33) [[38]](#ref-38) |
| VDCores, four models, three GPU platforms, batches 1–8 | Fastest available engine or kernel implementation per case | **1.31× geometric-mean offline decode throughput** over 48 cases. The inspected executor launches both instruction streams in one kernel. [Benchmark details](FINDINGS.md#gain-by-measurement-boundary) [[35]](#ref-35) |
| FlashMoE, top-2 routing across 32 experts, 16K tokens/GPU on H100 | Fastest measured layer baseline at each GPU count | **36.9 → 7.0 ms** mean layer time on eight GPUs (**5.27×** vs Megatron), **1.61×** on four vs Comet. FlashMoE used FP32, baselines FP16. Authors excluded anomalous eight-GPU Comet results. [F032](FINDINGS.md#f032) [[34]](#ref-34) |
| September and November Weave, distributed mixture-of-experts (MoE) | DeepEP + DeepGEMM in September, fused MegaMoE on NVIDIA in November | **1.95×** layer speedup on four H100s in September. November reports **1.24×** across SM90 layer tests and **1.08×** at fixed-shape decode. Its **1.44×** AMD layer result uses serialized RCCL+AITER. The papers share a research origin. [F028](FINDINGS.md#f028) · [F029](FINDINGS.md#f029) [[30]](#ref-30) [[31]](#ref-31) |
| OverlapAdvisor on NVIDIA | Original FlashMoE signals and fixed MegaMoE | Coarser signaling yielded **1.217× median operator speedup**. In a separate serving replay, strategy selection gained **1.78% average throughput**. Selected backends have different invocation boundaries. [F008](FINDINGS.md#f008) [[7]](#ref-7) |
| Fuse-All MoE expert pipeline on eight TPUv7 chips | Fused EP16 expert path | Expert placement cut decode-operator latency **up to 21.3%**. Routing, upstream exchange and the router-weighted sum remain outside the pipeline. [F009](FINDINGS.md#f009) [[8]](#ref-8) |

### GPU evidence versus TPU evidence

**Key message.** Multiple GPU studies support roughly **10–14% lower per-token latency** in the cited serving-stack and offline decode comparisons, plus **22.4% higher aggregate serving throughput** in the Llama-70B experiment. Larger layer-level gains depend strongly on the baseline. TPU evidence is limited to **one paper**, reporting **up to 21.3% lower decode-operator latency** against an already-fused implementation and **12–34.5% higher serving throughput** for a stack with several changes. These observations provide no hardware-normalized estimate of MegaKernel benefit. [[6]](#ref-6) [[32]](#ref-32) [[33]](#ref-33) [[8]](#ref-8)

| Hardware | Evidence and improvement | What the result supports |
|---|---|---|
| NVIDIA GPUs | Forge's 1.11× speedup corresponds to about 9.9% lower time per decoded token inside SGLang. Mirage reduces one A100 workload's token latency by 13.8%. ThunderKittens increases Llama-70B aggregate throughput by 22.4% on eight H100s. | Gains for the tested implementations and workloads. The 10–14% latency range summarizes these examples; it is not a pooled estimate or a forecast for every GPU workload. [[6]](#ref-6) [[32]](#ref-32) [[33]](#ref-33) |
| NVIDIA and AMD GPUs, MoE layers | Weave reports 1.24–1.30× over fused MegaMoE on NVIDIA and 1.44× over serialized RCCL+AITER on AMD. | Layer scheduling and overlap can improve performance. Different baselines prevent attributing the difference in gains to hardware architecture. [[30]](#ref-30) |
| Google TPUv7 | One study reports up to 21.3% lower decode-operator latency from expert placement within a fused expert pipeline. Its 12–34.5% serving-throughput gain includes other stack changes. | Limited evidence for heterogeneous scheduling on TPU. The fused region covers part of the MoE layer; whole-layer single-invocation execution and transfer to Ascend remain unestablished. [[8]](#ref-8) |

## When separate launches win

**Fact.** MegaOps used tile-level dependencies across CUDA streams. On one H100 at batch one, its Llama-1B decode throughput was **0.89× ThunderKittens** at 128 input/64 output tokens and **1.33×** at 1,024/1,024. That comparison changed the operators. Qiang et al.’s reconstruction preserved them and found separate launches beat ThunderKittens and approximately matched VDCores. NanoFlow provides another control. On eight A100s, overlapping separate kernels plus nano-batching gave **1.17× throughput** against its own sequential path with the same operator library and request scheduler. [F033](FINDINGS.md#f033) · [F006](FINDINGS.md#f006) · [NanoFlow comparison](FINDINGS.md#gain-by-measurement-boundary) [[37]](#ref-37) [[5]](#ref-5) [[36]](#ref-36)

**Interpretation.** Keep a split candidate when selecting the schedule. On H100 NVL a planner picked the measured winner in 13/13 held-out cases within its candidate pools. One fused prefill/decode kernel spilled registers. Weave also found that expert replication improved load balance while increasing average layer latency by 12.9%. Dependence on register use, tile size and weight traffic limits transfer across workloads. [F010](FINDINGS.md#f010) · [F028](FINDINGS.md#f028) [[9]](#ref-9) [[30]](#ref-30)

**Hypothesis for Ascend 950.** Test one MoE layer with tuned overlapping launches, fixed fusion and fusion selected after routing. Match operators, precision, ordering and routing traces. Sweep short and long decode contexts, prefill size and expert skew. Check outputs, then measure slowest-rank layer latency and request-level median/p95/p99 time per output token at equal concurrency. Whether a layer gain survives queueing and selector overhead on Ascend remains open. [[5]](#ref-5) [[7]](#ref-7) [[30]](#ref-30) [[37]](#ref-37)

## Weighted assessment of source reliability

**Assessment · December 10, 2026.** Give greater weight to demonstrated deployment, realistic request distributions, accuracy validation, tail latency and reproducible baselines. AI-lab and product-team experience adds relevance to deployment decisions. Assess the published experiment alongside the affiliation. The judgments below are qualitative assessments of the evidence available for each claim.

| Source and provenance | Evidence assessment | Weight in this investigation |
|---|---|---|
| **Fuse-All MoE — Meta SuperIntelligence Lab** | Strong production relevance. Authors report passing production evaluations, while source revisions, full deployment configuration, detailed quality thresholds and rollout records remain undocumented. | Substantial weight for the engineering direction. Treat the 12–34.5% serving-throughput gain as a result for the integrated stack; the kernel's contribution remains unresolved. [[8]](#ref-8) |
| **ForgeMegakernel — Tsinghua, UCAS and ModelBest** | Relatively strong controlled serving comparison. Both paths use the same SGLang scheduler, sampler, memory manager and detokenizer. Tests cover 200 variable-length GSM8K questions and answer accuracy. Production load and tail latency remain gaps. | Give the 1.11× per-decoded-token result greater weight than the larger kernel-level figure when assessing inference latency. [[6]](#ref-6) |
| **ThunderKittens — Stanford Hazy Research** | Substantial engineering evaluation: Llama-70B processes 65,536 ShareGPT prompts on eight H100s. The serving engine changes alongside the kernel. | Moderate confidence in the complete implementation's 22.4% output-throughput gain. Confidence in attributing that gain specifically to the MegaKernel is lower. [[33]](#ref-33) |
| **Mirage MPK — universities, NVIDIA and independent contributors** | Five models across A100, H100 and B200 strengthen hardware coverage. Exact baseline versions, numerical tolerances and online tail latency are insufficiently documented. | Moderate confidence in gains for the tested implementation. Limited basis for transferring the up-to-1.7× offline-throughput headline to a deployment. [[32]](#ref-32) |
| **Weave — SJTU, NUS, Fudan, Alibaba and TokMach** | Scheduling evidence spans NVIDIA and AMD. Exact board SKUs and Weave reference-output tolerances are missing, with limited serving measurements. | Moderate confidence in the scheduling mechanism. Lower confidence in predicting production latency from the layer gains. [[30]](#ref-30) |
| **FlashMoE and MegaOps — Cornell** | FlashMoE's layer comparison changes precision and excludes anomalous eight-GPU Comet results. MegaOps demonstrates that context length can reverse the winner. | Low weight for using FlashMoE's 5.27× as a production forecast. Use both studies to select mechanisms and workloads for testing. Their overlapping authorship limits independent corroboration. [[34]](#ref-34) [[37]](#ref-37) |
| **Why Residency Can Mislead — UC San Diego and RadixArk** | Strong control of the mechanism within its H100 experiment: operator code is preserved and required memory ordering is enforced in both execution paths. | High weight for testing the claim that a single launch itself improves latency. Broader deployment effects require further evidence. [[5]](#ref-5) |

**Decision weighting.** Prioritize Meta for deployment relevance, ForgeMegakernel for its controlled serving comparison, and the residency reconstruction for isolating execution effects. Use Weave and FlashMoE to generate scheduling candidates. A production speedup forecast still requires equal accuracy, request mix, concurrency and latency targets, with sufficient detail to reproduce the baseline. [[5]](#ref-5) [[6]](#ref-6) [[8]](#ref-8) [[30]](#ref-30) [[34]](#ref-34)

## Sources

<a id="ref-5"></a>[5] Qiang et al., [Understanding GPU Megakernels](https://arxiv.org/html/2611.00495v1), Oct 31, 2026, §§3–6.

<a id="ref-6"></a>[6] Li et al., [ForgeMegakernel](https://arxiv.org/html/2609.12379v1), Sep 11, 2026, §§5.2–5.3.

<a id="ref-7"></a>[7] Ding et al., [OverlapAdvisor](https://arxiv.org/html/2611.11857v1), Nov 9, 2026, §§6.1–6.5.

<a id="ref-8"></a>[8] Liu et al., [Fuse-All MoE Inference Kernel with Load Balancing on TPUs](https://arxiv.org/html/2611.17857v1), Nov 13, 2026, §5.

<a id="ref-9"></a>[9] Chatterjee et al., [One Megakernel is Not Enough](https://arxiv.org/html/2610.35336v1), Oct 26, 2026, §§V–VI.

<a id="ref-30"></a>[30] Huang et al., [Weave: Routing-Adaptive Runtime Warp Scheduling](https://arxiv.org/html/2611.27765v1), Nov 20, 2026, §IV.

<a id="ref-31"></a>[31] Huang et al., [Weave: Fine-Grained Dynamic SM Scheduling](https://arxiv.org/html/2609.21483v3), Sep 18, 2026, v3 Sep 25, §5.

<a id="ref-32"></a>[32] Cheng et al., [Mirage MPK](https://arxiv.org/html/2512.22219v2), [release](https://jiananji.me/) Jun 18, 2025, paper v2 Jun 10, 2026, §6.

<a id="ref-33"></a>[33] Spector et al., [ThunderKittens Llama-70B measurements](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main), Sep 28, 2025, Table 4.

<a id="ref-34"></a>[34] Aimuyo et al., [FlashMoE](https://proceedings.neurips.cc/paper_files/paper/2025/file/918d938bd209e5b56072777366f8a211-Paper-Conference.pdf), Jun 5, 2025 preprint, NeurIPS 2025, Fig. 8.

<a id="ref-35"></a>[35] He et al., [VDCores](https://arxiv.org/html/2605.03190v1), May 4, 2026, Fig. 10 and [CUDA launcher](https://github.com/vdcores/vdcores/blob/fd75b8d/src/runtime.cu#L18-L35).

<a id="ref-36"></a>[36] Zhu et al., [NanoFlow](https://arxiv.org/html/2408.12757v2), Aug 22, 2024, v2 May 25, 2025, §§5–6.

<a id="ref-37"></a>[37] Lin et al., [MegaOps](https://arxiv.org/html/2611.16248v1), Nov 12, 2026, Figs. 4–6.

<a id="ref-38"></a>[38] Hazy Research, [Designing a Low-Latency Megakernel for Llama-1B](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), May 27, 2025, Fig. 1.
