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

<a id="oleg-idea-2-together-cuda-graphs-pdl"></a>
## IDEA #2 — Together AI: CUDA Graphs and PDL

**Important · Selected by Oleg · Reviewed by Oleg · December 11, 2026**

**Source.** Together AI’s [Road to Together Compiler](https://www.together.ai/blog/road-to-together-compiler), especially Part 2. Its measurements and limitations are recorded in [F040](FINDINGS.md#f040). [[42]](#ref-42)

**Oleg’s review.** The article’s structure is very good, its logic is clear, and the explanations are easy to follow. Keep it as a reference for how to explain this research.

**Oleg’s concern · December 17, 2026.** How much of the gain survives a change in traffic, and what did tuning cost?

Together Compiler beat MegaKernel baselines by up to 1.7× on Llama 3.2 1B at batch size one. On four larger models, the reported gain of up to 2.6× compares entire serving engines. It cannot isolate the effect of fusion. [[45]](#ref-45)

On Kimi K3, one MoE optimization improved performance by 2.8–5% at 22–78 concurrent requests but slowed it by 6.6% at eight. The compiler applied it selectively. This shows sensitivity to traffic. Whether the selection rule overfits remains open. [[45]](#ref-45)

**Proposed check.** Freeze the tuned code and selection rules, then replay unseen traffic without retuning. Report throughput and latency by concurrency. Together gives a 24-hour tuning budget per setting with two replicas. Request agent token counts and GPU-hours per setting to estimate payback. [[45]](#ref-45)

**Ideas to follow up:**

1. **CUDA Graphs — capture and replay.** Study how capturing a decode step and replaying its kernels reduces CPU submission overhead. [[42]](#ref-42)
2. **CUDA PDL — Programmatic Dependent Launch.** To study: how the next kernel can prepare work while the previous kernel is still running, and where it must wait for its inputs. [[42]](#ref-42)

**Question to investigate.** When can CUDA Graphs plus PDL recover the benefit of a MegaKernel while keeping separate kernels?

<a id="oleg-idea-3-megakernel-abstraction"></a>
## IDEA #3 — A higher-level language for MegaKernels

**Proposed by Oleg · December 18, 2026**

**Oleg’s assessment.** AMD’s 3,300-line FlyDSL kernel reads like compiler intermediate representation (IR). Inline assembly and magic constants make it hard to understand, maintain and debug. Consider changing how workgroups divide a layer’s output. The programmer must connect the producer’s counter index, `down_tile // 10`, to the consumer’s wait target, `layer * 30`, more than a thousand lines away. A mismatch could leave a consumer waiting or let it read incomplete data. [Producer](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L1662-L1667) · [Consumer](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L495-L514) [[49]](#ref-49)

**Proposal.** Let the programmer express which output chunks each stage needs. Have the compiler derive the producer counts and lower those dependencies to counters, memory ordering and target-specific instructions. A debugger should map a stalled wait back to the missing chunk and its producers.

**Open question.** Can an AI coding agent reliably change the chunk layout in this implementation? Test whether it updates both sides of the handoff, preserves numerical results and avoids stalls across repeated launches.

## AMD MegaKernel — show me the code

**Fact.** For Qwen3.8-27B, AMD puts the loop over 64 layers **inside the GPU kernel**. Open the [FlyDSL definition](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L35-L36), then jump to the [layer loop](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L287-L297). These excerpts from the long-context, eight-row verification variant omit the computation between the loop entry and [increment](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3319-L3325). [[49]](#ref-49)

```python
@flyc.kernel(name=kernel_name, known_block_size=[256, 1, 1])
def kernel(pointer_table: fx.Pointer):
    # ...
    layer = fx.Int32(0)
    while (layer < 64) & (alive == 1):
        # ...
        layer = layer + 1
```

**Where does the host take over?** The [vLLM wrapper](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/vllm_engine.py#L125-L149) prepares recurrent state and imports cached keys and values. At line 135 it calls `self.kernel.launch(b.table)` once. The [HIP launcher](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/hip.py#L88-L101) submits 256 workgroups of 256 threads. After verification, a separate commit step saves state for accepted tokens. [[49]](#ref-49)

**Interpretation.** The code establishes who advances the layers. To measure what that saves, compare the same operators with a launch per layer, holding the draft tokens, precision and cache layout fixed. [F045](FINDINGS.md#f045) [[49]](#ref-49)

### What the MI355X benchmark establishes

**Fact.** AMD reports **2.00–2.06× faster single-request decode** for Qwen3.8-27B in ATOM across GSM8K, HumanEval and MT-Bench. On GSM8K the rate rose from 535 to 1,091 tokens/s. The benchmark excludes the first token. AMD also changed LM-head and drafter precision, and the optimized path captures the speculative round in a GPU graph. [F049](FINDINGS.md#f049) [[49]](#ref-49)

**Decision.** Prototype the per-head handoff below. Leave the fusion boundary configurable. The source shows which work can proceed independently, but the benchmark cannot tell us how much the 64-layer launch saves. MI355X utilization, concurrent-request scaling and the gain from fusion alone remain unverified. [F047](FINDINGS.md#f047) · [F048](FINDINGS.md#f048) · [F049](FINDINGS.md#f049) [[49]](#ref-49)

### How AMD schedules one verification pass

**Host and device.** The eight rows are consecutive candidate positions for **one request**. The host selects a compiled variant and submits GPU work to prepare state. The MegaKernel runs 48 recurrent layers and 16 full-attention layers, then computes logits. vLLM samples and commits the accepted prefix. The source establishes these responsibilities. Measuring CPU and GPU time requires a trace. [F045](FINDINGS.md#f045) · [Adapter contract](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/vllm_engine.py#L3-L10) · [Final projection](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3287-L3311) [[49]](#ref-49)

**GPU scheduling.** Follow one recurrent layer. Of 256 workgroups, 192 compute the recurrent core and 64 handle the remaining work. Eight of those 64 also fetch weights for a later projection. On every fourth layer the same grid switches to full attention. Above 16,384 positions including the eight candidates, a task handles all eight rows so they can share a key/value tile. [F046](FINDINGS.md#f046) · [Work assignments](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3194-L3204) · [Attention switch](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3146-L3162) [[49]](#ref-49)

**Communication.** Each recurrent head spans four workgroups. As soon as all four signal completion, that head can proceed while other heads are still working. Full attention takes a different path. The whole grid synchronizes before 192 workgroups reduce partial results. Both exchanges happen within one GPU. [F047](FINDINGS.md#f047) · [Four-way handoff](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L2919-L2946) · [Attention reduction](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3157-L3162) [[49]](#ref-49)

**Interference between launches.** The adapter reuses its logits and cache buffers. A new launch clears control words and advances a generation number. During graph capture the launcher assumes the grid has the GPU to itself. For concurrent requests, verify buffer ownership and whether all workgroups can run together before sharing an instance. [F048](FINDINGS.md#f048) · [Launch assumptions](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/hip.py#L88-L101) [[49]](#ref-49)

**Compiler experiment.** Keep the same workgroup assignments and replace the four-way handoff with a grid barrier at a point all 256 groups reach. Compare output logits, accepted tokens, time spent waiting and verification latency. This would isolate the value of letting independent heads advance.

<a id="historical-half-years"></a>
## Inference MegaKernels by half-year, January 2024–June 2026

The search verified **seven contributions** that ran a whole model forward or a distributed MoE layer from dispatch through combine in one launch per participating GPU. Six concern LLMs. An eighth, Alpha-MoE, fused only the local expert path. Each contribution appears in its first verified public half-year. The September 2025 Hazy result counts separately because it added inter-GPU scheduling to the earlier single-GPU design. Later papers describing the same implementation count once. [Historical count ledger](FINDINGS.md#historical-count-ledger) [[33]](#ref-33) [[38]](#ref-38) [[47]](#ref-47) [[48]](#ref-48)

| Half-year | Whole forward or dispatch through combine | Partial MoE | What the sources establish |
|---|---:|---:|---|
| 2024 H1 | 1 | 0 | Intel retained activations in registers across the layers of a narrow MLP for function approximation. This establishes a non-LLM starting point. [F043](FINDINGS.md#f043) [[48]](#ref-48) |
| 2024 H2 | 0 | 0 | NanoFlow overlapped compute, memory and networking across separate kernels. It provides a serving comparator. [[36]](#ref-36) |
| 2025 H1 | 3 | 0 | Hazy hand-built a Llama-1B decode forward. Mirage MPK compiled whole-model decode. FlashMoE fused distributed dispatch, expert computation and combine and measured the MoE layer. [F030](FINDINGS.md#f030) · [F032](FINDINGS.md#f032) [[38]](#ref-38) [[32]](#ref-32) [[34]](#ref-34) |
| 2025 H2 | 1 | 1 | Hazy extended decode to Llama-70B across eight GPUs. Alpha-MoE fused expert computation and local combine within a tensor-parallel shard. Routing and the global reduction remained outside its launch. [F031](FINDINGS.md#f031) · [F044](FINDINGS.md#f044) [[33]](#ref-33) [[47]](#ref-47) |
| 2026 H1 | 2 | 0 | DeepSeek released a dispatch-through-combine MegaMoE kernel. VDCores ran offline full-model decode on a persistent interpreter, with one CUDA launch in the previously inspected benchmark revision. [F039](FINDINGS.md#f039) [[39]](#ref-39) [[35]](#ref-35) |

The two search phrases used in each period had limited reach, especially in 2024. The zero marks a gap in verified coverage. These counts establish when particular designs were public and cannot measure publication growth or adoption. The performance evidence also spans different boundaries, from an isolated MoE layer to a serving engine. [Search record](FINDINGS.md#historical-count-ledger) [[34]](#ref-34) [[33]](#ref-33)

**Compiler implication.** Treat the end of a fused region as a choice. For a tensor-parallel MoE, compare a kernel ending at local combine with a schedule that includes distributed communication. Hold precision, expert operators and routing inputs fixed, then measure both layer time and request latency to see which savings survive in serving. [F032](FINDINGS.md#f032) · [F044](FINDINGS.md#f044) [[34]](#ref-34) [[47]](#ref-47)

## Two-year trace from Together AI

**Interpretation.** Hazy asked how much of a decode step could run in one GPU invocation. FlashInfer and Together later asked which stages benefit from sharing a kernel on a given workload and device. Six qualifying primary artifacts come from two inference research origins, Together/Hazy and FlashInfer. Their dated observations span May 2025–November 2026. The reference trail reached no dated 2024 artifact or independent reproduction. [Trace and coverage](FINDINGS.md#together-ai-backward-reference-discovery-checkpoint--2026-12-14) [[38]](#ref-38) [[42]](#ref-42) [[44]](#ref-44) [[45]](#ref-45)

**May 2025 · Whole-model execution.** Hazy hand-built an instruction graph on the host for Llama-1B decode through logits. One persistent GPU kernel interpreted it. Warps loaded weights into pages freed by the preceding instruction, while counters let each down-projection task start once its own chunk was ready. The schedule controlled which data a consumer needed and when memory became available. [Hazy implementation](https://github.com/HazyResearch/Megakernels/blob/7309cec801537b61fea3b50d7dfe454a6cde578e/include/megakernel.cuh#L119-L171) · [F031](FINDINGS.md#f031) [[38]](#ref-38) [[43]](#ref-43)

**September 2026 · A choice of MoE layer backends.** FlashInfer exposed fused and split execution through a library API. Its autotuned CuTe DSL backend lost to fused DeepGEMM at 512 tokens per rank and won at 8,192. The vLLM comparison reporting 6.1–19.5% higher throughput also changes the original MX checkpoint to an NVFP4 cast. Comparing two fused implementations with different precision leaves the contribution of fusion unresolved. [FlashInfer benchmarks](https://flashinfer.ai/2026/09/22/mega-moe.html) · [F041](FINDINGS.md#f041) [[44]](#ref-44)

**November 2026 · Choosing boundaries in a serving engine.** Together measured graph replay, early kernel launch and weight prefetch in stages. Four of five tested dependencies per layer required a full or effectively full barrier, limiting opportunities for overlap inside the MegaKernel. For batch-one Llama-1B, Inductor with graphs and PDL reached 975 versus 990 tokens/s for the handwritten MegaKernel on H100, and 1,249 versus 1,649 on B200. Together Compiler’s agent could change both operators and boundaries. Its persistent host process kept weights loaded, swapped forward functions and recaptured graphs to accelerate experiments. A separate decode sweep reported up to 1.7× the handwritten throughput across H100/B200, with operator differences limiting attribution. [Engineering post](https://www.together.ai/blog/road-to-together-compiler) · [F040](FINDINGS.md#f040) · [F042](FINDINGS.md#f042) [[42]](#ref-42) [[45]](#ref-45)

**Compiler implication.** Test fused and split regions at the dependency granularity the workload permits, then validate full-forward correctness and timing. On GB300, moving MoE dispatch to the copy engine made the layer 9.7% slower with balanced routing and 6.9% faster with imbalanced routing. Together reported both results. Cursor describes training, and the inference port and comparator revision remain open. Together dropped its prescribed BlockIR editing interface and retained profiling and verification. Would optional compiler feedback improve that same experiment under a fixed trial budget? [Figure 13(c)](https://arxiv.org/pdf/2611.14681v1#page=27) · [Oleg’s IDEA](#oleg-idea-compiler-feedback) [[42]](#ref-42) [[45]](#ref-45) [[46]](#ref-46)

## Performance summary

Performance comparisons exclude A100 measurements and pooled results that include A100. AMD remains in scope.

**Fact.** ForgeMegakernel reports a **1.11× speedup in time per decoded token** inside SGLang on H100. A reconstruction that kept ThunderKittens’ operator code and enforced the required memory ordering on both paths found **5.7% lower decode-step latency with separate launches**. [F007](FINDINGS.md#f007) · [F006](FINDINGS.md#f006) [[6]](#ref-6) [[5]](#ref-5)

**Interpretation.** Use the serving-stack and offline decode results to size an experiment. A layer benchmark can identify where time is saved. Estimating the contribution of fusion itself requires a split baseline with equally efficient operators, overlap and synchronization. The studies change different parts of the implementation, so a pooled speedup would have no common denominator. [[5]](#ref-5) [[6]](#ref-6) [[30]](#ref-30) [[34]](#ref-34) [[37]](#ref-37)

## What problems do MegaKernels solve?

### 1. Too many small kernels between large matrix operations

**Problem.** ForgeMegakernel reports a decode configuration with **280 kernel launches per token**. Of these, **158** perform small operations such as normalization, rotary position encoding and KV-cache writes. Even with CUDA Graph replay, the GPU still starts and finishes each kernel. [[6]](#ref-6)

**Solution.** Forge puts the decode step in one running kernel and performs those small operations inside it. This removes repeated kernel transitions and some intermediate writes to GPU memory. See [ForgeMegakernel, §5.2.3](https://arxiv.org/html/2609.12379v1). [[6]](#ref-6)

DeepSeek’s [November release](https://github.com/deepseek-ai/DeepGEMM/pull/525) adds optional RMSNorm after combining expert outputs inside its post-routing kernel. No isolated speedup was reported. [F039](FINDINGS.md#f039) [[41]](#ref-41)

### 2. Waiting for an entire matrix operation before using its results

**Problem.** A matrix multiplication produces its output in pieces. If the following all-reduce waits for the entire matrix, completed pieces cannot start communication early. [[32]](#ref-32)

**Solution.** MPK records dependencies between smaller tasks. Communication for a completed piece can start while other pieces are still being computed. This overlaps matrix computation and communication. See [MPK, introduction and §4.1](https://arxiv.org/html/2512.22219v2). [[32]](#ref-32)

### 3. Waiting for the next task's data

**Problem.** Finishing one task and then loading the next task's inputs leaves computation waiting on memory. [[32]](#ref-32)

**Solution.** MPK loads the next task's data into available shared memory while the current task computes. Its Qwen3-8B final-linear-layer experiment on B200 reports **1.2–1.3× speedup** from this pipelining. That result applies to this layer experiment. Prefetching hides transfer time; it does not eliminate the transferred bytes. See [MPK, §§5.3 and 6.6, Figure 12](https://arxiv.org/html/2512.22219v2). [[32]](#ref-32)

In Together AI’s Llama 1B test, saturated memory bandwidth erased the benefit of preloading the next QKV-projection weights during down-projection. [[42]](#ref-42)

### 4. A fixed split between communication and computation wastes GPU resources

**Problem.** In a mixture-of-experts layer, token routing changes each GPU's workload. A fixed allocation can leave communication workers idle while computation is unfinished, or the reverse. [[30]](#ref-30)

**Solution.** Weave uses routing counts to choose how many thread groups perform communication versus computation. It also changes their roles during the layer. Its baseline already uses a MegaKernel: the problem is scheduling work *inside* the kernel. See [Weave, §§II-B and III](https://arxiv.org/html/2611.27765v1). [[30]](#ref-30)

DeepSeek’s GPU multiprocessors prefer tasks near their weights and can steal tasks when another domain has enough work. [September release](https://github.com/deepseek-ai/DeepGEMM/pull/462) [[40]](#ref-40)

**Correctness.** DeepSeek fixed missing memory fences and unfinished final tasks that could leave the next stage reading stale data. [F038](FINDINGS.md#f038) [[41]](#ref-41)

### Does this require one kernel?

Not always. Qiang et al. reused ThunderKittens' operator code in separate kernels on H100. Overlapping startup and input loading made that version **5.7% faster** than the MegaKernel with the required memory ordering. This shows why we must compare against tuned separate kernels before attributing a gain to fusion. See [Understanding GPU Megakernels, §§3–4](https://arxiv.org/html/2611.00495v1). [[5]](#ref-5)

Together AI reports **975 vs. 990 tokens/s** for Inductor with CUDA Graphs and programmatic dependent launch versus its MegaKernel (98% of throughput, Llama 1B, batch one, BF16, H100). The comparison changes operator code and shares ThunderKittens’ lineage. [Engineering post](https://www.together.ai/blog/road-to-together-compiler) · [F040](FINDINGS.md#f040) [[42]](#ref-42)

## Working definition and investigation scope

A **MegaKernel** is a single device-kernel invocation that executes a substantial computation spanning several distinct stages, which a conventional implementation would execute as separate kernels.

For this investigation, the scope is **an inference layer or larger region**, coordinating its applicable matrix, vector, scalar, memory-transfer, and communication stages within **one invocation per accelerator**.

The original 90-day investigation covered September 10–December 8, 2026. The December 10 related-publication search adds MegaOps within that window and dated background on MPK, ThunderKittens, FlashMoE, VDCores and NanoFlow. The December 14 pass covers December 14, 2024–December 14, 2026, following hyperlinks and named works from Together AI’s article up to two reference steps. All measurements are author-reported. Independent reproduction, matched-precision FlashMoE results and serving-tail measurements under matched load remain open. [Evidence and search record](FINDINGS.md) [[32]](#ref-32) [[33]](#ref-33) [[34]](#ref-34) [[35]](#ref-35) [[36]](#ref-36) [[37]](#ref-37) [[38]](#ref-38) [[42]](#ref-42)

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
| Mirage MPK, Qwen3-1.7B tensor parallelism on H100 DGX | Serving baselines | 1.1–1.4× throughput across tested configurations. [F030](FINDINGS.md#f030) [[32]](#ref-32) |
| ThunderKittens, Llama-1B on one H100 and Llama-70B on eight H100s | vLLM/SGLang for 1B, SGLang for 70B | **Over 1.5×** on batch-one 1B decode (32 input, 128 output). Tokasaurus with the 70B MegaKernel delivered **9,043 vs 7,387 output tokens/s** on ShareGPT (**1.224× aggregate throughput**). The serving engine also changed. [F031](FINDINGS.md#f031) [[33]](#ref-33) [[38]](#ref-38) |
| VDCores, four models, three GPU platforms, batches 1–8 | Fastest available engine or kernel implementation per case | **1.31× geometric-mean offline decode throughput** over 48 cases. The inspected executor launches both instruction streams in one kernel. [Benchmark details](FINDINGS.md#gain-by-measurement-boundary) [[35]](#ref-35) |
| FlashMoE, top-2 routing across 32 experts, 16K tokens/GPU on H100 | Fastest measured layer baseline at each GPU count | **36.9 → 7.0 ms** mean layer time on eight GPUs (**5.27×** vs Megatron), **1.61×** on four vs Comet. FlashMoE used FP32, baselines FP16. Authors excluded anomalous eight-GPU Comet results. [F032](FINDINGS.md#f032) [[34]](#ref-34) |
| September and November Weave, distributed mixture-of-experts (MoE) | DeepEP + DeepGEMM in September, fused MegaMoE on NVIDIA in November | **1.95×** layer speedup on four H100s in September. November reports **1.24×** across SM90 layer tests and **1.08×** at fixed-shape decode. Its **1.44×** AMD layer result uses serialized RCCL+AITER. The papers share a research origin. [F028](FINDINGS.md#f028) · [F029](FINDINGS.md#f029) [[30]](#ref-30) [[31]](#ref-31) |
| OverlapAdvisor on NVIDIA | Original FlashMoE signals and fixed MegaMoE | Coarser signaling yielded **1.217× median operator speedup**. In a separate serving replay, strategy selection gained **1.78% average throughput**. Selected backends have different invocation boundaries. [F008](FINDINGS.md#f008) [[7]](#ref-7) |
| Fuse-All MoE expert pipeline on eight TPUv7 chips | Fused EP16 expert path | Expert placement cut decode-operator latency **up to 21.3%**. Routing, upstream exchange and the router-weighted sum remain outside the pipeline. [F009](FINDINGS.md#f009) [[8]](#ref-8) |

### GPU evidence versus TPU evidence

**Key message.** Forge reports **9.9% lower time per decoded token** in SGLang on H100. ThunderKittens reports **22.4% higher aggregate serving throughput** in the Llama-70B experiment. Larger layer-level gains depend strongly on the baseline. TPU evidence is limited to **one paper**, reporting **up to 21.3% lower decode-operator latency** against an already-fused implementation and **12–34.5% higher serving throughput** for a stack with several changes. These observations provide no hardware-normalized estimate of MegaKernel benefit. [[6]](#ref-6) [[33]](#ref-33) [[8]](#ref-8)

| Hardware | Evidence and improvement | What the result supports |
|---|---|---|
| NVIDIA GPUs | Forge's 1.11× speedup corresponds to about 9.9% lower time per decoded token inside SGLang. ThunderKittens increases Llama-70B aggregate throughput by 22.4% on eight H100s. | Gains for the tested implementations and workloads. [[6]](#ref-6) [[33]](#ref-33) |
| NVIDIA and AMD GPUs, MoE layers | Weave reports 1.24–1.30× over fused MegaMoE on NVIDIA and 1.44× over serialized RCCL+AITER on AMD. | Layer scheduling and overlap can improve performance. Different baselines prevent attributing the difference in gains to hardware architecture. [[30]](#ref-30) |
| Google TPUv7 | One study reports up to 21.3% lower decode-operator latency from expert placement within a fused expert pipeline. Its 12–34.5% serving-throughput gain includes other stack changes. | Limited evidence for heterogeneous scheduling on TPU. The fused region covers part of the MoE layer; whole-layer single-invocation execution and transfer to Ascend remain unestablished. [[8]](#ref-8) |

## When separate launches win

**Fact.** MegaOps used tile-level dependencies across CUDA streams. On one H100 at batch one, its Llama-1B decode throughput was **0.89× ThunderKittens** at 128 input/64 output tokens and **1.33×** at 1,024/1,024. That comparison changed the operators. Qiang et al.’s reconstruction preserved them and found separate launches beat ThunderKittens and approximately matched VDCores. [F033](FINDINGS.md#f033) · [F006](FINDINGS.md#f006) [[37]](#ref-37) [[5]](#ref-5)

**Interpretation.** Keep a split candidate when selecting the schedule. On H100 NVL a planner picked the measured winner in 13/13 held-out cases within its candidate pools. One fused prefill/decode kernel spilled registers. Weave also found that expert replication improved load balance while increasing average layer latency by 12.9%. Dependence on register use, tile size and weight traffic limits transfer across workloads. [F010](FINDINGS.md#f010) · [F028](FINDINGS.md#f028) [[9]](#ref-9) [[30]](#ref-30)

**Hypothesis for Ascend 950.** Test one MoE layer with tuned overlapping launches, fixed fusion and fusion selected after routing. Match operators, precision, ordering and routing traces. Sweep short and long decode contexts, prefill size and expert skew. Check outputs, then measure slowest-rank layer latency and request-level median/p95/p99 time per output token at equal concurrency. Whether a layer gain survives queueing and selector overhead on Ascend remains open. [[5]](#ref-5) [[7]](#ref-7) [[30]](#ref-30) [[37]](#ref-37)

## Weighted assessment of source reliability

**Assessment · December 10, 2026.** Give greater weight to demonstrated deployment, realistic request distributions, accuracy validation, tail latency and reproducible baselines. AI-lab and product-team experience adds relevance to deployment decisions. Assess the published experiment alongside the affiliation. The judgments below are qualitative assessments of the evidence available for each claim.

| Source and provenance | Evidence assessment | Weight in this investigation |
|---|---|---|
| **Fuse-All MoE — Meta SuperIntelligence Lab** | Strong production relevance. Authors report passing production evaluations, while source revisions, full deployment configuration, detailed quality thresholds and rollout records remain undocumented. | Substantial weight for the engineering direction. Treat the 12–34.5% serving-throughput gain as a result for the integrated stack; the kernel's contribution remains unresolved. [[8]](#ref-8) |
| **ForgeMegakernel — Tsinghua, UCAS and ModelBest** | Relatively strong controlled serving comparison. Both paths use the same SGLang scheduler, sampler, memory manager and detokenizer. Tests cover 200 variable-length GSM8K questions and answer accuracy. Production load and tail latency remain gaps. | Give the 1.11× per-decoded-token result greater weight than the larger kernel-level figure when assessing inference latency. [[6]](#ref-6) |
| **ThunderKittens — Stanford Hazy Research** | Substantial engineering evaluation: Llama-70B processes 65,536 ShareGPT prompts on eight H100s. The serving engine changes alongside the kernel. | Moderate confidence in the complete implementation's 22.4% output-throughput gain. Confidence in attributing that gain specifically to the MegaKernel is lower. [[33]](#ref-33) |
| **Mirage MPK — universities, NVIDIA and independent contributors** | H100 and B200 experiments cover different workloads and metrics. | Use the individual results only for the tested configurations. [[32]](#ref-32) |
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

<a id="ref-39"></a>[39] DeepSeek-AI. [DeepGEMM public release #304 introducing MegaMoE](https://github.com/deepseek-ai/DeepGEMM/pull/304). Opened 2026-04-16; merged 2026-04-17 at `7f2a703ed51ac1f7af07f5e1453b2d3267d37d50`. Background.

<a id="ref-40"></a>[40] DeepSeek, [MegaMoE scheduler](https://github.com/deepseek-ai/DeepGEMM/blob/057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh#L344-L370), Sep 30, 2026.

<a id="ref-41"></a>[41] DeepSeek, [DeepGEMM release #525](https://github.com/deepseek-ai/DeepGEMM/pull/525), Nov 26, 2026.

<a id="ref-42"></a>[42] Together AI, [Road to Together Compiler](https://www.together.ai/blog/road-to-together-compiler), Nov 16, 2026, Parts 2–3.

<a id="ref-43"></a>[43] Hazy Research, [Llama MegaKernel code snapshot](https://github.com/HazyResearch/Megakernels/commit/7309cec801537b61fea3b50d7dfe454a6cde578e), Jun 2, 2025.

<a id="ref-44"></a>[44] Gopal et al., [MegaMoE in FlashInfer](https://flashinfer.ai/2026/09/22/mega-moe.html), Sep 22, 2026, kernel and vLLM benchmarks.

<a id="ref-45"></a>[45] Abhyankar et al., [Together Compiler engineering post](https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference), Nov 4, 2026, and [Together Compiler paper](https://arxiv.org/html/2611.14681v1), v1 Nov 10, 2026, §§4–5, Figs. 6 and 13(c).

<a id="ref-46"></a>[46] Sul et al., [Mixture-of-Kittens engineering post](https://cursor.com/blog/mixture-of-kittens), Aug 4, 2026, and [Mixture-of-Kittens paper](https://arxiv.org/abs/2609.36070v1), v1 Sep 28, 2026. Training comparator.

<a id="ref-47"></a>[47] Aleph Alpha. [Alpha-MoE: A Megakernel for Faster Tensor Parallel Inference](https://aleph-alpha.com/en/blog/alpha-moe-a-megakernel-for-faster-tensor-parallel-inference/), 2025-12-01. Szymon Ożóg, Eric Schreiber and Lukas Blübaum, [technical report](https://aleph-alpha.com/downloads/alpha-moe-report.pdf#page=2), December 2025. “Kernel Operations” and “Results,” printed pp. 2–10.

<a id="ref-48"></a>[48] Kai Yuan et al. [Fully-fused Multi-Layer Perceptrons on Intel Data Center GPUs](https://arxiv.org/pdf/2403.17607v1), arXiv v1, 2024-03-26. §§I, III-A–III-C and IV-A, Table I.

<a id="ref-49"></a>[49] AMD, [MI355X implementation notes](https://rocm.blogs.amd.com/software-tools-optimization/megakernel-intro/README.html), October 20, 2026. AITER Qwen3.8-27B snapshot `29711d1`, October 18, 2026, inspected December 18. [Variant mapping](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/build.py#L57-L62) · [FlyDSL kernel](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L35-L36) · [HIP launcher](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/hip.py#L88-L101) · [vLLM wrapper](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/vllm_engine.py#L125-L149).
