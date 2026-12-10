# AI compiler trends — findings

**Window:** September 10–December 8, 2026, inclusive. **Last search:** December 9, 2026 (targeted arXiv update). **Scope:** initial investigation and targeted arXiv update under the [research charter](RESEARCH.md). This ledger contains 28 findings about compilers, kernels, or accelerator runtimes and one adjacent experiment on measuring recursive self-improvement (F023). The [report](REPORT.md) gives the strategic conclusions.

## Coverage and evidence boundaries

| Charter direction | Records | Main limitation |
|---|---|---|
| MegaKernels and inference latency | F001–F013, F028–F029 | Operator data and implementation evidence on Ascend, NVIDIA, AMD and TPU. The 64-NPU decode comparison changes several settings and uses simulated KV. Weave adds GPU layer and fixed-shape timings. |
| Generated kernels and agents | F014–F019 | Different tasks, devices, precision rules, and baselines prevent a single agent ranking. |
| Recursive self-improvement | F020–F023 | Kernel improvement, knowledge transfer, and changes to the optimizer itself have different controls. The controlled harness-revision experiment is on general software. |
| Unified IR | F024–F027 | Shared graph and tile representations are evidenced separately. Cross-generation Ascend device performance remains unverified. |

**Method.** Started from the charter’s benchmark, compiler and serving sources. Searched for dated work on persistent decode, fused MoE, compute/communication overlap, NPU kernel agents, negative transfer, harness ablations and multi-frontend lowering. Followed leads into original papers, workshop artifacts, release history, patches and tests. Searched for separate-kernel baselines, failed candidates, held-out results, previous releases, and superseding versions. Dates mark the earliest located artifact for the specific change or experiment. For papers, the source list gives the submission date and inspected version. For PRs, opening and merge dates bound development; benchmarks can refer to an intermediate revision.

**Verification.** Repository findings describe inspected code or tests. All timings, accuracy figures and test counts are author-reported. No hardware experiments or independent reproductions were run for this investigation. Different teams’ studies below corroborate mechanisms under different conditions. A paper, release notes, and its own benchmark count as one origin. The three DeepSeek repositories document one coordinated release family. CAKE and CANN Bench 2 share authors, as do the two Forge papers. The two Weave papers share 16 authors and form one evidence origin. OverlapAdvisor is a distinct experiment that shares two Alibaba authors with both Weave papers. [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3) [[6]](#ref-6) [[7]](#ref-7) [[14]](#ref-14) [[15]](#ref-15) [[19]](#ref-19) [[30]](#ref-30) [[31]](#ref-31)

## Priority zero · Heterogeneous MegaKernels and inference latency

<a id="f001"></a>
### F001 · A public 950DT MegaMoE gives the compiler a baseline it can run against

**Fact · Sep 30, 2026.** DeepSeek released an eight-rank operator combining expert dispatch, two grouped matrix multiplies, SwiGLU, and combine. At 96 experts, hidden width 5,120, intermediate width 2,304, top-6 plus one shared expert, it reports 138.7 µs at 64 tokens and 225.5 µs at 256. These are cold-L2 operator measurements averaged across ranks. The table gives absolute times and a test suite, with no matched unfused timing or model-level accuracy result. Earlier DeepSeek work had already described fine-grained expert parallelism. [[1]](#ref-1) [[28]](#ref-28)

**Interpretation.** Use the September implementation and its shapes as the tuned fused comparator. A claim about time per output token needs an additional serving experiment.

<a id="f002"></a>
### F002 · A spare Vector core can disappear once data movement is counted

**Fact · Sep 30, 2026.** In its 950 sparse-attention implementation, DeepSeek considered assigning one Vector core per Cube core so the other could handle work such as communication. Its microbenchmarks and pipeline analysis identified three limits: outstanding MTE2 copy requests, quantized KV dequantization, and transfers out of the Cube accumulator through FixPipe. The authors selected two Vector cores per Cube. This is a decision for this kernel and layout. [[2]](#ref-2)

**Interpretation.** An overlap scheduler needs copy-issue and transfer capacity alongside arithmetic utilization. Reserving a Vector core for communication may lengthen the producer’s critical path.

<a id="f003"></a>
### F003 · Scalar synchronization belongs in the fusion cost model

**Fact · Sep 30, 2026.** FlashMLA’s Vector function decides whether to rescale an attention accumulator. The scalar core must convey that decision through the SS buffer and cross-core flags. The team describes how a wait can block subsequent in-order work. Its pipeline issues future index reads early and computes gather-copy parameters in a Vector function. The write-up provides the schedule but no isolated scalar-overhead ablation. [[2]](#ref-2)

**Interpretation.** Track who produces a signal, who can publish it, and which pipe stalls while waiting. A data-dependency graph that treats signaling as free can select the wrong tile order.

<a id="f004"></a>
### F004 · Communication timing changes when the epilogue is included

**Fact · Sep 29, 2026.** DeepEP-Ascend measured FP8 dispatch and BF16 combine on 950DT/CANN 9.2.0 at hidden width 7,168, top-6 over 256 experts, and capacity of 16,384 tokens per rank. At EP8 it reports 373–375 GB/s dispatch and 345–347 GB/s combine; at EP128, 313–320 and 272–278. Timings include issue and drain but exclude final epilogues. The authors used manually configured proof-of-concept firmware and identify local reduction and HBM contention on combine. [[3]](#ref-3)

**Interpretation.** Compare from producer-ready to consumer-ready, including the deferred work and the slowest rank. Record topology and firmware before reusing a bandwidth figure.

<a id="f005"></a>
### F005 · Scheduling still matters after the operators have been fused

**Fact · Oct 31, 2026.** Huawei’s TileMoE changed the schedule inside an already-fused A5 MoE: assign ready tiles by core progress and start token accumulation while later GEMM and return work continues. On the same A5, A8W8, EP8, top-8 and 16 experts/card, the authors measured 3.69–7.15% lower operator time at decode batch sizes 16–128 and 13.76–21.93% lower at prefill sizes 512–2,048 versus the August AscendC fused baseline. Fig. 10 still shows idle time at the tail. Fig. 9 supplies layer timings, without a model-quality or serving-latency comparison. [[4]](#ref-4)

**Interpretation.** Prototype readiness-driven scheduling inside the existing fusion boundary first. This comparison controls for fusion itself and identifies where the remaining gain can come from.

<a id="f006"></a>
### F006 · Keeping a GPU program resident can lose to an ordered multi-kernel baseline

**Fact · Oct 31, 2026.** Qiang et al. reconstructed ThunderKittens and VDCores with the original operator code on H100. Separate kernels using programmatic dependent launch reduced ThunderKittens decode-step latency by 5.7% and approximately matched VDCores when both paths enforced the required memory ordering. Their compute/communication study also shows that reserving SMs can add a GEMM wave. These are GPU reconstructions under specified dependency patterns. [[5]](#ref-5)

**Interpretation.** Compare equal operator implementations and equally strong ordering. A baseline that serializes every launch or omits ordering on only one side confounds the fusion result.

<a id="f007"></a>
### F007 · Generated decode MegaKernels produced a smaller gain inside the serving engine

**Fact · Sep 11, 2026.** ForgeMegakernel used per-SM work streams and independently computed intermediate states to check generated kernels. On one H100 80 GB, §5.2 reports 1.21× geometric-mean speedup against SGLang in the kernel experiment. In §5.3, the same serving stack on 200 ragged GSM8K prompts gave 1.11× geometric-mean speedup in latency per decoded token across the configurations reported there, with answer accuracy within 1.5 percentage points. The abstract counts 14 kernels; the serving-results text says 13. [[6]](#ref-6)

**Interpretation.** Keep the intermediate-state oracle and retain both timing boundaries. The positive serving result and F006 can coexist because the operators, baseline, and schedule differ.

<a id="f008"></a>
### F008 · The winning tile communication granularity can move in opposite directions

**Fact · Nov 9, 2026.** OverlapAdvisor tested 103 MoE shapes on four NVIDIA platforms. It checked measured candidates against serial references with dtype-specific error thresholds. Adding arrival counters and starting GEMM by token group made one DeepEP-v1 variant 1.099× faster at the median. Coarsening FlashMoE’s combine signals instead yielded 1.217× median operator speedup across 1,030 configurations on eight H800s. In serving replays, the average throughput advantage of selection over fixed MegaMoE was only 1.78%. [[7]](#ref-7)

**Interpretation.** Search both finer and coarser communication groups. Charge for each signal and verify the winning choice again in the runtime.

<a id="f009"></a>
### F009 · On TPU, balancing the two compute devices per chip changed the decode optimum

**Fact · Nov 13, 2026.** On eight TPUv7 chips, Liu et al. split active expert computation across the two TensorCore devices per chip. For an FP4, 256-expert, top-8 model at 32–512 decode tokens, this cut kernel-operation latency by up to 21.3% against their fused EP16 path. The separately reported 12–34.5% serving-throughput gain uses a Megablox baseline and includes other stack changes. Production quality checks passed according to the authors, who do not publish their detailed tolerances. [[8]](#ref-8)

**Interpretation.** Test imbalance by chip and by expert before increasing fusion scope. The TPU result motivates an Ascend experiment with skewed routing, without supplying an Ascend effect size.

<a id="f010"></a>
### F010 · A compiler can select a deliberate cut in a persistent schedule

**Fact · Oct 26, 2026.** Chatterjee et al. ranked candidate fusion boundaries on H100 NVL using service times, resource allocation, and when chunks become available to consumers. The frozen planner selected the measured winner in 13/13 held-out model/batch cases within its candidate pools. Additive scoring selected 11/13. In the Llama-1B case, a combined prefill/decode entry spilled registers; the specialized entries won. Absolute latency predictions for one three-kernel family were 6–22% high. [[9]](#ref-9)

**Interpretation.** A first planner can aim to rank a small set of fused and split candidates correctly. Evaluate ranking error separately from absolute-time error.

<a id="f011"></a>
### F011 · Shared-expert fusion requires equivalence of the activation parameters

**Fact · Oct 9 → Nov 10, 2026.** The vLLM Ascend W4A4 MXFP4 integration packs shared weights for the A5 MegaMoE path and checks that shared and routed experts use the same activation and parameters. The PR identifies a case in which an unclamped shared activation would acquire the routed expert’s clamp. It also documents an enum comparison that had prevented valid fusion. The merged code and tests establish dispatch behavior, without an isolated latency comparison. [[10]](#ref-10)

**Interpretation.** Make numerical equivalence a legality check before costing a fusion. Include a negative test in which the operation names match but the clamp parameters differ.

<a id="f012"></a>
### F012 · Fusion introduced a buffer contract with the serving scheduler

**Fact · Nov 30 → Dec 5, 2026.** A merged vLLM Ascend fix sizes the decode-node MegaMoE symmetric buffer from the scheduler’s token budget. The prior decode-shape estimate could allocate for 256 tokens while startup profiling submitted 8,192. The PR explains why ranks need compatible allocations and why falling back for a single forward is insufficient with the fused weight layout. The change includes a regression test. [[11]](#ref-11)

**Interpretation.** Carry buffer capacity, rank agreement, and startup/recompute shapes through compilation and runtime setup. A steady-state decode benchmark alone misses this failure.

<a id="f013"></a>
### F013 · A 64-NPU decode result gives a system baseline and exposes an attribution limit

**Fact · Nov 11 → Nov 25, 2026.** For Kimi-K3.1 Pro, vLLM Ascend compared DP64/TP1 with seven local tensor-parallel splits of size eight against DP8/TP8/DCP8, both EP64. At 512 concurrent requests the PR reports mean time per output token (TPOT) of 33.06 versus 41.83 ms; at 256, 26.14 versus 27.87 ms. These are four measured rounds after warmup on revision `78250fbe5`, with simulated KV, deterministic routing, and synthetic speculative acceptance. The authors explicitly leave real-KV accuracy and hardware validation at the final revision pending. [[12]](#ref-12)

**Interpretation.** Use it as a serving-level comparator for placement and overlap. The seven simultaneous changes and synthetic inputs preclude assigning the 21% reduction to one kernel.

<a id="f028"></a>
### F028 · Routing can choose the communication allocation and when workers change roles

**Fact · Sep 18 → Nov 20, 2026.** September Weave partitions whole SMs per layer and GPU after routing, pipelines chunks, and lets idle communication SMs take GEMM tiles. On 4× H100 SXM5, EP4, it reports 1.95× geometric-mean MoE-layer speedup over DeepEP plus DeepGEMM across 18 BF16 configurations (six model shapes, 2K/4K/8K ShareGPT-derived inputs, batch one). The 1.12× figure against that baseline combines measured SGLang attention/pre-MoE block time with kernel time. November Weave goes inside an SM or CU. It uses deduplicated pulls, scatter counts and per-expert token counts to choose a warp/wave allocation and a scatter path on device. Warps switch roles by phase, and local per-token arrival counters let reduction begin before all ranks finish. The November selector’s median runtime is 1.86–3.65 µs across the tested GPUs. The papers do not report a matched comparison between the September and November implementations. [[30]](#ref-30) [[31]](#ref-31)

**Counterevidence.** In November §IV-F on SM103, expert replication lowered reported max/mean imbalance from 1.37 to 1.27 across 24 workloads and increased Weave latency by 12.9% on average. Smaller expert tile occupancies and added weight loads contributed. Weave’s advantage over the original-routing MegaMoE fell from 1.274× (24/24 wins) to 1.128× with replication (17/24 wins). [[30]](#ref-30)

**Interpretation.** Add separate dispatch, compute and scatter load estimates to candidate scheduling, and cost tile padding and the handoff to communication workers. F008 changes signaling granularity itself, while Weave changes worker allocation and role timing. Both show workload dependence. Their experiments share two authors, and neither provides a basis for a universal signaling granularity. [[7]](#ref-7) [[30]](#ref-30)

<a id="f029"></a>
### F029 · Weave’s GPU layer gains narrow at the decode measurement boundary

**Fact · Nov 20, 2026.** On each platform, Weave compared 30 MoE-layer workloads (six model shapes × five token counts) using ShareGPT routing, random weights and activations, and median slowest-rank latency after warmup. At NVLink EP8 it reports 1.30× on 8× NVIDIA SM103 (148 SMs/GPU, FP8/NVFP4) and 1.24× on 8× SM90 (78 SMs/GPU, FP8) over DeepGEMM-MegaMoE, or 1.22× and 1.21× against the fastest baseline per workload. On two nodes with 16× AMD CDNA3 (80 CUs/GPU, xGMI within each node, ROCm 7.2, FP8, EP16), it reports 1.44× over the fastest verified RCCL+AITER path for each workload. The one-stage path failed an FP64 check on MiniMax-M3 and was included in 25 cells; the two-stage CK path used by vLLM covered 30. The AMD comparison includes replacing serialized dispatch, expert compute and combine with a fused pipeline. These are the ledger’s first AMD measurements. The paper names architectures and resource counts, with exact board SKUs unstated. Table V’s ablations use a separate denominator of 48 workloads per platform. [[30]](#ref-30)

**Fact.** November Table IV compares MegaMoE with Weave on SM90 using five fixed model configurations. It reports 1.08× geometric mean at decode (128 tokens, 4K context) and 1.01× at prefill (16K tokens). One prefill case rises from 9.31 to 9.36 ms. November §IV-C and September §5.3 supply no request-level serving TPOT percentiles, concurrency or queueing results. November gives no end-to-end comparison on AMD or SM103. Neither paper publishes a Weave reference-output tolerance, per-case error distribution, or model-quality check. November’s layer setup describes an FP64 check for excluding the one-stage AMD baseline. [[30]](#ref-30) [[31]](#ref-31)

**Interpretation.** November Weave’s 2.30× layer gain over five-kernel DeepEP/DeepGEMM Graph+PDL on SM103 and F006’s 5.7% decode-step improvement with separate launches are results for different schedules and dependencies. Weave changes the MoE operators and their overlap, while F006 preserves the decode operator code and controls ordering. The Weave test leaves the equally ordered, matched-operator split comparison open. Its fixed-shape decode result also leaves the serving question raised by F008’s small throughput gain open. [[5]](#ref-5) [[7]](#ref-7) [[30]](#ref-30)

## Priority one · AI-generated kernels and agentic compilation

<a id="f014"></a>
### F014 · Gating replacements at model level changes the apparent value of kernel search

**Fact · Sep 24 → Nov 19, 2026.** KernelOPT v3 inspects Inductor dispatches, including external library calls, and tests candidate replacements for numerical agreement and a model-level speed threshold. Across all 250 KernelBench tasks on H200, the authors report geometric means over torch.compile of 1.40× for single operators, 1.15× for composite operators, and 1.07× for model tasks. Only 11 of 50 model tasks exceeded the 1.03× threshold. Some gains used algebraic simplification or changed arithmetic precision within the tested tolerances. [[13]](#ref-13)

**Interpretation.** Optimize dispatches on the measured critical path. Score all requested workloads, including fallbacks, and preserve the original precision policy when comparing with production.

<a id="f015"></a>
### F015 · An Ascend agent delivered deployable operators, with a measurable public/hidden gap

**Fact · Oct 22, 2026.** CAKE builds, installs, and evaluates generated operators. On Ascend 950PR its team reports 1,060/1,060 standard cases and 4,167/4,240 hidden cases passing across 53 CANN-Bench v1.1 operators. The score combines multiple criteria. Its shared knowledge system can promote CI-derived lessons with provenance and review, but §6.2 reports the combined workflow and retrieval records. The separate EngramGateFusion and router examples use 910-series parts. [[14]](#ref-14)

**Interpretation.** Use packaging and hidden-case acceptance as deliverables. These results justify testing the complete agent workflow on 950PR; they leave the isolated benefit of its knowledge updates unresolved.

<a id="f016"></a>
### F016 · CANN Bench 2 encodes chip differences directly into the evaluation denominator

**Fact · Nov 29, 2026.** The season-2 specification assigns 20 public and 80 hidden cases per operator. The 950PR/DT tracks cover 60 operators, the 910C track 58. Cross-platform fallback for missing metadata is prohibited. Performance uses per-case analytical hardware anchors. The authors explicitly say final-set NPU remeasurement of the anchors remains outstanding. CAKE’s earlier result used season 1 and shares authors with this benchmark team. [[15]](#ref-15) [[14]](#ref-14)

**Interpretation.** Use the new cases for coverage and adversarial shapes. Calibrate speed against a measured implementation on the actual device before promoting an optimization. A benchmark score is insufficient evidence of proximity to a measured hardware limit.

<a id="f017"></a>
### F017 · Optimizing existing Ascend kernels gives a different budget curve than generating from scratch

**Fact · Nov 8 → Nov 20, 2026.** AscendGYM defines 48 kernels with workload-derived shapes and dtypes and scores each candidate against the measured initial Ascend C implementation on 910C. It tracks speedup and tokens spent reaching each improvement. In the reported first batch of 17 tasks, roughly 70% of combinations achieved a geometric-mean speedup below 1.2×. The harness allows up to 80 candidate evaluations per task, including failures. The result is kernel-level and depends on the initial implementations. [[16]](#ref-16)

**Interpretation.** For an Ascend 950 pilot, budget device trials and model tokens separately. Record the first correct result and the first improvement over the best available implementation.

<a id="f018"></a>
### F018 · A passing numerical check can conceal an invalid generated kernel

**Fact · Dec 4, 2026.** Ibn Ziad et al. applied independent dynamic checks to kernels admitted by benchmark evaluators. Across eight models, 170 of 2,876 admitted CUDA kernels had a confirmed memory or thread-safety violation (5.9%). Some issues appeared only on other legal inputs. The primary study used Blackwell Ultra hardware and reports separate H100 replication work. These rates apply to the sampled CUDA kernels. [[17]](#ref-17)

**Interpretation.** For generated Ascend candidates add independent bounds and synchronization checks, tails, and repeated execution before timing. The CUDA rate is evidence for an evaluation gap, not an estimate of Ascend defect prevalence.

<a id="f019"></a>
### F019 · Expert knowledge helped more candidates survive compilation before tuning began

**Fact · Oct 20, 2026.** AscendEvolve compared search with and without its external knowledge base. In the Level 3 ablation, build coverage fell from 100% to 61.9% when the knowledge base was removed, and performance-case coverage from 48.3% to 17.9%. Build coverage is per operator; performance coverage is per case. The evaluation uses public CANN-Bench inputs and replaces the published performance anchor with measured torch_npu latency. The composite scores cannot be compared directly with CAKE’s. [[18]](#ref-18) [[14]](#ref-14)

**Interpretation.** Invest first in device-specific legality rules and diagnostics. Isolate their effect on the number of viable candidates before crediting search with faster code generation.

## Priority one · Recursive self-improvement (RSI)

<a id="f020"></a>
### F020 · Using a generated kernel as the next reference can improve that same kernel

**Fact · Oct 30 → Nov 3, 2026.** ForgeKernel seals a validated implementation, then lets the next run plan against its measured performance. From reference-free starting implementations it reports further gains of 9.5% for GDN prefill forward and 5.0% for GQA attention forward. Table 2 distinguishes directly measured final results from cumulative gains estimated by multiplying round speedups. The study also reports separate public-case 910C results. ForgeKernel and ForgeMegakernel have overlapping authors. [[19]](#ref-19) [[6]](#ref-6)

**Interpretation.** This is evidence for iterative kernel refinement. To test whether the optimizer itself improved, freeze the learned strategy and run it on unseen operator families with an unchanged budget.

<a id="f021"></a>
### F021 · Transferring a distilled optimization rule can make another implementation worse

**Fact · Oct 4, 2026.** MetaKernelBench paired 74 problems written in CuTe DSL and TIRx. The same model retried the target DSL with the source attempt’s natural-language skill, under matched limits of 40 minutes and ten submissions per attempt, with B200 verification on fresh inputs. Across six models and both transfer directions, aggregate lift ranged from −19% to +29%; regressions occurred on 16–45% of problems in every model/direction. The transfer task retains the same mathematical problem. [[20]](#ref-20)

**Interpretation.** Give learned rules an applicability condition and a rollback test. Cross-DSL transfer on a known problem is a weaker test than success on an unseen workload or new silicon.

<a id="f022"></a>
### F022 · A real ASIC search loop had to revise how it accepted improvements

**Fact · Oct 28, 2026.** On FuriosaAI RNGD, Chun’s team initially used compiler-predicted schedule length to decide which Gemma decode kernels reached the device. Four QKV candidates predicted to gain 6.7–14% gained at most 2.7% in hardware. The team moved toward repeated paired measurements against the incumbent, rechecking after toolchain changes. The campaign covered three kernels in one 12-day run. The author reports noise and explicitly lacks a no-onboarding ablation. [[21]](#ref-21)

**Interpretation.** This illustrates a change to the optimization procedure grounded in device evidence. It leaves open whether an autonomous rule update generalizes. Measure variance and reserve device trials to reject attractive predictions.

<a id="f023"></a>
### F023 · A controlled harness-revision experiment supplies a design for testing RSI

**Fact · Nov 6 → Nov 14, 2026.** BOXBOX lets an agent revise and reload parts of its own harness during a task. On 50 held-out PerfRace software tasks, three runs per task and method, it reports 1.70× aggregate best correct speedup at four hours against 1.54× for the strongest comparator. Revision time consumes the same clock. Offline harness evolution underperformed the frozen harness in this study. The tasks concern software performance and provide no Ascend compiler measurement. [[22]](#ref-22)

**Interpretation.** Adjacent methodological evidence. Reuse the frozen-harness control, fixed wall clock, and independent correctness evaluator on Ascend. A result on general software does not establish recursive improvement of an ASIC compiler.

## Priority two · Unified IR across frontends and hardware generations

<a id="f024"></a>
### F024 · Several frontends converged at register tiling, with large performance differences upstream

**Fact · Dec 2, 2026.** Golin et al. lowered Helion, Triton, cuTile and Lighthouse into a shared MLIR register-tiled form for Intel AMX. Across 24 BF16 GEMM-based KernelBench L2 tasks on a 64-core Xeon 8592+, the best DSL path reached 1.54× the geometric-mean performance of Inductor. Lighthouse and Helion shared the passes from register tiling onward yet differed by 2.8×. The authors identify upstream tiling and buffering as possible causes; this was a one-microarchitecture experiment. [[23]](#ref-23)

**Interpretation.** Share the tile contract while preserving frontend layout, fusion and buffer choices. Compare two frontends on the same backend before extending that contract across hardware generations.

<a id="f025"></a>
### F025 · A shared graph IR worked across frameworks while custom calls remained target-specific

**Fact · Nov 25, 2026.** Libtt accepts StableHLO through PJRT and lowers to Tenstorrent TTIR/TTNN. SGLang-TorchTPU ran without source changes, while SGLang-JAX needed target-specific attention and other custom calls. Table 13 reports 26,110 passes, 1,663 failures and 6,737 skips for JAX 0.11.2 on one chip, with some facilities excluded. The authors document dynamic-shape and TPU-specific limitations. This is a graph-level compatibility result. [[24]](#ref-24)

**Interpretation.** Use shared graph semantics for framework integration and an explicit interface for custom kernels. Evaluate coverage with failures and skips visible. This evidence does not establish portability of a low-level tile schedule.

<a id="f026"></a>
### F026 · Ascend’s target catalogue distinguishes unknown capability from unsupported capability

**Fact · Dec 4, 2026.** An AscendNPU-IR change shares C310 MMAD capability rows with the internal target dav-920r1, while allowing target-specific additions. A request missing from complete C220/C310 tables is unsupported; a miss for partially catalogued 920R1 remains unknown. The change removes an overly permissive match and includes capability tests. The evidence is the implementation diff, without device performance measurements or a public SKU mapping for 920R1. [[25]](#ref-25)

**Interpretation.** Represent target support explicitly in the IR lowering interface. A future target can inherit known cases without silently accepting every shape or prematurely rejecting a valid one.

<a id="f027"></a>
### F027 · Splitting a mixed-core kernel requires preserving the scope of its barriers

**Fact · Dec 4, 2026.** AscendNPU-IR’s SplitMixKernel fix examines a PIPE_ALL barrier inside control flow before filtering operations into Cube and Vector clones. If all core-typed siblings belong to the discarded side, it drops the barrier from that clone. Mixed or ambiguous blocks retain the existing handling. The patch documents a Cube pipe drain that survived after the Vector work it protected had vanished. The diff supports the transformation rule; it supplies no measured speedup. [[26]](#ref-26)

**Interpretation.** Make synchronization scope survive frontend lowering. Test both a barrier that disappears and one that must remain. This is a concrete IR requirement for the MegaKernel prototype.

## Open leads, exclusions and gaps

### Discovery checkpoint · 2026-12-09 arXiv pass

**Stage:** Discovery · **model:** `gpt-6-luna` · **requested effort:** high. Search covered arXiv work on persistent/MegaKernel inference and compute–communication scheduling, with GPU/AMD/TPU comparisons. Ascend Ecosystem work was excluded. **12 exact search queries** were run; 15 unique arXiv IDs returned across results were deduplicated and screened. Three new, in-window, adjacent candidates surfaced; prioritize the first for filtering. It is closely related by authors and topic to the September Weave paper, so do not count the two as independent evidence.

| Candidate | First public date | Discovery relevance | Filtering |
|---|---|---|---|
| [Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels (2611.27765)](https://arxiv.org/abs/2611.27765) | 2026-11-20 (v1) | New warp-level spatial and temporal runtime scheduling, selected per GPU from routing statistics; abstract compares NVIDIA SM90/SM103 and AMD CDNA3. Strongest addition for filtering and potential prototype relevance. | **Keep** for analysis: first in-window fine-grained warp-level continuation; version-pinned primary record reports per-GPU launch-time schedule selection and multi-platform results. Same origin as Sept Weave below. |
| [Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap (2609.21483)](https://arxiv.org/abs/2609.21483) | 2026-09-18 (v1; inspected current v3, 2026-09-25) | Earlier same-group work on routing-dependent SM partitioning and temporal scheduling; useful prior version/history for distinguishing what the November paper adds. | **Keep** as the linked predecessor. Same lead authors and overlapping team. The September v1 already includes the five baseline comparisons checked in v3. [[31]](#ref-31) |
| [Partition-Aware Scheduling for Mobile Heterogeneous Inference Co-Execution (2609.14213)](https://arxiv.org/abs/2609.14213) | 2026-09-13 (v1) | Joint device placement, operator partitioning and DAG order for CPU/GPU inference; adjacent scheduling work, but not a persistent kernel and limited to static-shape mobile workloads. | **Defer**: dated primary paper establishes a joint static-DAG mobile CPU/GPU scheduler, but its platform and workload scope are remote from heterogeneous accelerator MegaKernels; revisit only if broad DAG co-scheduling comparisons are needed. |

**Screened out:** 2609.08682 first appeared 2026-09-08, before the window; 2609.04244 first appeared 2026-08-19. **Duplicate** existing source records: [2611.00495](#ref-5), [2609.12379](#ref-6), [2611.11857](#ref-7), [2611.17857](#ref-8), and [2610.35336](#ref-9); no new record is created for these. Remaining hits were outside the window or addressed training, pruning, communication surveys, or different workloads. This is targeted search coverage, not an exhaustive arXiv census.

### Filtering checkpoint · 2026-12-09 arXiv pass

**Stage:** Filtering · **model:** `gpt-6-luna` · **requested effort:** high. Runtime metadata verified by parent for this stage. Checked version-pinned arXiv primary records for the three new leads only; existing source records were treated as duplicates without rechecking. The November Weave paper is the sole new candidate shortlisted for claim analysis; its September predecessor is context from the same origin, not independent evidence.

| Shortlist | Primary-record check |
|---|---|
| Keep: [Weave v1, 2611.27765](https://arxiv.org/abs/2611.27765v1) | Submitted 2026-11-20. Abstract establishes runtime-routing-driven SM/warp spatial allocation, temporal warp-role changes, and joint per-GPU launch-time selection. Reported speedups are author claims; verify experimental details in analysis. |
| Same-origin predecessor: [Weave v1, 2609.21483](https://arxiv.org/abs/2609.21483v1), current v3 | Submitted 2026-09-18, with v3 dated 2026-09-25. The first version already reports the five baselines in §§5.1–5.3. The papers share 16 authors. [[30]](#ref-30) [[31]](#ref-31) |
| Defer: [Partition-Aware Scheduling v1, 2609.14213](https://arxiv.org/abs/2609.14213v1) | Submitted 2026-09-13. Static-shape mobile inference DAG scheduler for mobile GPU/CPU clusters; adjacent co-scheduling comparison but does not establish MegaKernel or accelerator communication scheduling. |

**Exact query log (12):**

1. `site:arxiv.org/abs 2026 megakernel inference persistent kernel scheduling GPU communication overlap October November December 2026`
2. `site:arxiv.org/abs 2026 inference MegaKernel MoE TPU GPU kernel fusion persistent decoding scheduling arXiv`
3. `site:arxiv.org/abs 2026 persistent inference kernel communication scheduling AMD MI300 ROCm December November`
4. `site:arxiv.org/abs 2026 compute communication overlap scheduler inference kernel TPU Trainium arXiv`
5. `site:arxiv.org/abs/2026 "megakernel" inference December 2026 MoE compiler`
6. `site:arxiv.org/abs/2026 "persistent megakernel" GPU scheduling inference November 2026`
7. `site:arxiv.org/abs/2026 "compute-communication" overlap MoE kernel scheduling November 2026 GPU`
8. `site:arxiv.org/abs/2026 AMD CDNA3 RCCL AITER megakernel inference MoE November`
9. `site:arxiv.org/abs/2026 AMD "megakernel" inference MoE CDNA3`
10. `site:arxiv.org/abs/2026 Trainium inference persistent kernel scheduling fused kernel arXiv LLM`
11. `site:arxiv.org/abs/2026 TPU megakernel compiler inference persistent kernel scheduling MoE`
12. `site:arxiv.org/abs/2026 compiler "Cube" "Vector" inference kernel scheduling MegaKernel`

### Analysis checkpoint · 2026-12-09 arXiv pass

**Stage:** Analysis · **verified model:** `gpt-6.2-sol` · **requested effort:** medium. Parent verified model and effort against runtime metadata. Inspected both version-pinned Weave full texts and the September v1 evaluation. Promoted F028–F029 from one Weave evidence origin and checked the relevant comparisons in F006/F008. A targeted title/author search located no earlier primary Weave artifact or implementation release. Both papers describe a planned release. Open questions include output validation, extreme routing skew beyond the reported traces and replication case, matched split/fused timing, real-serving tail latency and transfer to non-GPU accelerators. [[5]](#ref-5) [[7]](#ref-7) [[30]](#ref-30) [[31]](#ref-31)

- **Timing on 950.** No inspected artifact compares a compiler-generated four-resource schedule with both a tuned hand-fused kernel and a tuned split implementation under identical real requests, KV state, routing, numerical tolerances and p95/p99 TPOT. TileMoE provides a layer experiment, and the Kimi PR gives a different, bundled decode comparison. [[4]](#ref-4) [[12]](#ref-12)
- **Estimator calibration.** The 950 kernel analyses identify scalar, Vector and transfer dependencies. There is no independent estimate here for scalar signaling cost across shapes or for the crossover between preserving a Vector core for communication and using it for the producer. [[2]](#ref-2) [[3]](#ref-3)
- **RSI on ASICs.** The inspected studies do not establish that an autonomously modified compiler policy beats a frozen policy over successive rounds on unseen Ascend families at equal total cost. AscendAgent is a relevant OpenReview lead. Its primary record could not be retrieved through the endpoints checked, so its reported gains are excluded. [[14]](#ref-14) [[19]](#ref-19) [[20]](#ref-20) [[21]](#ref-21) [[22]](#ref-22) [[29]](#ref-29)
- **Historical controls.** mKernel’s September preprint has a May engineering publication. DeepSeek described fine-grained expert parallelism before this window. These support the background only. F001 concerns the September public 950DT implementation and its specific measurements. [[1]](#ref-1) [[27]](#ref-27) [[28]](#ref-28)
- **Breadth.** This was a targeted search. Conference roundups and news served as discovery leads. Coverage is strongest for public Ascend, NVIDIA and TPU artifacts, with selected CPU and Tenstorrent comparisons. Private CANN passes, production traces, full LLVM/Triton change histories, energy measurements, and next-generation Ascend silicon did not receive equivalent coverage. The detailed low-level evidence on Ascend is disproportionately from its own ecosystem. Subsequent runs should look for independent 950 deployments and measurements that falsify the proposed scheduling policy.

## Sources

<a id="ref-1"></a>[1] DeepSeek. [DeepGEMM-Ascend initial release, performance tables](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/8491bbb4b8c02a094a2318965f50c70438a3e73c/README.md#megamoe). 2026-09-30. Ascend 950DT, “Performance” and “MegaMoE”.

<a id="ref-2"></a>[2] DeepSeek. [Technical deep dive into the Ascend 950 FlashMLA implementation](https://github.com/deepseek-ai/FlashMLA/blob/2e5429fc5653bab6e081f09477126f731882a6a9/docs/20260930-ascend-prefill-deep-dive.md). 2026-09-30. “Can We Use 1C1V?”, “Pipeline Schedule” and “Optimization Techniques”.

<a id="ref-3"></a>[3] DeepSeek. [DeepEP-Ascend initial public release](https://github.com/deepseek-ai/DeepEP-Ascend/blob/3b25377d04b24fc6154698ded78a2bcb2c59afff/README.md#performance). 2026-09-29. “Performance” and “Recommended HDK and firmware”.

<a id="ref-4"></a>[4] Yuan Zhang et al. [TileMoE workshop paper](https://visaworkshop.github.io/2026/papers/VISA2026-04-P067-Zhang.pdf). [VISA workshop](https://visaworkshop.github.io/2026/), 2026-10-31. [Paper archived November 11](https://github.com/visaworkshop/visaworkshop.github.io/commit/04e30fb5083d8364095dab5020e92c96368a440c). §§IV–V, Figs. 9–10.

<a id="ref-5"></a>[5] Xinwei Qiang et al.. [Understanding GPU Megakernels: Why Residency Can Mislead](https://arxiv.org/html/2611.00495v1). [Submission history](https://arxiv.org/abs/2611.00495). 2026-10-31. §§3–6.

<a id="ref-6"></a>[6] Leshan Li et al.. [ForgeMegakernel](https://arxiv.org/html/2609.12379v1). [Submission history](https://arxiv.org/abs/2609.12379). 2026-09-11. §§4–6, Fig. 3 and Table 2.

<a id="ref-7"></a>[7] Chutong Ding et al.. [OverlapAdvisor](https://arxiv.org/html/2611.11857v1). [Submission history](https://arxiv.org/abs/2611.11857). 2026-11-09. §§6.1–6.5, Figs. 9–12.

<a id="ref-8"></a>[8] Rupeng Liu et al.. [Fuse-All MoE Inference Kernel with Load Balancing on TPUs](https://arxiv.org/html/2611.17857v1). [Submission history](https://arxiv.org/abs/2611.17857). 2026-11-13. §§2.4, 3.4 and 5.

<a id="ref-9"></a>[9] Aditya Chatterjee et al.. [One Megakernel is Not Enough](https://arxiv.org/html/2610.35336v1). [Submission history](https://arxiv.org/abs/2610.35336). 2026-10-26. §§V–VI, Fig. 4.

<a id="ref-10"></a>[10] vLLM Ascend. [A5 shared-expert fusion for W4A4 MXFP4 (#18053)](https://github.com/vllm-project/vllm-ascend/pull/18053). Opened 2026-10-09, merged 2026-11-10. [Merged implementation](https://github.com/vllm-project/vllm-ascend/blob/e4d533d33211f0696bcdf65eda47245d52e428c5/vllm_ascend/ops/fused_moe/shared_experts.py).

<a id="ref-11"></a>[11] vLLM Ascend. [Size the MegaMoe symmetric buffer by the scheduler budget (#23903)](https://github.com/vllm-project/vllm-ascend/pull/23903). Opened 2026-11-30, merged 2026-12-05. [Merged implementation](https://github.com/vllm-project/vllm-ascend/blob/3a8309a2691f27bf01ab5bd04ba61b2c510ff32c/vllm_ascend/ascend_forward_context.py).

<a id="ref-12"></a>[12] vLLM Ascend. [Kimi fine-grained projection and shared-expert TP (#21624)](https://github.com/vllm-project/vllm-ascend/pull/21624). Opened 2026-11-11, merged 2026-11-25. [Merged implementation](https://github.com/vllm-project/vllm-ascend/blob/d0c15b011d51290968eac3aded5417f80c239662/tests/ut/ops/test_shared_expert_finegrained_tp.py).

<a id="ref-13"></a>[13] Aheli Poddar et al.. [KernelOPT](https://arxiv.org/html/2609.30059v3). [Submission history](https://arxiv.org/abs/2609.30059). v1 2026-09-24, v3 2026-11-19. §§4.4 and 6.1–6.5.

<a id="ref-14"></a>[14] Deng Pan et al.. [CANNBot-CAKE](https://arxiv.org/html/2610.31034v1). [Submission history](https://arxiv.org/abs/2610.31034). 2026-10-22. §§5–7.

<a id="ref-15"></a>[15] Jiasheng Li et al.. [CANN Bench 2](https://arxiv.org/html/2612.04382v1). [Submission history](https://arxiv.org/abs/2612.04382). 2026-11-29. §§2.3–2.5, 3.2–3.4 and 5.

<a id="ref-16"></a>[16] SLAI AI Training Platform Team. [AscendGYM](https://arxiv.org/html/2611.17621v2). [Submission history](https://arxiv.org/abs/2611.17621). v1 2026-11-13, v2 2026-11-20. §§3.1–3.4 and 4.2, Appendix D. [Initial 17-task repository snapshot, November 8](https://github.com/SLAI-AITP/AscendGYM/blob/4ae603e71488433348f375591814b86e3e73aebb/README.md).

<a id="ref-17"></a>[17] Mohamed Tarek Ibn Ziad et al.. [Correct but Unsafe](https://arxiv.org/html/2612.06798v1). [Submission history](https://arxiv.org/abs/2612.06798). 2026-12-04. §§III–IV, Figs. 2–3.

<a id="ref-18"></a>[18] Xi Chen et al.. [Beyond Experience: Knowledge-Guided Evolution for NPU Kernel Generation](https://arxiv.org/html/2610.27588v1). [Submission history](https://arxiv.org/abs/2610.27588). 2026-10-20. §§4.1 and 4.4–4.5.

<a id="ref-19"></a>[19] Yaojian Chen et al.. [ForgeKernel](https://arxiv.org/html/2611.04998v1). [Submission history](https://arxiv.org/abs/2611.04998). 2026-11-03. §§3.4–3.5 and 4.3–4.4, Table 2. [Initial release describing the reference-update loop, October 30](https://github.com/OpenBMB/ForgeKernel/blob/c376ec9d575ce70a3bf9e6e99e38cf4aedc50e36/README.md).

<a id="ref-20"></a>[20] Xueyi Chen et al.. [MetaKernelBench](https://arxiv.org/html/2610.05014v1). [Submission history](https://arxiv.org/abs/2610.05014). 2026-10-04. §§2.2, 3.2 and 4.1–4.4.

<a id="ref-21"></a>[21] Byonggon Chun. [A Case Study of a Multi-Agent Kernel-Optimization Loop That Learns a New AI Accelerator](https://arxiv.org/html/2610.38329v1). [Submission history](https://arxiv.org/abs/2610.38329). 2026-10-28. §§III, VI–IX.

<a id="ref-22"></a>[22] Yuhao Tan et al.. [BOXBOX](https://arxiv.org/html/2611.09218v3). [Submission history](https://arxiv.org/abs/2611.09218). v1 2026-11-06, v3 2026-11-14. §§4–5, Fig. 1.

<a id="ref-23"></a>[23] Renato Golin et al.. [Bridging Tiled Domain-Specific Languages to CPU Matrix Accelerator via MLIR Nano-Kernels](https://arxiv.org/html/2612.04467v1). [Submission history](https://arxiv.org/abs/2612.04467). 2026-12-02. §§4–6, Tables 2–3.

<a id="ref-24"></a>[24] Philipp Moritz and Sarah Dong. [Libtt, v1](https://arxiv.org/pdf/2611.34273v1). [Submission history](https://arxiv.org/abs/2611.34273). 2026-11-25. Fig. 1 and §11, Table 13 (tests dated November 22).

<a id="ref-25"></a>[25] AscendNPU-IR. [Target catalogue for MMAD on C220, C310 and 920R1](https://github.com/Ascend/AscendNPU-IR/commit/78e190b31e1421b8f995d3017288ad44ec47afbb). 2026-12-04. Commit rationale, implementation diff and regression coverage.

<a id="ref-26"></a>[26] AscendNPU-IR. [SplitMixKernel barrier placement](https://github.com/Ascend/AscendNPU-IR/commit/f03e337a4de602f6cbda78f0918753605a4d5ef3). 2026-12-04. Commit rationale, implementation diff and regression coverage.

<a id="ref-27"></a>[27] Ziming Mao and the UCCL team. [mKernel engineering article](https://uccl-project.github.io/posts/mkernel/), 2026-05-25. [September preprint](https://arxiv.org/abs/2609.13585v1), 2026-09-11. Earlier public description of the same system.

<a id="ref-28"></a>[28] DeepSeek-AI. [DeepSeek-V4 technical report, v1](https://arxiv.org/abs/2606.19348v1), submitted 2026-04-26. §3.2, fine-grained expert parallelism on GPU and NPU. Background.

<a id="ref-29"></a>[29] OpenReview. [AscendAgent submission record](https://openreview.net/forum?id=gtuspdBfQo). Original unavailable through the public endpoints checked on 2026-12-08. Unverified lead.

<a id="ref-30"></a>[30] Ziyu Huang et al. [Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels](https://arxiv.org/html/2611.27765v1). [Submission history](https://arxiv.org/abs/2611.27765). v1 submitted 2026-11-20. §§II-B, III-A–III-D, IV-A–IV-F and V, Tables I and III–V, Figs. 3 and 7–9.

<a id="ref-31"></a>[31] Ziyu Huang et al. [Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap](https://arxiv.org/html/2609.21483v3). [Submission history](https://arxiv.org/abs/2609.21483). [v1](https://arxiv.org/html/2609.21483v1) submitted 2026-09-18, v3 dated 2026-09-25. §§1, 3–4 and 5.1–5.6, Table 1 and Fig. 10.
