# AI compiler trends — research report

## December 9 arXiv update · Scheduling heterogeneous MegaKernels

**Decision for Ascend 950.** Prototype routing-aware scheduling for one expert-parallel mixture-of-experts (MoE) layer. Let the compiler generate a small set of schedules and let the runtime choose after routing reveals how many tokens each expert will receive. Compare the cost of making that choice with the latency it saves. This update covers industry and academic work first published September 10–December 8, 2026. Ascend is the target for the proposed experiment. The new evidence comes exclusively from outside its ecosystem. [F028](FINDINGS.md#f028) · [F029](FINDINGS.md#f029) [[30]](#ref-30) [[31]](#ref-31)

**Fact · Better routing balance can make a layer slower.** September Weave divided GPU streaming multiprocessors between communication and computation. November Weave used routing counts to allocate warps within a multiprocessor and change their roles as work became ready. Its on-device selector took a median 1.86–3.65 µs across tested GPUs. On SM103, replicating experts with the expert load balancer (EPLB) reduced the maximum-to-mean load ratio from 1.37 to 1.27, yet increased Weave latency by 12.9% on average across 24 workloads. Smaller expert tile occupancies and extra weight loads contributed. The two Weave papers describe one research effort. Weave and OverlapAdvisor also share two authors. [F028](FINDINGS.md#f028) · [F008](FINDINGS.md#f008) [[7]](#ref-7) [[30]](#ref-30) [[31]](#ref-31)

**Fact · Layer gains narrowed at model level.** Across 30 workloads per platform, November Weave reported 1.30× and 1.24× layer speedups over fused MegaMoE on NVIDIA SM103 and SM90 respectively. On 16 AMD CDNA3 GPUs, the 1.44× gain used the fastest verified RCCL+AITER baseline for each workload. That baseline serialized dispatch, expert compute and combine, so the comparison includes the benefit of overlapping those stages. Across five fixed SM90 model configurations, decode gained 1.08× and prefill 1.01×. Request-level latency under serving load and Weave’s numerical error against a reference remain unverified. [F029](FINDINGS.md#f029) [[30]](#ref-30)

**Hypothesis to test.** On 950, routing counts plus estimated tile occupancy, communication and weight traffic can help the runtime choose when Cube and Vector should start ready tiles and how much communication to overlap. Compare against both a fixed fused schedule and separate kernels with matched operators and ordering. Use identical requests, routing and weights. Check reference outputs and p95/p99 time per output token under concurrency before adopting the selector. [F006](FINDINGS.md#f006) · [F028](FINDINGS.md#f028) · [F029](FINDINGS.md#f029) [[5]](#ref-5) [[30]](#ref-30)

*Synthesis checkpoint · 2026-12-09. Runtime-verified model `gpt-6.2-astra`, requested effort high.*

## December 8 report · Historical scope

The following sections preserve the earlier charter’s conclusions, including Ascend ecosystem evidence and the research directions now deferred.

**Decision for Ascend 950:** Prototype a scheduler that can choose between a tuned sequence of kernels, an existing fused kernel, and a readiness-driven fused schedule. Start with one expert-parallel mixture-of-experts (MoE) layer. It has a public 950DT implementation, a second A5 implementation evaluated against a fused baseline, and concrete serving constraints. These make the first experiment both feasible and falsifiable. [[1]](#ref-1) [[4]](#ref-4) [[10]](#ref-10) [[11]](#ref-11)

**Scope.** September 10–December 8, 2026. The [evidence ledger](FINDINGS.md) contains 26 domain findings and one adjacent study of research methodology. Performance figures below are author-reported. The review inspected primary papers, implementation changes and tests. It did not run accelerator benchmarks.

## Executive summary

| Priority | Conclusion | Strategic implication |
|---|---|---|
| Zero · MegaKernels | The clearest Ascend evidence supports choosing a schedule *within* a fused layer. TileMoE reduced A5 decode-layer time by 3.69–7.15% against an already-fused implementation. On H100, a controlled separate-kernel reconstruction could match or beat persistent execution. [F005–F006](FINDINGS.md#f005) [[4]](#ref-4) [[5]](#ref-5) | Put fused and split candidates in the same search space. Judge the final choice on time per output token (TPOT) under real serving load. |
| First · Generated kernels | Independent studies on 950PR, 910C and H200 make different weaknesses visible: hidden-case failures, modest gains over existing kernels, and kernel wins that shrink at model level. [F014](FINDINGS.md#f014) · [F015](FINDINGS.md#f015) · [F017](FINDINGS.md#f017) [[13]](#ref-13) [[14]](#ref-14) [[16]](#ref-16) | Invest in a correctness and performance evaluator before scaling the agent’s search budget. |
| First · Recursive self-improvement | Iterating a kernel can improve that kernel. Transfer of the learned rules is mixed. The controlled example of an agent revising its own harness covers general software. [F020–F023](FINDINGS.md#f020) [[19]](#ref-19) [[20]](#ref-20) [[21]](#ref-21) [[22]](#ref-22) | Fund a controlled trial on unseen Ascend workloads. Broader investment depends on a repeatable advantage over a frozen optimizer at equal cost. |
| Second · Unified IR | Shared graph and tile representations can carry work from several frontends. Lowering still needs target-specific legality and synchronization rules. [F024–F027](FINDINGS.md#f024) [[23]](#ref-23) [[24]](#ref-24) [[25]](#ref-25) [[26]](#ref-26) | Prototype a small common tile interface with explicit target capabilities. Test frontend equivalence and backend legality separately. |

## Three emerging trends

### 1. Fusion is becoming a choice about work readiness and shared resources

**Fact.** Huawei’s TileMoE reassigned ready tiles and allowed accumulation to begin before all results returned. A separate GPU group found that finer signaling helped one dispatch/GEMM implementation, while batching signals improved another combine stage. A TPU team improved small-batch decode by sharing active experts across the two compute devices on a chip. These are independent implementations of related scheduling choices. Their percentages have different denominators. [F005](FINDINGS.md#f005) · [F008](FINDINGS.md#f008) · [F009](FINDINGS.md#f009) [[4]](#ref-4) [[7]](#ref-7) [[8]](#ref-8)

**Counterevidence.** In ForgeMegakernel, generated kernels improved latency per decoded token by a geometric mean of 1.11× inside SGLang on H100. Qiang et al. held operator code and memory ordering constant and found that separate dependent launches reduced one persistent implementation’s decode-step latency by 5.7%. A third team found a prefill/decode split that avoided register spills. A single persistent program, a good fusion boundary, and a faster fitted schedule are three distinct claims. [F006](FINDINGS.md#f006) · [F007](FINDINGS.md#f007) · [F010](FINDINGS.md#f010) [[5]](#ref-5) [[6]](#ref-6) [[9]](#ref-9)

**Interpretation for 950.** A second Vector core looks available until outstanding copy requests, dequantization and FixPipe traffic are charged to it. A rescale decision may pass from a Vector function through the scalar core before Cube can proceed. Across ranks, omitting a delayed communication epilogue changes what the reported bandwidth measures. Represent these resource and completion dependencies explicitly. [F002](FINDINGS.md#f002) · [F003](FINDINGS.md#f003) · [F004](FINDINGS.md#f004) [[2]](#ref-2) [[3]](#ref-3)

**First experiment.** On one named 950 SKU and CANN/firmware version, run a tuned split implementation, the available fused EP8 baseline, and a readiness-driven variant. Use identical weights, precision, routing, graph mode and completion semantics. Compare balanced and skewed routing at small decode sizes and larger prefill sizes. Validate per-token outputs, tails and collective completion against a reference. Measure the slowest rank, scalar waits, Cube/Vector idle intervals, communication epilogues and peak memory. Then measure median and p95/p99 TPOT on identical real requests, alongside prefill time and throughput. Keep the split path wherever it wins. Progress to broader fusion only if the serving gain survives repeated runs within the numerical contract.

The most relevant 64-NPU Kimi result illustrates why this second stage matters. At 512 concurrent requests, mean TPOT was 33.06 versus 41.83 ms, but parallel placements changed together and the experiment used simulated KV, enforced routing, and synthetic acceptance. Separately, merged vLLM fixes show that an activation mismatch can invalidate fusion and the wrong symmetric-buffer size can prevent server startup. [F011](FINDINGS.md#f011) · [F012](FINDINGS.md#f012) · [F013](FINDINGS.md#f013) [[10]](#ref-10) [[11]](#ref-11) [[12]](#ref-12)

### 2. Kernel agents are being evaluated against harder deployment criteria

**Fact.** CAKE reported all 1,060 public cases passing on 950PR, with 73 failures among 4,240 hidden cases. The independent AscendGYM team benchmarked improvements over existing implementations on 910C. Its reported comparison covers 17 of the suite’s 48 tasks, and roughly 70% of model–harness combinations stayed below 1.2× geometric-mean speedup. On H200, KernelOPT’s aggregate advantage over torch.compile fell to 1.07× for model tasks, with only 11/50 clearing its 1.03× acceptance threshold. These answer different questions about deployability. [F014](FINDINGS.md#f014) · [F015](FINDINGS.md#f015) · [F017](FINDINGS.md#f017) [[13]](#ref-13) [[14]](#ref-14) [[16]](#ref-16)

**Interpretation.** Use four gates for an Ascend agent: deployable build, hidden-case numerical and synchronization checks, operator timing against a tuned implementation, and serving-level impact at the declared precision. Track failures, model tokens, device trials and elapsed time. Two independent cautions justify that expense. A CUDA study found confirmed violations in 5.9% of kernels admitted by its benchmark evaluator. CANN Bench 2 supplies per-platform analytical targets but says hardware remeasurement of the final case set is outstanding. Neither result supplies an Ascend 950 defect rate or a measured speed ceiling. [F016](FINDINGS.md#f016) · [F018](FINDINGS.md#f018) [[15]](#ref-15) [[17]](#ref-17)

**RSI remains an open hypothesis.** The Forge researchers improved previously generated kernels in further rounds. On FuriosaAI hardware, another team found that apparently promising static schedule improvements often shrank on device. MetaKernelBench independently found regressions on 16–45% of tasks in each tested model/transfer direction. BOXBOX supplies a closer methodological comparison because its agent can revise its own harness and pays for revisions from the same clock, although its experiments concern general software. [F020](FINDINGS.md#f020) · [F021](FINDINGS.md#f021) · [F022](FINDINGS.md#f022) · [F023](FINDINGS.md#f023) [[19]](#ref-19) [[20]](#ref-20) [[21]](#ref-21) [[22]](#ref-22)

**Discriminating test.** Compare a frozen optimizer, the same optimizer with a library of past kernels, and an optimizer allowed to revise its search policy. Keep the model, evaluator, total wall time and device budget fixed. Freeze each round’s policy before testing on unseen operator families with fresh state. Include rule-learning cost, regressions and time to the first valid improvement. If only repeated tasks improve, invest in kernel reuse. If the third arm also improves held-out tasks over successive rounds, expand the RSI trial.

### 3. Common IRs are emerging at specific compiler boundaries

**Fact.** Golin et al. made four frontend paths converge at register tiling on Intel AMX. Two paths sharing the downstream passes still differed by 2.8×. At graph level, Libtt accepted StableHLO from JAX and PyTorch on Tenstorrent, with custom calls for part of one serving stack and substantial exclusions or failures in framework conformance. Ascend’s own code shows two reasons to specialize later: partially catalogued targets must distinguish unknown from unsupported MMAD shapes, and a mixed-core barrier may need to disappear from only one clone after splitting. [F024](FINDINGS.md#f024) · [F025](FINDINGS.md#f025) · [F026](FINDINGS.md#f026) · [F027](FINDINGS.md#f027) [[23]](#ref-23) [[24]](#ref-24) [[25]](#ref-25) [[26]](#ref-26)

**Hypothesis and test.** Start with two DSL frontends expressing one tile computation with explicit layout, accumulator lifetime, transfer completion and synchronization scope. Check equivalent outputs and inspect the lowered program for target-specific materializations or barriers. Add a second generation only when a real capability difference can be tested. The present evidence supports reusing semantics at a chosen boundary. It leaves portable peak performance across Ascend generations unmeasured.

## Unresolved decisions, in priority order

1. **950 serving crossover.** At which batch sizes, routing skews and communication loads does the fused schedule beat both tuned controls on real tail TPOT? The A5 operator and decode-system results measure different interventions. [[4]](#ref-4) [[12]](#ref-12)
2. **Agent economics and RSI.** Can a learned policy reach a correct, faster kernel sooner on an unseen Ascend workload after accounting for the trials spent learning it? CANN-native agents and transfer benchmarks give reasons to try and reasons to expect regressions. [[14]](#ref-14) [[16]](#ref-16) [[20]](#ref-20)
3. **Cross-generation IR.** Which aspects of completion, layout and memory scope can be shared while retaining correct fallback behavior? The compiler changes establish concrete legality rules. Matched multi-device execution and independent production traces remain coverage gaps. [[25]](#ref-25) [[26]](#ref-26)

## Evaluation of the research skill

| Outcome | What happened in this run | Proposed improvement |
|---|---|---|
| Worked | Searching for opposing baselines surfaced the H100 reconstruction alongside positive fusion results. Grouping by origin kept related Forge papers and CAKE/benchmark publications from being counted as independent replications. [[5]](#ref-5) [[6]](#ref-6) [[14]](#ref-14) [[15]](#ref-15) [[19]](#ref-19) | Keep claim-level findings, independent-origin checks, and explicit counterevidence. |
| Needed manual correction | The September mKernel preprint pointed back to the authors’ May article. The November AscendGYM paper postdated its initial repository release. A paper date alone would misclassify one and misdate the other. [[16]](#ref-16) [[27]](#ref-27) | Record the earliest located artifact for the specific change, the inspected revision, and any earlier public implementation. |
| Needed manual correction | ForgeMegakernel’s serving table has 13 rows despite the abstract’s broader count. The Kimi PR benchmark is tied to an intermediate build and synthetic inputs. Neither distinction fits cleanly in a single “verified” label. [[6]](#ref-6) [[12]](#ref-12) | Give each measurement a compact record of population, population actually tested, baseline, correctness check, timing boundary and benchmarked revision. |
| Failed to resolve | A relevant OpenReview primary record was inaccessible. Repeated searches also surfaced reviews and mirrors of the same studies. The skill supplied a place for open leads but little information for the next run to resume those searches. [[29]](#ref-29) | Save the unresolved question, attempted primary locator and a specific retrieval or replication step. On an update, revisit these before broad discovery. |
| Needs a sharper RSI test | Kernel revision, transfer of knowledge and revision of the optimizer itself can all be described as “self-improvement.” The experiments measure different things. [[19]](#ref-19) [[20]](#ref-20) [[22]](#ref-22) | Add a general check for iterative methods: identify what changes between rounds, what stays frozen, who pays the learning cost, and what is held out. |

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

<a id="ref-19"></a>[19] Yaojian Chen et al.. [ForgeKernel](https://arxiv.org/html/2611.04998v1). [Submission history](https://arxiv.org/abs/2611.04998). 2026-11-03. §§3.4–3.5 and 4.3–4.4, Table 2. [Initial release describing the reference-update loop, October 30](https://github.com/OpenBMB/ForgeKernel/blob/c376ec9d575ce70a3bf9e6e99e38cf4aedc50e36/README.md).

<a id="ref-20"></a>[20] Xueyi Chen et al.. [MetaKernelBench](https://arxiv.org/html/2610.05014v1). [Submission history](https://arxiv.org/abs/2610.05014). 2026-10-04. §§2.2, 3.2 and 4.1–4.4.

<a id="ref-21"></a>[21] Byonggon Chun. [A Case Study of a Multi-Agent Kernel-Optimization Loop That Learns a New AI Accelerator](https://arxiv.org/html/2610.38329v1). [Submission history](https://arxiv.org/abs/2610.38329). 2026-10-28. §§III, VI–IX.

<a id="ref-22"></a>[22] Yuhao Tan et al.. [BOXBOX](https://arxiv.org/html/2611.09218v3). [Submission history](https://arxiv.org/abs/2611.09218). v1 2026-11-06, v3 2026-11-14. §§4–5, Fig. 1.

<a id="ref-23"></a>[23] Renato Golin et al.. [Bridging Tiled Domain-Specific Languages to CPU Matrix Accelerator via MLIR Nano-Kernels](https://arxiv.org/html/2612.04467v1). [Submission history](https://arxiv.org/abs/2612.04467). 2026-12-02. §§4–6, Tables 2–3.

<a id="ref-24"></a>[24] Philipp Moritz and Sarah Dong. [Libtt, v1](https://arxiv.org/pdf/2611.34273v1). [Submission history](https://arxiv.org/abs/2611.34273). 2026-11-25. Fig. 1 and §11, Table 13 (tests dated November 22).

<a id="ref-25"></a>[25] AscendNPU-IR. [Target catalogue for MMAD on C220, C310 and 920R1](https://github.com/Ascend/AscendNPU-IR/commit/78e190b31e1421b8f995d3017288ad44ec47afbb). 2026-12-04. Commit rationale, implementation diff and regression coverage.

<a id="ref-26"></a>[26] AscendNPU-IR. [SplitMixKernel barrier placement](https://github.com/Ascend/AscendNPU-IR/commit/f03e337a4de602f6cbda78f0918753605a4d5ef3). 2026-12-04. Commit rationale, implementation diff and regression coverage.

<a id="ref-27"></a>[27] Ziming Mao and the UCCL team. [mKernel engineering article](https://uccl-project.github.io/posts/mkernel/), 2026-05-25. [September preprint](https://arxiv.org/abs/2609.13585v1), 2026-09-11. Earlier public description of the same system.

<a id="ref-29"></a>[29] OpenReview. [AscendAgent submission record](https://openreview.net/forum?id=gtuspdBfQo). Original unavailable through the public endpoints checked on 2026-12-08. Unverified lead.

<a id="ref-30"></a>[30] Ziyu Huang et al. [Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels](https://arxiv.org/html/2611.27765v1). [Submission history](https://arxiv.org/abs/2611.27765). v1 submitted 2026-11-20. §§II-B, III-A–III-D, IV-A–IV-F and V, Tables I and III–V, Figs. 3 and 7–9.

<a id="ref-31"></a>[31] Ziyu Huang et al. [Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap](https://arxiv.org/html/2609.21483v3). [Submission history](https://arxiv.org/abs/2609.21483). [v1](https://arxiv.org/html/2609.21483v1) submitted 2026-09-18, v3 dated 2026-09-25. §§1, 3–4 and 5.1–5.6, Table 1 and Fig. 10.
