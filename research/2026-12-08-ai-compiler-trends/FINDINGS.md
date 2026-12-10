# MegaKernels — evidence and limitations

**Question.** When does combining inference operators into a MegaKernel reduce end-to-end latency, and how should a compiler schedule heterogeneous compute and communication resources?

**Window:** September 10–December 8, 2026. **Last search:** December 9, 2026. **Edited:** December 10, 2026. Scope follows [RESEARCH.md](RESEARCH.md).

## Summary

**Interpretation.** The evidence supports choosing fusion boundaries, tile readiness, and resource allocation together. Persistent execution can help or hurt. Layer gains must be checked again inside the serving engine. The seven papers below cover NVIDIA, AMD and TPU, with author-reported measurements. The two Weave papers form one research line and share two authors with OverlapAdvisor. [[5]](#ref-5) [[6]](#ref-6) [[7]](#ref-7) [[8]](#ref-8) [[9]](#ref-9) [[30]](#ref-30) [[31]](#ref-31)

## Evidence

Finding IDs and source numbers retain their original values so existing citations continue to identify the same evidence.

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

<a id="f028"></a>
### F028 · Routing can choose the communication allocation and when workers change roles

**Fact · Sep 18 → Nov 20, 2026.** September Weave partitions whole SMs per layer and GPU after routing, pipelines chunks, and lets idle communication SMs take GEMM tiles. On 4× H100 SXM5, EP4, it reports 1.95× geometric-mean MoE-layer speedup over DeepEP plus DeepGEMM across 18 BF16 configurations (six model shapes, 2K/4K/8K ShareGPT-derived inputs, batch one). The 1.12× figure against that baseline combines measured SGLang attention/pre-MoE block time with kernel time. November Weave goes inside an SM or CU. It uses deduplicated pulls, scatter counts and per-expert token counts to choose a warp/wave allocation and a scatter path on device. Warps switch roles by phase, and local per-token arrival counters let reduction begin before all ranks finish. The November selector’s median runtime is 1.86–3.65 µs across the tested GPUs. The papers do not report a matched comparison between the September and November implementations. [[30]](#ref-30) [[31]](#ref-31)

**Counterevidence.** In November §IV-F on SM103, expert replication lowered reported max/mean imbalance from 1.37 to 1.27 across 24 workloads and increased Weave latency by 12.9% on average. Smaller expert tile occupancies and added weight loads contributed. Weave’s advantage over the original-routing MegaMoE fell from 1.274× (24/24 wins) to 1.128× with replication (17/24 wins). [[30]](#ref-30)

**Interpretation.** Add separate dispatch, compute and scatter load estimates to candidate scheduling, and cost tile padding and the handoff to communication workers. F008 changes signaling granularity itself, while Weave changes worker allocation and role timing. Both show workload dependence. The research teams share two authors, and neither provides a basis for a universal signaling granularity. [[7]](#ref-7) [[30]](#ref-30)

<a id="f029"></a>
### F029 · Weave’s GPU layer gains narrow at the decode measurement boundary

**Fact · Nov 20, 2026.** On each platform, Weave compared 30 MoE-layer workloads (six model shapes × five token counts) using ShareGPT routing, random weights and activations, and median slowest-rank latency after warmup. At NVLink EP8 it reports 1.30× on 8× NVIDIA SM103 (148 SMs/GPU, FP8/NVFP4) and 1.24× on 8× SM90 (78 SMs/GPU, FP8) over DeepGEMM-MegaMoE, or 1.22× and 1.21× against the fastest baseline per workload. On two nodes with 16× AMD CDNA3 (80 CUs/GPU, xGMI within each node, ROCm 7.2, FP8, EP16), it reports 1.44× over the fastest verified RCCL+AITER path for each workload. The one-stage path failed an FP64 check on MiniMax-M3 and was included in 25 cells; the two-stage CK path used by vLLM covered 30. The AMD comparison includes replacing serialized dispatch, expert compute and combine with a fused pipeline. These are the ledger’s first AMD measurements. The paper names architectures and resource counts, with exact board SKUs unstated. Table V’s ablations use a separate denominator of 48 workloads per platform. [[30]](#ref-30)

**Fact.** November Table IV compares MegaMoE with Weave on SM90 using five fixed model configurations. It reports 1.08× geometric mean at decode (128 tokens, 4K context) and 1.01× at prefill (16K tokens). One prefill case rises from 9.31 to 9.36 ms. November §IV-C and September §5.3 supply no request-level serving TPOT percentiles, concurrency or queueing results. November gives no end-to-end comparison on AMD or SM103. Neither paper publishes a Weave reference-output tolerance, per-case error distribution, or model-quality check. November’s layer setup describes an FP64 check for excluding the one-stage AMD baseline. [[30]](#ref-30) [[31]](#ref-31)

**Interpretation.** November Weave’s 2.30× layer gain over five-kernel DeepEP/DeepGEMM Graph+PDL on SM103 and F006’s 5.7% decode-step improvement with separate launches are results for different schedules and dependencies. Weave changes the MoE operators and their overlap, while F006 preserves the decode operator code and controls ordering. The Weave test leaves the equally ordered, matched-operator split comparison open. Its fixed-shape decode result also leaves the serving question raised by F008’s small throughput gain open. [[5]](#ref-5) [[7]](#ref-7) [[30]](#ref-30)

## Coverage and open questions

- **Search coverage.** The December 9 arXiv pass recorded 12 queries and reported 15 unique paper IDs screened. Its saved log enumerates selected candidates and exclusions. The earlier broader search lacks a complete screening log. Coverage is targeted and its completeness cannot be quantified.
- **Source independence.** Seven papers represent six research lines, with authorship overlap between Weave and OverlapAdvisor. Their workload sets and performance denominators differ. These results cannot be pooled into an average industry speedup. [[7]](#ref-7) [[30]](#ref-30) [[31]](#ref-31)
- **Serving latency.** Weave supplies fixed-configuration decode measurements. TPU serving gains include other stack changes. A matched comparison with real requests, routing skew, concurrency and p95/p99 time per output token remains open. [[8]](#ref-8) [[30]](#ref-30)
- **Correctness and reproducibility.** No experiment was reproduced in this investigation. Weave omits exact board SKUs and reference-output error tolerances. The TPU paper leaves detailed quality thresholds undocumented. [[8]](#ref-8) [[30]](#ref-30)
- **Transfer to Ascend 950.** The proposed mapping to Cube, Vector, scalar and communication resources is a hypothesis. The active source policy uses industry and academic evidence outside the Ascend ecosystem. Historical Ascend observations and deferred directions are preserved in [later/FINDINGS.md](later/FINDINGS.md).
- **Earlier publication.** mKernel is background because its authors published the engineering description in May, before the window, despite a September preprint. [[27]](#ref-27)

## Search record

The December 9 pass used Discovery and Filtering on runtime-verified `gpt-6-luna` / high, Analysis on `gpt-6.2-sol` / medium, and Synthesis on `gpt-6.2-astra` / high. The two Weave papers were retained. The mobile CPU/GPU scheduling lead (arXiv 2609.14213) was deferred. Full stage checkpoints are preserved in [later/FINDINGS.md](later/FINDINGS.md#open-leads-exclusions-and-gaps).

<details>
<summary>Exact queries from December 9</summary>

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

</details>

## Sources

<a id="ref-5"></a>[5] Xinwei Qiang et al.. [Understanding GPU Megakernels: Why Residency Can Mislead](https://arxiv.org/html/2611.00495v1). [Submission history](https://arxiv.org/abs/2611.00495). 2026-10-31. §§3–6.

<a id="ref-6"></a>[6] Leshan Li et al.. [ForgeMegakernel](https://arxiv.org/html/2609.12379v1). [Submission history](https://arxiv.org/abs/2609.12379). 2026-09-11. §§4–6, Fig. 3 and Table 2.

<a id="ref-7"></a>[7] Chutong Ding et al.. [OverlapAdvisor](https://arxiv.org/html/2611.11857v1). [Submission history](https://arxiv.org/abs/2611.11857). 2026-11-09. §§6.1–6.5, Figs. 9–12.

<a id="ref-8"></a>[8] Rupeng Liu et al.. [Fuse-All MoE Inference Kernel with Load Balancing on TPUs](https://arxiv.org/html/2611.17857v1). [Submission history](https://arxiv.org/abs/2611.17857). 2026-11-13. §§2.4, 3.4 and 5.

<a id="ref-9"></a>[9] Aditya Chatterjee et al.. [One Megakernel is Not Enough](https://arxiv.org/html/2610.35336v1). [Submission history](https://arxiv.org/abs/2610.35336). 2026-10-26. §§V–VI, Fig. 4.

<a id="ref-27"></a>[27] Ziming Mao and the UCCL team. [mKernel engineering article](https://uccl-project.github.io/posts/mkernel/), 2026-05-25. [September preprint](https://arxiv.org/abs/2609.13585v1), 2026-09-11. Earlier public description of the same system.

<a id="ref-30"></a>[30] Ziyu Huang et al. [Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels](https://arxiv.org/html/2611.27765v1). [Submission history](https://arxiv.org/abs/2611.27765). v1 submitted 2026-11-20. §§II-B, III-A–III-D, IV-A–IV-F and V, Tables I and III–V, Figs. 3 and 7–9.

<a id="ref-31"></a>[31] Ziyu Huang et al. [Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap](https://arxiv.org/html/2609.21483v3). [Submission history](https://arxiv.org/abs/2609.21483). [v1](https://arxiv.org/html/2609.21483v1) submitted 2026-09-18, v3 dated 2026-09-25. §§1, 3–4 and 5.1–5.6, Table 1 and Fig. 10.
