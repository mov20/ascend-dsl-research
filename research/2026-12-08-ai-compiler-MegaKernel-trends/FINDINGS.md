# MegaKernels — evidence and limitations

**Question.** When does combining inference operators into a MegaKernel reduce end-to-end latency, and how should a compiler schedule heterogeneous compute and communication resources?

**Window:** September 10–December 8, 2026. **Last search:** December 10, 2026. The related-publication performance review includes explicitly dated background. Scope follows [RESEARCH.md](RESEARCH.md).

## Summary

**Interpretation.** The evidence supports choosing fusion boundaries, tile readiness, and resource allocation together. Persistent execution can help or hurt. Layer gains must be checked again inside the serving engine. The December 9 evidence covers NVIDIA, AMD and TPU. The two Weave papers form one research line and share two authors with OverlapAdvisor. The December 10 review adds NVIDIA comparisons with conventional engines and separately launched overlapping kernels. All measurements are author-reported. [[5]](#ref-5) [[6]](#ref-6) [[7]](#ref-7) [[8]](#ref-8) [[9]](#ref-9) [[30]](#ref-30) [[31]](#ref-31) [[32]](#ref-32) [[37]](#ref-37)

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

## Related-publication performance review

The [working definition](REPORT.md#working-definition-and-investigation-scope) requires one device-kernel invocation per accelerator for an inference layer or larger region. The December 10 review contains three pre-window findings and one in-window study of separate launches.

<a id="f030"></a>
### F030 · Mirage MPK improved batch-one offline decoding against tuned engines

**Fact · Background.** MPK compiles a model forward into a single launch per GPU and schedules dependency-ready tasks on device. The paper tests five models on single A100/H100/B200 GPUs at max batch sizes 1–16, with BF16, continuous batching, paged attention and fixed 64-token prompts and 1,024-token outputs. At batch one, the model/hardware results span 1.0–1.7× throughput over the faster of SGLang and vLLM. For Qwen3-8B on A100, the authors report 14.5 → 12.5 ms per decoded token, a 13.8% latency reduction. Qwen3-1.7B tensor-parallel scaling on H100 DGX reports 1.1–1.4× throughput over the serving baselines. §§6.2–6.5 give no baseline release numbers, output tolerances or online tail latencies. [[32]](#ref-32)

**Interpretation.** The comparison bundles scheduling and KV-page management on device, early data preparation and fewer launches. Within MPK, cross-task prefetch gave 1.2–1.3× on the Qwen3-8B final linear layer on B200, and fine-grained compute–communication overlap gave 1.1× per iteration for Qwen3-1.7B on 4× H100. These ablations change different workloads and timing boundaries. F007 provides a separate measurement inside one serving engine. [[6]](#ref-6) [[32]](#ref-32)

<a id="f031"></a>
### F031 · ThunderKittens measured separate small-batch and serving-throughput gains

**Fact · Background.** The May Llama-3.2-1B post fuses the forward pass for BF16 batch-one decode on one H100 and reports over 1.5× against vLLM/SGLang with a 32-token prompt and 128 generated tokens, without speculation. The September Llama-70B post reports Table 4's throughput over 65,536 ShareGPT prompts and completion lengths on an 8-H100 tensor-parallel setup. Tokasaurus with the MegaKernel reached 9,043 output tok/s versus SGLang's 7,387, or 1.224×. The benchmark changes the serving engine. The post gives no exact SGLang revision, Table 4 concurrency, numerical equivalence results or TPOT distribution. [[33]](#ref-33) [[38]](#ref-38)

**Interpretation.** In the 70B cookie-joke decode ablation, replacing the global queue with round-robin reduced throughput by 14.2% at batch 8,192 and increased it by 1.9% at batch 1,024. Scheduling benefits depend on available work. F006 uses ThunderKittens operator code and controlled memory ordering to ask a narrower launch-boundary question. [[5]](#ref-5) [[33]](#ref-33)

<a id="f032"></a>
### F032 · FlashMoE's gains measure a distributed MoE layer

**Fact · Background.** FlashMoE puts token dispatch, expert computation and combine into one persistent launch per rank. With 32 experts, top-2 routing, hidden and intermediate dimensions of 2,048 and 16K tokens/GPU on 8× H100 80 GB over NVLink, Fig. 8 reports mean layer forward latency of 7.0 ms, versus 36.9 ms for the fastest measured baselines (Megatron-CUTLASS and Megatron-TE, 5.27×) and 45.3 ms for FasterMoE (6.47×). At 4 GPUs, 6.2 ms versus the fastest baseline, Comet at 10.0 ms, gives 1.61×. Results average 32 runs after 32 warmups. FlashMoE uses FP32 and the baselines FP16. The authors exclude anomalous Comet results at 8 GPUs. The evaluation gives no output-equivalence tolerance or full-model serving benchmark. [[34]](#ref-34)

**Interpretation.** Payload-efficient device communication, task pipelining and the launch boundary change together. Fig. 11's efficiency uses two-GPU latency as a weak-scaling reference. F029 supplies a separate comparison against an already fused MoE baseline and shows the smaller gain at fixed-shape decode. [[30]](#ref-30) [[34]](#ref-34)

<a id="f033"></a>
### F033 · Separate overlapping kernels can match MegaKernels and can lose at short context

**Fact · Nov 12, 2026.** MegaOps launches kernels on separate CUDA streams and uses tile-level semaphores, early weight loads and resource constraints to overlap them. With a single fixed batch, CUDA 13.1 and PyTorch 2.11.0, it reports medians of five runs and uses vLLM 0.31.0's CUDA-graphed forward pass with a shared greedy sampler. On one H100 80 GB, Llama-3.2-1B batch one, it reached 0.89× of ThunderKittens at 128 prompt/64 output tokens and 1.33× at 1,024/1,024. The VDCores baseline at revision `fd75b8d` failed the long-context test with a KV index overflow. On 8× H100, long-context decode averaged 1.11× vLLM over the evaluated Qwen3-8B and Llama-3.1-70B batches with the tested MPK revision `8b981a4` trailing vLLM where evaluated. In 70B prefill, MegaOps reached 0.94–1.15× ThunderKittens. Precision and numerical tolerances for these comparisons are unstated in the evaluation. [[37]](#ref-37)

**Interpretation.** MPK measures offline serving with device-side request management and short prompts. MegaOps uses fixed batches, removes host/framework costs from the vLLM comparison and uses different operators, making this a workload and implementation comparison. F006 comes closer to isolating the launch boundary by holding operator code and memory ordering constant. Two MegaOps authors coauthored FlashMoE. [[5]](#ref-5) [[32]](#ref-32) [[34]](#ref-34) [[37]](#ref-37)

### Gain by measurement boundary

| System | Scope | Hardware and workload | Baseline | Metric and result | Limit |
|---|---|---|---|---|---|
| Mirage MPK | Model forward and offline engine | A100, BF16 Qwen3-8B, batch one | SGLang/vLLM | 14.5 → 12.5 ms per decoded token | Includes engine and scheduling changes. [[32]](#ref-32) |
| ThunderKittens | Model forward in serving engine | 8× H100, Llama-70B, ShareGPT | SGLang | 7,387 → 9,043 output tok/s | Aggregate throughput. [[33]](#ref-33) |
| FlashMoE | MoE layer | 8× H100, 16K tokens/GPU, top-2/32 | Fastest tested Megatron path | 36.9 → 7.0 ms mean forward | Different precision; Comet excluded at EP8. [[34]](#ref-34) |
| ForgeMegakernel | Decode kernel and SGLang integration | H100 80 GB; serving uses 200 ragged GSM8K prompts | SGLang | 1.21× kernel and 1.11× serving per decoded token, geometric means | Different tested populations. [[6]](#ref-6) |
| Weave | MoE layer and fixed decode | EP8 SM90; 30 layer workloads; five decode configs at 128 tokens/4K context | Fused DeepGEMM-MegaMoE | 1.24× layer and 1.08× fixed decode, geometric means | Fixed decode supplies no queueing or tail latency evidence. [[30]](#ref-30) |
| VDCores | Resource-decoupled persistent executor | H100, GH200, RTX 6000 Pro; four models, fixed batches 1–8, 128 prompt/64 decode steps | Best available baseline per cell from vLLM, SGLang, MPK, TK and Torch+TK | 1.31× geometric-mean offline decode throughput, 1.68× peak, 48 cells | The inspected `fd75b8d` launcher invokes one CUDA executor with both instruction streams. This comparison varies implementations. [[35]](#ref-35) |
| NanoFlow | Separate CUDA kernels, scheduling control | 8× A100 SXM 80 GB, Llama-2-70B, three trace datasets | TensorRT-LLM 0.8.0 | 1.91× average offline input + output throughput | Against its own sequential path with the same library and request scheduler, overlap plus nano-batching gave 1.17× on 512-input/1,024-output requests. [[36]](#ref-36) |
| MegaOps | Separate overlapping kernels, scheduling control | One H100, Llama-3.2-1B batch one | ThunderKittens | 0.89× short-context and 1.33× long-context decode throughput | Different operators and fixed batches, with no request-level tail metrics. [[37]](#ref-37) |

## Technical challenges behind inference speed

**Interpretation.** Trace the token's critical path from submission through data readiness, resource admission, execution and result visibility. A MegaKernel can remove transitions or overlap work on that path. The same schedule can also add dispatch, coordination and contention. Peak matrix throughput is a hardware limit. Scheduling can change how closely the workload approaches it. [[5]](#ref-5) [[32]](#ref-32)

| Cause and when it matters | Mechanism | Limit or split-kernel control | What to measure |
|---|---|---|---|
| Startup gaps between short decode stages | Resident workers take the next task without admitting a new grid. | CUDA Graphs amortize host submission. Programmatic dependent launch (PDL) can overlap device startup if successor blocks fit. [[5]](#ref-5) | Host submission time, device launch-to-first-work gap, successor admission relative to producer retirement. |
| Whole-operator waits, partial final waves, or skewed tile lengths | Release consumer tiles when their inputs arrive and fill idle workers with ready tasks. | Narrow dependencies or saturated bandwidth leave little to overlap. Smaller tasks can cost more to signal and schedule. [[5]](#ref-5) [[7]](#ref-7) [[32]](#ref-32) | Tile-ready timestamps, queue depth, per-worker execution and wait time, final-wave fill and finish spread. |
| Late operand loads or intermediate write/read traffic | Prefetch independent operands. Forward intermediates on chip when producer and consumer share accessible storage. | Prefetch can hide latency with the same byte count. Shared-memory pressure, spills and cross-worker handoffs can erase byte savings. PDL also supports early independent loads. [[5]](#ref-5) [[6]](#ref-6) [[32]](#ref-32) | First-load-to-first-use delay, memory stalls, DRAM/L2 bytes, shared-memory footprint and spills. |
| Distributed MoE dispatch, expert GEMMs and combine compete for workers and bandwidth | Pipeline token groups and adapt worker roles and communication granularity to routing. | Reserved workers can add GEMM waves. Small messages, padding, weight loads and policy overhead can cost more than hidden communication. [[5]](#ref-5) [[7]](#ref-7) [[30]](#ref-30) [[31]](#ref-31) | Slowest-rank phase times, routed tokens per expert, message sizes and counts, link utilization and GEMM waves. |

<a id="f034"></a>
### F034 · Early launch eligibility and actual admission can diverge

**Fact · Oct 31, 2026.** In Qiang et al. §§2.3, 3 and 4.2, the main ThunderKittens H100 decode comparisons replay one CUDA Graph per step. PDL lets successors initialize and load independent operands before producer completion when resources permit. Within that schedule, 97% of output-projection CTAs issued weight loads before the attention grid ended, compared with about 1% of up/gate CTAs at the next boundary. The experiment measures startup and prefetch together. [[5]](#ref-5)

**Interpretation.** Count device admissions and measure preparation windows at each boundary. Inspect graph dependencies and PDL settings to determine which stages can overlap.

<a id="f035"></a>
### F035 · Earlier tile readiness helps when it coincides with spare capacity

**Fact · Oct 31, 2026.** Qiang et al. §6.2 observed sparse waves in a constructed compute-bound MLP. Releasing input slices early let split-K down-projection tiles fill the up/gate tail. In ordered batch-one ThunderKittens decode, coarser completion signaling instead reduced step latency. MPK §4.1 derives dependence edges from overlapping tensor regions and merges redundant events. [[5]](#ref-5) [[32]](#ref-32)

**Worked example.** For a token-row tile of a SwiGLU MLP, finish the up and gate reductions for hidden slice `s`, then form `A_s = up_s * SiLU(gate_s)`. Once `A_s` is visible, a split-K worker can compute `P_s = A_s @ W_down[s, J]` for output columns `J` while later hidden slices are still being produced. The final output tile requires the sum over all `P_s`; bias or residual addition occurs once. This is a legal partial accumulation given a compatible precision contract and reduction order. It buys time only if workers and the required memory bandwidth are available, and partial-result storage and reduction cost less than the overlap saves. PDL's producer-completion wait provides early preparation. Tile-level consumption requires its own data-ready protocol. [[5]](#ref-5) [[32]](#ref-32)

<a id="f036"></a>
### F036 · Operand prefetch and intermediate reuse save different costs

**Fact · Background and Sep 11, 2026.** MPK §5.3 preloads a chunk from device memory into available shared-memory pages while another task computes. Forge §4.1 checks for shared-memory buffer pooling. Both mechanisms work with explicitly staged data. [[6]](#ref-6) [[32]](#ref-32)

**Interpretation.** Prefetch moves operand loads earlier. Weight residency still depends on working-set size, capacity and reuse. Keeping an intermediate in registers or shared memory can eliminate a global store and reload when access scope and lifetime permit. An unfused intermediate may hit L2, so measure DRAM bytes separately from operand wait time.

<a id="f037"></a>
### F037 · Overlap changes the compute and communication service times

**Fact · Oct–Nov 2026.** In Qiang et al. §6.1, reserving SMs for communication can add a GEMM wave. Weave §§II-B and III-C vary worker allocation and scatter path with routing counts, which affect padding, weight traffic and link utilization. OverlapAdvisor §6.5 found cases that benefit from finer dispatch and cases that benefit from coarser combine. [[5]](#ref-5) [[7]](#ref-7) [[30]](#ref-30)

**Interpretation.** Compare full schedules, including the slowdown of each overlapped stage, handoffs and selection time, against a tuned split implementation under the same routing.

<a id="f038"></a>
### F038 · Correctness obligation for cross-stage execution

**Fact · Sep–Oct 2026.** In Qiang et al. §2.4, observing a completion counter alone can leave a consumer reading stale payload. Forge §4.2 validates intermediate KV state and final logits against a separate reference. [[5]](#ref-5) [[6]](#ref-6)

**Interpretation.** Use an ordered publication and observation protocol at the scope shared by the workers. Recycle buffers only after each consumer and asynchronous transfer finishes. Verify progress under resource constraints and test intermediate states, reduction precision and repeated buffer reuse before timing.

## Coverage and open questions

- **Search coverage.** The December 9 arXiv pass recorded 12 queries and reported 15 unique paper IDs screened. Its saved log enumerates selected candidates and exclusions. The earlier broader search lacks a complete screening log. Coverage is targeted and its completeness cannot be quantified.
- **Source independence.** The December 9 evidence comprises seven papers and six research lines, with authorship overlap between Weave and OverlapAdvisor. The December 10 review adds distinct workload sets and performance denominators. These results cannot be pooled into an average industry speedup. [[7]](#ref-7) [[30]](#ref-30) [[31]](#ref-31) [[32]](#ref-32) [[33]](#ref-33) [[34]](#ref-34) [[37]](#ref-37)
- **Serving latency.** Weave supplies fixed-configuration decode measurements. TPU serving gains include other stack changes. A matched comparison with real requests, routing skew, concurrency and p95/p99 time per output token remains open. [[8]](#ref-8) [[30]](#ref-30)
- **Correctness and reproducibility.** No experiment was reproduced in this investigation. Weave omits exact board SKUs and reference-output error tolerances. The TPU paper leaves detailed quality thresholds undocumented. [[8]](#ref-8) [[30]](#ref-30)
- **Transfer to Ascend 950.** The proposed mapping to Cube, Vector, scalar and communication resources is a hypothesis. The active source policy uses industry and academic evidence outside the Ascend ecosystem.
- **Earlier publication.** mKernel is background because its authors published the engineering description in May, before the window, despite a September preprint. [[27]](#ref-27)

## Search record

The December 9 pass used Discovery and Filtering on runtime-verified `gpt-6-luna` / high, Analysis on `gpt-6.2-sol` / medium, and Synthesis on `gpt-6.2-astra` / high. The two Weave papers were retained. The mobile CPU/GPU scheduling lead (arXiv 2609.14213) was deferred.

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

## Open leads

### Selected for further study

- **ForgeMegakernel — selected by Oleg.** The explanation was understandable and worth exploring in more depth. Revisit the per-SM instruction streams, dependency counters, shared-memory buffer pool, and intermediate-state validation in §4, then connect them to the kernel and serving results in §5. [[6]](#ref-6)

### Related-publication performance checkpoint · 2026-12-10

**Stages:** Discovery and Filtering · **model:** `gpt-6-luna` · **requested effort:** high; runtime verified by parent. The candidate table records discovery decisions. Full-text checks and corrections are captured in F030–F033 and the Analysis checkpoint.

| Candidate | Title, first public date, primary source | Decision |
|---|---|---|
| MPK | *Mirage Persistent Kernel: A Compiler and Runtime for Mega-Kernelizing Tensor Programs*, 2025-06-18 release; [arXiv:2512.22219 v1](https://arxiv.org/abs/2512.22219v1), 2025-12-22 | **Keep;** dated background. [[32]](#ref-32) |
| Stanford/TK Llama-70B | *We Bought the Whole GPU, So We're Damn Well Going to Use the Whole GPU*, 2025-09-28, [primary post](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main) | **Keep;** pre-window engineering post. |
| FlashMoE | *FlashMoE: Fast Distributed MoE in a Single Kernel*, 2025-06-05 preprint, NeurIPS 2025 conference paper | **Keep;** layer-only measurements. [[34]](#ref-34) |
| VDCores | *VDCores: Resource Decoupled Programming and Execution for Asynchronous GPU*, 2026-05-04, [arXiv:2605.03190 v1](https://arxiv.org/abs/2605.03190v1) | **Keep as a persistent-executor variant;** one CUDA launch in the inspected revision. [[35]](#ref-35) |
| NanoFlow | *NanoFlow: Towards Optimal Large Language Model Serving Throughput*, 2024-08-22, [arXiv:2408.12757 v1](https://arxiv.org/abs/2408.12757v1) | **Keep adjacent;** older overlap comparator. |
| mKernel | *mKernel: Fast Multi-GPU, Multi-Node Fused Kernels*, 2026-05-25 article, [primary post](https://uccl-project.github.io/posts/mkernel/) and [arXiv:2609.13585 v1](https://arxiv.org/abs/2609.13585v1) | **Defer/background;** first technical article predates window. |
| MegaMoE | No standalone original paper identified; [Weave v1, 2026-11-20](https://arxiv.org/abs/2611.27765v1) uses MegaMoE as a baseline. | **Defer as publication;** existing F029 records its comparison. |
| MegaOps | *A Kernel Overlapping Framework with PyTorch-like Modularity and Megakernel Performance*, 2026-11-12, [arXiv:2611.16248 v1](https://arxiv.org/abs/2611.16248v1) | **Keep as an in-window control;** multiple launches with tile dependencies. [[37]](#ref-37) |

**Analysis checkpoint.** Runtime-verified `gpt-6.2-sol` / medium. Inspected full evaluations and ablations, promoted F030–F033 and checked the VDCores launch at the MegaOps baseline revision. Open questions include same-operator split/fused comparisons against similarly overlapped MoE stages, matched precision for FlashMoE, output validation and serving tail latency. [[32]](#ref-32) [[33]](#ref-33) [[34]](#ref-34) [[35]](#ref-35) [[36]](#ref-36) [[37]](#ref-37)

**Synthesis checkpoint · December 10.** Runtime-verified `gpt-6.2-astra` / high. Updated REPORT with performance comparisons by measurement boundary, older background dates and split-schedule controls. All four stages used the configured models and efforts.

### Mechanism challenges checkpoint · 2026-12-10

**Stages:** Discovery and Filtering · **model:** `gpt-6-luna` · **effort:** high; runtime verified by parent. Selected five primary mechanism passages for deeper synthesis; no new findings or report edits in this pass.

| Challenge beneath inference speed | Cause → symptom | Mechanism to examine | Limit or added complexity | Primary locator |
|---|---|---|---|---|
| Launch and memory-preparation bubbles | Short decode operators expose startup and operand-load gaps between launches. | PDL overlaps startup/load; persistent scheduling can prefetch successor weights and issue work when dependencies become ready. | Completion-signal ordering, prefetch traffic, resource admission, and whole-operator tails can erase overlap. Matched-order split launches cut TK step latency 5.7% and matched VDCores. | Qiang et al. §§4.1–4.3, 5.1–5.3; F006 [[5]](#ref-5) |
| Coarse work distribution and unpipelined memory | Barrier-serialized operator work leaves SMs idle and independent streams fail to overlap loads, compute, and stores. | Forge per-SM typed instruction streams, tile dependency counters instead of grid barriers, and a shared-memory buffer pool; independent mid-state oracle checks correctness. | Persistent buffer lifetimes, counter state, pool fragmentation and long-run stability become compiler/runtime obligations; static ordering can still expose tails. | Forge §§3.1–3.2, 4.1–4.2, Appendix A [[6]](#ref-6) |
| Dependency-ready work is hidden by operator-level scheduling | Whole-op dependencies delay consumers despite ready tiles and leave schedule decisions centralized. | MPK lowers tensor programs to SM-level task graphs, fuses events, and runs an in-kernel event-driven decentralized scheduler; paged shared memory and cross-task pipelining support reuse/prefetch. | Runtime dispatch/events and per-task resource footprints add overhead; ready work is not useful without spare bottleneck capacity. | MPK §§3–5, especially §§5.1–5.3; F030 [[32]](#ref-32) |
| Routing-dependent compute/communication imbalance and head/middle/tail bubbles | MoE routing changes loads per GPU; fixed SM or warp splits strand compute or communication resources, while static roles wait for inputs or finish early. | Weave selects spatial worker ratios per GPU from routing statistics, pipelines chunks, and dynamically switches warp roles; v1 adds warp-level allocation and fused cost model. | Runtime selection costs time; more comm capacity can add GEMM waves, and replication/padding/extra loads can outweigh balance improvements. | Weave v3 §§2.3, 3.1–3.3; v1 §§II-B, III-A–III-C; F028–F029 [[30]](#ref-30) [[31]](#ref-31) |
| Residency is mistaken for available overlap | An SM appears idle or has released work, but successor CTAs cannot enter with their full register/shared-memory footprint; extra scheduling can contend on saturated memory. | Model readiness and resource admission separately; reserve or reuse resources only when useful work and bottleneck capacity exist. | Persistent residency is not itself a speedup; communication reservation may add GEMM waves, and ordering constraints can offset prefetch. | Qiang et al. §§5–6; F006 [[5]](#ref-5) |

**Filtering.** Retained the four systems mechanisms plus the matched-operator residency control. TPU load balancing remains optional and deferred; it is a useful cross-architecture check but adds less to this first cause-to-mechanism pass than the selected GPU scheduling evidence.

**Exact discovery log.** Four searches: `arxiv ForgeMegakernel 2609.12379 per-SM instruction streams dependency counters shared memory buffer pool`; `arxiv Mirage Persistent Kernel 2512.22219 event scheduler tasks dependency counters memory`; `arxiv Weave 2611.27765 routing adaptive runtime warp scheduling resource allocation scatter counts`; `arxiv Understanding GPU Megakernels Why Residency Can Mislead 2611.00495 memory ordering SM reservation`. Opened five primary pages: Forge v1, MPK v2, Weave Nov v1, Weave Sep v3, and Qiang et al. v1. No Ascend-source searches.

**Analysis checkpoint.** Runtime-verified `gpt-6.2-sol` / medium. Verified primary passages in Qiang et al., Forge, MPK, November Weave and OverlapAdvisor. F034–F038 record mechanisms, controls and validation obligations. Matched schedules, memory traffic and serving-tail results on Ascend remain open. [[5]](#ref-5) [[6]](#ref-6) [[7]](#ref-7) [[30]](#ref-30) [[32]](#ref-32)

**Mechanism synthesis checkpoint · December 10.** Runtime-verified `gpt-6.2-astra` / high. Added five bottlenecks, a chunked MLP example and correctness obligations to REPORT. This pass reused the existing evidence base and retained the charter window.

**Editorial revision · December 11.** Replaced the abstract bottleneck checklist and mathematical example in REPORT with four paper-based explanations: small-kernel transitions (Forge), partial-result dependencies and input prefetch (MPK), and routing-dependent resource allocation (Weave). Added direct paper links and retained the separate-kernel counterexample. F034–F038 preserve the detailed evidence and correctness requirements.

## Sources

<a id="ref-5"></a>[5] Xinwei Qiang et al.. [Understanding GPU Megakernels: Why Residency Can Mislead](https://arxiv.org/html/2611.00495v1). [Submission history](https://arxiv.org/abs/2611.00495). 2026-10-31. §§3–6.

<a id="ref-6"></a>[6] Leshan Li et al.. [ForgeMegakernel](https://arxiv.org/html/2609.12379v1). [Submission history](https://arxiv.org/abs/2609.12379). 2026-09-11. §§4–6, Fig. 3 and Table 2.

<a id="ref-7"></a>[7] Chutong Ding et al.. [OverlapAdvisor](https://arxiv.org/html/2611.11857v1). [Submission history](https://arxiv.org/abs/2611.11857). 2026-11-09. §§6.1–6.5, Figs. 9–12.

<a id="ref-8"></a>[8] Rupeng Liu et al.. [Fuse-All MoE Inference Kernel with Load Balancing on TPUs](https://arxiv.org/html/2611.17857v1). [Submission history](https://arxiv.org/abs/2611.17857). 2026-11-13. §§2.4, 3.4 and 5.

<a id="ref-9"></a>[9] Aditya Chatterjee et al.. [One Megakernel is Not Enough](https://arxiv.org/html/2610.35336v1). [Submission history](https://arxiv.org/abs/2610.35336). 2026-10-26. §§V–VI, Fig. 4.

<a id="ref-27"></a>[27] Ziming Mao and the UCCL team. [mKernel engineering article](https://uccl-project.github.io/posts/mkernel/), 2026-05-25. [September preprint](https://arxiv.org/abs/2609.13585v1), 2026-09-11. Earlier public description of the same system.

<a id="ref-30"></a>[30] Ziyu Huang et al. [Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels](https://arxiv.org/html/2611.27765v1). [Submission history](https://arxiv.org/abs/2611.27765). v1 submitted 2026-11-20. §§II-B, III-A–III-D, IV-A–IV-F and V, Tables I and III–V, Figs. 3 and 7–9.

<a id="ref-31"></a>[31] Ziyu Huang et al. [Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap](https://arxiv.org/html/2609.21483v3). [Submission history](https://arxiv.org/abs/2609.21483). [v1](https://arxiv.org/html/2609.21483v1) submitted 2026-09-18, v3 dated 2026-09-25. §§1, 3–4 and 5.1–5.6, Table 1 and Fig. 10.

<a id="ref-32"></a>[32] Xinhao Cheng et al. [MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs](https://arxiv.org/html/2512.22219v2). [Submission history](https://arxiv.org/abs/2512.22219), v1 submitted 2025-12-22, v2 dated 2026-06-10. [Author's initial release record](https://jiananji.me/), 2025-06-18. [OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/cheng). §§6.1–6.7 and Figs. 9–13.

<a id="ref-33"></a>[33] Benjamin Spector et al. [We Bought the Whole GPU, So We're Damn Well Going to Use the Whole GPU](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main). 2025-09-28. Tables 2–4. [Earlier description confirming the 8-GPU Llama-70B implementation](https://hazyresearch.stanford.edu/blog/2025-09-22-pgl), 2025-09-22.

<a id="ref-34"></a>[34] Osayamen Jonathan Aimuyo, Byungsoo Oh and Rachee Singh. [FlashMoE: Fast Distributed MoE in a Single Kernel](https://proceedings.neurips.cc/paper_files/paper/2025/file/918d938bd209e5b56072777366f8a211-Paper-Conference.pdf). NeurIPS 2025. [Submission history](https://arxiv.org/abs/2506.04667), v1 submitted 2025-06-05 as FlashDMoE. §§4–5 and Figs. 8–12.

<a id="ref-35"></a>[35] Zijian He et al. [VDCores: Resource Decoupled Programming and Execution for Asynchronous GPUs](https://arxiv.org/html/2605.03190v1). 2026-05-04. §§4.2–4.3, 5–6 and Fig. 10. [CUDA launcher at MegaOps's benchmark revision](https://github.com/vdcores/vdcores/blob/fd75b8d/src/runtime.cu#L18-L35).

<a id="ref-36"></a>[36] Kan Zhu et al. [NanoFlow: Towards Optimal Large Language Model Serving Throughput](https://arxiv.org/html/2408.12757v2). [Submission history](https://arxiv.org/abs/2408.12757), v1 submitted 2024-08-22, v2 dated 2025-05-25. [OSDI 2025](https://www.usenix.org/conference/osdi25/presentation/zhu-kan). §§5–6 and Figs. 7–9.

<a id="ref-37"></a>[37] Jinkun Lin, Byungsoo Oh and Rachee Singh. [MegaOps: A Kernel Overlapping Framework with PyTorch-like Modularity and Megakernel Performance](https://arxiv.org/html/2611.16248v1). 2026-11-12. §§2.2–2.3, 5.1–5.2, Figs. 4–6 and Appendix C.

<a id="ref-38"></a>[38] Hazy Research. [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles). 2025-05-27. Fig. 1 and benchmark description.
