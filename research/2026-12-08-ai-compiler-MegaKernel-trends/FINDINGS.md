# MegaKernels — evidence and limitations

**Question.** When does combining inference operators into a MegaKernel reduce end-to-end latency, and how should a compiler schedule heterogeneous compute and communication resources?

**Original investigation window** September 10–December 8, 2026. **Together AI reference trace** December 14, 2024–December 14, 2026. **Historical pass** January 1, 2024–June 30, 2026, checked December 18, 2026. The historical pass addresses single-launch inference at layer scale and above. Sparse discovery, especially in 2024, limits coverage. See [RESEARCH.md](RESEARCH.md) for the original charter and [the historical search record](#historical-discovery--2024-012026-06) for the separately authorized scope.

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
### F030 · Mirage MPK schedules ready tasks on device

**Fact · Background.** MPK compiles a model forward into a single launch per GPU and schedules dependency-ready tasks on device. Qwen3-1.7B tensor-parallel scaling on H100 DGX reports 1.1–1.4× throughput over the serving baselines. §§6.2–6.5 give no baseline release numbers, output tolerances or online tail latencies. [[32]](#ref-32)

**Interpretation.** The comparison bundles scheduling and KV-page management on device, early data preparation and fewer launches. Within MPK, cross-task prefetch gave 1.2–1.3× on the Qwen3-8B final linear layer on B200, and fine-grained compute–communication overlap gave 1.1× per iteration for Qwen3-1.7B on 4× H100. These ablations change different workloads and timing boundaries. F007 provides a separate measurement inside one serving engine. [[6]](#ref-6) [[32]](#ref-32)

<a id="f031"></a>
### F031 · ThunderKittens measured separate small-batch and serving-throughput gains

**Fact · Background.** The May Llama-3.2-1B post fuses the forward pass for BF16 batch-one decode on one H100 and reports over 1.5× against vLLM/SGLang with a 32-token prompt and 128 generated tokens, without speculation. The September Llama-70B post reports Table 4's throughput over 65,536 ShareGPT prompts and completion lengths on an 8-H100 tensor-parallel setup. Tokasaurus with the MegaKernel reached 9,043 output tok/s versus SGLang's 7,387, or 1.224×. The benchmark changes the serving engine. The post gives no exact SGLang revision, Table 4 concurrency, numerical equivalence results or TPOT distribution. [[33]](#ref-33) [[38]](#ref-38)

**Fact · May 27, 2025 · Two-year trace.** The host builds an instruction DAG across the transformer layers and LM head. One GPU kernel interprets it, assigning different warps to data movement and computation. Blocks pass freed shared-memory pages to the next instruction for early weight loading. Dependency counters allow each down-projection task to wait on its own chunk of the intermediate MLP output. This is the decode forward pass through logits. The June 2 code snapshot confirms the host schedule and device interpreter. [[38]](#ref-38) [[43]](#ref-43)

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
| ThunderKittens | Model forward in serving engine | 8× H100, Llama-70B, ShareGPT | SGLang | 7,387 → 9,043 output tok/s | Aggregate throughput. [[33]](#ref-33) |
| FlashMoE | MoE layer | 8× H100, 16K tokens/GPU, top-2/32 | Fastest tested Megatron path | 36.9 → 7.0 ms mean forward | Different precision; Comet excluded at EP8. [[34]](#ref-34) |
| ForgeMegakernel | Decode kernel and SGLang integration | H100 80 GB; serving uses 200 ragged GSM8K prompts | SGLang | 1.21× kernel and 1.11× serving per decoded token, geometric means | Different tested populations. [[6]](#ref-6) |
| Weave | MoE layer and fixed decode | EP8 SM90; 30 layer workloads; five decode configs at 128 tokens/4K context | Fused DeepGEMM-MegaMoE | 1.24× layer and 1.08× fixed decode, geometric means | Fixed decode supplies no queueing or tail latency evidence. [[30]](#ref-30) |
| VDCores | Resource-decoupled persistent executor | H100, GH200, RTX 6000 Pro; four models, fixed batches 1–8, 128 prompt/64 decode steps | Best available baseline per cell from vLLM, SGLang, MPK, TK and Torch+TK | 1.31× geometric-mean offline decode throughput, 1.68× peak, 48 cells | The inspected `fd75b8d` launcher invokes one CUDA executor with both instruction streams. This comparison varies implementations. [[35]](#ref-35) |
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

**Fact · November 26, 2026.** DeepSeek’s MegaMoE release fixes missing asynchronous global proxy fences and tail-task draining. The pinned device code drains asynchronous dispatch stores before publishing readiness and fences asynchronous reads after readiness checks. [[41]](#ref-41)

**Interpretation.** Use an ordered publication and observation protocol at the scope shared by the workers. Recycle buffers only after each consumer and asynchronous transfer finishes. Verify progress under resource constraints and test intermediate states, reduction precision and repeated buffer reuse before timing.

<a id="f039"></a>
### F039 · MegaMoE schedules expert tiles near their weights

**Fact · April 16 background and September 30, 2026 release · Priority zero.** DeepSeek introduced one FP8×FP4 MoE invocation spanning dispatch, first linear, SwiGLU, second linear and combine. September adds optional weight localization and domain-aware SM scheduling. The pinned scheduler takes local tasks first and allows cross-domain stealing above a minimum work threshold. [[39]](#ref-39) [[40]](#ref-40)

**Fact · November 26, 2026 release.** DeepSeek extends the invocation with optional RMSNorm after combine, batches dispatch pulls, and reports reduced atomic traffic. The pinned FP8×FP4 launcher issues one device launch. [[41]](#ref-41)

**Interpretation.** Add a data-locality cost to MoE scheduling alongside worker balance. September’s power and clock figures leave end-to-end impact open. November supplies no isolated latency measurements for its changes. [[40]](#ref-40) [[41]](#ref-41)

<a id="f040"></a>
### F040 · Separate launches recover most of one H100 MegaKernel’s throughput

**Fact · November 16, 2026 · Priority zero.** For BF16 batch-one Llama 1B decode on H100, Together AI reports 669 tokens/s for Torch Compile, 864 with CUDA Graphs, 953 with programmatic dependent launch (PDL) and an immediate consumer wait, and 975 after delaying the wait until the first dependent read to let the consumer preload weights. Its handwritten MegaKernel reached 990 tokens/s. Four of five tested in-kernel dependencies per layer required a full or effectively full barrier. At down-projection to QKV, bandwidth contention canceled the early-load benefit. The B200 headline chart puts Graphs plus PDL at 1,249 versus 1,649 tokens/s for the handwritten MegaKernel, about 76% in that comparison. [[42]](#ref-42)

**Interpretation.** Compare against separate kernels with early input loading. This author-reported result shares ThunderKittens lineage, changes operator implementations, and leaves request-level latency open. [[42]](#ref-42)

<a id="f041"></a>
### F041 · FlashInfer's fused MoE backends have a workload crossover

**Fact · September 22, 2026 · Priority zero.** FlashInfer's per-rank persistent kernel fuses dispatch, quantization, both expert GEMMs and combine. Its layer API also offers split communication and compute for configurations constrained by topology or data type. For DeepSeek-V4-Flash on 8× SM100, the authors' layer microbenchmark at 512 tokens/rank reports 189.4 µs for CuTe DSL NVFP4 with BF16 combine versus 154.7 µs for the already fused DeepGEMM backend. At 8,192 tokens/rank those times are 1,104.8 and 1,320.4 µs, and NVFP4 combine brings the tuned variant to 772.2 µs. In vLLM 0.25.1 on the same model and EP8 hardware, the reported end-to-end throughput gains range from 1.061× to 1.195× versus native DeepGEMM. The NVFP4 path casts the MX checkpoint. FlashInfer gates quality using 200 GSM8K questions and reports reference, multi-rank equivalence and graph replay tests. [[44]](#ref-44)

**Interpretation.** Choose the layer backend against its token count, topology and precision budget. The crossover compares different fused implementations. The post's split benchmark also changes the transport and timing conditions, so it leaves Together's 17% dispatch-only split claim unresolved. [[42]](#ref-42) [[44]](#ref-44)

<a id="f042"></a>
### F042 · Together moves optimization to the forward-pass source and serving measurements

**Fact · November 4, 2026 · Priority zero.** Together Compiler hot-reloads candidate forward functions in a long-lived inference process and recaptures CUDA/HIP graphs for measurement. This engine can run multiple GPU kernels per forward pass, including selectively persistent operators. In the B200 GLM 5.3 optimization, fast screening and higher-fidelity measurement tested 1,354 versus 168 candidates for a slow tier alone and found a 7.2% faster candidate. For batch-one Llama-3.2-1B-Instruct at a 32-token input, Fig. 6 sweeps output length on H100/B200 and reports up to 1.7× decode throughput against open MegaKernels. The later B200 blog chart reports 2,118 versus 1,649 output tokens/s against the handwritten MegaKernel. Appendix A.2 links the baseline repositories and omits their exact revisions and benchmark-specific numerical tolerances. [[42]](#ref-42) [[45]](#ref-45)

**Fact · Routing sensitivity.** Together's Appendix C.1, Fig. 13(c) reports that moving dispatch to the copy engine changed MoE layer time versus Cursor's Mixture-of-Kittens by +9.7% under balanced routing and −6.9% under imbalanced routing on GB300. The paper describes large batches and leaves the exact comparator revision and inference workload configuration open. Cursor's original artifacts describe training. [[42]](#ref-42) [[45]](#ref-45) [[46]](#ref-46)

**Interpretation.** The authors dropped BlockIR as the agent's editing interface after it hid host-side optimizations, and found that enforced knowledge hubs and experiment logs could slow search. The paper retains profiling and verification. Oleg's proposal for optional compiler diagnostics has a distinct test: give both agents source access and the same profiling, verification and trial budget, then measure whether the added feedback improves time to a correct, faster result. [[42]](#ref-42) [[45]](#ref-45)

<a id="f043"></a>
### F043 · Intel kept a narrow MLP's intermediate activations in registers across layers

**Fact · March 26, 2024 · Priority zero.** Yuan et al. fuse the forward pass of a fixed-width, arbitrary-depth MLP on Intel Data Center GPU Max 1550. The fused SYCL kernel stages each layer's weights in shared local memory, retains intermediate activations in the general register file and writes the final output. The implementation supports widths of 16, 32, 64 and 128, with large-register mode required for the discussed eight-row mapping above width 64. In the width-64 nonlinear approximation benchmark, Table I reports 0.083 s for the SYCL inference workload and 0.236 s for the fully fused CUDA implementation on H100, a 2.84× ratio. The paper matches the workload and architecture of the MLP and measures the forward calculation. It also uses different accelerators and implementations. [[48]](#ref-48)

**Interpretation.** This is a whole narrow-MLP forward pass for applications such as function approximation and neural rendering. The capacity assumptions in §III-A explain why the same register reuse cannot be assumed for wider transformer layers. The cross-device timing cannot isolate the effect of fusion. [[48]](#ref-48)

<a id="f044"></a>
### F044 · Alpha-MoE fused expert compute and local combine within a tensor-parallel shard

**Fact · December 1, 2025 · Priority zero.** Alpha-MoE's FP8 W8A8 Hopper kernel takes routed tokens and runs up/gate projection, SwiGLU, activation quantization, down projection and local combine in one launch. The router and global all-reduce are outside that launch. With narrow intermediate shards, the down-projection block can keep intermediate activations in shared memory and overlap weight loading with compute. Its TP16-shaped DeepSeek microbenchmark on H100, at batch 8,192 with 256 experts plus one shared expert, hidden size 7,168 and per-shard intermediate width 128, reports 0.956 ms against 1.860 ms for the five-kernel SGLang baseline. The report also benchmarks Qwen3-Next-80B and DeepSeek-R1 in SGLang and gives a GSM8K accuracy spot check for DeepSeek-R1. [[47]](#ref-47)

**Interpretation.** The approximately 1.95× kernel ratio compares the fused expert path with a baseline that also uses a different down-projection implementation. The authors identify down projection as the largest contributor. Full-layer communication and serving behavior require their own measurements. [[47]](#ref-47)

<a id="f045"></a>
### F045 · AMD advances 64 Qwen layers inside one verification kernel

**Fact · October 18, 2026 · Priority zero.** AITER maps `m8_long` to [verify_m8_long.py](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L1-L6). Its [device loop](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L287-L297) advances to [layer 63 and exits](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3287-L3325) on the normal path. The HIP wrapper selects an ordinary launch during graph capture and a cooperative launch otherwise. The vLLM adapter imports KV data before verification and exports accepted state separately. [[49]](#ref-49)

**Interpretation.** This qualifies as a model-scale MegaKernel for verification. The surrounding speculative decoding cycle still has multiple GPU operations. Static source inspection cannot establish a fusion-only speedup. No MI355X run was performed. [[49]](#ref-49)

<a id="f046"></a>
### F046 · Block IDs assign work and context length sets the attention split

**Fact · October 18, 2026 · Priority zero.** In `m8_long`, layers 3, 7, …, 63 use full attention. In the recurrent branch blocks 0–191 run `core_stage`, 192–255 run `core_tail_stage`, and 240–247 then prefetch up-projection weights into their chiplet’s L2. Before an attention layer, blocks 192–255 also copy context. [Layer branch](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3125-L3138) · [Recurrent schedule](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3194-L3228) · [L2 prefetch](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L2969-L2992) [[49]](#ref-49)

**Fact.** Above 16,384 positions, the eight-row path uses two 16 KiB tile buffers per wave. Block b takes tasks b, b + 256, … across four KV heads and up to 64 splits. At 16,385 positions, the split spans 288 tokens, giving 57 splits and 228 tasks. The reduction recomputes the same partition. [Tile buffers and task arithmetic](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L2311-L2333) · [Reduction](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L2602-L2612) · [Threshold](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3146-L3157) [[49]](#ref-49)

**Interpretation.** Workgroup roles are explicit. Runtime input length changes the amount of parallel work. A profile around the threshold would show whether tile reuse offsets changes in idle time.

<a id="f047"></a>
### F047 · Different dependencies use different synchronization scopes

**Fact · October 18, 2026 · Priority zero.** Each of 48 recurrent heads has four producers. Each drains outstanding memory operations, synchronizes its workgroup and publishes the phase number. One wave checks the four peers before finalization. Attention uses a grid rendezvous before reduction. The last layer also synchronizes around final normalization. [Peer protocol](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L2919-L2948) · [Consumer](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3194-L3205) · [Attention](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3156-L3163) · [Final layer](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3287-L3311) [[49]](#ref-49)

**Fact.** Across layers, the binding aliases the previous down projection and residual as inputs. In the normalization step, each chunk publishes an epoch and a floating-point partial together. Eight lanes check the tags for one row, combining readiness with lane shuffles. The up projection uses a separate chiplet-local release word. [Buffer aliases](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/binding.py#L112-L119) · [Chunk exchange](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L549-L568) · [Local polling](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L139-L183) · [Next layer](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L3115-L3122) [[49]](#ref-49)

**Interpretation.** The compiler needs to know which producers each consumer depends on and when their storage can be reused. A workgroup barrier alone covers only threads in that group.

<a id="f048"></a>
### F048 · A verification round owns mutable state across launches

**Fact · October 18, 2026 · Priority zero.** The wrapper defaults to `m8`. This inspection follows `m8_long`. Both use a single-sequence interface. If the cached slot matches, the import starts at the smaller of the cached length and current base. Otherwise it starts at zero. Commit writes the accepted prefix back to recurrent, convolution and KV caches. The next verification reuses logits. [Interface](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/vllm_engine.py#L3-L10) · [Import range](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/vllm_state_kernels.py#L51-L58) · [Verification and commit](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/vllm_engine.py#L120-L153) [[49]](#ref-49)

**Fact.** Setup clears counters and advances a bounded epoch. The kernel derives phase tags from the command and layer. Peer polling checks failure and limits retries. HIP uses a cooperative launch outside capture. During capture it records an ordinary launch and relies on exclusive execution for residency. [Setup](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/vllm_state_kernels.py#L64-L76) · [Command](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L85-L90) · [Layer](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L287-L300) · [Timeout](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L2929-L2948) · [HIP](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/hip.py#L88-L101) [[49]](#ref-49)

**Hypothesis.** Concurrent use of one round could overwrite pending results. Test alternating requests first, then independent instances on two streams. Compare logits and committed cache state against serial execution, record timeout flags and measure tail latency. Generation tags identify fresh data but provide no ownership lock.

<a id="f049"></a>
### F049 · AMD measures the complete speculative decode path

**Fact · AMD test configuration, checked December 21, 2026.** On one MI355X, AMD compared two ATOM paths for Qwen3.8-27B on ROCm 10.0 with one hardware queue, greedy decoding and one request at a time. It averaged each request’s token rate after the first token. Both paths use MXFP4 model weights and seven DFlash2 drafts. The regular path keeps the LM head and drafter in BF16. The optimized path lowers their precision, runs a persistent drafter and captures the speculative round in a GPU graph. The vLLM adapter in F045 illustrates the launch boundary. AMD measured the ratios below in ATOM. [[49]](#ref-49)

| Workload | Prompts | Regular tokens/s | Optimized tokens/s | Ratio |
|---|---:|---:|---:|---:|
| GSM8K | 128 | 535 | 1,091 | 2.04× |
| HumanEval | 128 | 443 | 913 | 2.06× |
| MT-Bench first turns | 80 | 412 | 824 | 2.00× |

**Interpretation.** AMD’s GSM8K figures imply 5.6 accepted tokens / 5.11 ms ≈ 1,096 tokens/s, consistent with the reported rate given rounding and averaging. AMD reports a 10–25% slowdown for the optimized path with four hardware queues instead of one. Queue sensitivity alone cannot identify the bottleneck. AMD lists separate quality evaluations on GSM8K, HumanEval, GPQA-Diamond and MMLU-Pro. These do not establish identical logits or accepted prefixes between benchmark paths. [[49]](#ref-49)

**Hypothesis.** Keeping the layer loop on device reduces gaps between layers. Replay identical candidate tokens and cache snapshots through one launch and a per-layer graph with matched operators, precision and workgroup assignments. Check logits, accepted prefixes and committed state first. Trace launch gaps, barrier waits, HBM traffic and active waves across the context switch in F046. Report verification time separately from round time and tokens per second. No device measurements or concurrent-request scaling results were obtained here.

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

<a id="historical-discovery--2024-012026-06"></a>
### Historical discovery · 2024-01–2026-06

**Stage:** Discovery · **model:** `gpt-6-luna` · **requested effort:** high; runtime verified by parent. **Search date:** 2026-12-18. **Scope:** broad historical search authorized by Oleg, superseding the earlier Together-only reference restriction; January 2024–June 2026. Searched the same paired query concepts in five half-year windows: `"inference megakernel(s)" layer` and `"persistent fused inference" kernel`, with each window’s dates appended. Screened search results for primary artifacts, excluded superkernel and Ascend results, and cross-checked listed prior sources. Search-engine date filtering was noisy; this is a bounded candidate search, not an exhaustive bibliography. Entries below have now been filtered; decisions concern relevance, while prior sources are reused rather than duplicated.

| Half-year | Primary candidate and first public date | Relevance / status |
|---|---|---|
| **2024 H1** | [Yuan et al., *Fully-fused Multi-Layer Perceptrons on Intel Data Center GPUs*](https://arxiv.org/abs/2403.17607), 2024-03-26 (v1) | **Keep:** single fused narrow-MLP forward across multiple layers in non-LLM applications. See [F043](#f043). [[48]](#ref-48) |
| **2024 H2** | [Zhu et al., *NanoFlow*](https://arxiv.org/abs/2408.12757), 2024-08-22 (v1; v2 2025-05-25) | **Keep as comparator:** overlaps heterogeneous compute, memory and networking through duplicated operations and nano-batches; this is a multi-kernel serving schedule, not a persistent fused invocation. Reuse [[36]](#ref-36). |
| **2025 H1** | [Spector et al., *Low-Latency Llama*](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), 2025-05-27; [Cheng et al., Mirage MPK release](https://github.com/mirage-project/mirage), 2025-06-18 | **Keep:** Hazy reports a whole-model single-kernel decode result. MPK publicly demonstrated whole-model decode in one launch per GPU for its supported workload. [[38]](#ref-38) [[32]](#ref-32) |
| **2025 H2** | [Spector et al., *We Bought the Whole GPU…*](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main), 2025-09-28; [Aleph Alpha, *A Megakernel for Faster Tensor Parallel Inference*](https://aleph-alpha.com/wp-content/uploads/Alpha-MoE_A-Megakernel-for-Faster-Tensor-Parallel-Inference_Report.pdf), 2025-12 | **Keep as separate categories:** Hazy reports a whole-model tensor-parallel Llama-70B kernel [[33]](#ref-33); Alpha-MoE fuses the expert forward and local combine within a tensor-parallel shard. See [F044](#f044). Aleph Alpha's official blog is dated 2025-12-01; the report says December 2025, so use Dec 1 as the first public date [[47]](#ref-47). |
| **2026 H1** | [Mirage MPK v2](https://arxiv.org/abs/2512.22219v2), 2026-06-10 | **Keep as revision, not independent origin:** updates compiler/runtime paper with multi-GPU inference results; reuse [[32]](#ref-32). Query results returned little additional primary work in this interval; coverage is limited. |
| **Cross-window, already catalogued** | [FlashMoE](https://arxiv.org/abs/2506.04667), [VDCores](https://arxiv.org/abs/2605.03190), [DeepSeek MegaMoE](https://github.com/deepseek-ai/DeepGEMM/pull/304) | **Keep with scope labels:** FlashMoE is a single-launch distributed MoE layer [[34]](#ref-34); VDCores runs full-model decode on a persistent interpreter, with one CUDA launch in the inspected benchmark revision [[35]](#ref-35); DeepSeek MegaMoE is a fused MoE layer and dated background from April 2026 [[39]](#ref-39). These existing source numbers are reused. |

**Coverage note.** Two identical query concepts were run for each of the five windows. The 2024 queries surfaced mostly later material, so the 2024 H1 Intel paper came from the parent’s supplementary discovery and was checked directly on arXiv; NanoFlow was confirmed from its arXiv record. Existing source references above were reused rather than duplicated. The 2025 and 2026 search results also surfaced later-year or non-primary pages; these were not counted as candidates. No claim of absence is made for intervals with sparse results.

**Filtering checkpoint · 2026-12-18.** Runtime-verified `gpt-6-luna` / requested high effort (verification supplied by parent). Decisions above distinguish whole-model or layer-level single-launch evidence from multi-kernel comparators and compiler/runtime systems. Reused existing source IDs 34, 35, and 39; added source 47 only for the verified Alpha-MoE first-public date. No candidate was excluded as irrelevant after this pass.

<a id="historical-count-ledger"></a>

### Historical count ledger · 2026-12-18

Count each distinct technical contribution once in its first verified half-year. The threshold is one device launch per participating GPU spanning the forward computation of a layer-scale region or more. Record which operations lie outside that launch. A new measured communication architecture counts as a contribution even when it shares a research line. Revisions and descriptions of the same contribution count once.

| First public half-year | Verified contributions | Dated evidence |
|---|---:|---|
| 2024 H1 | 1 | March 26 · Intel narrow MLP forward across multiple layers. Non-LLM evidence. [[48]](#ref-48) |
| 2024 H2 | 0 | August 22 · NanoFlow is a multi-kernel LLM serving comparator with operation co-scheduling. [[36]](#ref-36) |
| 2025 H1 | 3 | May 27 · Hazy Llama-1B single-GPU decode forward. June 5 · FlashMoE single persistent dispatch–expert–combine forward per rank, measured as a layer microbenchmark. June 18 · Mirage MPK whole-model decode compilation and GPU runtime, documented in detail June 19. [[38]](#ref-38) [[34]](#ref-34) [[32]](#ref-32) |
| 2025 H2 | 2 | September 22 · Hazy Llama-70B tensor-parallel decode over eight GPUs, with the full description and serving result dated September 28. Same line as the May work, with new in-kernel inter-GPU scheduling. December 1 · Alpha-MoE expert forward and local combine per GPU, with routing and global all-reduce outside. The December 22 MPK v1 paper documents the June release. [[33]](#ref-33) [[47]](#ref-47) [[32]](#ref-32) |
| 2026 H1 | 2 | April 16 · DeepSeek MegaMoE FP8×FP4 dispatch–expert–combine release. May 4 · VDCores full-model offline decode on a persistent interpreter, with one CUDA launch in the previously inspected benchmark revision. The May 25 mKernel release benchmarks individual fused stages and lists full-layer fusion on its roadmap. June 10 MPK v2 revises the existing contribution. [[39]](#ref-39) [[35]](#ref-35) [[27]](#ref-27) [[32]](#ref-32) |

A complete-layer threshold that requires the global combine removes Alpha-MoE from 2025 H2. An LLM-only threshold removes Intel from 2024 H1. The zero in 2024 H2 means no qualifying contribution was verified in this bounded pass. [[47]](#ref-47) [[48]](#ref-48)

**Analysis checkpoint · 2026-12-18.** Runtime-verified `gpt-6.2-sol` with requested medium effort, confirmed by the parent. Read the Intel and Alpha-MoE reports and promoted [F043](#f043) and [F044](#f044). Checked VDCores v1 §§4.3, 5 and 6.1 for the persistent executor and full-model workload. Its launch count uses the prior code inspection at `fd75b8d`, which could not be reopened in this pass. Checked the release dates and scope of MPK, Hazy, FlashMoE, NanoFlow, mKernel and DeepSeek MegaMoE. Same-model serving comparisons with matched precision and request-level latency remain open. [[27]](#ref-27) [[32]](#ref-32) [[33]](#ref-33) [[34]](#ref-34) [[35]](#ref-35) [[36]](#ref-36) [[38]](#ref-38) [[39]](#ref-39) [[47]](#ref-47) [[48]](#ref-48)

**Synthesis checkpoint · 2026-12-18.** The parent verified `gpt-6.2-astra` at high effort. The [half-year comparison](REPORT.md#historical-half-years) distinguishes seven whole-forward or dispatch-through-combine contributions and one partial expert path. Matched serving measurements remain open. [F032](#f032) · [F043](#f043) · [F044](#f044) [[34]](#ref-34) [[47]](#ref-47) [[48]](#ref-48)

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

### Industry-source Discovery checkpoint · 2026-12-11

**Stage:** Discovery · **model:** `gpt-6-luna` · **requested effort:** high; runtime metadata verified by parent for session `01a263a2-a497-7b22-8f91-8069f92aebf0`. **Scope:** 12 bounded searches (6 English, 2 Chinese, 4 Russian); targeted industry/lab primary sources and mechanism terms. No REPORT edits.

**Filtering checkpoint · 2026-12-11.** **Stage:** Filtering · **model:** `gpt-6-luna` · **requested effort:** high; route verified by parent. Reviewed only these saved candidates. Dates below are source publication/change dates: GitHub PR merge/release artifacts for DeepGEMM and the page's explicit publication date for Together AI. This is not a new paper publication date. The Together post is primary engineering evidence for its authors' work, but shares ThunderKittens lineage and does not independently corroborate ThunderKittens.

| Candidate | First public date | Origin and one-line relevance | Filtering |
|---|---|---|
| [DeepGEMM public release #432](https://github.com/deepseek-ai/DeepGEMM/pull/432) | 2026-09-10 (PR release change) | DeepSeek-AI. Mega Gate and Mega mHC fuse operator groups, but the release adds no distinct dependency or resource-scheduling mechanism for the investigation's layer-or-larger MegaKernel scope. | **Exclude:** narrow operator fusion only; no added mechanism for this scope. |
| [DeepGEMM public release #462](https://github.com/deepseek-ai/DeepGEMM/pull/462) | 2026-09-30 (PR release change) | DeepSeek-AI. Locality-aware Mega MoE uses domain-aware SM scheduling and pipeline changes, a candidate for routing-sensitive data placement and scheduling. | **Keep:** distinct locality/scheduling mechanism. Treat claimed local clock/benchmark deltas as unverified, not end-to-end speedup; same source lineage as #525. |
| [DeepGEMM public release #525](https://github.com/deepseek-ai/DeepGEMM/pull/525) | 2026-11-26 (PR release change) | DeepSeek-AI. MegaMoE fused RMSNorm and low-latency updates include synchronization/fence and task-draining changes. | **Keep:** distinct synchronization/correctness evolution in the same MegaMoE implementation; no isolated speedup claim established here. |
| [Last year we built megakernels. This year we deleted them](https://www.together.ai/blog/road-to-together-compiler) | 2026-11-16 (blog publication) | Together AI engineering by Dylan Lim, Reyna Abhyankar and Simran Arora. Reports 975 vs. 990 tokens/s for CUDA Graphs + fine-grained PDL vs. a Llama 1B H100 MegaKernel (98% throughput), and discusses dependency granularity, lookahead weight prefetch, bandwidth contention and when separate launches suffice. | **Keep:** directly tests the invocation-boundary premise and supplies controls/counterexamples. Author-reported, one workload; not independent corroboration of its ThunderKittens lineage. |

**One targeted Filtering query.** Exact query: `site:docs.nvidia.com/cuda/cuda-programming-guide Programmatic Dependent Launch griddepcontrol.wait prefetch producer kernel official NVIDIA archived 2026`. Opened NVIDIA's [archived CUDA 13.4.2 PDL guide](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html) and the [current fine-grained synchronization guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/fine-grained-synchronization.html). **Decision: defer as technical background; first public date unknown in this pass.** It clarifies that a dependent successor can run independent preamble work before its producer completes, while dependent reads require `cudaGridDependencySynchronize` or explicit fine-grained readiness; overlap is opportunistic, not guaranteed. This explains the dependency mechanism, but is not a MegaKernel performance result or an in-window discovery.

**Coverage and gaps.** The Chinese DeepSeek lead was followed to the official DeepGEMM release artifacts above. Search results in Russian were explanatory or unrelated; no Russian-team primary source met the charter scope. Targeted searches did not surface qualifying new primary sources from Meta, OpenAI, ByteDance or Alibaba. A Google TPU ragged-attention paper surfaced but its arXiv version is from April 2026 and it fuses a single attention kernel; exclude from this in-window MegaKernel candidate set. Current DeepEP README includes releases newer than the window, so do not date its present content as an in-window change without pinning a historical revision. #462 and #525 are distinct changes within one DeepSeek codebase, not independent corroborating origins. Coverage is targeted, not exhaustive.

**Analysis checkpoint · 2026-12-11.** Runtime-verified `gpt-6.2-sol` / requested medium effort (session `01a263a7-5f72-7830-a421-89113f2598ea`). Verified release descriptions and merge revisions, the pinned MegaMoE scheduler, launcher and device synchronization, and Together AI Part 2. Promoted F039–F040 and updated F038. Open checks include matched-operator comparisons, per-change MoE latency, and serving tail latency. [[39]](#ref-39) [[40]](#ref-40) [[41]](#ref-41) [[42]](#ref-42)

<details>
<summary>Exact Discovery queries (12 total)</summary>

**English**

1. `site:github.com/DeepSeek-AI OR site:github.com/deepseek-ai DeepEP DeepGEMM MegaMoE 2026 September December fine grained scheduling`
2. `NVIDIA 2026 September December inference megakernel persistent kernel launch overhead dependencies prefetch`
3. `Meta Google OpenAI ByteDance Alibaba 2026 inference megakernel compiler launch transitions fine grained dependencies`
4. `DeepSeek technical blog DeepEP DeepGEMM routing compute communication overlap 2026`
5. `site:github.com/togethercomputer "megakernels" "PDL" "prefetch" 2026 blog`
6. `site:github.com OR site:engineering.fb.com OR site:research.google/blog 2026 inference persistent kernel scheduling dependencies prefetch MoE ByteDance Alibaba`

**Chinese**

7. `2026年9月 10月 11月 12月 DeepSeek MegaMoE DeepEP DeepGEMM 融合 内核 细粒度 依赖 通信 计算 重叠`
8. `大模型推理 MegaKernel 持久化内核 kernel launch 开销 预取 中间结果复用 2026 英伟达 字节 阿里`

**Russian**

9. `2026 мегаядеро LLM инференс persistent kernel запусков мелкозернистые зависимости prefetch промежуточные данные`
10. `DeepSeek DeepEP DeepGEMM MegaMoE перекрытие вычислений и коммуникаций ядро ноябрь 2026`
11. `site:yandex.ru OR site:habr.com 2026 инференс MoE перекрытие вычислений коммуникаций ядро CUDA граф зависимостей`
12. `site:sberdevices.ru OR site:github.com/sberdevices 2026 LLM инференс fused kernel запуск ядер предвыборка зависимость`

</details>

**Follow-up search coverage · December 11.** The 12 Discovery queries, one English Filtering query and four follow-up queries bring the total to 17 (7 English, 3 Chinese, 7 Russian). The Chinese search led to DeepSeek’s primary releases. Two Russian-language results illustrate why the language of discovery and the origin of evidence are recorded separately. [[40]](#ref-40) [[41]](#ref-41)

| Follow-up query | Language |
|---|---|
| `MegaKernel мегаядра инференс CUDA DeepSeek Яндекс Сбер 2026` | Russian |
| `DeepSeek MegaMoE 融合 通信 计算 调度 2026 技术` | Chinese |
| `"мегаядра" GPU инференс` | Russian |
| `"MegaKernel" "инференс"` | Russian |

- **Duplicate.** A [Russian translation of Together AI’s post](https://dev48.org/ru/articles/v-proshlom-godu-my-sozdali-megakernely-v-etom-udalili-ih-put-k-together-compiler) describes the same experiment as F040. Its measurements count once under Together AI. [[42]](#ref-42)
- **Defer.** A [Russian-language lead](https://neuralbox.tech/runanywhereai-trnrt) points to [RunAnywhere’s trnrt repository](https://github.com/RunanywhereAI/trnrt). RunAnywhere describes one kernel per layer half on Trainium2. The repository was created October 30 and last pushed December 7 when checked December 11, 2026. The first public date of the NKI feature remains unverified. RunAnywhere is an independent developer. Its reported performance includes other changes. Keep this as a partial-layer ASIC lead pending a dated revision and an isolated comparison.

**Synthesis checkpoint · December 11.** Runtime-verified `gpt-6.2-astra`, requested high effort (session `01a263aa-17e5-7d73-b3a2-6023c7610025`). Updated the four-problem section with DeepSeek’s optional normalization, locality-aware scheduling and correctness fixes, plus Together AI’s bandwidth limit and separate-kernel comparison. Isolated DeepSeek timings and an independent matched-operator reproduction of Together AI’s result remain open. [F038](#f038) · [F039](#f039) · [F040](#f040) [[40]](#ref-40) [[41]](#ref-41) [[42]](#ref-42)

### Together AI backward-reference Discovery checkpoint · 2026-12-14

**Stage:** Discovery · **model:** `gpt-6-luna` · **requested effort:** high; runtime metadata verified by parent (session `01a2753a-d459-7ea2-9b0d-fffdb0f270dc`). **Scope:** backward-reference tracing from the Together AI post only, with the requested window 2024-12-14–2026-12-14. No broad web searches; no REPORT or charter edits. Existing source IDs are reused for the Together post [[42]](#ref-42) and the Hazy Research post [[38]](#ref-38).

| Candidate / date | Reachability path and link evidence | Discovery relevance / boundary | Filtering |
|---|---|---|---|
| [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) · 2025-05-27 | Together post → Hazy post: the word “megakernels” in the sentence “some of the first AI megakernels” is linked to this post (depth 1). | Earlier whole-model Llama-1B implementation; persistent SM instruction scheduling, shared-memory paging, dependency counters, and chunk-level MLP readiness. | **Keep as dated background.** Shared Together/Hazy lineage, not independent corroboration. |
| [HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels) · first public code date unknown | Hazy post → repository: “open-sourcing all of our code here” (depth 2). The repo page exposes `demos/low-latency-llama` and a ThunderKittens submodule pinned at `664c108`. GitHub API date/revision lookup failed in this environment. | Primary implementation lead for the whole-model kernel and interpreter. | **Defer.** The current repository page is reachable, but a dated revision was not pinned; do not infer publication date from current branch contents. |
| [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) · publication/revision date unknown | Hazy post → CUDA docs: “Programmatic Dependent Launch” is linked from its launch-ahead discussion (depth 2). The page could not be opened in the web reader. | Technical background for the coarse PDL dependency boundary. | **Defer.** Unopened and undated documentation, not a MegaKernel result. |
| [ThunderMLA: FlashMLA, Faster and Fused-er!](https://hazyresearch.stanford.edu/blog/2025-03-04-thundermla) · 2025-03-04 | Hazy post → ThunderMLA: “infrastructure underlying ThunderMLA” (depth 2). | Same interpreter/template lineage; its measured target is an attention decode kernel, below layer-or-model scope. | **Exclude from qualifying results.** Keep as attribution only; attention-kernel fusion is below scope. |
| [Together Compiler: Continual Compilation for AI inference](https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference) · 2026-11-04 | Together post → this article: the body says “You can read much more about this through our Tiered Persistent Engine in our earlier blog post” and links “earlier blog post” (depth 1). | Later compiler endpoint: persistent hot-reload engines, agent experiment throughput/fidelity, cost model, and a Llama-1B Megakernel comparison. | **Keep.** Relevant agent/compiler system; same Together/Hazy research lineage as the root, not an independent origin. |
| [Together Compiler: Continual Compilation for AI Inference](https://arxiv.org/abs/2611.14681) · 2026-11-10, v1 | Together Compiler article → arXiv: its “Paper” link resolves to arXiv:2611.14681 (depth 2). The intervening article is linked directly from root text as above. | Primary paper on the persistent engine and continual agent loop; reports up to 1.7× over hand-written MegaKernels for Llama 1B, plus wider engine comparisons. | **Keep; deduplicate with the blog as one origin.** Favor the dated paper for detailed technical verification. |
| [MegaMoE in FlashInfer: Fused Expert-Parallel MoE Kernels](https://flashinfer.ai/2026/09/22/mega-moe.html) · 2026-09-22 | Root post → named system “FlashInfer’s MegaMoE” in the sentence reporting 17% faster after factoring dispatch into its own kernel (depth 1; exact-name lookup resolved the primary post). | Inference MoE layer with fused and split backends and a fused-backend crossover. | **Keep.** Directly pertinent inference-layer split/fused decision; author-reported root comparison needs matched-workload checking. |
| [Mixture-of-Kittens: MoE Megakernel for NVL72s](https://arxiv.org/abs/2609.36070) · 2026-09-28, v1; [Cursor engineering post](https://cursor.com/blog/mixture-of-kittens) · 2026-08-04 | Root post → named system “Mixture of Kitten’s MoE megakernel” in the sentence comparing dispatch moved to the copy engine (depth 1; exact-name lookup resolved the paper and origin post). | The primary paper and post describe a whole MoE layer on NVL72s with communication-compute overlap, but explicitly for training. | **Defer as comparator.** The root cites it in an inference claim, while the source describes training; verify the exact MoK port/workload before treating the 6.9% figure as in-scope evidence. The two artifacts are one origin. |

**Lineage and coverage.** The root post’s Megakernel account is explicitly connected to the Hazy implementation; Dylan Lim and Simran Arora appear as authors on both posts, and Hazy thanks Together AI for GPU resources. Count this as one shared Together/Hazy line. The FlashInfer and Cursor/MoK sources are separate organizations, but MoK’s source is training-focused; FlashInfer provides a distinct in-window inference layer result. **Ten unique content artifact pages were opened:** Together root, Hazy Llama-1B post, Hazy repository, ThunderMLA post, Together Compiler blog, alphaXiv paper landing page, arXiv Together Compiler paper, FlashInfer MegaMoE post, MoK arXiv paper, and Cursor MoK post. **One additional pertinent link was screened but inaccessible:** NVIDIA CUDA guide. Excluding two exact-name resolution lookups, **broad search queries: 0; targeted lookup queries: 2** (Mixture-of-Kittens and FlashInfer MegaMoE). No dated 2024 artifact was found on the traced path. Related-post cards, nav, footers and author profiles were not followed. GitHub API reads for Hazy and FlashInfer could not connect; no revision dates are claimed.

**Filtering checkpoint · 2026-12-14.** **Stage:** Filtering · **model:** `gpt-6-luna` · **requested effort:** high; same runtime-verified route as Discovery. Reviewed only artifacts in this reference path. Keep: dated whole-model Hazy background, in-window Together Compiler blog/paper, and FlashInfer’s in-scope inference layer post. Defer: Hazy code pending a pinned dated commit, undated inaccessible CUDA documentation, and Mixture-of-Kittens pending evidence that the cited copy-engine comparison uses an inference-relevant implementation. Exclude: ThunderMLA result because it measures attention-kernel fusion below the specified layer/model scope. Together Compiler blog/paper are duplicates within one origin. No findings or report edits in this stage.

**Analysis checkpoint · 2026-12-14.** **Stage:** Analysis · **model:** `gpt-6.2-sol` · **requested effort:** medium; runtime metadata verified by parent (session `01a27540-6068-7111-ad33-45273c1d56e1`). Updated [F031](#f031) and [F040](#f040), and added [F041](#f041) and [F042](#f042). Verified six qualifying artifacts in detail (Hazy blog and pinned code, Together root, Together Compiler blog and v1 paper, FlashInfer blog), from two inference research origins. Also checked Cursor's blog and arXiv abstract as comparator context. No additional discovery queries. June 2 pins the inspected Hazy code after the May 27 blog. No dated 2024 artifact reached. [[38]](#ref-38) [[42]](#ref-42) [[43]](#ref-43) [[44]](#ref-44) [[45]](#ref-45) [[46]](#ref-46)

- **Open.** Reproducing the copy-engine result requires the MoK revision or port and the matched inference workload and GB300 layout. The 17% FlashInfer split requires a matched dispatch-only ablation. The traced path supplies no independent reproduction of either comparison. [[42]](#ref-42) [[44]](#ref-44) [[45]](#ref-45) [[46]](#ref-46)

**Synthesis checkpoint · 2026-12-14.** Synthesis used `gpt-6.2-astra` at the requested high effort, verified by the parent against session `01a27544-200b-73e3-802d-cd99c1847ac9`. The report’s [two-year trace](REPORT.md#two-year-trace-from-together-ai) draws on [F031](#f031), [F040](#f040), [F041](#f041) and [F042](#f042). Discovery opened ten pages and screened one inaccessible guide, using two exact-name lookups and zero broad queries. Analysis verified six qualifying primary artifacts across two inference research origins. Evidence begins in May 2025 and ends in November 2026. Attribution still requires matched operator and precision baselines, the exact Mixture-of-Kittens inference comparator, and independent reproduction. [[38]](#ref-38) [[42]](#ref-42) [[43]](#ref-43) [[44]](#ref-44) [[45]](#ref-45) [[46]](#ref-46)

## Sources

<a id="ref-5"></a>[5] Xinwei Qiang et al.. [Understanding GPU Megakernels: Why Residency Can Mislead](https://arxiv.org/html/2611.00495v1). [Submission history](https://arxiv.org/abs/2611.00495). 2026-10-31. §§3–6.

<a id="ref-6"></a>[6] Leshan Li et al.. [ForgeMegakernel](https://arxiv.org/html/2609.12379v1). [Submission history](https://arxiv.org/abs/2609.12379). 2026-09-11. §§4–6, Fig. 3 and Table 2.

<a id="ref-7"></a>[7] Chutong Ding et al.. [OverlapAdvisor](https://arxiv.org/html/2611.11857v1). [Submission history](https://arxiv.org/abs/2611.11857). 2026-11-09. §§6.1–6.5, Figs. 9–12.

<a id="ref-8"></a>[8] Rupeng Liu et al.. [Fuse-All MoE Inference Kernel with Load Balancing on TPUs](https://arxiv.org/html/2611.17857v1). [Submission history](https://arxiv.org/abs/2611.17857). 2026-11-13. §§2.4, 3.4 and 5.

<a id="ref-9"></a>[9] Aditya Chatterjee et al.. [One Megakernel is Not Enough](https://arxiv.org/html/2610.35336v1). [Submission history](https://arxiv.org/abs/2610.35336). 2026-10-26. §§V–VI, Fig. 4.

<a id="ref-27"></a>[27] Ziming Mao and the UCCL team. [mKernel engineering article](https://uccl-project.github.io/posts/mkernel/), 2026-05-25. [September preprint](https://arxiv.org/abs/2609.13585v1), 2026-09-11. Earlier public description of the same system.

<a id="ref-30"></a>[30] Ziyu Huang et al. [Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels](https://arxiv.org/html/2611.27765v1). [Submission history](https://arxiv.org/abs/2611.27765). v1 submitted 2026-11-20. §§II-B, III-A–III-D, IV-A–IV-F and V, Tables I and III–V, Figs. 3 and 7–9.

<a id="ref-31"></a>[31] Ziyu Huang et al. [Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap](https://arxiv.org/html/2609.21483v3). [Submission history](https://arxiv.org/abs/2609.21483). [v1](https://arxiv.org/html/2609.21483v1) submitted 2026-09-18, v3 dated 2026-09-25. §§1, 3–4 and 5.1–5.6, Table 1 and Fig. 10.

<a id="ref-32"></a>[32] Xinhao Cheng et al. [MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs](https://arxiv.org/html/2512.22219v2). [Submission history](https://arxiv.org/abs/2512.22219), v1 submitted 2025-12-22, v2 dated 2026-06-10. [Author’s initial release record](https://jiananji.me/), 2025-06-18. [Compiling LLMs into a MegaKernel](https://zhihaojia.medium.com/compiling-llms-into-a-megakernel-a-path-to-low-latency-inference-cf7840913c17), 2025-06-19. [OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/cheng). §§6.1–6.7 and Figs. 9–13.

<a id="ref-33"></a>[33] Benjamin Spector et al. [We Bought the Whole GPU, So We're Damn Well Going to Use the Whole GPU](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main). 2025-09-28. Tables 2–4. [Earlier description confirming the 8-GPU Llama-70B implementation](https://hazyresearch.stanford.edu/blog/2025-09-22-pgl), 2025-09-22.

<a id="ref-34"></a>[34] Osayamen Jonathan Aimuyo, Byungsoo Oh and Rachee Singh. [FlashMoE: Fast Distributed MoE in a Single Kernel](https://proceedings.neurips.cc/paper_files/paper/2025/file/918d938bd209e5b56072777366f8a211-Paper-Conference.pdf). NeurIPS 2025. [Submission history](https://arxiv.org/abs/2506.04667), v1 submitted 2025-06-05 as FlashDMoE. §§4–5 and Figs. 8–12.

<a id="ref-35"></a>[35] Zijian He et al. [VDCores: Resource Decoupled Programming and Execution for Asynchronous GPUs](https://arxiv.org/html/2605.03190v1). 2026-05-04. §§4.2–4.3, 5–6 and Fig. 10. [CUDA launcher at MegaOps's benchmark revision](https://github.com/vdcores/vdcores/blob/fd75b8d/src/runtime.cu#L18-L35).

<a id="ref-36"></a>[36] Kan Zhu et al. [NanoFlow: Towards Optimal Large Language Model Serving Throughput](https://arxiv.org/html/2408.12757v2). [Submission history](https://arxiv.org/abs/2408.12757), v1 submitted 2024-08-22, v2 dated 2025-05-25. [OSDI 2025](https://www.usenix.org/conference/osdi25/presentation/zhu-kan). §§5–6 and Figs. 7–9.

<a id="ref-37"></a>[37] Jinkun Lin, Byungsoo Oh and Rachee Singh. [MegaOps: A Kernel Overlapping Framework with PyTorch-like Modularity and Megakernel Performance](https://arxiv.org/html/2611.16248v1). 2026-11-12. §§2.2–2.3, 5.1–5.2, Figs. 4–6 and Appendix C.

<a id="ref-38"></a>[38] Hazy Research. [Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles). 2025-05-27. Fig. 1 and benchmark description.

<a id="ref-39"></a>[39] DeepSeek-AI. [DeepGEMM public release #304 introducing MegaMoE](https://github.com/deepseek-ai/DeepGEMM/pull/304). Opened 2026-04-16; merged 2026-04-17 at `7f2a703ed51ac1f7af07f5e1453b2d3267d37d50`. Background.

<a id="ref-40"></a>[40] DeepSeek-AI. [DeepGEMM public release #462](https://github.com/deepseek-ai/DeepGEMM/pull/462). Opened and merged 2026-09-30 at `057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7`. [Pinned domain-aware scheduler](https://github.com/deepseek-ai/DeepGEMM/blob/057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7/deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh#L344-L370).

<a id="ref-41"></a>[41] DeepSeek-AI. [DeepGEMM public release #525](https://github.com/deepseek-ai/DeepGEMM/pull/525). Opened and merged 2026-11-26 at `09e7d8e7edfb12b84042526bff814844b2c1dbbf`. [Pinned FP8×FP4 launcher](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp#L223-L240) and [device implementation](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh), lines 434–443, 575–582, 802–813, 1482–1593.

<a id="ref-42"></a>[42] Dylan Lim, Reyna Abhyankar and Simran Arora (Together AI). [Last year we built megakernels. This year we deleted them](https://www.together.ai/blog/road-to-together-compiler). Published 2026-11-16, checked 2026-12-14. Parts 2–3 cover benchmarks, memory overlap, BlockIR and agent scaffolding. Code revisions unstated.

<a id="ref-43"></a>[43] HazyResearch/Megakernels. [June 2, 2025 snapshot](https://github.com/HazyResearch/Megakernels/commit/7309cec801537b61fea3b50d7dfe454a6cde578e). [Llama GPU kernel binding](https://github.com/HazyResearch/Megakernels/blob/7309cec801537b61fea3b50d7dfe454a6cde578e/demos/low-latency-llama/llama.cu#L26-L52), [host DAG](https://github.com/HazyResearch/Megakernels/blob/7309cec801537b61fea3b50d7dfe454a6cde578e/megakernels/demos/latency/scheduler.py#L244-L262) and [device interpreter](https://github.com/HazyResearch/Megakernels/blob/7309cec801537b61fea3b50d7dfe454a6cde578e/include/megakernel.cuh#L119-L171).

<a id="ref-44"></a>[44] Anerudhan Gopal et al. (FlashInfer). [MegaMoE in FlashInfer: Fused Expert-Parallel MoE Kernels](https://flashinfer.ai/2026/09/22/mega-moe.html). Dated 2026-09-22, checked 2026-12-14. Usage, vLLM EP8 results, kernel and split-path microbenchmarks, accuracy gate. Web revision history unpinned.

<a id="ref-45"></a>[45] Reyna Abhyankar et al. (Together AI). [Together Compiler: Continual Compilation for AI Inference](https://arxiv.org/html/2611.14681v1). [Submission history](https://arxiv.org/abs/2611.14681), v1 submitted 2026-11-10. First public technical description [Together Compiler engineering post](https://www.together.ai/blog/together-compiler-continual-compilation-for-ai-inference), 2026-11-04. Paper §§4.2–4.4, §§5.1–5.2, Fig. 6, Appendices A.2, C.1–C.2 and [Fig. 13(c), PDF page 27](https://arxiv.org/pdf/2611.14681v1#page=27).

<a id="ref-46"></a>[46] Stuart Sul et al. (Cursor). [Mixture-of-Kittens engineering post](https://cursor.com/blog/mixture-of-kittens), 2026-08-04. [Mixture-of-Kittens: MoE Megakernel for NVL72s](https://arxiv.org/abs/2609.36070v1), v1 submitted 2026-09-28. Training comparator.

<a id="ref-47"></a>[47] Aleph Alpha. [Alpha-MoE: A Megakernel for Faster Tensor Parallel Inference](https://aleph-alpha.com/en/blog/alpha-moe-a-megakernel-for-faster-tensor-parallel-inference/), 2025-12-01. Szymon Ożóg, Eric Schreiber and Lukas Blübaum, [technical report](https://aleph-alpha.com/downloads/alpha-moe-report.pdf#page=2), December 2025. “Kernel Operations” and “Results,” printed pp. 2–10.

<a id="ref-48"></a>[48] Kai Yuan et al. [Fully-fused Multi-Layer Perceptrons on Intel Data Center GPUs](https://arxiv.org/pdf/2403.17607v1), arXiv v1, 2024-03-26. §§I, III-A–III-C and IV-A, Table I.

<a id="ref-49"></a>[49] AMD, [MI355X implementation notes](https://rocm.blogs.amd.com/software-tools-optimization/megakernel-intro/README.html), October 20, 2026. AITER Qwen3.8-27B snapshot `29711d1`, October 18, 2026, inspected December 18. [Variant mapping](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/build.py#L57-L62) · [FlyDSL kernel](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/verify_m8_long.py#L35-L36) · [HIP launcher](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/kernels/hip.py#L88-L101) · [vLLM wrapper](https://github.com/proaditya/aiter/blob/29711d1798ab756cd49570ee09b6fb709e84c999/aitermk/megakernels/qwen38_27b/python/aitermk_qwen38/provider/vllm_engine.py#L125-L149).
