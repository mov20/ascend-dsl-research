# Six directions for Ascend 950 MegaKernel compilers

Discovery screening, 22 December 2026. This note lists six software directions for compiling or running heterogeneous MegaKernels on existing Ascend 950 hardware, plus one guardrail. No Ascend 950 measurements were run yet. Every expected benefit is a hypothesis to test. Facts are linked to pinned primary sources; proposals are marked as proposals.

## Directions

| ID | Direction (origin) | Ascend problem | Proposed software | Expected benefit and first test | Score |
|---|---|---|---|---|---:|
| **MK1** | Engine-role partition + cross-engine handoff synthesis | Roles and handoff are hand-coded per kernel. SSBuffer does not automatically generate message queues, valid flags, or completion notifications (Ascend C doc); DeepGEMM/CANNBot hand-write notify/wait roles | Compiler pass that tags engine roles, cuts the tile graph into Cube/Vector/DMA partitions, synthesizes a verified put/get/consumed channel protocol | Correct, verified overlap on any fused chain. Test: one tuned kernel's handoff in the IR vs hand-tuned + separate | **89** |
| **MK2** | Cross-memory lifetime/storage + sync co-planning | Memory planner covers only L1/L0/UB (no GM workspace); pipe slot_num=1, free only in one statement scope; CANNBot manually aliases kv/aq/asc/yq/ysc into one qfull arena | Lifetime-interval planner across L1/L0/UB + managed workspace, with false-dependence renaming, fission/strip-mining, and minimal-wait placement | Fewer workspace bytes, legal barrier removal. Test: double-buffered GEMM to Vector chain vs TL_ASCEND_MEMORY_PLANNING | **87** |
| **MK3** | Joint Cube/Vector pipeline scheduler + buffer sizing | Intra/inter-core pipelining not jointly scheduled; buffer sizes are fixed inputs; CV Pipelining skips loops with scf.if in a branch; dynamic depth is future work | Modulo/polyhedral/affine scheduler (Kung to ALPHA to Feautrier to Omega) deriving schedule, skew, buffer versions, and branch handling under UB/L1/L0C capacity | Higher overlap, right buffer count, branchy kernels pipelined. Test: fused loop needing both overlaps vs best manual | **86** |
| **MK4** | Cost-model fusion-boundary + engine-placement planner | No planner chooses cut points, engine per stage, handoff medium; HFusion runs only after fusion units are fixed | Cost-model planner (ILP / Cascades / chain-group clustering) enumerating cut points, engine placement, layout enforcers | Right composition per shape. Test: rank compositions on 2 chains vs measured best | **84** |
| **MK5** | Staged execution runtime: persistent + spatial | No multi-cycle resident kernel (Simpler persistent=True still per-step host submission, PyPTO #3643); no stage-to-AI-core-block spatial mapping with credits | Persistent-session runtime + tile-stream contract; optionally map stages to separate AI core blocks with ring buffers/credits | Lower decode latency at B=1. Test: resident kernel at least 64 cycles vs ACLGraph/SuperKernel | **84** |
| **MK6** | FIFO-group + irregular-join + spill synchronization | Multi-round-trip FIFO loops demoted to sequential; irregular multi-producer joins hand-coded; data-dependent chains deadlock with fixed slots | FIFO-group skew + timestamp/frontier sync IR + quasi-static spill/backpressure | Overlap on varlen/MoE chains. Test: C-V-C-V loop + grouped-MoE join vs hand flags | **75** |
| **MK7** | Guardrail: monolithic fusion over-claimed | Ascend already has SuperKernel + ACLGraph capture; megakernel studies favor 2-4 cuts, not one monolith | Not a build: attribution harness measuring dispatch-amortization vs true cross-stage overlap | Honest null result. Test: head-to-head of MK5/MK6 vs best separate + capture | — |

## Score breakdown

Formula: `7*M + 5*A + 3*O + 3*F + 2*I` (MegaKernel relevance, Ascend specificity, originality, six-month feasibility, strategic impact; each 0-5).

- **MK1 (89)**: M5 A5 O3 F4 I4. AIC/AIV 1C2V split plus the verified SSBuffer gap.
- **MK2 (87)**: M5 A5 O3 F4 I3. Verified memory-planning scope, per-statement free-pipe, and the CANNBot qfull arena.
- **MK3 (86)**: M5 A5 O3 F3 I4. T.Pipelined intra/inter split, Z3 buffer_sizes as input, and the CV-pipelining scf.if skip.
- **MK4 (84)**: M5 A4 O3 F4 I4. General method; Ascend angle is the AIC/AIV layout-enforcer design space.
- **MK5 (84)**: M4 A5 O4 F3 I5. Runtime/programming-model; RFC reports ~85-90% of the step still handwritten.
- **MK6 (75)**: M4 A4 O3 F4 I3. Narrowest; Ascend need is the least verified.

## History lineage (1960-2010)

A deep history pass added 9 techniques and 3 failed approaches. None required a new direction; all reinforce the six above.

| Technique | Original constraint to method | Ascend match | Does NOT transfer |
|---|---|---|---|
| Cray-1 chaining + V-register allocation | Dependent vector ops wait a full vector; hardware chains if compiler orders instructions and allocates registers | Cube L0C to Vector UB direct path vs GM round-trip; chain-group clustering of stages | No element-level hardware chain or shared register file; two separate cores |
| Cray CFT fission-by-name + strip-mining | Finite vector registers force sectioning and splitting live temporaries | L1/UB/L0C capacity; choose fission, tile size, or GM spill | Vector registers are single-core; Ascend buffers are partitioned by engine |
| ALPHA to Feautrier affine scheduling + Omega | Derive a space-time schedule for regular iterative arrays via parametric LP | Derive tile-loop skew/preload/buffer depth across Cube/Vector | Static affine domains only; breaks on gather/dynamic bounds |
| Trace/superblock/region scheduling | Basic blocks too short for VLIW; global code motion across branches | Branchy fused kernels (CV Pipelining skips scf.if) | Heavy DMA/Cube ops cannot be freely speculated |
| Warp/iWarp queues + credits | Skew producer/consumer cells; bounded queues prevent deadlock | Map stages to separate AI core blocks with ring buffers/credits | No word-level neighbour links; coarse memory + explicit flags |
| Imagine/StreamIt stream-scratchpad scheduling | 128KB SRF must hold intermediate streams; graph-level buffer lifetimes | Multi-space allocation across L1/UB/L0 + direct CV paths | Single address-space SRF; VLIW clusters |
| Cell SPE DMA + mailbox | Non-coherent 256KB local store; queued DMA + mailbox control messages | SSBuffer (3KB) control messages + bulk data via UB-L1/L0C-UB | 32-bit mailbox hardware; DMA tag semantics |
| SCORE quasi-static scheduling | Finite FPGA pages; logically unbounded streams with spill + backpressure | Data-dependent/varlen chains; fixed slots deadlock | FPGA reconfiguration cost (Ascend has none) |

Three failed approaches and their lessons:
1. **Itanium/EPIC static scheduling** (Gray et al. 2005): compilers predicted latency/cache/branches and lost. Restrict static schedules to regular tile loops.
2. **Multiflow VLIW trace scheduling** (Lowney 1993, closed 1990): profile-driven speculation did not generalize. Never make trace speculation the default; keep a branchless fallback.
3. **General-purpose tagged-token dataflow** (Culler TAM; Manchester 1985): matching-store impractical, no locality, ~1-2 MIPS. Use compile-time ownership + bounded channels; runtime credits only where rates vary.

## Merged and rejected IDs

Merged into the six directions:
- **A1 + B3 + M2 + V1 to MK1** (handoff/role synthesis; SSBuffer gap is the verified anchor).
- **C3 + D3 + B2 + M1 + V2 + V3 to MK2** (IREE lifetime + Murthy + pipe slots + stream scratchpad + fission + renaming).
- **C2 + D1 + D2 + E1 + S1 + V1 + S2 to MK3** (Tiramisu + Rau + SDF + CSDF + affine lineage + chaining + branch scheduling).
- **A3 + C1 + E2 + V1 to MK4** (composition planner + Korch ILP + Cascades + chain-group clustering).
- **A2 + F1 + F2 + S3 + M3 to MK5** (tile-stream/PDL + persistent session + dynamic DAG + spatial stage pipeline + quasi-static spill).
- **B1 + E3 + M3 to MK6** (FIFO-group skew + timely-dataflow frontier + spill/backpressure).

Rejected:
- CUDA/HIP Graphs alone: keeps grid barriers; no tile release. Baseline for MK5.
- Thread-block clusters / DSMEM: hardware change, no Ascend counterpart.
- Stream-K / split-K: single-operator work distribution.
- CUTLASS warp-spec: folded into MK1.
- FlyDSL FlashAttention operand-layout trick: removes an AMD LDS transpose; AIC/AIV share no registers.
- CAL hand assembly: isolated kernel tuning.
- STAR-100 memory-to-memory ISA: hardware change; counterexample against GM-only streaming.
- Cell software-cache / BrookGPU: weak fit for regular tensor chains / GPU-texture virtualization.
- Itanium, Multiflow VLIW, tagged-token dataflow: failed approaches, boundary conditions, not projects.
- Monolith-MegaKernel claim: MK7 guardrail; every candidate must compare against best separate kernels + ACLGraph/SuperKernel and report the null.

## Facts vs proposals

Facts verified against pinned source:
- PyPTO SkewCrossCorePipeline demotes multi-round-trip loops to sequential; doc marks it TODO.
- TileLang-Ascend sets cross-core pipe slot_num = 1 and inserts free_pipe only within one statement scope.
- AscendMemoryPlanning covers only shared.l1 / wmma.matrix_a / wmma.matrix_b / wmma.accumulator / shared.ub.
- DeepGEMM-Ascend hand-codes AIV0/AIV1 roles and notify/wait_intra_block handoffs.
- PyPTO #3643 (open RFC) documents the persistent MIX kernel gap and ~85-90% handwritten share.
- Ascend C SSBuffer doc: does not auto-generate message queues, valid flags, or completion notifications; 3KB, 950PR/950DT only, at most 15 unconsumed notifications per ID.
- CANNBot mega_mla_continuous.py manually aliases kv/aq/asc/yq/ysc into one qfull arena with explicit offsets and a hand-managed live_regions map.
- Megakernel studies (arXiv:2610.35336, arXiv:2611.00495) find best compositions are 2-4 megakernels or separate kernels, never one monolith.

Documented by vendor sources but not independently re-verified: CV Pipelining skips loops with scf.if in a branch (AscendNPU IR doc); BiShengIR dynamic pipeline-depth/buffer-count is future work.

Proposals (hypotheses, not results): every expected benefit in the table, all MK1-MK6 designs, and all score judgments.

## Sources

- PyPTO SkewCrossCorePipeline: https://github.com/hw-native-sys/pypto/blob/0b6d7f34adb8698dc921ea4eb2b4052d2d93c35b/docs/en/dev/passes/31-skew_cross_core_pipeline.md
- TileLang-Ascend workspace reduction: https://github.com/tile-ai/tilelang-ascend/blob/3e6b80b3f5f7ff3ab7a4528580c96b81e02faf6a/src/transform/ascend_workspace_reduction.cc
- TileLang-Ascend memory planning: https://github.com/tile-ai/tilelang-ascend/blob/3e6b80b3f5f7ff3ab7a4528580c96b81e02faf6a/src/transform/ascend_memory_planning.cc
- DeepGEMM-Ascend mega_moe.hpp: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp
- PyPTO issue #3643: https://github.com/hw-native-sys/pypto/issues/3643
- Ascend C SSBuffer doc: https://asc.gitcode.com/guide/programming_guide/advanced_programming/inter_core_communication/ssbuffer_inter_core_memory_feature.html
- CANNBot mega_mla_continuous.py: https://gitcode.com/cann/cannbot-dsl/blob/aaecb7b8b76486f48ed51b2909ce7369ea3f18d7/samples/attention/mega_mla/impl/mega_mla_continuous.py
- Cut prediction (arXiv:2610.35336); Megakernel residency (arXiv:2611.00495); aref/Tawa (arXiv:2510.14719); Korch (arXiv:2406.09465); Tiramisu (arXiv:1804.10694); Rau modulo (DOI 10.1145/192724.192731); SDF (DOI 10.1109/TC.1987.5009446); CSDF (IEEE TC 57(10), 2008); Cascades (IEEE DE Bulletin 18(3), 1995); Naiad (SOSP 2013); Murthy lifetime (DOI 10.1109/43.908427); MPK (arXiv:2512.22219); DynaFlow (arXiv:2605.21603); IREE Stream commit 1da61391; Russell Cray-1 (CACM 1978); Padua and Wolfe (CACM 29(12), 1986); Allen and Kennedy section 10.3.1; Kung systolic (Computer 15(1), 1982); Le Verge/Quinton ALPHA (1991); Feautrier affine (1992); Pugh Omega (1992); Fisher Trace (IEEE TC C-30(7), 1981); Hwu Superblock (1993); Gupta/Soffa Region (1990); Lowney Multiflow (1993); Warp (IEEE TC C-36(12), 1987); iWarp (SC'88); Kapasi Stream Scheduling TR122; Gordon (ASPLOS 2006); IBM Cell SDK tutorial v3.1 (2008); Caspi SCORE (2000); Markovskiy FPGA (2002); Culler TAM; Gurd/Kirkham/Watson Manchester (1985); Gray Itanium (USENIX ATC 2005).
