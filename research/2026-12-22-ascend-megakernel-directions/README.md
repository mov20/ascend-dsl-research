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

### Ascend sources

- PyPTO SkewCrossCorePipeline: https://github.com/hw-native-sys/pypto/blob/0b6d7f34adb8698dc921ea4eb2b4052d2d93c35b/docs/en/dev/passes/31-skew_cross_core_pipeline.md
- TileLang-Ascend workspace reduction: https://github.com/tile-ai/tilelang-ascend/blob/3e6b80b3f5f7ff3ab7a4528580c96b81e02faf6a/src/transform/ascend_workspace_reduction.cc
- TileLang-Ascend memory planning: https://github.com/tile-ai/tilelang-ascend/blob/3e6b80b3f5f7ff3ab7a4528580c96b81e02faf6a/src/transform/ascend_memory_planning.cc
- DeepGEMM-Ascend mega_moe.hpp: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7/deep_gemm/include/deep_gemm/mega_moe.hpp
- PyPTO issue #3643: https://github.com/hw-native-sys/pypto/issues/3643
- Ascend C SSBuffer doc: https://asc.gitcode.com/guide/programming_guide/advanced_programming/inter_core_communication/ssbuffer_inter_core_memory_feature.html
- CANNBot mega_mla_continuous.py: https://gitcode.com/cann/cannbot-dsl/blob/aaecb7b8b76486f48ed51b2909ce7369ea3f18d7/samples/attention/mega_mla/impl/mega_mla_continuous.py

### Historical documents (1960-2010)

Vector supercomputers and their compilers
- Russell, The CRAY-1 Computer System, CACM 1978 — https://cray-history.net/wp-content/uploads/2021/07/cray1_PaperbyRussell.pdf
- CRAY-1 Hardware Reference Manual (HR-0004F, 1982) — https://bitsavers.trailing-edge.com/pdf/cray/CRAY-1/HR-0004F_CRAY-1_Computer_Systems_Hardware_Reference_Manual_May82.pdf
- CRAY X-MP Reference Manual (HR-0097B, 1986) — https://bitsavers.trailing-edge.com/pdf/cray/CRAY_X-MP/HR-0097B_Cray_X-MP_Four-Processor_Mainframe_Reference_Manual_Aug86.pdf
- CFT Internal Reference Manual (SM-0017B, 1986) — https://bitsavers.trailing-edge.com/pdf/cray/CFT/SM-0017B_CFT_Internal_Reference_Jan86.pdf
- CDC STAR-100 Hardware Reference (1975) — https://bitsavers.trailing-edge.com/pdf/cdc/star-100/60256000-09_STAR-100_Hardware_Reference_197512.pdf
- STAR FORTRAN Reference (1974) — https://bitsavers.trailing-edge.com/pdf/cdc/star-100/60386200A_STAR_FORTRAN_Reference_197406.pdf
- Padua and Wolfe, Advanced Compiler Optimizations for Supercomputers, CACM 1986 — http://rsim.cs.uiuc.edu/arch/qual_papers/compilers/optimizations.pdf
- Allen and Kennedy, Optimizing Compilers for Modern Architectures (2002), ISBN 1-55860-286-0 — book, no stable free PDF

VLIW and instruction scheduling
- Fisher, Trace Scheduling, IEEE TC 1981 — https://doi.org/10.1109/TC.1981.1675827
- Gupta and Soffa, Region Scheduling, IEEE TSE 1990 — http://www.cs.ucr.edu/~gupta/research/Publications/Comp/tse90.pdf
- Hwu et al., The Superblock, 1993 — https://web.eecs.umich.edu/~mahlke/courses/583w24/reading/hwu_jsuper93.pdf
- Lowney et al., The Multiflow Trace Scheduling Compiler, 1993 — https://doi.org/10.1007/BF01205182
- Rau, Iterative Modulo Scheduling, MICRO-27 1994 — https://web.eecs.umich.edu/~mahlke/courses/583f19/reading/rau_micro94.pdf (DOI 10.1145/192724.192731)
- TI C6000 software pipelining, section 4.6 — https://downloads.ti.com/docs/esd/SPRUI04/optimizing-software-pipelining-spru1875784.html

Systolic arrays and polyhedral compilation
- Kung, Why Systolic Architectures?, IEEE Computer 1982 — https://doi.org/10.1109/MC.1982.1653825
- Le Verge, Mauras, Quinton, The ALPHA Language, 1991 — https://doi.org/10.1007/BF00925828
- Feautrier, Affine Scheduling I, 1992 — https://doi.org/10.1007/BF01407835
- Pugh, The Omega Test, CACM 1992 — https://www.cs.utexas.edu/~pingali/CS380C/2016/papers/pugh92omega.pdf
- Annaratone et al., The Warp Computer, IEEE TC 1987 — https://www.eecs.harvard.edu/~htk/publication/1987-ieee-toc-annaratone-arnould-gross-kung-lam-menzilcioglu-webb.pdf
- Borkar et al., iWarp, SC'88 — https://eecs.harvard.edu/~htk/publication/1988-supercomputing-borkar-etc.pdf

DSP and synchronous dataflow
- Lee and Messerschmitt, Static Scheduling of SDF Programs, IEEE TC 1987 — https://bears.ece.ucsb.edu/class/ece253/papers/lee_sdf87.pdf (DOI 10.1109/TC.1987.5009446)
- Murthy and Bhattacharyya, Shared Buffer Implementations via Lifetime Analysis, TCAD 2001 — http://dspcad.umd.edu/papers/murt2001x1.pdf (DOI 10.1109/43.908427)
- Stuijk et al., SDF3: SDF for Free, ACSD 2006 — https://sstuijk.estue.nl/publications/acsd06_sdf3.pdf
- Stuijk et al., Throughput-Buffering Trade-Off for CSDF, IEEE TC 2008 — https://sstuijk.estue.nl/publications/tc_csdf_buffersizing.pdf

Stream processors and software-managed memory
- Kapasi et al., Stream Scheduling, Stanford TR122 2002 — http://cva.stanford.edu/publications/2002/stream_scheduling_TR122.pdf
- Gordon et al., A Stream Compiler for Communication-Exposed Architectures, ASPLOS 2002 — https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/A-Stream-Compiler-for-Communication-Exposed-Architectures.pdf
- Gordon, Thies, Amarasinghe, StreamIt, ASPLOS 2006 — https://doi.org/10.1145/1168857.1168877
- StreamIt technical memo (MIT-LCS-TM-622) — http://bitsavers.trailing-edge.com/pdf/mit/lcs/tm/MIT-LCS-TM-622.pdf
- IBM Cell SDK Programming Tutorial v3.1 (2008) — https://public.dhe.ibm.com/software/dw/cell/CBE_Programming_Tutorial_v3.1.pdf
- Caspi et al., SCORE: Introduction and Tutorial (2000) — http://brass.cs.berkeley.edu/documents/score_tutorial.pdf
- Markovskiy et al., Quasi-Static Scheduling, FPGA 2002 — http://brass.cs.berkeley.edu/documents/fpga02_sched_print.pdf
- Buck et al., Brook for GPUs (2004) — https://graphics.stanford.edu/papers/brookgpu/brookgpu.pdf

Failed approaches (kept as boundary conditions)
- Gurd, Kirkham, Watson, The Manchester Prototype Dataflow Computer, CACM 1985 — https://doi.org/10.1145/2465.2468
- Culler et al., TAM — A Compiler Controlled Threaded Abstract Machine — https://groups.csail.mit.edu/cag/PSRG/papers/culler-jpdc93.pdf
- Gray et al., Itanium — A System Implementor's Tale, USENIX ATC 2005 — https://trustworthy.systems/publications/papers/Gray_CCMH_05.pdf

### Recent papers (2024-2026)

- Cut prediction (arXiv:2610.35336); Megakernel residency (arXiv:2611.00495); aref/Tawa (arXiv:2510.14719); Korch (arXiv:2406.09465); Tiramisu (arXiv:1804.10694); MPK (arXiv:2512.22219); DynaFlow (arXiv:2605.21603); IREE Stream commit 1da61391.
