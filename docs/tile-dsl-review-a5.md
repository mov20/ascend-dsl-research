# A5 hardware content review

**Historical review of the original longer draft, before the 2026-12-08 condensation.**

Reviewed `tile-dsl-api-ir-comparison.md` in one source-only pass against the five snapshots in `tile-dsl-source-baseline.json` (2026-11-12). Scope includes the API table, existing pipelines, P1–P5 proposal, conclusions and GEMM trace. No network, builds, compiler execution or hardware tests were used. Severity measures the consequence if wording becomes an implementation contract; omissions below are not demonstrated runtime bugs.

## Findings

1. **Medium — incomplete hardware resource contract.** Locations: main document line 35; P3/P4 at lines 97–109; lowering rule at line 130. The document correctly flags conflicting TileLang constants, but resolving those constants alone is insufficient for safe allocation. P4 should explicitly consume a target capability record containing usable capacity per memory owner, reserved regions, alignment, physical layout/padding and finite synchronization resources. CANNBot's pinned guide distinguishes 256 KiB physical UB **per AIV** from 248 KiB returned as usable UB, with reserved spill/dump storage; SIMT requires an additional budget adjustment. These are documented framework values, not hardware measurements performed here. Its L1 budget is per AIC and its memory spaces must not be pooled with the two AIV UBs. [[1]](#ref-1) AscendC queue allocations round each block to 32 bytes; matrix loads operate on data fractals rather than arbitrary dense byte ranges. [[2]](#ref-2) [[3]](#ref-3) **Correction:** add this capability contract before P3→P4, including an explicit rejection/fallback for unsupported shape/layout/dtype combinations. Require capacity checks over padded slot sizes and runtime/compiler reservations. Do not infer usable capacity from `262144` or treat every frontend's reservation policy as identical.

2. **Medium — PIPE_V ordering is easy to confuse with VF-internal ordering.** Location: API table, “Automation: sync injection”, AscendC cell, line 31: “On 3510, hardware orders V→V operations.” The cited source supports the narrower statement that synchronization **between PIPE_V operations** is hardware guaranteed. It does not guarantee arbitrary ordering of UB loads/stores inside a VF. AscendC's `LocalMemBar` explicitly describes separate VF load/store pipelines and dependencies needing barriers when register ordering does not apply. [[4]](#ref-4) [[5]](#ref-5) The document's later P5 “VF-internal sync” is directionally correct, but does not remove this table ambiguity. **Correction:** write “3510 hardware handles PIPE_V→PIPE_V synchronization; VF-internal overlapping UB accesses still need the applicable memory-order rules/barriers.” Keep the documented Basic Tensor auto-sync scope and exclusion of Cube sync. This is misleading wording, not evidence that the present compiler generates incorrect code.

3. **Low — concrete GEMM operation list omits the input DMA.** Locations: P5 diagram lines 112–115 and GEMM line 148. `LoadData / Mmad / Fixpipe` covers L1→L0, compute and result export, but not the GM→L1 operation already required at P3/P4. The pinned AscendC example maps this to **MTE2/DataCopy**, followed by MTE1/LoadData, Cube/Mmad and Fixpipe. [[6]](#ref-6) This distinction matters on 3510: GM→L0A/L0B was removed, so LoadData cannot silently stand in for that first copy. [[3]](#ref-3) [[7]](#ref-7) **Correction:** include `DataCopy` and its completion/release dependencies in both P5 lists. Retain the proposed distinction between L1-slot release after MTE1 finishes reading and L0-slot release after Cube finishes reading. The current generic “last reader” rule is safe; fully overlapping MTE2/MTE1/Cube would additionally require independent L0 slot planning, as in the example. [[6]](#ref-6)

4. **Low — unresolved alias, not a proven identity error.** Location: target paragraph, line 7, “Ascend A5 (David).” The cited detector proves TileLang's `950`/`910_95`→`A5` classification; PyAsc proves listed `Ascend950PR_95…`→`C310`; CANNBot documents 950PR/950DT as 3510. None of these passages establishes the public alias **David**, nor universal equivalence of every SKU/API support matrix. [[8]](#ref-8) [[9]](#ref-9) [[10]](#ref-10) **Correction:** remove “(David)” or supply an explicit authoritative mapping; retain the existing per-frontend mappings and product-support caveat. No evidence here establishes that PyAsc supports 950DT merely because another frontend uses architecture 3510.

## Checks without additional findings

- **Cube/Vector split:** UB-backed Vector data ultimately enters vector registers; L1/L0A/L0B/L0C serve the Cube path. The proposal's register/VF region and separate compute domains fit the official 3510 Regbase migration. “Cube memory spaces” should describe their principal role, not prohibit legal cross-domain transfers: 3510 adds UB→L1 and L0C→UB. The proposal does not explicitly prohibit these paths. [[7]](#ref-7)
- **Double buffering and lifetimes:** two slots alone are not a schedule. The document correctly separates allocation from prefetch/issue order and keeps storage live through asynchronous completion. AscendC's example requires readiness and reverse release events, including initialized reverse flags to prevent first-wait deadlock. These details are future P5 verifier obligations, not errors in explanatory pseudocode. [[6]](#ref-6)
- **Fusion and compiler limits:** no basis for promising unlimited VF fusion or general Cube auto-sync. The document correctly states safety/cost checks, separate Cube synchronization and revalidation after VF changes. Official fusion guidance warns about register spills to UB and code-size/dependency costs. Bisheng can still perform late fusion, so the proposed “finalize VF groups” is an IR scheduling boundary, not proof that final machine register usage is fixed. [[4]](#ref-4) [[11]](#ref-11)
- **Cross-core handoff/cache:** keeping cross-core dependencies explicit is appropriate. The existing CANNBot wording fairly distinguishes automatic Tensor-access handoffs from manual barriers/cache work. A new common IR must preserve handoff participants, visibility and completion separately; a signal alone must not be assumed to invalidate per-core Scalar DCache. The source explicitly assigns cache maintenance to the author. [[12]](#ref-12)
- **Existing pipelines:** PyAsc's inspected scheduler distinguishes VF construction, allocation, cross-core sync and BufID sync; its order is evidence for that implementation, not proof of a universal hardware pass order. The document already makes that distinction. No extra hardware-specific pipeline error was found. CANNBot internals and external backends remain unverified. [[13]](#ref-13)

## Sources

<a id="ref-1"></a>**[1]** CANNBot documented capacities, ownership, usable UB and SIMT reservations: [hardware-model.md:105–170](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/hardware-model.md#L105-L170).

<a id="ref-2"></a>**[2]** AscendC queue block count and alignment: [InitBuffer.md:97–108](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/resource_management/TPipe/InitBuffer.md#L97-L108).

<a id="ref-3"></a>**[3]** AscendC 2D LoadData fractals and 950-specific paths: [LoadData_2D.md:40–48](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/cube_compute_ISASI/cube_compute_load/LoadData_2D.md#L40-L48).

<a id="ref-4"></a>**[4]** Basic Tensor/compiler synchronization constraints: [key_features.md:129–163](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md#L129-L163).

<a id="ref-5"></a>**[5]** VF-internal UB ordering and pipeline identities: [LocalMemBar.md:50–92](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/reg_vector_compute/sync_control/LocalMemBar.md#L50-L92).

<a id="ref-6"></a>**[6]** Concrete GEMM stages, L1/L0 buffering, readiness/release events: [README_en.md:67–150](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/examples/01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance/README_en.md#L67-L150).

<a id="ref-7"></a>**[7]** Official 3510 transfer and Regbase changes: [2201_to_3510_arch_changes.md:3–43](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/guide/cross_gen_migration_guide/3510_arch_migration/2201_to_3510_arch_changes.md#L3-L43).

<a id="ref-8"></a>**[8]** TileLang platform detector: [target.py:143–155](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/utils/target.py#L143-L155).

<a id="ref-9"></a>**[9]** PyAsc architecture mapping: [config.py:129–135](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/config.py#L129-L135).

<a id="ref-10"></a>**[10]** CANNBot target declaration: [hardware-model.md:1–7](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/hardware-model.md#L1-L7).

<a id="ref-11"></a>**[11]** VF fusion legality, register spill and cost limits: [vf_fusion_optimization.md:5–30](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/guide/operator_practice/simd_operator_optimization/vector_compute/vf_optimization/vf_fusion_optimization.md#L5-L30).

<a id="ref-12"></a>**[12]** CANNBot handoffs, SSBUF and explicit cache maintenance: [synchronization.md:183–214](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/synchronization.md#L183-L214).

<a id="ref-13"></a>**[13]** PyAsc VF, allocation and synchronization scheduling: [compiler.py:193–268](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L193-L268).

## Resolution recheck

Rechecked only the revised target paragraph, synchronization cell, P3–P5 resource/lowering rules, GEMM trace and cross-core visibility wording on 2026-11-12. Original findings above are preserved as review history.

- **Finding 1 resolved at proposal level:** P3→P4 now requires a target/toolchain resource profile with per-owner usable capacity, reservations, padded layouts, alignment and finite synchronization resources. It prohibits pooling AIV UBs and accounts for late backend fusion/spills. P2→P3 explicitly rejects unsupported transfer combinations or requires a fallback. This addresses the resource-contract omission; implementing and validating those contracts remains future work. [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3)
- **Finding 2 resolved:** the table now distinguishes hardware PIPE_V→PIPE_V synchronization from VF-internal overlapping UB accesses. [[4]](#ref-4) [[5]](#ref-5)
- **Finding 3 resolved:** both P5 lists include DataCopy; the GEMM explanation identifies MTE2 and MTE1 and separately states L1 and L0 operand release conditions. [[6]](#ref-6)
- **Finding 4 resolved as an evidence qualification:** “David” is now explicitly user-provided, with the inspected sources' inability to establish that alias stated. The per-frontend mappings and SKU/API support caveat remain. [[8]](#ref-8) [[9]](#ref-9) [[10]](#ref-10)
- **Cross-core clarification accepted:** participants, visibility and completion are preserved separately, and a signal is explicitly distinguished from cache invalidation. [[12]](#ref-12)

No material remaining issue was found in these revised passages. This recheck does not certify compiler output, device correctness, usable capacities on an actual installed toolchain, or performance.
