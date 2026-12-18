# AscendC counterpart evidence

**Historical evidence: 2026-11-12 source snapshot. Not refreshed for the 2026-12-08 condensation.**

Source inspection only, 2026-11-12. Latest isolated `master` snapshot: `50183e8a667c57c10d4ab4e2610872826518f447`. No compiler or hardware execution. A5/David is the requested target label; preserve the source's 950PR/950DT and architecture terminology rather than treating all names as proven aliases.

| Concern | Evidence |
|---|---|
| API abstraction | AscendC includes Basic Tensor + TPipe/TQue, layout-bearing Tensor API, pointer SIMD C, and SIMT; high-level Matmul/Softmax also exist. Thus AscendC is not a single instruction-level abstraction. [[1]](#ref-1) |
| Tensor versus buffer | GlobalTensor/LocalTensor/RegTensor distinguish storage; basic tensors carry pointer/size, while extended tensors carry shape/stride. LocalTensor spans UB and L1/L0 spaces; extended Tensor API Vector coverage is described as future work. [[2]](#ref-2) |
| UB allocation | `TPipe::InitBuffer(TQue,num,len)` / `InitBuffer(TBuf,len)` allocate framework storage and explicitly list 950PR/950DT support; static arrays/pointers and local allocators are alternatives, not a whole-program automatic liveness allocator. [[3]](#ref-3) [[2]](#ref-2) |
| Cube local memory | The 950PR/950DT-supported static Tensor example expresses GM -> L1 -> L0A/L0B -> Mmad/L0C -> Fixpipe/GM and explicit Ping/Pong buffers and SetFlag/WaitFlag dependencies. [[4]](#ref-4) |
| Sync injection | Hardware guarantees PIPE_V-to-PIPE_V ordering on architecture 3510. TQue protocol supports some cross-pipeline dependencies. Bisheng auto-sync applies to constrained Basic Tensor operations, not all address accesses; docs exclude automatic Cube sync and require manual overlapping-MTE handling. Some project templates default --cce-auto-sync=on; no universal default asserted. [[8]](#ref-8) [[5]](#ref-5) |
| Double buffering | User chooses two queue blocks with InitBuffer(num=2), or explicit Ping/Pong storage/events. Correct lifetime/sync and enough UB are required; allocation alone does not guarantee overlap or speedup. [[6]](#ref-6) [[4]](#ref-4) |
| VF fusion | Documented compiler optimization on suitable VF regions, with control-flow equivalence, legality and profitability checks; VF-internal sync is separate from Cube/cross-pipeline synchronization. Not a guarantee that arbitrary VFs fuse. [[7]](#ref-7) |

## Sources

<a id="ref-1"></a>**[1] API layers.** [docs/en/asc_how_to_choose_api.md:15-31](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/en/asc_how_to_choose_api.md#L15-L31).

<a id="ref-2"></a>**[2] Tensor and pointer semantics.** [docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/cpp_tensor_programming/cpp_tensor_programming_overview.md:9-63](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/cpp_tensor_programming/cpp_tensor_programming_overview.md#L9-L63).

<a id="ref-3"></a>**[3] UB resource allocation and product support.** [docs/zh/api/SIMD-API/basic_api/resource_management/TPipe/InitBuffer.md:3-57](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/resource_management/TPipe/InitBuffer.md#L3-L57).

<a id="ref-4"></a>**[4] A5 matrix memory and pipeline example.** [examples/01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance/README_en.md:5-156](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/examples/01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance/README_en.md#L5-L156).

<a id="ref-5"></a>**[5] Synchronization scope and constraints.** [docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md:129-163](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md#L129-L163).

<a id="ref-6"></a>**[6] Double buffering contracts.** [docs/zh/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.md:33-88](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.md#L33-L88).

<a id="ref-7"></a>**[7] VF fusion contract.** [docs/zh/guide/operator_practice/simd_operator_optimization/vector_compute/vf_optimization/vf_fusion_optimization.md:5-34](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/guide/operator_practice/simd_operator_optimization/vector_compute/vf_optimization/vf_fusion_optimization.md#L5-L34).

<a id="ref-8"></a>**[8] Hardware and queue synchronization.** [docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md:3-67](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md#L3-L67).
