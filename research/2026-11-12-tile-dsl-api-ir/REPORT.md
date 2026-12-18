# Tile DSL APIs and IR layers — 12 November 2026 snapshot

[Research scope](RESEARCH.md) · [Findings and evidence](FINDINGS.md)

**Historical research, not a current API reference.** Sources were synchronized on **2026-11-12** and pinned below. This note was condensed on **2026-12-08** without refreshing repositories. Findings came from source and sample inspection; kernels were not compiled or run. The proposed stack is not implemented.

## 1. API abstraction and responsibilities

The main distinction is **tile values versus writable storage**. cuTile exposes tile values; CANNBot and TileLang expose buffers/views. AscTile adds tile expressions and explicit accumulators above lower-level AscendC-style operations. [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3) [[4]](#ref-4)

**Scope:** Ascend A5; “David” is user terminology, not an independently verified alias. The inspected sources use A5, C310, and 3510/950PR/950DT with different support boundaries. cuTile is a CUDA reference. `pyAscV1` below means lower-level `asc` from the inspected **v2 checkout**, not a separately checked v1 release. [[5]](#ref-5) [[6]](#ref-6) [[7]](#ref-7) [[8]](#ref-8)

Examples are independent fragments. `ct` = `cuda.tile`, `at` = `asctile`, `asc` = `asc.language`, `T` = `tilelang.language`; CANNBot calls omit the module prefix. **Bold types identify the object holding data**, including an in-place destination. Element dtype is separate; options do not produce data. [[9]](#ref-9)

| Concern | cuTile | CANNBot-DSL | pyAscV2: AscTile | pyAscV1 | TileLang-Ascend | AscendC counterpart |
|---|---|---|---|---|---|---|
| **Create** (128 fp32 elements) | `ct.zeros((128,), dtype=ct.float32)` → **`Tile`** value. [[10]](#ref-10) | `Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))` → **`Tensor`**, UB buffer/view. [[11]](#ref-11) | `at.zeros((128,), dtype=at.float32)` → **`asctile.LocalTensor`**, logical tile in UB. [[12]](#ref-12) | `pool = asc.LocalMemAllocator(asc.Hardware.UB)`; `pool.alloc(asc.TPosition.VECCALC, asc.float32, 128)` → **`asc.language.LocalTensor`**, buffer handle. [[13]](#ref-13) | `T.alloc_ub((128,), "float32")` → **`tir.Buffer`**. [[14]](#ref-14) | `AscendC::LocalMemAllocator<AscendC::Hardware::UB> pool;`<br>`pool.Alloc<float,128>()` → **`LocalTensor<float>`**, buffer handle. [[15]](#ref-15) |
| **Vector compute** (sum) | `ct.sum(x, axis=0)` → **`Tile`**. [[16]](#ref-16) | `vreduce_sum(src, mask=mask)` → **`RawVReg`** inside SIMD VF; same element dtype, result in lane 0. [[17]](#ref-17) | `at.reduce_sum(x, 0)` → **`LocalTensor`** for 2D input; all-element sum → scalar **`PlainValue`**. [[18]](#ref-18) | `asc.reduce_sum(dst,x,tmp,N)` writes **`LocalTensor`** `dst`; returns `None`. [[19]](#ref-19) | `T.reduce_sum(x,out,dim=0)` writes **`Buffer/BufferRegion`** in UB; frontend return is an IR expression. Dtype docs name A2/A3. [[20]](#ref-20) [[21]](#ref-21) | `AscendC::ReduceSum(dst,x,tmp,N);` writes **`LocalTensor<T>`**; returns `void`. [[22]](#ref-22) |
| **Cube / matrix compute** | `ct.mma(a,b,acc)` → **`Tile`**, element dtype = `acc.dtype`. [[23]](#ref-23) | `matmul(c,a,b,init=True)` writes L0C and returns a **`Tensor`** destination view; subsequent K blocks use `init=False`. [[24]](#ref-24) [[25]](#ref-25) | `acc = at.zeros_acc((M,N),dtype=at.float32)`; `at.matmul_acc(acc,a,b)` updates **`LocalTensor`** accumulator, fp32 L0C; returns `None`. [[26]](#ref-26) | `asc.mmad(c,a,b,params)` writes **`LocalTensor`** in L0C; returns `None`. [[27]](#ref-27) | `T.gemm_v0(A,B,C,init=True)` writes **`Buffer/BufferRegion`** `C` in L0C: fp32 for floating inputs, int32 for int8. Default `init=False` reads existing C. [[28]](#ref-28) [[29]](#ref-29) | `AscendC::Mmad(c,a,b,params);` writes **`LocalTensor<T>`** in L0C; returns `void`. [[30]](#ref-30) |
| **Views / layout** | `ct.load(A,(i,j),(M,K))` returns a **`Tile`**, not a storage alias. [[31]](#ref-31) | `x.view(16,8)` → **`Tensor`** alias of a 128-element ND buffer; no copy. [[32]](#ref-32) | `at.copy(x,location="UB")` → new **`LocalTensor`**; a copy, not an alias. [[33]](#ref-33) | `x[offset]` / `x.reinterpret_cast(asc.half)` → **`LocalTensor`** buffer views. [[8]](#ref-8) [[34]](#ref-34) | `T.view(x,shape=(16,8))` → **`tir.Buffer`** sharing storage. [[35]](#ref-35) | `asc::te::make_tensor(ptr,layout)` → **`global_tensor<...>`** or **`local_tensor<...>`**, depending on pointer location. [[36]](#ref-36) |
| **UB allocation / reuse** | Physical allocation is beyond the external compiler boundary. [[37]](#ref-37) | Planned buffers or manual roots; do not mix both in one kernel/memory space. Automatic last-use reuse algorithm unknown. [[38]](#ref-38) | C310 normally selects static allocation, with Broadcast fallback. `reuse_alloc=0` off; `2` selects modern reuse. [[39]](#ref-39) [[40]](#ref-40) | Explicit queue alloc/free or static `LocalMemAllocator`; separate allocation modes. [[41]](#ref-41) [[42]](#ref-42) | `tl.ascend_memory_planning=True` enables reuse; off by default. [[43]](#ref-43) [[44]](#ref-44) | Queue/TBuf or static allocation; caller sizes storage. [[45]](#ref-45) |
| **Cube memory / copies** | MMA does not expose Ascend L1/L0 spaces. [[23]](#ref-23) | Explicit L1/L0A/L0B/L0C buffers and `mem_copy` calls. [[46]](#ref-46) [[25]](#ref-25) | Location resolution and legal transfer completion, including intermediate L1 copies. Not an optimal-placement guarantee. [[47]](#ref-47) [[48]](#ref-48) | Explicit `data_copy`, `load_data`, `mmad`, `fixpipe` and destinations. [[49]](#ref-49) | Explicit memory scopes; `gemm_v0` handles L1→L0 operand copies. [[14]](#ref-14) [[28]](#ref-28) | Explicit `DataCopy`, `LoadData`, `Mmad`, `Fixpipe` and pipeline events. [[50]](#ref-50) |
| **Sync injection** | Compiler tracks memory dependencies; cross-block ordering still needs explicit semantics. [[51]](#ref-51) [[52]](#ref-52) | `CANNBOTDSL_AUTO_BUFFER_SYNC` on by default; manual VF barriers/cache work remain. [[53]](#ref-53) [[54]](#ref-54) | `insert_sync=True`: BufID on C310; cross-core passes separate. Bisheng sync is another option. [[55]](#ref-55) [[56]](#ref-56) | `auto_sync=True`; queue-sync insertion depends on module needs. [[56]](#ref-56) [[57]](#ref-57) | DSL sync off by default; AscendC/Bisheng sync on, but V/S mode disables it unless overridden. PTO V/S sync on, compiler sync off. [[58]](#ref-58) [[59]](#ref-59) [[60]](#ref-60) | Queue sync and compiler sync differ; Bisheng excludes Cube. Hardware PIPE_V ordering does not replace VF-internal UB barriers. [[61]](#ref-61) [[62]](#ref-62) |
| **Double buffering** | Latency/TMA hints, not an explicit two-buffer guarantee. [[63]](#ref-63) | `RingBuffer(...,depth=2)` provides slots; sample code writes prefetch/compute/drain order. [[64]](#ref-64) [[65]](#ref-65) | Loop unrolling exists; a general automatic double-buffer scheduler was not established. [[66]](#ref-66) [[67]](#ref-67) | `pipe.init_buffer(q,2,nbytes)` provides two queue buffers. [[68]](#ref-68) | `T.Pipelined(K,num_stages=2)` versions eligible buffers; default 0 disables it. [[69]](#ref-69) [[70]](#ref-70) | `pipe.InitBuffer(q,2,nbytes)` plus correct queue use, capacity and ordering. [[71]](#ref-71) |
| **VF construction / fusion** | No A5 VF API; CUDA reference. [[37]](#ref-37) | Explicit VF scopes/register ops. Backend fusion documented; implementation/default switch unknown. [[72]](#ref-72) [[73]](#ref-73) | `vf_fusion=0` off; `1` legacy, `2` modern; nonzero restricted to C310. [[39]](#ref-39) [[74]](#ref-74) | No dedicated Python VF/fusion API established in inspected exports/pipeline. [[49]](#ref-49) [[75]](#ref-75) | Dedicated A5 VF fusion not established; late vector-selection path is A2/A3-only. [[76]](#ref-76) | Compatible VFs can fuse after legality/cost checks. [[77]](#ref-77) |

**Important limits:** `at.matmul()` returns a new result, but that result is not a legal `matmul_acc` accumulator: use `zeros_acc`. Reduction input/result dtypes and trees differ by API; never infer fp32 accumulation from a container name. TileLang's A5 codegen and planner had conflicting memory limits. Exact signatures, flags, absent-feature findings and capacity constants need rechecking before current implementation work. [[78]](#ref-78) [[79]](#ref-79) [[80]](#ref-80) [[81]](#ref-81) [[82]](#ref-82)

CANNBot sample use supports practical adoption: `Buffer` occurred in 50 files, `RingBuffer` in 58, `matmul` in 53 and `vreduce_sum` in 29, across 116 Python files. Compatibility branches show version-sensitive signatures. These are authored calls, not device-test results or proof of automatic fusion. See the [sample evidence](evidence/tile-dsl-evidence-cannbot-samples.md) and [documentation site](https://cannbot-dsl.gitcode.com/en/). [[83]](#ref-83) [[84]](#ref-84)

## 2. Existing pipelines and proposed IR layers

**Observed paths** (source-inspected; CANNBot internals documented only). PyAsc emits several MLIR dialects together, not a mandatory standalone EmitAsc stage. TileLang uses TVM TIR, not MLIR; cuTile's physical lowering is outside the inspected frontend. [[74]](#ref-74) [[85]](#ref-85) [[86]](#ref-86) [[87]](#ref-87) [[88]](#ref-88) [[89]](#ref-89) [[37]](#ref-37)

```text
[I] AscTile Python
      |
      v
    asctile + generic MLIR operations
      | resolve locations, add legal copies, prepare Cube/Vector groups
      | optional modern VF grouping/vectorization (vf_fusion=2)
      v
    ascendc + emitasc + remaining generic MLIR operations
      | optional legacy VF fusion (vf_fusion=1), allocation, sync
      v
    AscendC source --> Bisheng --> device code

[I] pyAscV1 buffer API --> ascendc / emission operations
      --> materialize tensors + optional queue sync --> same emitter

[D] CANNBot buffer/register API --> CANNIR (MLIR)
      --> backend passes [implementation not inspected]
      --> AscendC source --> Bisheng --> dav-3510 binary

[I] TileLang-Ascend --> TVM TIR buffers and operations
      --> scope/layout/tile lowering --> pipeline/memory/sync passes
      --> AscendC or PTO source --> Bisheng

[I] cuTile --> Python frontend IR --> Tile IR bytecode
      --> external tileiras --> CUDA cubin [internal lowering unknown]
```

**Proposal, not existing interoperability:** P1–P5 are representation levels on MLIR, not five required new dialects. A buffer/register adapter enters at P3 and must retain explicit addresses, layouts, effects and schedule choices. No adapter between these compilers was implemented.

```text
  Tile-value API (AscTile-like)
        |
        v
  +------------------------------------------------------------+
  | P1  Tile semantics IR                                      |
  |     tile values: shape + element dtype                      |
  |     Vector: add, reduce     Cube: matmul/accumulate          |
  +------------------------------------------------------------+
        | decompose operations; make loops/domains explicit
        v
  +------------------------------------------------------------+
  | P2  Structured compute IR                                  |
  |     loops, tile sizes, Cube/Vector ownership                 |
  |     VF candidates; accumulator identity and initialization   |
  +------------------------------------------------------------+
        | locations, layouts, copy paths
        |                       Buffer/register API
        |                       (CANNBot / pyAscV1-like)
        |                                  | adapter
        v                                  v
  +------------------------------------------------------------+
  | P3  Buffer and transfer IR                                 |
  |     Vector: UB buffers       Cube: L1/L0A/L0B/L0C buffers    |
  |     views, aliases, read/write effects, transfers           |
  |     explicit register/VF regions retained from expert APIs  |
  +------------------------------------------------------------+
        | select VF realization; plan schedule and storage
        v
  +------------------------------------------------------------+
  | P4  Scheduled execution IR                                 |
  |     async completion + dependencies + buffer lifetimes      |
  |     slots, offsets, usable capacity and alignment per owner |
  +------------------------------------------------------------+
        | verify capacity/overlap; map dependencies to A5 sync
        v
  +----------------------------+-------------------------------+
  | P5  A5 Vector operations   | P5  A5 Cube operations         |
  |     VF register compute    |     DataCopy / LoadData       |
  |     UB loads/stores        |     Mmad / Fixpipe            |
  |     VF-internal sync       |     Cube pipeline sync        |
  +----------------------------+-------------------------------+
        |          cross-core handoff stays explicit           |
        +----------------------+-------------------------------+
                               v
                 AscendC emission --> Bisheng --> A5 code

  MLIR infrastructure spans P1-P5:
  SSA values, regions, types, verification, effects, analyses, rewrites
```

Proposed contracts between levels:

- **P1→P2:** preserve shape, input/accumulation/result dtypes, reduction tree/rounding rules, mutation, and accumulator identity/initialization. Relax numerical rules only through an explicit mode.
- **P2→P3:** choose legal locations/layouts and materialize copies; retain view aliases and read/write effects. Reject unsupported cases or select an explicit fallback. AscTile provides reference mechanisms, not compatible CANNIR passes. [[90]](#ref-90) [[91]](#ref-91) [[48]](#ref-48)
- **P3→P4:** plan pipelining, reuse and offsets together, using usable capacity per AIC/AIV, reservations, padding, alignment and finite sync resources. Keep storage live through asynchronous completion; recheck after schedule/VF changes and budget for backend spills. [[92]](#ref-92)
- **P4→P5:** distinguish Vector, Cube and cross-core dependencies; preserve visibility/cache obligations. Bisheng auto-sync is not a general Cube-sync solution. [[61]](#ref-61) [[54]](#ref-54)

**GEMM trace — explanatory pseudocode.** Assume fp16 inputs, fp32 accumulation, fixed tiles and a nonempty K loop. This is the Cube path; a Vector reduction is a separate region.

```text
P1  C: tile<MxNxf32> = matmul(A, B)
 |
P2  K loop: multiply tiles; first iteration initializes C,
 |          following iterations accumulate into C
 |
P3  buffers: A_L1, B_L1, A_L0A, B_L0B, C_L0C
 |  copies: GM -> L1 -> L0A/L0B; result: L0C -> GM
 |
P4  if selected and capacity permits:
 |    load next L1 slot || consume current slot
 |    reuse each slot only after its last reader finishes
 |
P5  DataCopy / LoadData / Mmad / Fixpipe + waits/signals
 |
 +-> AscendC -> Bisheng
```

The reference sample uses DataCopy/MTE2 for GM→L1 and LoadData/MTE1 for L1→L0. An L1 slot is reusable after its MTE1 reader finishes; L0 operands after Cube finishes reading. Two slots alone do not establish an overlapping schedule. [[50]](#ref-50) [[71]](#ref-71)

## 3. Conclusions and source baseline

Keep two API entry levels: tile expressions and explicit buffers/registers. Separate Vector and Cube lowering while sharing effects and memory analysis. Define aliasing, precision, accumulator and asynchronous-completion contracts before considering pass reuse. A shared MLIR base or AscendC target does not establish compatible dialects. These are architecture recommendations, not measured performance results. [[2]](#ref-2) [[4]](#ref-4) [[74]](#ref-74) [[86]](#ref-86) [[87]](#ref-87)

The original [A5 review](evidence/tile-dsl-review-a5.md) and [compiler review](evidence/tile-dsl-review-compiler.md) preserve findings and resolutions. They reviewed the longer draft; this condensed edition preserves the corrected accumulator, initialization, numerical and resource contracts. There was no hardware execution.

All observations refer to these **2026-11-12** snapshots. [Baseline metadata](evidence/tile-dsl-source-baseline.json) records the method and limitations. Supporting evidence: [PyAsc/CANNBot](evidence/tile-dsl-evidence-ascend.md), [cuTile/TileLang](evidence/tile-dsl-evidence-tiles.md), [AscendC](evidence/tile-dsl-evidence-ascendc.md).

| Repository | Branch | Commit |
|---|---|---|
| pyasc | `v2` | [88225d37ea73](https://gitcode.com/compiler-team/pyasc/commit/88225d37ea732f65206765a887d2c63430be9559) |
| cannbot-dsl | `master` | [fc438d3ef031](https://gitcode.com/cann/cannbot-dsl/commit/fc438d3ef03129929eb8faae3906365b3162f163) |
| cutile-python | `main` | [5fe1aef19a12](https://github.com/NVIDIA/cutile-python/commit/5fe1aef19a12a74978590f13c96efe9a09133c43) |
| tilelang-ascend | `ascendc_pto` | [4805777d691b](https://github.com/tile-ai/tilelang-ascend/commit/4805777d691b0c586e647fc0f975fa4cc306c00e) |
| asc-devkit | `master` | [50183e8a667c](https://gitcode.com/cann/asc-devkit/commit/50183e8a667c57c10d4ab4e2610872826518f447) |

<details>
<summary>Sources at the recorded commits</summary>

<a id="ref-1"></a>**[1]** [`docs/source/index.rst:58–73`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/docs/source/index.rst#L58-L73).

<a id="ref-2"></a>**[2]** Tensor is storage plus layout; views do not move/reorder/convert data. [docs/zh/guide/data-and-layout.md:5–79](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/data-and-layout.md#L5-L79).

<a id="ref-3"></a>**[3]** [`tilelang/language/allocate.py:31–60`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/allocate.py#L31-L60).

<a id="ref-4"></a>**[4]** Functional matmul and explicit in-place matmul_acc exception. [experimental/asctile/python/asctile/language/binary_ops.py:293–370](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/binary_ops.py#L293-L370).

<a id="ref-5"></a>**[5]** [`tilelang/utils/target.py:111–155`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/utils/target.py#L111-L155).

<a id="ref-6"></a>**[6]** Explicit Ascend950PR to C310 mapping. [python/asc/runtime/config.py:129–135](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/config.py#L129-L135).

<a id="ref-7"></a>**[7]** CANNBot target: NPU ARCH 3510, Ascend 950PR/950DT. [docs/zh/guide/hardware-model.md:1–7](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/hardware-model.md#L1-L7).

<a id="ref-8"></a>**[8]** Lower-level local-memory handle constructors, TPosition/address/tile size and offset subviews. [python/asc/language/core/tensor.py:199–275](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/core/tensor.py#L199-L275).

<a id="ref-9"></a>**[9]** [experimental/asctile/python/asctile/__init__.py:56–122](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/__init__.py#L56-L122).

<a id="ref-10"></a>**[10]** [src/cuda/tile/_stub.py:1937–1960](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L1937-L1960).

<a id="ref-11"></a>**[11]** Buffer API: compile-time capacity, layout-derived footprint, default ND/NZ and memory spaces. [docs/zh/api/data-structures/storage/buffer/buffer.md:7–35](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/api/data-structures/storage/buffer/buffer.md#L7-L35).

<a id="ref-12"></a>**[12]** [experimental/asctile/python/asctile/language/creation_ops.py:25–122](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/creation_ops.py#L25-L122).

<a id="ref-13"></a>**[13]** [python/asc/language/core/memory_allocator.py:23–92](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/core/memory_allocator.py#L23-L92).

<a id="ref-14"></a>**[14]** [`tilelang/language/allocate.py:128–157`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/allocate.py#L128-L157).

<a id="ref-15"></a>**[15]** [docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/cpp_tensor_programming/cpp_tensor_programming_overview.md:25–37](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/guide/programming_guide/programming_model/ai_core_simd_programming/cpp_tensor_programming/cpp_tensor_programming_overview.md#L25-L37).

<a id="ref-16"></a>**[16]** [`src/cuda/tile/_stub.py:2611–2614`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L2611-L2614).

<a id="ref-17"></a>**[17]** [CANNBot register reduction signature](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/api/compute/vector/reg_reduce/vreduce-sum.md#L34-L65).

<a id="ref-18"></a>**[18]** Reduction dimensions, UB location, tensor or scalar result and keep_dims default. [experimental/asctile/python/asctile/language/reduction_ops.py:38–99](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/reduction_ops.py#L38-L99).

<a id="ref-19"></a>**[19]** [PyAsc reduction overload with scratch and count](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/basic/vec_reduce.py#L392-L405).

<a id="ref-20"></a>**[20]** [`tilelang/language/reduce_ascend.py:456–488`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/reduce_ascend.py#L456-L488).

<a id="ref-21"></a>**[21]** [tilelang/language/reduce_ascend.py:321–361](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/reduce_ascend.py#L321-L361).

<a id="ref-22"></a>**[22]** [AscendC Vector ReduceSum signature](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/include/basic_api/kernel_operator_vec_reduce_intf.h#L174-L185).

<a id="ref-23"></a>**[23]** [`src/cuda/tile/_stub.py:1993–2009`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L1993-L2009).

<a id="ref-24"></a>**[24]** Destination-passing matmul signature, accumulator semantics, local memories and explicit transfers. [docs/zh/guide/compute.md:15–78](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/compute.md#L15-L78).

<a id="ref-25"></a>**[25]** Explicit GM/L1/L0 transfers and K accumulation: [samples/matmul/matmul/matmul.py:1106–1155](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/matmul/matmul/matmul.py#L1106-L1155).

<a id="ref-26"></a>**[26]** [PyAsc accumulator constructor and usage, `creation_ops.py:157–190`](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/creation_ops.py#L157-L190).

<a id="ref-27"></a>**[27]** Lower-level destination-passing MMAD. [python/asc/language/basic/mm.py:199–241](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/basic/mm.py#L199-L241).

<a id="ref-28"></a>**[28]** [`tilelang/language/ascend.py:418–459`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/ascend.py#L418-L459).

<a id="ref-29"></a>**[29]** [tilelang/language/ascend.py:461–532](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/ascend.py#L461-L532).

<a id="ref-30"></a>**[30]** [include/basic_api/kernel_operator_mm_intf.h:303–308](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/include/basic_api/kernel_operator_mm_intf.h#L303-L308).

<a id="ref-31"></a>**[31]** [src/cuda/tile/_stub.py:1162–1183](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L1162-L1183).

<a id="ref-32"></a>**[32]** [docs/zh/guide/data-and-layout.md:73–90](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/data-and-layout.md#L73-L90).

<a id="ref-33"></a>**[33]** Copy produces a new tensor; static shape and supported local paths. [experimental/asctile/python/asctile/language/memory_ops.py:44–92](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/memory_ops.py#L44-L92).

<a id="ref-34"></a>**[34]** Lower-level reinterpret_cast view. [python/asc/language/core/tensor.py:377–389](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/core/tensor.py#L377-L389).

<a id="ref-35"></a>**[35]** [`tilelang/language/customize.py:84–112`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/customize.py#L84-L112).

<a id="ref-36"></a>**[36]** [impl/tensor_api/tensor/tensor_impl.h:285–333](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/impl/tensor_api/tensor/tensor_impl.h#L285-L333).

<a id="ref-37"></a>**[37]** [`src/cuda/tile/_compile.py:1036–1081`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_compile.py#L1036-L1081).

<a id="ref-38"></a>**[38]** Buffer/RingBuffer semantics; automatic versus manual allocation; physical layout. [docs/zh/guide/onchip-memory.md:37–70](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/onchip-memory.md#L37-L70).

<a id="ref-39"></a>**[39]** Exact allocation/sync/VF options and architecture restriction. [experimental/asctile/python/asctile/runtime/compiler.py:38–100](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L38-L100).

<a id="ref-40"></a>**[40]** C310 static default except BroadcastOp; TPipe fallback. [experimental/asctile/lib/Dialect/AscendC/Transforms/DispatchAlloc.cpp:34–65](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscendC/Transforms/DispatchAlloc.cpp#L34-L65).

<a id="ref-41"></a>**[41]** alloc_tensor/enque/deque/free_tensor explicit lifecycle. [python/asc/language/fwk/tpipe.py:63–150](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/fwk/tpipe.py#L63-L150).

<a id="ref-42"></a>**[42]** Manual static LocalMemAllocator; cannot mix with TPipe; explicit alloc. [python/asc/language/core/memory_allocator.py:23–92](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/core/memory_allocator.py#L23-L92).

<a id="ref-43"></a>**[43]** [`src/transform/ascend_memory_planning.cc:58–99`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L58-L99).

<a id="ref-44"></a>**[44]** [`src/transform/ascend_memory_planning.cc:303–324`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L303-L324).

<a id="ref-45"></a>**[45]** UB resource allocation and product support. [docs/zh/api/SIMD-API/basic_api/resource_management/TPipe/InitBuffer.md:3-57](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/resource_management/TPipe/InitBuffer.md#L3-L57).

<a id="ref-46"></a>**[46]** RingBuffer allocation across L1/L0 spaces: [samples/matmul/matmul/matmul.py:967–1001](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/matmul/matmul/matmul.py#L967-L1001).

<a id="ref-47"></a>**[47]** Resolve locations, fulfill transfers, split Cube loads, legalize matmul. [experimental/asctile/python/asctile/runtime/compiler.py:106–128](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L106-L128).

<a id="ref-48"></a>**[48]** Legal-path completion via L1/UB, including UB to L0 via L1. [experimental/asctile/lib/Dialect/AscTile/Transforms/FulfillDataTransfer.cpp:33–78](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscTile/Transforms/FulfillDataTransfer.cpp#L33-L78).

<a id="ref-49"></a>**[49]** Lower-level exported module families and explicit copy/load/MMAD/barrier APIs. [python/asc/language/__init__.py:9–77](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/__init__.py#L9-L77).

<a id="ref-50"></a>**[50]** A5 matrix memory and pipeline example. [examples/01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance/README_en.md:5-156](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/examples/01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance/README_en.md#L5-L156).

<a id="ref-51"></a>**[51]** [`src/cuda/tile/_passes/token_order.py:260–303`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_passes/token_order.py#L260-L303).

<a id="ref-52"></a>**[52]** [`docs/source/memory_model.rst:10–23`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/docs/source/memory_model.rst#L10-L23).

<a id="ref-53"></a>**[53]** Exact synchronization environment defaults and same-pipe write limitation. [docs/zh/guide/compiler-options.md:114–133](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/compiler-options.md#L114-L133).

<a id="ref-54"></a>**[54]** Automatic dependency synchronization versus user barriers and cache coherence. [docs/zh/guide/synchronization.md:7–28](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/synchronization.md#L7-L28).

<a id="ref-55"></a>**[55]** Lowering, reuse, allocation dispatch, fusion, cross-core and BufID/queue sync scheduling. [experimental/asctile/python/asctile/runtime/compiler.py:181–268](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L181-L268).

<a id="ref-56"></a>**[56]** Lower-level auto_sync=True, insert_sync=None; C310 VF register length. [python/asc/runtime/compiler.py:54–90](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/compiler.py#L54-L90).

<a id="ref-57"></a>**[57]** insert_sync=None resolved from mod.need_insert_sync(). [python/asc/runtime/compiler.py:233–241](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/compiler.py#L233-L241).

<a id="ref-58"></a>**[58]** [`tilelang/transform/pass_config.py:38–62`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/transform/pass_config.py#L38-L62).

<a id="ref-59"></a>**[59]** [`tilelang/transform/pass_config.py:189–231`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/transform/pass_config.py#L189-L231).

<a id="ref-60"></a>**[60]** [`tilelang/jit/adapter/libgen.py:81–109`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/jit/adapter/libgen.py#L81-L109).

<a id="ref-61"></a>**[61]** Synchronization scope and constraints. [docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md:129-163](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md#L129-L163).

<a id="ref-62"></a>**[62]** VF-internal UB ordering and pipeline identities: [LocalMemBar.md:50–92](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/reg_vector_compute/sync_control/LocalMemBar.md#L50-L92).

<a id="ref-63"></a>**[63]** [`docs/source/performance.rst:32–47`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/docs/source/performance.rst#L32-L47).

<a id="ref-64"></a>**[64]** Two-slot ring buffer declarations in Add: [samples/vector/add/add.py:198–219](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/add/add.py#L198-L219).

<a id="ref-65"></a>**[65]** Explicit load/compute/store schedule and drain: [samples/vector/add/add.py:311–334](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/add/add.py#L311-L334).

<a id="ref-66"></a>**[66]** Loop controls: unroll_factor=1, gm_barrier=False. [experimental/asctile/python/asctile/language/range.py:23–86](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/range.py#L23-L86).

<a id="ref-67"></a>**[67]** Unrolled iterations receive modulo reuse groups. [experimental/asctile/lib/Dialect/AscendC/Transforms/ComputeReuseGroup.cpp:98–114](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscendC/Transforms/ComputeReuseGroup.cpp#L98-L114).

<a id="ref-68"></a>**[68]** TPipe queue buffer count/length or TBuf length initialization. [python/asc/language/fwk/tpipe.py:455–479](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/fwk/tpipe.py#L455-L479).

<a id="ref-69"></a>**[69]** [`tilelang/language/pipeline.py:11–34`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/pipeline.py#L11-L34).

<a id="ref-70"></a>**[70]** [`src/transform/inject_pipeline.cc:215–242`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/inject_pipeline.cc#L215-L242).

<a id="ref-71"></a>**[71]** Double buffering contracts. [docs/zh/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.md:33-88](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/guide/operator_practice/simd_operator_optimization/pipeline_scheduling/enable_double_buffer.md#L33-L88).

<a id="ref-72"></a>**[72]** Register model, explicit VF scope, barriers and fusion caveat. [docs/zh/guide/compute.md:126–161](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/compute.md#L126-L161).

<a id="ref-73"></a>**[73]** Explicit placement, transfers, tiles and order; backend VF fusion claim. [docs/zh/guide/overview.md:7–19](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/overview.md#L7-L19).

<a id="ref-74"></a>**[74]** [experimental/asctile/python/asctile/runtime/compiler.py:106–268](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L106-L268).

<a id="ref-75"></a>**[75]** Lower-level materialization and conditional queue sync passes. [python/asc/runtime/compiler.py:162–178](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/compiler.py#L162-L178).

<a id="ref-76"></a>**[76]** [`tilelang/engine/phase.py:97–138`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/engine/phase.py#L97-L138).

<a id="ref-77"></a>**[77]** VF fusion contract. [docs/zh/guide/operator_practice/simd_operator_optimization/vector_compute/vf_optimization/vf_fusion_optimization.md:5-34](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/guide/operator_practice/simd_operator_optimization/vector_compute/vf_optimization/vf_fusion_optimization.md#L5-L34).

<a id="ref-78"></a>**[78]** [PyAsc `LegalizeMatmul.cpp:28–45`](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscTile/Transforms/LegalizeMatmul.cpp#L28-L45).

<a id="ref-79"></a>**[79]** [PyAsc reduction result construction, `reduction_ops.py:38–70`](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/reduction_ops.py#L38-L70), and [sum dtype restrictions, lines 85–119](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/reduction_ops.py#L85-L119).

<a id="ref-80"></a>**[80]** [CANNBot register sum tree, dtype, and lane convention, `vreduce-sum.md:7–67`](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/api/compute/vector/reg_reduce/vreduce-sum.md#L7-L67).

<a id="ref-81"></a>**[81]** [`src/target/codegen_ascend.cc:36–46`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/target/codegen_ascend.cc#L36-L46). Also [`src/target/codegen_ascend.cc:886–893`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/target/codegen_ascend.cc#L886-L893).

<a id="ref-82"></a>**[82]** [`src/transform/ascend_memory_planning.cc:35–39`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L35-L39). Also [`src/transform/ascend_memory_planning.cc:106–118`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L106-L118).

<a id="ref-83"></a>**[83]** CANNBot source-use census: [compact counts](evidence/cannbot-sample-usage.json), [method and sample links](evidence/tile-dsl-evidence-cannbot-samples.md), and [reproduction script](evidence/audit_cannbot_samples.py). Counts describe authored calls, not successful execution.

<a id="ref-84"></a>**[84]** Buffer signature detection and compatibility branch: [samples/vector/engram_gate/engram_gate.py:46–61](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/engram_gate/engram_gate.py#L46-L61).

<a id="ref-85"></a>**[85]** [lib/Target/AscendC/Translation.cpp:76–115](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/lib/Target/AscendC/Translation.cpp#L76-L115).

<a id="ref-86"></a>**[86]** [docs/zh/guide/compiler-options.md:7–47](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/compiler-options.md#L7-L47).

<a id="ref-87"></a>**[87]** [tilelang/engine/phase.py:50–140](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/engine/phase.py#L50-L140).

<a id="ref-88"></a>**[88]** [tilelang/engine/lower.py:159–168](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/engine/lower.py#L159-L168).

<a id="ref-89"></a>**[89]** [src/cuda/tile/_compile.py:472–496](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_compile.py#L472-L496).

<a id="ref-90"></a>**[90]** Tile locations map to TPosition; createTensorOp produces LocalTensorAutoOp. [experimental/asctile/lib/Conversion/LowerToAsc/Common.h:137–178](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Conversion/LowerToAsc/Common.h#L137-L178).

<a id="ref-91"></a>**[91]** Concrete value-to-destination conversion: allocate dst, emit L2 op, replace tile result. [experimental/asctile/lib/Conversion/LowerToAsc/LowerArithBinary.cpp:34–49](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Conversion/LowerToAsc/LowerArithBinary.cpp#L34-L49).

<a id="ref-92"></a>**[92]** CANNBot documented capacities, ownership, usable UB and SIMT reservations: [hardware-model.md:105–170](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/hardware-model.md#L105-L170).

</details>
