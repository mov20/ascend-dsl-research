# Compiler architecture review

**Historical review of the original longer draft, before the 2026-12-08 condensation.**

Reviewed the complete `tile-dsl-api-ir-comparison.md` and its pinned baseline on 2026-11-12. Findings below refer to the original reviewed text, before subsequent corrections. This was one focused source review, with no network access, builds, generated-code inspection, or device execution.

## Findings

### High — the AscTile matmul/accumulate sequence is illegal

**Location:** Section 1, “Data model: values or storage” and “Compute: Cube / matrix operations”, AscTile column (original lines 23 and 25).

Both cells show `c = at.matmul(a, b)` followed by `at.matmul_acc(c, a, b)`. The first call produces a `MatmulOp` result. The compiler requires the accumulator passed to every `MatmulAccOp` to be defined by `AccumulatorOp`; otherwise `LegalizeMatmul` emits an error and fails the pass. Matching Python class, shape, `float32`, and L0C location is insufficient. The documented accumulator constructor is `zeros_acc`. [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3)

**Correction:** Keep standalone `c = at.matmul(a, b)` separate from `acc = at.zeros_acc((M, N), dtype=at.float32); at.matmul_acc(acc, a, b)`. Identify `acc` as a mutable accumulator, including its initialization/provenance requirement. The P1/P2 contract should retain accumulator identity and initialization state, rather than treating any compatible tile value as a legal accumulator. This is a specific frontend legality requirement, not a claim that a functional accumulation IR is impossible. [[1]](#ref-1) [[2]](#ref-2)

### Medium — TileLang's bare GEMM call hides an accumulator read

**Location:** Section 1, “Compute: Cube / matrix operations” and “Buffer: Cube memory and copies”, TileLang column (original lines 25 and 30).

`T.gemm_v0(A, B, C)` defaults to `init=False`: its semantics are `C += A @ B`, requiring valid prior accumulator contents. The cells identify a destination and dtype but omit this read/modify/write behavior. The frontend itself marks C's pointer `rw` for this default, versus `w` for `init=True`. This distinction matters directly to the proposed effect analysis and first-iteration GEMM initialization. [[4]](#ref-4)

**Correction:** Use `init=True` for a standalone matrix product, or explicitly label the shown call as accumulation into initialized C. Preserve this initialization/effect distinction through an adapter. No complete kernel or extra synchronization example is needed. [[4]](#ref-4)

### Medium — reduction precision needs one concrete contract

**Location:** Section 1, “Compute: Vector operations”, and Section 2, P1→P2 rule (original lines 24 and 128).

“Keep precision” is directionally correct but leaves the proposed reduction decomposition's numerical legality unresolved. At this snapshot AscTile's nontrivial dimensional sum accepts `int32`, `int64`, or `float32`, whereas all-element sum accepts `int64`, `float16`, or `float32`; result construction preserves the input element dtype. CANNBot's register reduction explicitly documents a binary tree, including an fp16→fp16 example, with the answer in lane 0 and remaining lanes zero. These are materially different contracts despite both APIs being called sum. [[5]](#ref-5) [[6]](#ref-6)

**Correction:** Add a short rule retaining input, accumulation, and result types separately, and declaring when reassociation or widening is permitted. Do not infer fp32 accumulation from a reduction name or result container. In the table, give AscTile's sum dtype restrictions/result dtype and CANNBot's lane-result convention. For a proposed generic tile sum, its permitted tree/reassociation policy remains a design choice; the inspected sources do not establish a shared default. [[5]](#ref-5) [[6]](#ref-6)

## Supported checks and limits

- The observed pipeline distinguishes MLIR-based PyAsc from TileLang's TVM TIR. The inspected schedulers support its branch-sensitive description: modern PyAsc VF transformation precedes general lowering; legacy grouping precedes final allocation dispatch; TileLang places pipeline injection before memory planning and synchronization. No additional pass-order error was found. [[7]](#ref-7) [[8]](#ref-8)
- The proposed separation of scheduling from physical synchronization is reasonable because it already requires asynchronous lifetimes, aliases, final access information, and rechecking after schedule/VF changes. It does not claim lexical last-use alone proves reuse safety. Bisheng's documented Cube-sync exclusion supports the explicit Cube dependency path. [[9]](#ref-9)
- Buffer/register entry at P3 is a proposal rather than demonstrated interoperability. Retaining expert addresses, views, VF regions, and schedule choices is the necessary stated constraint. The findings above tighten accumulator/effect/numerical contracts; they do not require implementing P1–P5 to make this architecture note reviewable.

## Sources

<a id="ref-1"></a>**[1]** [PyAsc `LegalizeMatmul.cpp:28–45`](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscTile/Transforms/LegalizeMatmul.cpp#L28-L45).

<a id="ref-2"></a>**[2]** [PyAsc accumulator constructor and usage, `creation_ops.py:157–190`](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/creation_ops.py#L157-L190).

<a id="ref-3"></a>**[3]** [PyAsc `matmul` creates `MatmulOp`, `binary_ops.py:343–354`](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/binary_ops.py#L343-L354).

<a id="ref-4"></a>**[4]** [TileLang `gemm_v0` semantics/default, `ascend.py:418–443`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/ascend.py#L418-L443), and [destination access, lines 507–513](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/ascend.py#L507-L513).

<a id="ref-5"></a>**[5]** [PyAsc reduction result construction, `reduction_ops.py:38–70`](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/reduction_ops.py#L38-L70), and [sum dtype restrictions, lines 85–119](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/reduction_ops.py#L85-L119).

<a id="ref-6"></a>**[6]** [CANNBot register sum tree, dtype, and lane convention, `vreduce-sum.md:7–67`](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/api/compute/vector/reg_reduce/vreduce-sum.md#L7-L67).

<a id="ref-7"></a>**[7]** [PyAsc pass scheduler, `compiler.py:145–252`](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L145-L252).

<a id="ref-8"></a>**[8]** [TileLang TIR pipeline, `phase.py:50–138`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/engine/phase.py#L50-L138).

<a id="ref-9"></a>**[9]** [AscendC auto-sync constraints, `key_features.md:129–163`](https://gitcode.com/cann/asc-devkit/blob/50183e8a667c57c10d4ab4e2610872826518f447/docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md#L129-L163).

## Resolution recheck — 2026-11-12

Rechecked only the changed passages in the main document; the original findings above remain as the review record.

- **Finding 1 resolved:** both AscTile cells now separate `matmul` from `zeros_acc` → `matmul_acc`, explicitly retaining mutable accumulator identity and constructor provenance. P2 and the P1→P2 rule retain initialization and identity. This matches the inspected constructor and compiler legality check. [[1]](#ref-1) [[2]](#ref-2)
- **Finding 2 resolved:** both standalone TileLang examples now pass `init=True`; the Cube cell states that default `False` reads and accumulates into initialized C. This matches the frontend's documented semantics and `w`/`rw` selection. [[4]](#ref-4)
- **Finding 3 resolved at architecture-note scope:** the Vector row now states AscTile's sum dtype restrictions/result dtype and CANNBot's binary-tree, lane-0/zero-lane, and fp16 result behavior. The P1→P2 rule separates input/accumulation/result dtypes and retains numerical rules while requiring explicit relaxed modes. The sources support those API observations; defining a new generic API's defaults remains proposed design work. [[5]](#ref-5) [[6]](#ref-6)

No new broad review, compiler execution, or device validation was performed.
