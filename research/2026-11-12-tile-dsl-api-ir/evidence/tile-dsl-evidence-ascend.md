# Ascend API evidence: CANNBot-DSL and PyAsc

**Historical evidence: 2026-11-12 source snapshot. Not refreshed for the 2026-12-08 condensation.**

Focused first-milestone evidence, inspected from isolated source snapshots on 2026-11-12. This is a source/API comparison, without compilation, hardware, performance or generated-code validation.

## Baselines and labels

- CANNBot-DSL: `cann/cannbot-dsl`, branch `master`, commit `fc438d3ef03129929eb8faae3906365b3162f163`; public repository supplies documentation and examples, while the compiler is distributed as a wheel. The README retains a **0.8.0** release announcement, but its supported-version matrix specifies **0.8.2** with CANN **9.2.1**. Samples include constructor compatibility paths, so do not assume one signature works on every wheel. [[51]](#ref-51) English API/guide pages are translation-status stubs, so exact API evidence below uses the checked Chinese pages. [[1]](#ref-1) [[2]](#ref-2)
- PyAsc: `compiler-team/pyasc`, branch `v2`, commit `88225d37ea732f65206765a887d2c63430be9559`. Both APIs below are inspected **inside this same checkout**. `pyAscV2: AscTile` means the experimental `asctile` frontend; the user label `pyAscV1` means lower-level **`asc`**, not a separately verified historical v1 release. The checked packaging default is **1.1.1**, with an environment override and SCM-derived version construction. [[3]](#ref-3)
- **Target boundary:** PyAsc explicitly maps `Ascend950PR_95*` to **C310**. CANNBot documents **NPU ARCH 3510 / Ascend950PR and 950DT**. These sources alone do **not** establish the user's **A5 / David** alias mapping, nor does the PyAsc mapping establish 950DT support. C310/3510 observations below stay qualified until that alias is confirmed independently. [[4]](#ref-4) [[5]](#ref-5)

“Unknown” means unverified from this public source evidence. It does not mean unsupported. “Rejected” below is used only where checked code explicitly rejects an option.

## API comparison

| Responsibility | CANNBot-DSL | pyAscV2: AscTile | pyAscV1: lower-level `asc` in v2 snapshot |
|---|---|---|---|
| Tile / value semantics | `Tensor` = storage location + layout. `tile_slice` and views address existing storage; a RingBuffer tensor remains an alias of a physical slot, so overwrite changes what an old alias sees. This is buffer/view semantics, not an immutable tile snapshot. [[6]](#ref-6) [[8]](#ref-8) | LocalTensor wraps a shaped IR value with fixed integer dimensions and a location; ordinary `copy`/`matmul` return new tensors. **Exception:** `matmul_acc(acc, ...) -> None` explicitly mutates an L0C accumulator. Do not describe the whole API as purely functional. [[17]](#ref-17) [[19]](#ref-19) [[21]](#ref-21) | Local-memory handles with `TPosition`, address and tile size; explicit `set_value` writes and destination-passing compute. Offset indexing yields another handle. [[35]](#ref-35) [[37]](#ref-37) [[38]](#ref-38) |
| Matmul / reductions | `matmul(dst,lhs,rhs, bias=None, init=True, unit_flag=0, disable_gemv=True, mx_mode=False)` writes destination and returns its actual view. L0A/L0B inputs, L0C output; `init=False` accumulates. Reductions include register `vreduce_sum/max/min`, block variants and pair sum inside VF. [[9]](#ref-9) [[10]](#ref-10) [[11]](#ref-11) | `matmul(a,b,bias=None,hf32=False)` returns fp32 L0C; fp16/bf16/fp32 inputs. In-place `matmul_acc` for K accumulation. `reduce_sum(input,*dims,keep_dims=False)` reduces selected axes or all elements to a scalar; reduction implementation casts input to UB. [[19]](#ref-19) [[20]](#ref-20) | Basic `mmad(dst,...,MmadParams)` and reductions write user-supplied LocalTensor; repeat/mask/stride parameters are explicit. The presence of wrappers is not proof that every operation is supported on C310. [[38]](#ref-38) [[39]](#ref-39) |
| Tile to buffer lowering | The documented API already supplies Buffer/RingBuffer-backed Tensor views and explicit destinations. No separate immutable tile-to-buffer pipeline is established by this repository; exact compiler bufferization/alias analysis remains **unknown** without wheel internals. [[6]](#ref-6) [[7]](#ref-7) [[9]](#ref-9) | Public conversion: tile location maps to `TPosition`, `createTensorOp` creates `LocalTensorAutoOp`; binary lowering creates destination, emits destination-passing L2 operation and replaces the original tile result. Allocation is dispatched later. [[22]](#ref-22) [[23]](#ref-23) [[26]](#ref-26) | User can supply explicit handles/destinations. `LocalTensorAuto` is also materialized by the core compiler (hoist → materialize tensor → unify pipe); this is not evidence of AscTile value lowering in `asc`. [[35]](#ref-35) [[45]](#ref-45) |
| Buffers / pointers / views / layout | Buffer footprint follows physical layout; logical and physical layouts share storage. Layout is shape+stride; `tile_slice`, `view`, `from_tensor`, `permute` describe access without implicit data motion. Buffer data format defaults NZ in L1/L0, ND elsewhere; capacity must be compile-time known. [[6]](#ref-6) [[48]](#ref-48) | GM descriptor is contiguous ND with runtime shape; local tile carries static shape/dtype/location. `copy` explicitly makes a new local tensor, with offsets/static shape and optional location. These are not the same API as CANNBot's arbitrary logical/physical Layout views. [[17]](#ref-17) [[18]](#ref-18) [[21]](#ref-21) | Explicit local address/position/size; offset subviews; `reinterpret_cast` builds a reinterpreted handle. Transfer and compute repeat/stride parameters are explicit. No CANNBot-style logical/physical Layout object is established in the inspected frontend. [[35]](#ref-35) [[36]](#ref-36) [[39]](#ref-39) |
| UB allocation / lifetime / reuse | Buffer/RingBuffer declarations allocate planned addresses; manual `UB.view()` roots + binding are also documented, but automatic and manual allocation cannot mix in one Kernel×space. `onchip_rewind(reset_sync_id=True)` marks an allocation boundary, **not** a barrier/free of live resources. Automatic lifetime-based reuse algorithm/default is **unknown** from public compiler source. [[7]](#ref-7) [[13]](#ref-13) | `static_alloc=None`: dispatch chooses static on C310 **unless a BroadcastOp requires TPipe**, otherwise TPipe; explicit bool overrides. `reuse_alloc=0` default disables optional reuse, `1` legacy, `2` modern recommended. Modern reuse checks lifetimes/aliases; static allocator assigns aligned offsets per position. [[24]](#ref-24) [[27]](#ref-27) [[28]](#ref-28) [[29]](#ref-29) | TPipe initializes TQue/TBuf bytes; user calls alloc/enque/deque/free. Also `LocalMemAllocator` for explicit static allocation; documentation forbids mixing it with TPipe. No AscTile `reuse_alloc` switch is established in this core compiler. [[40]](#ref-40) [[41]](#ref-41) [[43]](#ref-43) |
| Cube local memories / transfers | User allocates L1/L0A/L0B/L0C (and bias), explicitly issues GM→L1→L0A/B, matmul, then L0C→GM/UB/L1. Destination layout can select on-transfer format conversion; this is not automatic placement. [[9]](#ref-9) [[16]](#ref-16) [[48]](#ref-48) | User can specify location; compiler resolves Auto locations, inserts legal transfer intermediates and splits GM→L0 loads through L1. UB→L0A/B can be completed via L1. Static allocation covers these positions; modern `reuse_alloc=2` covers L1/L0A/B/C as well as UB. Legal-path completion is not a cost-optimal placement/scheduling claim. [[25]](#ref-25) [[28]](#ref-28) [[29]](#ref-29) [[30]](#ref-30) [[31]](#ref-31) | `TPosition` selects local buffers; user passes explicit destinations to `data_copy`, `load_data`, `mmad`, `fixpipe`; TQue/TBuf or static allocator manage storage. Automatic selection of optimal memory hierarchy/transfers is **not established**. [[35]](#ref-35) [[41]](#ref-41) [[43]](#ref-43) [[47]](#ref-47) |
| Synchronization injection | `CANNBOTDSL_AUTO_BUFFER_SYNC` **on** by default: dependencies from actual accesses, resource identity and control flow; RingBuffer cross-core handoff can be inferred. User still handles VF UB overlap, precise pipe/block barriers and GM cache coherence. `CANNBOTDSL_BARALL` **off**. Same-pipe repeated MTE2 pure writes can require explicit pipe completion barrier. [[14]](#ref-14) [[15]](#ref-15) | `insert_sync=True`; C310 schedules BufID and bias-BufID sync, other arch queue sync. Cross-core sync passes are separately scheduled outside that conditional. Core `auto_sync=True` also enables Bisheng automatic pipeline synchronization. [[24]](#ref-24) [[26]](#ref-26) [[44]](#ref-44) | Core `auto_sync=True`; `insert_sync=None` resolves through `mod.need_insert_sync()`, then queue-sync rewrite runs conditionally. Explicit flag/wait/barrier APIs remain available. This is a distinct pipeline from AscTile's C310 BufID insertion. [[44]](#ref-44) [[45]](#ref-45) [[46]](#ref-46) [[47]](#ref-47) |
| Double buffering | Explicit RingBuffer `depth=2` plus user-written prefetch/prologue/loop/drain. Depth adds physical slots; documentation says it does **not** reorder issue order. [[12]](#ref-12) | Verified loop controls are `unroll_factor=1`, `gm_barrier=False`; compiler assigns unrolled iterations modulo reuse groups. A general automatic software-pipelining/double-buffer scheduling guarantee or a `num_stages` API is **unknown** in checked sources. Unrolling alone is insufficient evidence of such a guarantee. [[32]](#ref-32) [[33]](#ref-33) | Explicit queue buffer count: checked example initializes two buffers. Queue depth/count and user program order expose control; no general automatic cross-iteration prefetch scheduler is established. [[41]](#ref-41) [[42]](#ref-42) |
| VF construction / fusion | User writes `with vf(mode="simd")`, explicit `vload`→register arithmetic/reductions→`vstore`; SIMT mode also documented. Documented backend fusion merges adjacent VFs with equivalent control flow and removes UB intermediates; implementation, full eligibility checks and enable default are **unknown** without the compiler wheel. Member access inside VF can block fusion; VF hazards may need `vmem_bar`. [[10]](#ref-10) [[16]](#ref-16) [[49]](#ref-49) | `vf_fusion=0` **off** default; `1` legacy **recommended**, `2` modern. Nonzero is explicitly **rejected outside C310**. Pipeline exposes separate legacy/modern group/vectorization/register lowering passes. `inline_vf` injects raw Ascend C `__VEC_SCOPE__` body, UB inputs/output. [[24]](#ref-24) [[26]](#ref-26) [[34]](#ref-34) [[50]](#ref-50) | No public Python VF construction/fusion API was found in the checked `python/asc/language` exports or core compiler pipeline; label **unknown**, not unsupported. C310 `vf_vec_len` option exists (default resolves to 256), which by itself does not establish a VF frontend or automatic fusion. [[44]](#ref-44) [[45]](#ref-45) [[47]](#ref-47) |

## Sources

Source links are commit-pinned. Paths are relative to the named repository; line ranges refer to the inspected snapshot. CANNBot compiler behavior documented here is a documentation claim, not a reverse-engineered implementation proof.

<a id="ref-1"></a>**[1]** CANNBot release announcement: wheel 0.8.0. [README.md:16–20](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/README.md#L16-L20).

<a id="ref-2"></a>**[2]** English documentation status; API and guide remain Chinese. [docs/en/README.md:17–24](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/en/README.md#L17-L24).

<a id="ref-3"></a>**[3]** PyAsc wheel base version defaults to 1.1.1; environment override and SCM version construction. [setup.py:216–244](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/setup.py#L216-L244).

<a id="ref-4"></a>**[4]** Explicit Ascend950PR to C310 mapping. [python/asc/runtime/config.py:129–135](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/config.py#L129-L135).

<a id="ref-5"></a>**[5]** CANNBot target: NPU ARCH 3510, Ascend 950PR/950DT. [docs/zh/guide/hardware-model.md:1–7](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/hardware-model.md#L1-L7).

<a id="ref-6"></a>**[6]** Tensor is storage plus layout; views do not move/reorder/convert data. [docs/zh/guide/data-and-layout.md:5–79](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/data-and-layout.md#L5-L79).

<a id="ref-7"></a>**[7]** Buffer/RingBuffer semantics; automatic versus manual allocation; physical layout. [docs/zh/guide/onchip-memory.md:37–70](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/onchip-memory.md#L37-L70).

<a id="ref-8"></a>**[8]** RingBuffer cursor semantics, aliases, depth and layouts. [docs/zh/guide/onchip-memory.md:76–119](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/onchip-memory.md#L76-L119).

<a id="ref-9"></a>**[9]** Destination-passing matmul signature, accumulator semantics, local memories and explicit transfers. [docs/zh/guide/compute.md:15–78](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/compute.md#L15-L78).

<a id="ref-10"></a>**[10]** Register model, explicit VF scope, barriers and fusion caveat. [docs/zh/guide/compute.md:126–161](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/compute.md#L126-L161).

<a id="ref-11"></a>**[11]** Vector operations and register reductions. [docs/zh/guide/compute.md:201–214](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/compute.md#L201-L214).

<a id="ref-12"></a>**[12]** Double buffering is depth=2 plus user-written prefetch; depth does not reorder issue order. [docs/zh/guide/onchip-memory.md:136–188](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/onchip-memory.md#L136-L188).

<a id="ref-13"></a>**[13]** onchip_rewind defaults and limitations. [docs/zh/guide/onchip-memory.md:203–230](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/onchip-memory.md#L203-L230).

<a id="ref-14"></a>**[14]** Exact synchronization environment defaults and same-pipe write limitation. [docs/zh/guide/compiler-options.md:114–133](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/compiler-options.md#L114-L133).

<a id="ref-15"></a>**[15]** Automatic dependency synchronization versus user barriers and cache coherence. [docs/zh/guide/synchronization.md:7–28](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/synchronization.md#L7-L28).

<a id="ref-16"></a>**[16]** Explicit placement, transfers, tiles and order; backend VF fusion claim. [docs/zh/guide/overview.md:7–19](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/overview.md#L7-L19).

<a id="ref-17"></a>**[17]** LocalTensor IR value has static integer shape and location. [experimental/asctile/python/asctile/language/local_tensor.py:31–73](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/local_tensor.py#L31-L73).

<a id="ref-18"></a>**[18]** Contiguous GM descriptor and dynamic/runtime shape. [experimental/asctile/python/asctile/language/global_tensor.py:67–115](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/global_tensor.py#L67-L115).

<a id="ref-19"></a>**[19]** Functional matmul and explicit in-place matmul_acc exception. [experimental/asctile/python/asctile/language/binary_ops.py:293–370](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/binary_ops.py#L293-L370).

<a id="ref-20"></a>**[20]** Reduction dimensions, UB location, tensor or scalar result and keep_dims default. [experimental/asctile/python/asctile/language/reduction_ops.py:38–99](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/reduction_ops.py#L38-L99).

<a id="ref-21"></a>**[21]** Copy produces a new tensor; static shape and supported local paths. [experimental/asctile/python/asctile/language/memory_ops.py:44–92](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/memory_ops.py#L44-L92).

<a id="ref-22"></a>**[22]** Tile locations map to TPosition; createTensorOp produces LocalTensorAutoOp. [experimental/asctile/lib/Conversion/LowerToAsc/Common.h:137–178](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Conversion/LowerToAsc/Common.h#L137-L178).

<a id="ref-23"></a>**[23]** Concrete value-to-destination conversion: allocate dst, emit L2 op, replace tile result. [experimental/asctile/lib/Conversion/LowerToAsc/LowerArithBinary.cpp:34–49](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Conversion/LowerToAsc/LowerArithBinary.cpp#L34-L49).

<a id="ref-24"></a>**[24]** Exact allocation/sync/VF options and architecture restriction. [experimental/asctile/python/asctile/runtime/compiler.py:38–100](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L38-L100).

<a id="ref-25"></a>**[25]** Resolve locations, fulfill transfers, split Cube loads, legalize matmul. [experimental/asctile/python/asctile/runtime/compiler.py:106–128](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L106-L128).

<a id="ref-26"></a>**[26]** Lowering, reuse, allocation dispatch, fusion, cross-core and BufID/queue sync scheduling. [experimental/asctile/python/asctile/runtime/compiler.py:181–268](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L181-L268).

<a id="ref-27"></a>**[27]** C310 static default except BroadcastOp; TPipe fallback. [experimental/asctile/lib/Dialect/AscendC/Transforms/DispatchAlloc.cpp:34–65](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscendC/Transforms/DispatchAlloc.cpp#L34-L65).

<a id="ref-28"></a>**[28]** Per-position static offsets, shape requirement and Cube/UB alignment. [experimental/asctile/lib/Dialect/AscendC/Transforms/AllocateTensor.cpp:35–83](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscendC/Transforms/AllocateTensor.cpp#L35-L83).

<a id="ref-29"></a>**[29]** Modern reuse handles UB and Cube memories; lifetime and alias restrictions. [experimental/asctile/lib/Dialect/AscendC/Transforms/ReuseTensorAllocation.cpp:15–32](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscendC/Transforms/ReuseTensorAllocation.cpp#L15-L32).

<a id="ref-30"></a>**[30]** Legal-path completion via L1/UB, including UB to L0 via L1. [experimental/asctile/lib/Dialect/AscTile/Transforms/FulfillDataTransfer.cpp:33–78](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscTile/Transforms/FulfillDataTransfer.cpp#L33-L78).

<a id="ref-31"></a>**[31]** GM to L0A/L0B/BT load split through L1. [experimental/asctile/lib/Dialect/AscTile/Transforms/SplitCubeLoad.cpp:31–49](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscTile/Transforms/SplitCubeLoad.cpp#L31-L49).

<a id="ref-32"></a>**[32]** Loop controls: unroll_factor=1, gm_barrier=False. [experimental/asctile/python/asctile/language/range.py:23–86](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/range.py#L23-L86).

<a id="ref-33"></a>**[33]** Unrolled iterations receive modulo reuse groups. [experimental/asctile/lib/Dialect/AscendC/Transforms/ComputeReuseGroup.cpp:98–114](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/lib/Dialect/AscendC/Transforms/ComputeReuseGroup.cpp#L98-L114).

<a id="ref-34"></a>**[34]** inline_vf injects Ascend C __VEC_SCOPE__ code with UB inputs/output. [experimental/asctile/python/asctile/language/low_level_ops.py:143–164](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/language/low_level_ops.py#L143-L164).

<a id="ref-35"></a>**[35]** Lower-level local-memory handle constructors, TPosition/address/tile size and offset subviews. [python/asc/language/core/tensor.py:199–275](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/core/tensor.py#L199-L275).

<a id="ref-36"></a>**[36]** Lower-level reinterpret_cast view. [python/asc/language/core/tensor.py:377–389](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/core/tensor.py#L377-L389).

<a id="ref-37"></a>**[37]** Lower-level explicit set_value writes. [python/asc/language/core/tensor.py:436–445](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/core/tensor.py#L436-L445).

<a id="ref-38"></a>**[38]** Lower-level destination-passing MMAD. [python/asc/language/basic/mm.py:199–241](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/basic/mm.py#L199-L241).

<a id="ref-39"></a>**[39]** Lower-level destination-passing reduction with repeats, masks and strides. [python/asc/language/basic/vec_reduce.py:20–70](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/basic/vec_reduce.py#L20-L70).

<a id="ref-40"></a>**[40]** alloc_tensor/enque/deque/free_tensor explicit lifecycle. [python/asc/language/fwk/tpipe.py:63–150](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/fwk/tpipe.py#L63-L150).

<a id="ref-41"></a>**[41]** TPipe queue buffer count/length or TBuf length initialization. [python/asc/language/fwk/tpipe.py:455–479](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/fwk/tpipe.py#L455-L479).

<a id="ref-42"></a>**[42]** Two-buffer queue example and queue synchronization role. [python/asc/language/fwk/tpipe.py:518–542](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/fwk/tpipe.py#L518-L542).

<a id="ref-43"></a>**[43]** Manual static LocalMemAllocator; cannot mix with TPipe; explicit alloc. [python/asc/language/core/memory_allocator.py:23–92](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/core/memory_allocator.py#L23-L92).

<a id="ref-44"></a>**[44]** Lower-level auto_sync=True, insert_sync=None; C310 VF register length. [python/asc/runtime/compiler.py:54–90](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/compiler.py#L54-L90).

<a id="ref-45"></a>**[45]** Lower-level materialization and conditional queue sync passes. [python/asc/runtime/compiler.py:162–178](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/compiler.py#L162-L178).

<a id="ref-46"></a>**[46]** insert_sync=None resolved from mod.need_insert_sync(). [python/asc/runtime/compiler.py:233–241](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/runtime/compiler.py#L233-L241).

<a id="ref-47"></a>**[47]** Lower-level exported module families and explicit copy/load/MMAD/barrier APIs. [python/asc/language/__init__.py:9–77](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/python/asc/language/__init__.py#L9-L77).

<a id="ref-48"></a>**[48]** Buffer API: compile-time capacity, layout-derived footprint, default ND/NZ and memory spaces. [docs/zh/api/data-structures/storage/buffer/buffer.md:7–35](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/api/data-structures/storage/buffer/buffer.md#L7-L35).

<a id="ref-49"></a>**[49]** Documented adjacent VF fusion semantics. [docs/zh/guide/appendix.md:159–163](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/docs/zh/guide/appendix.md#L159-L163).

<a id="ref-50"></a>**[50]** Modern VF fusion pipeline selected only for vf_fusion=2. [experimental/asctile/python/asctile/runtime/compiler.py:146–178](https://gitcode.com/compiler-team/pyasc/blob/88225d37ea732f65206765a887d2c63430be9559/experimental/asctile/python/asctile/runtime/compiler.py#L146-L178).

<a id="ref-51"></a>**[51]** Current supported-version matrix: [README.md:34–43](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/README.md#L34-L43).
