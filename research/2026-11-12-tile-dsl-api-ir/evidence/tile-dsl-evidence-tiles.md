# Tile/value DSL source evidence: cuTile and TileLang-Ascend

**Historical evidence: 2026-11-12 source snapshot. Not refreshed for the 2026-12-08 condensation.**

| Baseline | Branch and full commit | Inspection boundary |
|---|---|---|
| NVIDIA/cutile-python | `main`, `5fe1aef19a12a74978590f13c96efe9a09133c43` (commit date 2026-11-10) | Isolated local checkout; CUDA conceptual reference, not an Ascend implementation. |
| tile-ai/tilelang-ascend | `ascendc_pto`, `4805777d691b0c586e647fc0f975fa4cc306c00e` (commit date 2026-11-06) | Isolated local checkout; A5 source branches inspected explicitly. |
| Method | Source inspection, 2026-11-12 | No builds, device tests, benchmarks, or source-repository modifications; “unknown” means not established by the cited source. |

| Concern | cuTile: CUDA conceptual reference | TileLang-Ascend: source evidence relevant to A5 |
|---|---|---|
| Actual A5 target support | **Not applicable:** compilation targets NVIDIA `sm_arch` and emits a cubin through the external compiler. [[1]](#ref-1) | **Explicit/automatic target selection:** `determine_platform(platform="auto")` honors an explicit argument, then `TL_PLATFORM`, then detects names containing `950` or `910_95` as `A5`; failure falls back to `A3`. The PTO build chooses `dav-c310` and `REGISTER_BASE` for A5, and codegen emits `PTO_PLATFORM_A5`, establishing an implemented A5 compilation path; hardware correctness and performance remain untested here. [[2]](#ref-2) [[3]](#ref-3) [[4]](#ref-4) |
| Tile/value semantics | **Value semantics:** tiles are immutable, without defined storage, and have compile-time power-of-two dimensions; mutable global arrays carry physical strided layouts. [[5]](#ref-5) | **Explicit buffers:** `alloc_shared(shape,dtype,scope="shared")` and `alloc_fragment(...,scope="local.fragment")` return `T.alloc_buffer` buffers; `T.tile.add(dst,src0,src1)` writes `dst` and permits aliasing/in-place operation. The name “tile” therefore does not establish cuTile-style immutable SSA value semantics. [[6]](#ref-6) [[7]](#ref-7) |
| Matmul | **Explicit value operation:** `ct.mma(x,y,acc,use_fast_acc=False)` returns `(x @ y)+acc` preserving accumulator dtype; `ct.matmul(x,y)` returns a tile with promoted input dtype. `TileMma` emits Tile IR `MmaIOp`/`MmaFOp`, leaving physical storage downstream. [[8]](#ref-8) [[9]](#ref-9) [[10]](#ref-10) | **Explicit destination and placement, some automatic movement:** `T.gemm_v0(A,B,C,transpose_A=False,transpose_B=False,init=False,kL0Size=128,n_actual=None)` takes A/B in L1 and C in L0C and internally performs L1→L0A/L0B movement. `T.mma` is the exported alias of `npu_gemm(A,B,C,init=False,n_actual=None,unit_flag=None,k_actual=None)`; these are separate APIs from generic `T.gemm`. [[11]](#ref-11) [[12]](#ref-12) [[13]](#ref-13) |
| Reductions | **Explicit value operation:** `ct.sum(x,axis=None,keepdims=False,rounding_mode=None,flush_to_zero=False)` returns a tile; the internal `TileReduce` holds input values, an axis, identities and a nested reducer block. [[14]](#ref-14) [[15]](#ref-15) | **Explicit input/output, optional scratch:** the exported Ascend `T.reduce_sum(buffer,out,dim=-1,*args,clear=sentinel,real_shape=sentinel,tmp=None)` resolves omitted `clear` to `True` and `real_shape` to `None`; source/output must be UB buffers and explicit scratch is optional. Its docstring still qualifies dtype support as A2/A3, while PTO codegen handles `ascend_reduce`; this is evidence of a lowering path, not an A5 dtype/correctness certification. [[13]](#ref-13) [[16]](#ref-16) [[17]](#ref-17) [[18]](#ref-18) |
| Tile→buffer lowering boundary | **Unknown physical lowering in this repository:** public source generates Tile IR operations and invokes external `tileiras` to compile bytecode to cubin; tile-to-register/shared-memory allocation cannot be reconstructed from this call boundary alone. [[1]](#ref-1) [[10]](#ref-10) | **Already buffer-oriented, then automatic lowering:** `LowerAndLegalize` invokes scope inference, temporary-buffer insertion, parallel-to-vector lowering, layout inference and `LowerTileOp`. `LowerTileOp` parses buffer-associated operators and calls each operator's `Lower` with target, thread bounds, layout/remapping maps and a workspace callback; it is not the initial introduction of user buffers. [[19]](#ref-19) [[20]](#ref-20) |
| Buffer/pointer/view/layout abstractions | **Explicit logical array/view indexing:** arrays have physical strides, while `TiledView.load(index,check_bounds=True,latency=None,allow_tma=None)` produces an immutable tile; traversal steps default to `tile_shape`. `Array.foreign_pointer` exposes a scalar pointer for foreign calls or `Array.from_foreign(pointer,shape,strides)`, explicitly excluding ordinary pointer arithmetic; these APIs specify logical access, not Ascend UB/L1 placement. [[5]](#ref-5) [[21]](#ref-21) [[45]](#ref-45) | **Explicit aliases and layouts:** `T.reshape(src,shape)` and `T.view(src,shape=None,dtype=None)` create a `T.Buffer` sharing `src.data`; `T.annotate_layout({buffer:layout})` writes a buffer-data layout map and `T.annotate_address` writes an address map. Intrinsic arguments use `Buffer.access_ptr` or region offsets, while layout inference and buffer flattening subsequently run in the compiler pipeline. [[22]](#ref-22) [[23]](#ref-23) [[24]](#ref-24) [[46]](#ref-46) |
| UB allocation/scope | **Not applicable to Ascend:** tile values have no defined physical storage in the API. [[5]](#ref-5) | **Explicit or automatically inferred scope:** `T.alloc_ub(shape,dtype)` explicitly selects `shared.ub`; `T.alloc_shared` initially selects `shared`, and `AscendInferBufferScope` maps vector-only usage to UB and Cube-only usage to L1. Mixed Cube/Vector usage currently selects L1 with a conflict TODO, so this pass is not evidence that arbitrary mixed usage gets a complete legal transfer plan. [[25]](#ref-25) [[26]](#ref-26) |
| UB lifetime/reuse | **Unknown physical allocator:** storage allocation lies beyond the inspected `tileiras` boundary. [[1]](#ref-1) | **Automatic addresses; opt-in reuse:** `tl.ascend_memory_planning=False` selects linear allocation, while `True` selects liveness-based per-scope planning that releases expired intervals for reuse; loop-aware lifetime extension protects buffers initialized before and read inside loops. User `address_map` annotations are also consumed. [[27]](#ref-27) [[28]](#ref-28) [[29]](#ref-29) [[30]](#ref-30) |
| A5 allocation capacity qualification | **Not applicable.** | **Source inconsistency to retain:** AscendC codegen selects A5 UB/L0C constants of `262144` bytes, but the shared memory planner still initializes its UB limit to `196352` and L0C to `131072`, without a platform argument. These are compiler implementation limits, not independently verified A5 hardware capacities. [[31]](#ref-31) [[32]](#ref-32) |
| Cube local memory/transfers | **Not an Ascend mechanism:** `ct.mma` specifies values and accumulation, not L1/L0A/L0B/L0C buffers. [[8]](#ref-8) | **Explicit placement plus encapsulated transfers:** `alloc_L1/alloc_L0A/alloc_L0B/alloc_L0C` select distinct memory scopes; `gemm_v0` encapsulates L1→L0 movement. `T.copy` exports `npu_copy_v2(...,tmp=None,...)`, whose A5 UB→L1 path uses ND→NZ scratch, while experimental PTO A5 APIs expose direct L0C→UB `TMOV` (`copy_cv_experiment`, default `DualSplitM`) and UB→L1 `TINSERT` (`copy_vc_experiment`, explicit `tmp`). [[25]](#ref-25) [[11]](#ref-11) [[13]](#ref-13) [[33]](#ref-33) [[34]](#ref-34) |
| Synchronization injection | **Automatic compiler dependencies, explicit inter-block semantics:** the token pass tracks aliases/memory effects and keeps strong memory operations ordered; documented cross-block ordering still requires explicit synchronization semantics. `ct.load/store` default to `memory_order=WEAK`, `memory_scope=NONE`. [[35]](#ref-35) [[36]](#ref-36) [[37]](#ref-37) | **Distinct DSL and downstream sync:** `tl.ascend_auto_sync=False`, `tl.ascend_auto_cross_core_sync=False`; `tl.ascend_auto_sync_vs` is target-dependent and is enabled by default for PTO. Memory planning precedes `AscendSyncInsert`/`AscendSyncInsertVS`, and A5 has explicit PIPE_V handling; default C/V ownership inference (`tl.ascend_auto_cv_combine=True`) is a separate mechanism from automatic synchronization. For the AscendC target, downstream Bisheng auto-sync defaults on; V/S injection pairs it off (and O3), subject to overrides. PTO has compiler auto-sync off by default and no derived disable flag is emitted. [[47]](#ref-47) [[48]](#ref-48) [[38]](#ref-38) [[39]](#ref-39) [[24]](#ref-24) [[40]](#ref-40) |
| Double buffering/software pipeline | **Hinted, backend result unknown:** `latency=None` and `allow_tma=None` are optional load/store hints, with TMA allowed by default; larger `latency` values (1–10) may increase prefetch depth. This does not establish a specific number of physical buffers or guaranteed overlap. [[37]](#ref-37) [[41]](#ref-41) | **Explicit enablement, automatic buffer versioning:** `T.Pipelined(start,stop=None,num_stages=0,order=None,stage=None,sync=None,group=None,cross_interval=1)` disables pipelining at `num_stages=0`; enabled injection computes buffer versions from accesses, expands allocations and selects versions with modulo indexing. Buffers defined outside the pipeline are kept at one version, so `num_stages=2` is not proof that every buffer is duplicated. [[42]](#ref-42) [[43]](#ref-43) [[44]](#ref-44) |
| VF construction/fusion | **Not an A5 VF implementation:** the inspected compilation boundary is Tile IR→external CUDA compiler. [[1]](#ref-1) | **Unknown as a dedicated A5 VF builder/fuser:** the inspected pipeline exposes parallel-to-vector lowering, C/V partitioning and individual PTO terminals (`ascend_add→TADD`, `ascend_mul→TMUL`); these do not establish multi-operation VF construction or fusion. The pipeline's late `AscendVectorInstructionSelection`/`AscendVectorMaskLegalize` branch is explicitly restricted to AscendC A2/A3, so it cannot be cited as A5 VF support. [[19]](#ref-19) [[18]](#ref-18) [[24]](#ref-24) |

## Sources

<a id="ref-1"></a>**[1]** [`src/cuda/tile/_compile.py:1036–1081`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_compile.py#L1036-L1081).

<a id="ref-2"></a>**[2]** [`tilelang/utils/target.py:111–155`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/utils/target.py#L111-L155).

<a id="ref-3"></a>**[3]** [`tilelang/jit/adapter/libgen.py:184–205`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/jit/adapter/libgen.py#L184-L205).

<a id="ref-4"></a>**[4]** [`src/target/codegen_ascend_pto.cc:506–512`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/target/codegen_ascend_pto.cc#L506-L512).

<a id="ref-5"></a>**[5]** [`docs/source/index.rst:58–73`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/docs/source/index.rst#L58-L73).

<a id="ref-6"></a>**[6]** [`tilelang/language/allocate.py:31–60`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/allocate.py#L31-L60).

<a id="ref-7"></a>**[7]** [`tilelang/language/ascend_tile.py:1126–1140`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/ascend_tile.py#L1126-L1140).

<a id="ref-8"></a>**[8]** [`src/cuda/tile/_stub.py:1993–2009`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L1993-L2009).

<a id="ref-9"></a>**[9]** [`src/cuda/tile/_stub.py:2207–2222`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L2207-L2222).

<a id="ref-10"></a>**[10]** [`src/cuda/tile/_ir/ops.py:2081–2103`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_ir/ops.py#L2081-L2103).

<a id="ref-11"></a>**[11]** [`tilelang/language/ascend.py:418–459`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/ascend.py#L418-L459).

<a id="ref-12"></a>**[12]** [`tilelang/language/customize.py:115–131`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/customize.py#L115-L131).

<a id="ref-13"></a>**[13]** [`tilelang/language/__init__.py:53–86`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/__init__.py#L53-L86).

<a id="ref-14"></a>**[14]** [`src/cuda/tile/_stub.py:2611–2614`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L2611-L2614).

<a id="ref-15"></a>**[15]** [`src/cuda/tile/_ir/ops.py:2243–2259`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_ir/ops.py#L2243-L2259).

<a id="ref-16"></a>**[16]** [`tilelang/language/reduce_ascend.py:456–488`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/reduce_ascend.py#L456-L488).

<a id="ref-17"></a>**[17]** [`tilelang/language/reduce_ascend.py:188–225`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/reduce_ascend.py#L188-L225).

<a id="ref-18"></a>**[18]** [`src/target/codegen_ascend_pto.cc:914–927`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/target/codegen_ascend_pto.cc#L914-L927).

<a id="ref-19"></a>**[19]** [`tilelang/engine/phase.py:49–71`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/engine/phase.py#L49-L71).

<a id="ref-20"></a>**[20]** [`src/transform/lower_tile_op.cc:463–503`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/lower_tile_op.cc#L463-L503).

<a id="ref-21"></a>**[21]** [`src/cuda/tile/_stub.py:695–729`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L695-L729).

<a id="ref-22"></a>**[22]** [`tilelang/language/customize.py:84–112`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/customize.py#L84-L112).

<a id="ref-23"></a>**[23]** [`tilelang/language/__init__.py:101–131`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/__init__.py#L101-L131).

<a id="ref-24"></a>**[24]** [`tilelang/engine/phase.py:97–138`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/engine/phase.py#L97-L138).

<a id="ref-25"></a>**[25]** [`tilelang/language/allocate.py:128–157`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/allocate.py#L128-L157).

<a id="ref-26"></a>**[26]** [`src/transform/ascend_infer_buffer_scope.cc:372–419`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_infer_buffer_scope.cc#L372-L419).

<a id="ref-27"></a>**[27]** [`src/transform/ascend_memory_planning.cc:58–99`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L58-L99).

<a id="ref-28"></a>**[28]** [`src/transform/ascend_memory_planning.cc:303–324`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L303-L324).

<a id="ref-29"></a>**[29]** [`src/transform/ascend_memory_planning.cc:494–541`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L494-L541).

<a id="ref-30"></a>**[30]** [`src/transform/ascend_memory_planning.cc:695–724`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L695-L724).

<a id="ref-31"></a>**[31]** [`src/target/codegen_ascend.cc:36–46`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/target/codegen_ascend.cc#L36-L46). Also [`src/target/codegen_ascend.cc:886–893`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/target/codegen_ascend.cc#L886-L893).

<a id="ref-32"></a>**[32]** [`src/transform/ascend_memory_planning.cc:35–39`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L35-L39). Also [`src/transform/ascend_memory_planning.cc:106–118`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_memory_planning.cc#L106-L118).

<a id="ref-33"></a>**[33]** [`tilelang/language/copy_op.py:257–283`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/copy_op.py#L257-L283).

<a id="ref-34"></a>**[34]** [`tilelang/language/copy_op.py:410–448`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/copy_op.py#L410-L448).

<a id="ref-35"></a>**[35]** [`src/cuda/tile/_passes/token_order.py:260–303`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_passes/token_order.py#L260-L303).

<a id="ref-36"></a>**[36]** [`docs/source/memory_model.rst:10–23`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/docs/source/memory_model.rst#L10-L23).

<a id="ref-37"></a>**[37]** [`src/cuda/tile/_stub.py:1162–1171`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L1162-L1171).

<a id="ref-38"></a>**[38]** [`tilelang/transform/pass_config.py:38–62`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/transform/pass_config.py#L38-L62).

<a id="ref-39"></a>**[39]** [`tilelang/transform/pass_config.py:119–124`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/transform/pass_config.py#L119-L124).

<a id="ref-40"></a>**[40]** [`src/transform/ascend_sync_insert_vs.cc:767–780`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/ascend_sync_insert_vs.cc#L767-L780).

<a id="ref-41"></a>**[41]** [`docs/source/performance.rst:32–47`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/docs/source/performance.rst#L32-L47).

<a id="ref-42"></a>**[42]** [`tilelang/language/pipeline.py:11–34`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/pipeline.py#L11-L34).

<a id="ref-43"></a>**[43]** [`src/transform/inject_pipeline.cc:215–242`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/inject_pipeline.cc#L215-L242).

<a id="ref-44"></a>**[44]** [`src/transform/inject_pipeline.cc:274–283`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/inject_pipeline.cc#L274-L283). Also [`src/transform/inject_pipeline.cc:455–466`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/src/transform/inject_pipeline.cc#L455-L466).


<a id="ref-45"></a>**[45]** [`src/cuda/tile/_stub.py:301–348`](https://github.com/NVIDIA/cutile-python/blob/5fe1aef19a12a74978590f13c96efe9a09133c43/src/cuda/tile/_stub.py#L301-L348).

<a id="ref-46"></a>**[46]** [`tilelang/language/reduce_ascend.py:288–299`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/language/reduce_ascend.py#L288-L299).

<a id="ref-47"></a>**[47]** [`tilelang/transform/pass_config.py:189–231`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/transform/pass_config.py#L189-L231).

<a id="ref-48"></a>**[48]** [`tilelang/jit/adapter/libgen.py:81–109`](https://github.com/tile-ai/tilelang-ascend/blob/4805777d691b0c586e647fc0f975fa4cc306c00e/tilelang/jit/adapter/libgen.py#L81-L109).
