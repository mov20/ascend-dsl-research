# CANNBot sample-use evidence

**Historical evidence: 2026-11-12 source snapshot. Not refreshed for the 2026-12-08 condensation.**

Inspected commit `fc438d3ef03129929eb8faae3906365b3162f163`; samples were not executed. Counts cover 116 Python files under `samples/`, with zero parse errors. The AST audit resolves direct CANNBot imports/aliases and local name shadowing. It excludes comments, import-only mentions, local wrapper calls and unproven object methods. Different implementations in one folder count as one operator folder. Compatibility branches count as possible source paths, not confirmed runtime paths. [[1]](#ref-1)

| API | Call sites | Files | Operator folders |
|---|---:|---:|---:|
| `Buffer` | 562 | 50 | 33 |
| `RingBuffer` | 976 | 58 | 42 |
| `cube_sync_pipe` | 13 | 8 | 6 |
| `from_tensor` | 914 | 49 | 35 |
| `get_mem_size` | 85 | 27 | 20 |
| `matmul` | 215 | 53 | 36 |
| `mem_copy` | 1940 | 71 | 46 |
| `onchip_rewind` | 248 | 25 | 17 |
| `tile_slice` | 2330 | 70 | 45 |
| `vadd` | 605 | 45 | 34 |
| `vec_sync_pipe` | 1 | 1 | 1 |
| `vf` | 796 | 59 | 43 |
| `vmem_bar` | 422 | 41 | 32 |
| `vreduce_sum` | 129 | 29 | 22 |

All counts above: [[1]](#ref-1). Of the RingBuffer call sites, 423 in 48 files resolve `depth` to 2 from a literal or module constant. Dynamic depths are not counted as two-slot buffers. [[1]](#ref-1)

**What is supported by samples:**

- Allocation and explicit views are common. The flash-attention wrapper calls the current layout-based Buffer API. `engram_gate` detects its constructor signature and retains a shape-based branch for older wheels. A high call count therefore supports the API family, not every historical signature. [[2]](#ref-2) [[3]](#ref-3)
- The matmul sample explicitly allocates L1/L0 rings, copies operands, initializes the first K block, and accumulates later blocks. This supports the explicit-buffer/Cube model used in the comparison. [[4]](#ref-4) [[5]](#ref-5)
- Add uses depth-two UB rings and an explicit three-stage schedule with startup/drain handling. The sample uses SIMT, so it is not evidence for SIMD VF fusion. [[6]](#ref-6) [[7]](#ref-7) [[8]](#ref-8)
- `engram_gate` uses explicit SIMD VF scopes, register reductions and memory barriers. This supports those programming patterns, not a measured backend fusion rate or universal automatic synchronization. [[9]](#ref-9)
- Authored Add and matmul tests compare device output with reference results. They were not run here; no test-pass or CI status is inferred from source presence. [[10]](#ref-10) [[11]](#ref-11)

**Judgment:** frequent use in several operator folders is positive evidence of practical adoption. Describe the shown API pattern as sample-backed. Keep compiler-internal claims, absent modes and unsupported argument combinations separate. The baseline README specifies DSL 0.8.2 and CANN 9.2.1 for 950PR/950DT. [[12]](#ref-12)

## Sources

<a id="ref-1"></a>**[1]** [Compact call-site counts](cannbot-sample-usage.json), reproduced by [audit_cannbot_samples.py](audit_cannbot_samples.py).

<a id="ref-2"></a>**[2]** Current Buffer signature used inside sample wrapper: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/attention/flash_attn/flash_attn.py#L132-L137).

<a id="ref-3"></a>**[3]** Buffer signature detection and compatibility branch: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/engram_gate/engram_gate.py#L46-L61).

<a id="ref-4"></a>**[4]** RingBuffer allocation across L1/L0 spaces: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/matmul/matmul/matmul.py#L967-L1001).

<a id="ref-5"></a>**[5]** Explicit GM/L1/L0 transfers and K accumulation: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/matmul/matmul/matmul.py#L1106-L1155).

<a id="ref-6"></a>**[6]** Two-slot ring buffer declarations in Add: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/add/add.py#L198-L219).

<a id="ref-7"></a>**[7]** Explicit load/compute/store schedule and drain: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/add/add.py#L311-L334).

<a id="ref-8"></a>**[8]** Add SIMT compute: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/add/add.py#L251-L265).

<a id="ref-9"></a>**[9]** SIMD VF and register reduction use: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/engram_gate/engram_gate.py#L140-L185). Explicit VF barrier: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/samples/vector/engram_gate/engram_gate.py#L306-L316).

<a id="ref-10"></a>**[10]** Authored Add device accuracy test, not run here: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/test/vector/add/test_add.py#L82-L99).

<a id="ref-11"></a>**[11]** Authored NPU matmul accuracy test, not run here: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/test/matmul/matmul/test_matmul.py#L222-L250).

<a id="ref-12"></a>**[12]** Declared sample hardware/toolchain versions: [source](https://gitcode.com/cann/cannbot-dsl/blob/fc438d3ef03129929eb8faae3906365b3162f163/README.md#L34-L43).


To reproduce the compact summary from the pinned checkout, run this command in the evidence directory.

```bash
python3 audit_cannbot_samples.py --repo /path/to/cannbot-dsl --output /tmp/cannbot-sample-summary.json
```

Use `--include-call-sites` to generate the full call-site manifest outside the repository.
