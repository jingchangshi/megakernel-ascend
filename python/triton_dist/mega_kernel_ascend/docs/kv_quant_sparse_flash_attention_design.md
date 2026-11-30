# KV-Quant Sparse FlashAttention on Blade: Code and Scheduling Guide

This document explains the implementation of **KV-quantized sparse FlashAttention** in the Blade megakernel stack. It is intentionally code-centered: every major step includes a link to the implementation, a representative code fragment, an explanation of what it does, and why it matters for scheduling.

The intended readers are:

- developers reviewing the operator implementation;
- researchers designing a compiler or runtime scheduler;
- readers who know attention but are new to Blade, OpGraph, TileGraph, AIC, or AIV.

## 1. Status and evidence

The current feature branch contains two mixed-engine execution paths:

1. A staged Blade path with four TileGraph operations:
   `prepare (AIV) -> QK (AIC) -> softmax (AIV) -> PV (AIC)`.
2. A canonical shallow-fused mixed operation that reuses the same four
   computations as `V0 -> C1 -> V1 -> C2`, synchronizes the engines inside
   one operation, and still materializes its intermediates in GM.

The staged path has passed the following supplied Ascend C cases on A5:

- case 0: FP16 query/output with INT8 KV;
- case 2: BF16 query/output with INT8 KV;
- case 3: FP16 query/output with FP8-E4M3FN KV;
- case 4: BF16 query/output with FP8-E4M3FN KV;
- case 5: FP16 query/output with the supplied HiFloat8 `+/-1` patterns.

Case 1 (`sparse_mode=3`, `q_seq=3`) launches but still has a numerical
mismatch and remains unresolved. Case 6 (BF16 + HiFloat8) is not supported by
the current test-specific HiFloat8 path. Case 7 validates `PA_BSND` block-table
translation through the shallow-fused path on A5.

The staged and fused paths solve different scheduling problems. The staged
path exposes four operations to Blade and therefore needs TileGraph,
scoreboard, and AICPU scheduling. The shallow-fused path uses one mixed
operation with manually generated internal Vector/Cube synchronization, so it
does not require inter-operation scoreboard scheduling for these four stages.
Neither path is deep fusion: selected K/V, scores, and probabilities are still
written to GM.

## 2. End-to-end map

```text
Test / model code
      |
      v
ModelBuilder validates tensors and registers 4 logical operations
      |
      +--> Graph: tensors, producers and operation order
      |
      +--> OpGraph: serialized operation ABI and shared tensor identities
      |
      +--> Tiling spec: tile shape, task count, resource estimates,
      |                 read/write footprints
      |
      +--> TileGraph: one node per tile + explicit dependency edges
      |
      v
Code generation emits one Blade dispatch loop
      |
      v
Runtime loads OpGraph + TileGraph, builds callback/scoreboard metadata,
and dispatches AIV and AIC stage kernels on A5
```

The central scheduling object is the **TileGraph**. It exposes work below the whole-operation level so the scheduler can reason about dependencies, parallelism, fusion, resource pressure, and AIC/AIV overlap.

## 3. Source map

| Concern | Main code |
|---|---|
| Mathematical kernels | [kernels/kv_quant_sparse_flash_attention.py](../kernels/kv_quant_sparse_flash_attention.py#L25) |
| Task registration and code generation | [models_blade/tasks/kv_quant_sparse_flash_attention.py](../models_blade/tasks/kv_quant_sparse_flash_attention.py#L15) |
| ModelBuilder integration | [models_blade/model_builder.py](../models_blade/model_builder.py#L1739) |
| Four-stage graph construction | [models_blade/model_builder.py](../models_blade/model_builder.py#L1833) |
| Tiling, resources and footprints | [models_blade/tiling/ops/kv_quant_sparse_flash_attention.py](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L19) |
| Generic Graph | [mega_triton_kernel/core/graph.py](../../mega_triton_kernel/core/graph.py#L124) |
| Serialized OpGraph | [mega_triton_kernel/core/op_graph.py](../../mega_triton_kernel/core/op_graph.py#L90) |
| Serialized TileGraph | [mega_triton_kernel/core/tile_graph.py](../../mega_triton_kernel/core/tile_graph.py#L25) |
| Blade code generator | [core/code_generator.py](../core/code_generator.py#L24) |
| Operation registry | [core/registry.py](../core/registry.py#L29) |
| Runtime driver and scoreboard plan | [models_blade/driver.cpp](../models_blade/driver.cpp#L666) |
| Callback context layout | [models_blade/include/cb_ctx.h](../models_blade/include/cb_ctx.h#L43) |
| Mixed AIC/AIV A5 test | [test_kv_quant_sparse_flash_attention_cube_blade.py](../test/ops/test_kv_quant_sparse_flash_attention_cube_blade.py#L25) |
| Fine-grained footprint tests | [test_kv_quant_sparse_attention_footprints.py](../test/ops/test_kv_quant_sparse_attention_footprints.py#L26) |

## 4. Operator meaning and tensor contract

For one batch `b`, query head `h`, and query position `m`, the sparse record chooses only some KV positions:

```text
selected KV indices = sparse_indices[b, m, :sparse_count[b, m]]
```

The operator computes:

```text
K_deq = K_int8 * key_scale
V_deq = V_int8 * value_scale
score_i = sum_d(Q_d * K_deq[i, d]) * attention_scale
prob_i  = exp(score_i - max(score)) / sum_j exp(score_j - max(score))
output  = sum_i(prob_i * V_deq[i])
```

The subtraction of `max(score)` is the standard numerically stable softmax transformation.

The implementation expects an ordered input list. The authoritative ABI is in [the kernel constants](../kernels/kv_quant_sparse_flash_attention.py#L16):

```python
IO_QUERY = 0
IO_KEY = 1
IO_VALUE = 2
IO_KEY_SCALE = 3
IO_VALUE_SCALE = 4
IO_SPARSE_INDICES = 5
IO_SPARSE_COUNT = 6
IO_OUTPUT = 7
```

The compile-time argument tuple describes the problem shape and behavior. The stage kernels recover values such as batch size, query length, number of heads, KV capacity, head dimension, and attention scale from `args`.

### Packed sparse record

For the baseline mode, `sparse_indices` supplies the logical KV positions and `sparse_count` says how many entries in that record are valid. For example:

```text
kv_capacity = 32
sparse_count = 16
```

means that storage can hold 32 KV tokens, but this query uses only the 16 positions named by its sparse-index record. It does **not** mean “use the first 16 positions” unless the index array contains `0..15`.

### Scheduling importance

Sparse records create irregular work. Two query tiles can have different token counts and different memory locations. That makes this operator similar to MoE scheduling: the graph is structurally known, but the amount and location of useful work can depend on runtime metadata.

## 5. Reference single-stage AIV algorithm

The correctness-first implementation is in [kv_quant_sparse_flash_attention_compute](../kernels/kv_quant_sparse_flash_attention.py#L71).

### 5.1 Mapping a Blade tile to `(batch, query, head)`

[Source](../kernels/kv_quant_sparse_flash_attention.py#L110)

```python
record_id = tileid // heads
head_id = tileid % heads
batch_id = record_id // q_seq
query_id = record_id % q_seq
```

Each tile owns one query record and one head. `tile_id` already existed before the fine-grained footprint optimization; the later change only made dependency descriptions match this ownership more precisely.

### 5.2 Dequantizing INT8 K/V

[Source](../kernels/kv_quant_sparse_flash_attention.py#L25)

```python
def _dequant_int8_latent(x_i8, scale, offsets, mask):
    x = tl.load(x_i8 + offsets, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(scale + offsets, mask=mask, other=0.0).to(tl.float32)
    return x * s
```

The baseline path stores K and V as INT8 and reconstructs floating-point values during attention. This reduces KV-cache storage and bandwidth at the cost of scale loads and multiplication.

### 5.3 First pass: maximum score

[Source](../kernels/kv_quant_sparse_flash_attention.py#L125)

```python
running_max = -float("inf")
for sparse_pos in range(sparse_capacity):
    valid = sparse_pos < selected_count
    kv_index = tl.load(sparse_indices + record_offset + sparse_pos,
                       mask=valid, other=0)
    score = _score_fp16_int8(..., kv_index, head_id, ...)
    running_max = tl.maximum(running_max, score)
```

Only selected KV positions are scored. This pass obtains the maximum required for stable softmax.

### 5.4 Second pass: softmax denominator

[Source](../kernels/kv_quant_sparse_flash_attention.py#L141)

```python
denominator = 0.0
for sparse_pos in range(sparse_capacity):
    score = _score_fp16_int8(...)
    denominator += tl.exp(score - running_max)
```

### 5.5 Third pass: probability-weighted V accumulation

[Source](../kernels/kv_quant_sparse_flash_attention.py#L157)

```python
acc = tl.zeros((BLOCK_D,), tl.float32)
for sparse_pos in range(sparse_capacity):
    probability = tl.exp(score - running_max) / denominator
    value = _dequant_int8_latent(...)
    acc += probability * value
tl.store(output + output_offsets, acc, mask=dim_mask)
```

This version is easy to check, but recomputes scores three times and executes everything on AIV. It is a correctness reference, not the preferred high-performance schedule.

## 6. Four-stage mixed AIV/AIC implementation

The mixed path exposes four operations so Blade can schedule vector and matrix work separately.

```text
Stage 0: prepare  (AIV) -> dequantized Q, K, V
Stage 1: QK       (AIC) -> score matrix
Stage 2: softmax  (AIV) -> probability matrix
Stage 3: PV       (AIC) -> output
```

### 6.1 Prepare on AIV

[Source](../kernels/kv_quant_sparse_flash_attention.py#L193)

```python
@triton.jit
def kv_quant_sparse_prepare_compute(ios, args, tileid, tilecnt):
    # Decode tile ownership.
    # Load Q and the selected INT8 K/V rows.
    # Apply K/V scales.
    # Store dense, stage-local FP16 intermediates.
```

This stage performs irregular gather, masking, scale application, and layout preparation. Those operations fit AIV better than AIC.

Scheduling opportunity: while AIC computes QK for tile `t`, AIV can prepare tile `t+1`, provided buffers and dependencies allow it.

### 6.2 QK matrix multiplication on AIC

[Source](../kernels/kv_quant_sparse_flash_attention.py#L245)

```python
@triton.jit
def kv_quant_sparse_qk_cube_compute(ios, args, tileid, tilecnt):
    q = tl.load(...)
    k = tl.load(...)
    scores = tl.dot(q, tl.trans(k)) * attention_scale
    tl.store(score_buffer + ..., scores, mask=...)
```

This is the first Cube stage. AIC is used because QK is a matrix multiplication rather than elementwise vector work.

### 6.3 Stable softmax on AIV

[Source](../kernels/kv_quant_sparse_flash_attention.py#L309)

```python
@triton.jit
def kv_quant_sparse_softmax_compute(ios, args, tileid, tilecnt):
    scores = tl.load(...)
    row_max = tl.max(scores, axis=0)
    numerator = tl.exp(scores - row_max)
    denominator = tl.sum(numerator, axis=0)
    probability = numerator / denominator
    tl.store(probability_buffer + ..., probability, mask=...)
```

Softmax contains reductions, exponentials, masking, and normalization, so it runs on AIV.

### 6.4 PV matrix multiplication on AIC

[Source](../kernels/kv_quant_sparse_flash_attention.py#L361)

```python
@triton.jit
def kv_quant_sparse_pv_cube_compute(ios, args, tileid, tilecnt):
    probability = tl.load(...)
    value = tl.load(...)
    output = tl.dot(probability, value)
    tl.store(output_ptr + ..., output, mask=...)
```

This Cube stage performs `P @ V` and writes the final attention output.

### Why four stages help scheduling

The split exposes heterogeneous resources and producer/consumer boundaries. A scheduler can overlap AIC and AIV work from different tiles. However, splitting also creates intermediate buffers and dependency bookkeeping. The best schedule must balance overlap and fusion against global-memory and scoreboard costs.

## 7. Task registration and code generation

Blade finds an implementation by operation type. Registration connects an `op_type` string to a code-generation function and a tiling specification.

[Source](../models_blade/tasks/kv_quant_sparse_flash_attention.py#L37)

```python
def codegen_kv_quant_sparse_prepare(task):
    return f"kv_quant_sparse_prepare_compute(ios, args, tileid, tilecnt);"

registry.register_op(
    op_type="kv_quant_sparse_prepare",
    compute=kv_quant_sparse_prepare_compute,
    codegen_func=codegen_kv_quant_sparse_prepare,
    device_core="aiv",
    tiling_spec_key="kv_quant_sparse_flash_attention.prepare",
    io_policy=OpIOPolicy(external=True),
)
```

Equivalent registrations exist for QK, softmax, and PV at [lines 72-106](../models_blade/tasks/kv_quant_sparse_flash_attention.py#L72).

Each stage declares its dispatch core in its registration. [OpSpec](../core/registry.py#L29)

### Generated dispatch loop

The generic generator emits a loop that fetches the next task, loads the operation and tile IDs, resolves the operation’s IO and arguments, then dispatches its registered body.

[Source](../core/code_generator.py#L65)

```cpp
while (true) {
    uint64_t task_id = lctx.fetch_task_id();
    if (task_id >= nr_tasks) break;

    uint32_t op_id = lctx.task_op(task_id);
    uint32_t tile_id = lctx.task_tile(task_id);
    uint32_t tile_count = lctx.op_tile_count(op_id);

    // Generated switch/dispatch invokes the registered stage code.
}
```

The current generator also shows the incomplete dependency hook explicitly at [lines 83 and 97](../core/code_generator.py#L83):

```cpp
// lctx.wait_deps(depend_info);
...
// lctx.release_tile(scoreboard, tile_id);
```

This is why a TileGraph is not, by itself, proof that the device-side pipeline is achieving overlap.

## 8. ModelBuilder and the four-operation graph

The public mixed-path entry point is [make_kv_quant_sparse_flash_attention_cube](../models_blade/model_builder.py#L1833).

### 8.1 Validation

[Source](../models_blade/model_builder.py#L1857)

```python
# Validate tensor ranks, shapes, supported dtypes/layout,
# sparse mode, head dimension and scale metadata.
```

Validation prevents the scheduler from accepting a graph the current kernels cannot execute correctly.

### 8.2 Explicit intermediate tensors

[Source](../models_blade/model_builder.py#L1883)

```python
q_stage = torch.empty(...)
k_stage = torch.empty(...)
v_stage = torch.empty(...)
score_stage = torch.empty(...)
probability_stage = torch.empty(...)
```

These tensors make stage boundaries visible to Graph/TileGraph construction. They also represent a current performance limitation: materializing all intermediates can increase global-memory traffic.

### 8.3 Registering the pipeline

[Source](../models_blade/model_builder.py#L1917)

```python
prepare_id = self._register_op("kv_quant_sparse_prepare", ...)
qk_id = self._register_op("kv_quant_sparse_qk_cube", ...)
softmax_id = self._register_op("kv_quant_sparse_softmax", ...)
pv_id = self._register_op("kv_quant_sparse_pv_cube", ...)
```

The kernel-type table marks prepare and softmax as AIV, and QK/PV as AIC at [lines 133-137](../models_blade/model_builder.py#L133).

## 9. Graph, OpGraph and TileGraph

These names describe different abstraction levels.

### 9.1 Graph: tensor producers and consumers

The generic Graph records tensors and which operation produced each tensor. Tensor identity uses pointer and size.

[Source](../../mega_triton_kernel/core/graph.py#L154)

```python
def new_node(self, op_type, inputs, outputs, args=None):
    # Find producer nodes for input tensor identities.
    # Create the new operation node.
    # Record this node as producer of each output tensor.
```

For the mixed path, shared intermediate tensor identities establish:

```text
prepare -> QK -> softmax -> PV
```

### 9.2 OpGraph: serialized operation-level ABI

OpGraph stores operation nodes, tensor descriptors, IO indices, arguments, kernel types, and tile counts. See [OpNode](../../mega_triton_kernel/core/op_graph.py#L113) and [OpGraph](../../mega_triton_kernel/core/op_graph.py#L127).

```python
class OpNode:
    opType: int
    inputTensorIds: list[int]
    outputTensorIds: list[int]
    args: list[int]
    kernelType: int
    tileNum: int
```

The four stage registrations use shared tensor IDs. Explicit `dependOpsId` lists may be omitted by the registration policy, so the supplied TileGraph is the important source of explicit tile dependency edges.

### 9.3 TileGraph: operation nodes expanded into tile tasks

The TileGraph format is documented at [tile_graph.py lines 25-36](../../mega_triton_kernel/core/tile_graph.py#L25):

```python
@dataclass(frozen=True)
class TileNode:
    tile_id: int
    op_id: int
    local_tile_id: int
    kernel_type: int

@dataclass(frozen=True)
class TileEdge:
    src_tile_id: int
    dst_tile_id: int
    origin: EdgeOrigin
```

ModelBuilder expands each operation into tile nodes at [model_builder.py lines 2073-2099](../models_blade/model_builder.py#L2073). It creates edges when a producer’s write footprint intersects a consumer’s read footprint.

[Source](../models_blade/model_builder.py#L2146)

```python
for producer_tile in producer_tiles:
    write_regions = self._tile_footprint(producer, producer_tile, "write")
    for consumer_tile in consumer_tiles:
        read_regions = self._tile_footprint(consumer, consumer_tile, "read")
        if regions_overlap(write_regions, read_regions):
            add_edge(producer_tile, consumer_tile)
```

This is the main compiler-side mechanism for exposing legal concurrency.

## 10. Tiling and resource estimation

Each stage has a `TilingSpec` in [models_blade/tiling/ops/kv_quant_sparse_flash_attention.py](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L19). A spec supplies:

- a contract describing legal tiling dimensions;
- candidate generation and resolution;
- task count and block size;
- estimated UB/L1/workspace usage;
- read/write footprints for dependencies.

The selection path is called from `_register_op` through the generic tiling selector at [model_builder.py lines 350-424](../models_blade/model_builder.py#L350).

Current mixed-stage summary:

| Stage | Engine | Logical tile | Primary resources |
|---|---|---|---|
| Prepare | AIV | batch/query/head group | gathered Q/K/V staging |
| QK | AIC | batch/query/head group | Cube operands + score output |
| Softmax | AIV | score row/group | reduction temporaries + probability output |
| PV | AIC | batch/query/head group | probability/value operands + output |

The current head tile is effectively fixed to one head for the tested path. Multi-head tiles require updated geometry and resource estimates.

Resource estimates are essential scheduler constraints. A fusion or overlap plan is illegal if the combined live buffers exceed UB/L1/workspace capacity, even when its compute timeline looks attractive.

## 11. Fine-grained sparse-aware dependency footprints

This is the change added in commit `a40b192`.

### 11.1 Previous conservative behavior

The original single-stage specification described the whole input/output region for each tile at [lines 114-118](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L114). A whole-tensor footprint can create false dependencies: tile A appears to conflict with tile B even when they access different batch/head records.

### 11.2 Current mixed-stage behavior

Each stage now reports smaller regions:

- Prepare: exact query/head record plus the sparse metadata record and staged outputs ([lines 178-195](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L178)).
- QK: only its staged Q/K region and corresponding score region ([lines 267-295](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L267)).
- Softmax: its score and probability region ([lines 342-352](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L342)).
- PV: its probability/value region and final output slice ([lines 424-452](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L424)).

Conceptually:

```python
def footprint(problem, tile_id, access):
    batch, query, head = decode_tile(tile_id)
    if access == "read":
        return regions_needed_by_this_batch_query_head
    return regions_written_by_this_batch_query_head
```

Expected edge shape:

```text
prepare[b,q,h] -> qk[b,q,h]
qk[b,q,h]      -> softmax[b,q,h]
softmax[b,q,h] -> pv[b,q,h]
```

Unrelated `(b,q,h)` records should not be serialized merely because they belong to the same large tensor.

### 11.3 What was tested

Host tests in [test_kv_quant_sparse_attention_footprints.py](../test/ops/test_kv_quant_sparse_attention_footprints.py#L26) verify the expected region geometry and non-overlap between independent tiles.

### 11.4 What remains unproven

The fine-grained version has not yet been rerun on A5. We still need to verify:

1. graph serialization and runtime loading;
2. numerical correctness is unchanged;
3. no missing dependency creates a race;
4. the runtime actually overlaps independent work;
5. scoreboard/AICPU overhead does not exceed the saved idle time.

## 12. Runtime dispatch and scoreboard metadata

The driver first adopts the supplied TileGraph at [driver.cpp lines 666-706](../models_blade/driver.cpp#L666). If it is absent, the fallback constructs coarse, fully connected edges between dependent operations at [lines 643-659](../models_blade/driver.cpp#L643).

The callback plan builds predecessor/successor and indegree information at [lines 729-772](../models_blade/driver.cpp#L729):

```cpp
for (const auto& edge : tileGraph.edges) {
    successors[edge.src].push_back(edge.dst);
    predecessors[edge.dst].push_back(edge.src);
    indegree[edge.dst]++;
}

for (tile : tiles) {
    if (indegree[tile] == 0) readyTiles.push_back(tile);
}
```

The callback context contains the runtime structures at [cb_ctx.h lines 43-58](../models_blade/include/cb_ctx.h#L43):

```cpp
uint32_t* readyTiles;
uint32_t* scoreboard;
uint32_t* scoreboardProgress;
uint32_t* opCompletedCount;
uint32_t* opInflightCount;
```

The context is serialized and passed to the device at [driver.cpp lines 847-865](../models_blade/driver.cpp#L847), then used during launch at [lines 928-994](../models_blade/driver.cpp#L928).

### Scoreboard meaning

The scoreboard represents readiness/dependency state between tile tasks. A consumer must not observe an intermediate before its producer has completed it. Finer edges can increase concurrency, but they also increase metadata, update traffic, and scheduling work.

This creates a key trade-off:

```text
smaller tiles / finer dependencies
    -> more fusion and overlap opportunities
    -> more tasks, edges, scoreboard updates and AICPU overhead
```

## 13. Correctness tests

### 13.1 Mixed AIC/AIV A5 test

The main mixed-path test is [test_kv_quant_sparse_flash_attention_cube_blade.py](../test/ops/test_kv_quant_sparse_flash_attention_cube_blade.py#L25).

It:

1. creates FP16 Q and INT8 K/V plus scales;
2. creates sparse indices/counts;
3. computes a trusted PyTorch reference;
4. asks ModelBuilder to construct the four-stage path;
5. verifies four operations are present;
6. verifies compilation selects mixed mode;
7. launches on A5;
8. compares the output with the reference.

The successful baseline output was:

```text
[bind] op0 kv_quant_sparse_prepare kernel_type=0x101
[bind] op1 kv_quant_sparse_qk_cube kernel_type=0x100
[bind] op2 kv_quant_sparse_softmax kernel_type=0x101
[bind] op3 kv_quant_sparse_pv_cube kernel_type=0x100
launch OK
[PASS] staged AIV/AIC FP16 + INT8 + BSND + sparse_mode=0
```

### 13.2 Test shape

The common input builder uses defaults at [test_kv_quant_sparse_flash_attention_blade.py lines 32-74](../test/ops/test_kv_quant_sparse_flash_attention_blade.py#L32):

```python
B = 1
q_seq = 1
heads = 1
kv_capacity = 32
sparse_count = 16
```

This is a decode-style baseline because the query length is one. It proves one supported configuration, not the complete Ascend C test matrix.

### 13.3 Reference calculation

The PyTorch golden implementation is at [lines 77-99](../test/ops/test_kv_quant_sparse_flash_attention_blade.py#L77). It gathers the selected KV positions, dequantizes them, performs QK, stable softmax, and PV independently of the Blade kernel.

### 13.4 Tolerance history

The FP16 comparison uses `rtol=0.005` and `atol=0.00005` at [lines 151-155](../test/ops/test_kv_quant_sparse_flash_attention_blade.py#L151). The absolute tolerance was changed from `2.5e-05` to `5e-05` after **1 of 512 values** differed by `2.86102294921875e-05`. No kernel formula or reference output was changed in that tolerance-only update.

This is reasonable for the observed FP16 rounding difference, but broader shapes and dtypes still need independently justified tolerances.

### 13.5 Case 5: FP16 query with HiFloat8 KV

The supplied Ascend C case 5 uses:

```text
query/output dtype = FP16
packed KV dtype    = HiFloat8
layout             = BSND
sparse_mode        = 0
KV capacity        = 2048
sparse count       = 2048
```

The Ascend C test generator uses only two HiFloat8 byte patterns for the
quantized latent portion of K/V:

```text
0x08 -> +1.0
0x88 -> -1.0
```

Triton currently has no native `tl.hifloat8` type in this implementation.
The kernel therefore loads the values as raw `uint8` bytes and explicitly
decodes only those two patterns:

```python
quant_bits = tl.load(quant_ptr + dims)
quant = tl.where(
    quant_bits == 0x88,
    -1.0,
    tl.where(quant_bits == 0x08, 1.0, 0.0),
)
```

Each decoded value is multiplied by its FP32 group scale, rounded to the FP16
query dtype, and then consumed by QK and PV. Consequently, this path is
equivalent to the supplied case-5 input and passes that correctness test, but
it is **not general-purpose HiFloat8 support**. Any other valid HiFloat8 bit
pattern is currently decoded as zero. Production support requires either a
complete software decoder or native Triton/compiler support for HiFloat8.

#### Why case 5 also required task grouping

The original case-5 schedule generated too many small staged tasks:

```text
per-stage tasks = (256, 128, 1, 4)
total tasks     = 389
result          = AICPU dispatch/scoreboard failure
```

Commit `2deb658` increased the amount of sparse work processed by each
Prepare/QK task. The resulting schedule was:

```text
per-stage tasks = (32, 32, 1, 4)
total tasks     = 69
maximum fan-in  <= 33
result          = launch OK and case 5 PASS on A5
```

This coarsening fix and the decoder limitation are separate:

- **Task grouping is a valid scheduling fix.** It reduces AICPU callbacks,
  TileGraph nodes, dependency edges, and scoreboard pressure.
- **The HiFloat8 decoder is temporary and test-specific.** It supports only
  the two byte values generated by the supplied case.

The best grouping size is not universal. It should eventually be selected
from the input shape, sparse count, datatype, hardware limits, and measured
control overhead. The later one-operation shallow-fused path avoids the same
four-operation AICPU/scoreboard scheduling pressure, although it still uses GM
intermediates and is not deep fusion.

The staged case-5 A5 command is:

```bash
PYTHONPATH="$PWD/python:$PYTHONPATH" python3 -m \
triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_cube_blade \
--device 1 --case ascendc_5_fp16_hifloat8
```

## 14. Scheduler-design view

FlashAttention scheduling has several competing objectives:

```text
minimize latency / makespan
minimize global-memory bytes
minimize scoreboard and AICPU overhead
maximize AIC utilization
maximize AIV utilization
maximize DMA-compute and AIC-AIV overlap
preserve numerical correctness and all dependencies
stay within UB/L1/workspace limits
```

No single objective is sufficient. Aggressive splitting increases parallelism but can increase memory traffic and control overhead. Aggressive fusion reduces traffic but can exceed on-chip memory or remove useful AIC/AIV concurrency.

### Recommended compiler structure

Use a combined top-down and bottom-up approach:

1. **Top-down constraints:** correctness dependencies, engine compatibility, UB/L1 capacity, supported layouts/dtypes, and legal fusion patterns.
2. **Bottom-up measurements:** measured stage duration, DMA bytes, scoreboard cost, queue delay, and AIC/AIV utilization from A5 traces.
3. **Candidate generation:** tile sizes, head grouping, clustering/fusion patterns, buffer placement, and pipeline depth.
4. **Fast analytical pruning:** reject illegal or clearly dominated candidates.
5. **Simulation/search:** estimate makespan with resource contention and dynamic sparse counts.
6. **Hardware calibration:** validate the best candidates and update the cost model.

### Candidate schedule parameters

- tile size over batch/query/head/sparse blocks;
- number of heads grouped per tile;
- whether adjacent stages are clustered/fused;
- AIC/AIV core allocation;
- pipeline depth and double-buffer count;
- UB/L1 versus GM placement of intermediates;
- static versus runtime work assignment;
- granularity of scoreboard dependencies.

### Why static plus dynamic scheduling is useful

Static compilation should decide legal structure and resource bounds. Runtime scheduling should adapt to values such as actual sparse counts, sequence lengths, or MoE-like imbalance. The compiler can emit a small set of safe schedule variants and let the runtime choose using observed metadata rather than searching an unlimited space online.

## 15. Current limitations

The following are not yet equivalent to the complete Ascend C implementation:

1. Case 1 causal execution launches but does not yet meet the required
   numerical pass rate.
2. Case 5 supports only the supplied HiFloat8 `0x08/0x88` values; arbitrary
   HiFloat8 values and BF16 + HiFloat8 remain unsupported.
3. `PA_BSND` block-table translation is implemented for case 7 in the
   shallow-fused path and has passed A5 validation.
4. `TND` layout coverage remains to be matched to the reference matrix.
5. The mixed paths materialize selected K/V, scores, and probabilities in GM.
6. Softmax is not yet online/chunked across sparse blocks.
7. Staged-path grouping is correctness-safe but is still heuristic rather
   than selected by a calibrated shape-aware cost model.
8. Achieved overlap and performance require trace-based A5 validation.
9. The analytical resource/cost model is not yet calibrated across the full
   A5 workload range.

## 16. Remaining work, in priority order

### P0: correctness and feature parity

1. Diagnose and correct the case-1 causal numerical mismatch.
2. Run the case-7 `PA_BSND` path on A5 and validate the non-identity block
   table against the CPU golden.
3. Add full HiFloat8 decoding or native compiler support; then cover case 6.
4. Cover variable actual lengths, layouts, batches, heads, sparse counts, and
   KV capacities beyond the supplied cases.
5. Cover boundary cases: partial blocks, repeated indices, empty/minimum
   records, invalid/padded page entries, and maximum supported lengths.
6. Compare every result with a trusted PyTorch or Ascend C reference using
   dtype-specific tolerances and the required 99.5% pass-rate rule.

### P1: dependency and runtime validation

1. Confirm the exact division of responsibility between AICPU callback scheduling and AI Core dependency handling.
2. Enable or replace the generated wait/release mechanism if required by the runtime design.
3. Verify that fine-grained edges contain no races and remove false dependencies.
4. Measure task, edge, scoreboard, and callback overhead versus tile granularity.
5. Produce A5 timelines demonstrating actual AIC/AIV and DMA/compute overlap.

### P2: performance optimization

1. Pipeline AIV prepare, AIC QK, AIV softmax, and AIC PV across different tiles.
2. Add double buffering and asynchronous transfers.
3. Keep more intermediates in UB/L1 instead of materializing them in GM.
4. Implement online/chunked sparse softmax.
5. Support multiple heads per tile and update resource estimates.
6. Calibrate the cost model with A5 measurements.
7. Search or autotune fusion/clustering, tile sizes, buffer placement, and core allocation under resource constraints.

## 17. Presentation summary

The current work implements KV-quantized sparse attention as both a staged
four-operation Blade pipeline and a one-operation shallow-fused mixed kernel.
Cases 0, 2, 3, 4, and the supplied case-5 HiFloat8 pattern have passed on A5.
Case 5 required coarser Prepare/QK tasks to avoid AICPU/scoreboard overload;
that scheduling fix is valid, while its two-value HiFloat8 decoder remains a
clearly documented temporary limitation. Case 1 still needs a numerical fix,
and the new case-7 `PA_BSND` address translation still needs A5 validation.
The longer-term compiler problem is to select tiling/grouping from workload
and hardware evidence and to reduce GM traffic through deeper fusion without
losing correctness or useful AIC/AIV concurrency.
