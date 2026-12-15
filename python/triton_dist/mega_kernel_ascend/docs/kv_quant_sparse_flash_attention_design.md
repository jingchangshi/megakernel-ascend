# KV-Quantized Sparse FlashAttention on Blade

This guide covers the operator contract, the Ascend C reference, the Triton
execution paths, and the scheduling and validation evidence from A5.

- [Implementations and Coverage](#implementations-and-coverage)
- [Operator Math and Inputs](#operator-math-and-inputs)
- [Ascend C Execution Flow](#ascend-c-execution-flow)
- [Blade Graph and Runtime](#blade-graph-and-runtime)
- [Fused Triton Implementation](#fused-triton-implementation)
- [Current GLM 5.2 Streaming Path](#current-glm-52-streaming-path)
- [Optimization History and A5 Results](#optimization-history-and-a5-results)
  - [Standalone TP8 Rank Measurements](#standalone-tp8-rank-measurements)
- [End-to-End GLM 5.2 Performance](#end-to-end-glm-52-performance)
  - [Two-NPU Prefill Without Decode or MTP](#two-npu-prefill-without-decode-or-mtp)
- [Background: How Triton-D QSFA Runs in GLM-5.2](#background-how-triton-d-qsfa-runs-in-glm-52)

## Implementations and Coverage

Blade uses methods on the `ModelBuilder` class in
`models_blade/model_builder.py` to register these attention paths.

| Path | `ModelBuilder` Method | Scheduling and Memory |
| --- | --- | --- |
| Four-operation Blade graph | [`make_kv_quant_sparse_flash_attention_cube`](../models_blade/model_builder.py#L5149) | Blade schedules separate Vector prepare, Cube QK, Vector softmax, and Cube PV tasks. The stages exchange intermediates through global memory (GM). |
| Staged fused operation | [`make_kv_quant_sparse_flash_attention`](../models_blade/model_builder.py#L5276) | One mixed operation with one task per query token. Vector and Cube synchronize within the operation and use GM for the online-softmax and PV workspaces. |
| Streaming fused operation | [`make_kv_quant_sparse_flash_attention`](../models_blade/model_builder.py#L5276) with `streaming=True` | One mixed operation with one task per query token. Scores and PV weights stay on chip. The GLM 5.2 Triton-D provider enables the live-key, direct-L1, and compact-tile options by default. |

### Numbered Ascend C Test Cases

The case numbers come from `GetTestCases()` in the Ascend C reference
driver. KV capacity is measured per batch entry, and sparse slots are
allocated per query. Mode 0 is noncausal and mode 3 is causal.

| Case | Query / KV Dtype | KV Layout | Sparse Mode | Batch × Query Tokens × Heads | KV Capacity / Sparse Slots | Four-Operation Test | Fused Test Route |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| 0 | FP16 / INT8 | `BSND` | 0 | 2 × 1 × 128 | 384 / 256 | CI | Streaming |
| 1 | FP16 / INT8 | `BSND` | 3 | 1 × 3 × 128 | 256 / 256 | Selectable outside CI | Streaming |
| 2 | BF16 / INT8 | `BSND` | 0 | 1 × 1 × 1 | 256 / 256 | CI | Streaming |
| 3 | FP16 / FP8-E4M3FN | `BSND` | 0 | 1 × 1 × 1 | 256 / 256 | CI | Streaming |
| 4 | BF16 / FP8-E4M3FN | `BSND` | 0 | 1 × 1 × 1 | 256 / 256 | CI | Streaming |
| 5 | FP16 / HiFloat8 | `BSND` | 0 | 1 × 1 × 1 | 2,048 / 2,048 | CI | Streaming |
| 6 | BF16 / HiFloat8 | `BSND` | 0 | 1 × 1 × 1 | 2,048 / 2,048 | — | — |
| 7 | FP16 / FP8-E4M3FN | `PA_BSND` | 3 | 16 × 3 × 128 | 256 / 128 | — | Staged fused and streaming |

In the four-operation column, **CI** means the case runs with `--case ci`.
Aligning case 1's input and reference calculation with Ascend C resolved
the original fused test mismatch. Case 5 uses the supplied HiFloat8
`0x08` and `0x88` patterns. Case 6 is reference-only because Triton-D
requires FP16 queries for HiFloat8. Case 7 uses 32-token pages and a
non-identity block table. Its numbered test name selects staged fusion,
and `streaming_pa_bsnd` runs the same fixture through streaming.

[Four-operation fixtures](../test/ops/test_kv_quant_sparse_flash_attention_cube_blade.py#L183) · [Four-operation CI list](../test/ops/test_kv_quant_sparse_flash_attention_cube_blade.py#L248) · [Fused case names](../test/ops/test_kv_quant_sparse_flash_attention_blade.py#L40) · [Fused routing](../test/ops/test_kv_quant_sparse_flash_attention_blade.py#L113)

## Operator Math and Inputs

Each batch/query record names the KV positions available to its query heads.

```text
selected KV indices = valid entries of sparse_indices[b, m]
```

For the INT8 example, the operator dequantizes the selected records and computes stable attention.

```text
latent_i[d] = cast_to_query_dtype(quant_i[d] * scale_i[d // 128])
K_i = concatenate(latent_i, RoPE_i)
V_i = latent_i
score_i = sum_d(Q_d * K_i[d]) * attention_scale
prob_i  = exp(score_i - max(score)) / sum_j exp(score_j - max(score))
output  = sum_i(prob_i * V_i)
```

The subtraction of `max(score)` is the standard numerically stable softmax transformation.

The fused kernel uses packed MLA KV records, with the layout and block-table
addressing described below. Physical sparse capacity determines the storage
stride. The fused paths use the KV length and sparse mode to bound the
number of entries used. The staged fused path and streaming with live-key
clipping also trim a negative padding suffix. Different query tiles can
therefore have different work and memory accesses with the same tensor shapes.
The four-operation gather requires in-range cache indices across the allocated
sparse row. Its softmax stage uses the KV length and sparse mode to mask scores.

## Ascend C Execution Flow

Source paths in this section are relative to `examples/operators/kv_quant_sparse_flash_attention/` in the MegaKernel reference tree.

### Overview

The reference streams selected KV tokens in blocks of 128, using one Cube
core and two Vector cores. Each task handles one query token and a group of
up to 64 heads. It keeps softmax state and the output numerator in local
memory rather than materializing the full attention matrix in global memory.

```mermaid
flowchart LR
    A["Vector V0: gather + dequantize KV"] --> B["Cube C1: QK transpose"]
    B --> C["Vector V1: online softmax"]
    C --> D["Cube C2: PV"]
    D --> E["Vector V2: update output"]
    E --> F["Final block: normalize + store"]
```

### Decode the Megakernel Task

Each task owns `(batch index, query-token index, head group)`.

The host chooses `heads_per_tile = min(head_count, 64)`. For 128 heads,
there are two head-group tasks per query token. The total task count is
`B * S1 * head_tiles`.

`BuildDecodeTileParams` offsets the query, output, sparse-index,
sequence-length, and cache pointers to the task. For paged KV, it offsets
the block-table row and retains the global cache pointer. The original
query-token index is preserved for causal calculations even though the
inner kernel receives a one-token query slice.

See host tiling in `register/register_kv_quant_sparse_flash_attention.cpp` and task decoding in `register/op_kernel/kv_quant_sparse_flash_attention.h`.

### Initialize Buffers and Synchronization

| Memory | Purpose |
| --- | --- |
| L1 | Query and three rotating KV/probability buffers |
| UB | Two QK-result buffers, one PV-result buffer, gather/dequantization buffers, softmax state, output accumulation |
| L0A/L0B | Cube matmul operands |
| L0C | FP32 matmul results |

Vector sends scalar parameters to Cube through SSBUF. Cross-core flags
coordinate producer completion and buffer reuse. Local hardware events
coordinate transfers, matmul, and Fixpipe.

The selected dispatch uses `IS_SPLIT_G=false`, so gathered KV travels from
UB directly to L1. A separate split-group variant in the source uses GM
workspace for KV exchange.

See `register/op_kernel/arch35/kv_quant_sparse_flash_attention_kernel_mla.h`, particularly `Init` and `InitMMResBuf`.

### Determine the Sparse Range

`ComputeS2LoopInfo` determines the valid range and divides it into
128-token blocks.

For sparse mode 0:

```text
effective_count = min(actual_kv_length, sparse_count)
```

For sparse mode 3, the reference clips the range using the global
query-token index, actual sequence lengths, and causal bounds, then caps
the end by `sparse_count`. In the supplied target-verification CPU golden,
the effective count is:

```text
max(0, min(sparse_count, actual_kv_length - S1 + query_token_index + 1))
```

These limits cap the number of positions read from the sparse list.
Each selected position then supplies a cache-token index.

See `ComputeS2LoopInfo` in `register/op_kernel/arch35/kv_quant_sparse_flash_attention_kvcache.h` and `BuildCpuGolden` in `kv_quant_sparse_flash_attention.cpp`.

### Vector V0: Gather and Dequantize KV

The two Vector cores divide the selected tokens between them. They gather
packed records in small batches, dequantize the latent data, retain RoPE,
and write a Cube-compatible layout to L1.

Each packed record contains 656 bytes:

| Byte Offset | Contents |
| --- | --- |
| 0..511 | 512 INT8, FP8-E4M3FN, or HiFloat8 latent values |
| 512..639 | 64 FP16/BF16 RoPE values, using the query dtype |
| 640..655 | Four FP32 scales, one per 128 latent dimensions |

For latent dimension `d`:

```text
latent[d] = cast_to_query_dtype(quant[d] * scale[d // 128])
K = concatenate(latent, RoPE)  # 576 elements
V = latent                    # 512 elements
```

Both K and V come from the packed key in MLA absorb mode. The separate
`value` input is reserved by this reference path.

BSND uses direct cache addressing. PA_BSND maps a logical token through
the block table:

```text
physical_block = block_table[batch, token // block_size]
record = physical_block * block_size + token % block_size
```

The gather code handles `-1` as an end marker. A Triton port must ensure
padding or inactive entries cannot issue invalid cache loads.

See `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h`, particularly `ProcessVec0`, `ProcessSparseKv`, and `DequantKv`.

### Cube C1: Compute QK Transpose

Cube loads the query head group into L1 on the first token block and
reuses it for subsequent blocks.

```text
Q:      [heads_in_tile, 576]
K:      [tokens_in_block, 576]
scores: [heads_in_tile, tokens_in_block], FP32

scores = Q @ K.T
```

This matmul includes both the 512-dimensional latent contribution and
the 64-dimensional RoPE contribution. Fixpipe transfers scores from
L0C to UB, splitting head rows between the two Vector cores.

See `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_cube_mla.h`, particularly `PrepareLeftMatrixBmm1QSFA` and `IterateBmm1QSFA`.

### Vector V1: Online Softmax

Vector applies `scale_value`, excludes padded lanes, and maintains a
running maximum `m` and denominator `l` for every head.

The conceptual recurrence for one block is:

```text
S     = scores * scale_value
m_new = max(m_old, row_max(S))
alpha = exp(m_old - m_new)
P     = exp(S - m_new)
l_new = alpha * l_old + row_sum(P)
```

The first block initializes the state. Later blocks update it using the
rescaling factor `alpha`. The actual implementation separates softmax
computation from the running-state update to support pipeline overlap.

`P` is cast to the query dtype and copied to L1 for PV. It is not yet
divided by the final denominator. After QK consumes RoPE, probabilities
occupy that region of the rotating L1 buffer, while latent V remains
available for PV.

See `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h`, particularly `ProcessVec1` and `ProcessVec1SoftmaxDispatchQSFA`.

### Cube C2: Compute the Block PV Contribution

```text
P:       [heads_in_tile, tokens_in_block], query dtype
V:       [tokens_in_block, 512], query dtype
partial: [heads_in_tile, 512], FP32

partial = P @ V
```

Fixpipe transfers the result from L0C to Vector UB. The rotating
KV/probability buffer becomes reusable only after PV has consumed it.

See `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_cube_mla.h`, particularly `IterateBmm2QSFA`.

### Vector V2: Update, Normalize, and Store

Vector maintains a running FP32 output numerator:

```text
O_new = alpha * O_old + partial
```

The first block initializes `O` from its PV result. On the final block,
Vector normalizes and casts the output:

```text
attention_out = cast_to_output_dtype(O_new / l_new)
```

The output slice has shape `[heads_in_tile, 512]` and is written to GM. The Triton routes explicitly return zero for an empty valid range.

See `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h`, particularly `ProcessVec2`.

### Overlap Blocks and Drain the Pipeline

`ProcessMainLoop` schedules work with the following block offsets:

| Pipeline Group | Block |
| --- | --- |
| V0 gather/dequantize and C1 QK | t |
| V1 softmax and C2 PV | t - 1 |
| V2 output update | t - 2 |

Buffer flags coordinate the groups across Cube and Vector. Two extra iterations
drain any pending results. Cleanup waits for outstanding
cross-core transfers and releases local resources.

See `register/op_kernel/arch35/kv_quant_sparse_flash_attention_kernel_mla.h`, particularly `ProcessMainLoop` and `ReleaseMegakernelResources`.

## Blade Graph and Runtime

### Source Map

| Concern | Main Code |
|---|---|
| Mathematical kernels | [kernels/kv_quant_sparse_flash_attention.py](../kernels/kv_quant_sparse_flash_attention.py) |
| Task registration and code generation | [models_blade/tasks/kv_quant_sparse_flash_attention.py](../models_blade/tasks/kv_quant_sparse_flash_attention.py) |
| ModelBuilder integration | [models_blade/model_builder.py](../models_blade/model_builder.py) |
| GLM 5.2 routing | [runtime_adapters.py](../models_blade/models/glm5_2/runtime_adapters.py) |
| Tiling, resources and footprints | [models_blade/tiling/ops/kv_quant_sparse_flash_attention.py](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py) |
| Generic Graph | [mega_triton_kernel/core/graph.py](../../mega_triton_kernel/core/graph.py) |
| Serialized OpGraph | [mega_triton_kernel/core/op_graph.py](../../mega_triton_kernel/core/op_graph.py) |
| Serialized TileGraph | [mega_triton_kernel/core/tile_graph.py](../../mega_triton_kernel/core/tile_graph.py) |
| Blade code generator | [core/code_generator.py](../core/code_generator.py) |
| Operation registry | [core/registry.py](../core/registry.py) |
| Runtime driver and scoreboard plan | [models_blade/driver.cpp](../models_blade/driver.cpp) |
| Callback context layout | [models_blade/include/cb_ctx.h](../models_blade/include/cb_ctx.h) |
| Fused and streaming tests | [test_kv_quant_sparse_flash_attention_blade.py](../test/ops/test_kv_quant_sparse_flash_attention_blade.py) |
| Mixed AIC/AIV A5 test | [test_kv_quant_sparse_flash_attention_cube_blade.py](../test/ops/test_kv_quant_sparse_flash_attention_cube_blade.py) |
| Fine-grained footprint tests | [test_kv_quant_sparse_attention_footprints.py](../test/ops/test_kv_quant_sparse_attention_footprints.py) |

### Four-Operation Path Through Blade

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

The TileGraph exposes work below the whole-operation level so Blade can reason about dependencies, parallelism, resource pressure, and AIC/AIV overlap. The fused paths register a single operation and use Vector/Cube synchronization inside each query tile.

### Historical Single-Stage AIV Algorithm

The original correctness reference assigned each tile to one batch, query,
and head. It decoded that mapping with `record_id = tileid // heads` and
`head_id = tileid % heads`. Its ABI used separate query, key, value, key
scale, value scale, sparse indices, sparse count, and output pointers.

It dequantized the selected INT8 K/V values and traversed the sparse row
three times to compute the maximum score, the softmax denominator,
and the probability-weighted output. Each pass recomputed scores
on Vector. The mixed implementation replaced this single-AIV entry point,
its host registration, and its head-row tiling policy.

### Four-Stage Mixed AIV/AIC Implementation

The mixed path exposes four operations so Blade can schedule Vector and Cube
work separately. The pseudocode below illustrates the dataflow across the
four tasks.

```text
Stage 0: prepare  (AIV) -> dequantized selected K and V
Stage 1: QK       (AIC) -> score matrix
Stage 2: softmax  (AIV) -> probability matrix
Stage 3: PV       (AIC) -> output
```

#### Prepare on AIV

[Prepare kernel](../kernels/kv_quant_sparse_flash_attention.py#L92)

```python
@triton.jit
def kv_quant_sparse_prepare_compute(ios, args, tileid, tilecnt):
    # Decode tile ownership.
    # Load the selected packed KV rows.
    # Apply per-group scales to the quantized latent values.
    # Store dense, query-dtype K/V intermediates.
```

This stage performs irregular gather, masking, scale application, and layout preparation. Those operations fit AIV better than AIC.

Scheduling opportunity: while AIC computes QK for tile `t`, AIV can prepare tile `t+1`, provided buffers and dependencies allow it.

#### QK Matrix Multiplication on AIC

[QK kernel](../kernels/kv_quant_sparse_flash_attention.py#L202)

```python
@triton.jit
def kv_quant_sparse_qk_cube_compute(ios, args, tileid, tilecnt):
    q = tl.load(...)
    k = tl.load(...)
    scores = tl.dot(q, tl.trans(k))
    tl.store(score_buffer + ..., scores, mask=...)
```

This is the first Cube stage. AIC is used because QK is a matrix multiplication rather than elementwise vector work.

#### Stable Softmax on AIV

[Softmax kernel](../kernels/kv_quant_sparse_flash_attention.py#L284)

```python
@triton.jit
def kv_quant_sparse_softmax_compute(ios, args, tileid, tilecnt):
    scores = tl.load(...) * attention_scale
    row_max = tl.max(scores, axis=0)
    numerator = tl.exp(scores - row_max)
    denominator = tl.sum(numerator, axis=0)
    probability = numerator / denominator
    tl.store(probability_buffer + ..., probability, mask=...)
```

Softmax contains reductions, exponentials, masking, and normalization, so it runs on AIV.

#### PV Matrix Multiplication on AIC

[PV kernel](../kernels/kv_quant_sparse_flash_attention.py#L693)

```python
@triton.jit
def kv_quant_sparse_pv_cube_compute(ios, args, tileid, tilecnt):
    probability = tl.load(...)
    value = tl.load(...)
    output = tl.dot(probability, value)
    tl.store(output_ptr + ..., output, mask=...)
```

This Cube stage performs `P @ V` and writes the final attention output.

#### Why Four Stages Help Scheduling

The split exposes heterogeneous resources and producer/consumer boundaries. A scheduler can overlap AIC and AIV work from different tiles. However, splitting also creates intermediate buffers and dependency bookkeeping. The best schedule must balance overlap and fusion against global-memory and scoreboard costs.

### Task Registration and Code Generation

Blade finds an implementation by operation type. Each registration binds an
`op_type` to a kernel, a code-generation function, a core type, and a tiling
specification. The prepare generator supplies the compiled latent and RoPE
block sizes, the data types, and the layout flags. The same module registers
QK, softmax, and PV. [Task registrations](../models_blade/tasks/kv_quant_sparse_flash_attention.py#L88) · [Prepare code generator](../models_blade/tasks/kv_quant_sparse_flash_attention.py#L38) · [OpSpec](../core/registry.py)

#### Generated Dispatch Loop

The generated Triton loop reads a task from the dispatch ring and decodes the
operation ID, tile ID, and tile count. It resolves the tensor addresses and
tiling arguments before dispatching the registered body. With pre-dispatch
enabled, the worker waits for the input data counters and publishes readiness
to downstream tasks when it completes. [Dispatch loop](../core/code_generator.py#L105) · [Dependency wait](../core/code_generator.py#L178) · [Completion](../core/code_generator.py#L192)

### ModelBuilder and the Four-Operation Graph

The public four-operation entry point is [make_kv_quant_sparse_flash_attention_cube](../models_blade/model_builder.py#L5149).

#### Validation

The builder checks tensor shapes, data types, contiguity, device, layout,
sparse mode, and scale. Each query sequence must use its full padded length.
[Input validation](../models_blade/model_builder.py#L5174)

#### Explicit Intermediate Tensors

The builder allocates `selected_k`, `selected_v`, `scores`, and
`probabilities` through its tensor allocator. The Graph and TileGraph use
these tensors to track stage dependencies. The intermediates are materialized
in GM. [Workspace allocation](../models_blade/model_builder.py#L5214)

#### Registering the Pipeline

The builder registers prepare, QK, softmax, and PV in that order and returns
the PV operation ID. Prepare and softmax run on AIV. QK and PV run on AIC.
[Builder registrations](../models_blade/model_builder.py#L5248) · [Task registrations](../models_blade/tasks/kv_quant_sparse_flash_attention.py#L88)

### Graph, OpGraph and TileGraph

These names describe different abstraction levels.

#### Graph: Tensor Producers and Consumers

The generic Graph looks up the producer of each input and records the new
operation as the producer of its outputs. Tensor identity uses the data
pointer and byte size. [Graph.new_node](../../mega_triton_kernel/core/graph.py#L154)

For the mixed path, shared intermediate tensor identities establish:

```text
prepare -> QK -> softmax -> PV
prepare -----------------> PV  (selected V)
```

#### OpGraph: Serialized Operation-Level ABI

OpGraph stores tensor descriptors and operation nodes. An OpNode records
its ID and type, input, output, and workspace tensor IDs, attributes such as
`tile_count`, and optional operation-level dependencies. The four stages
refer to shared intermediate tensor IDs. TileGraph carries the individual
tile dependency edges. The runtime receives packed tiling arguments and
kernel types separately. [OpNode and OpGraph](../../mega_triton_kernel/core/op_graph.py#L164) · [Runtime inputs](../models_blade/driver.cpp#L1699)

#### TileGraph: Operation Nodes Expanded into Tile Tasks

The TileGraph stores nodes and edges. These fields identify each tile and its
dependencies. [TileNode and TileEdge](../../mega_triton_kernel/core/tile_graph.py#L56)

```python
@dataclass
class TileNode:
    id: int
    op_id: int
    tile_id: int
    output_index: int

@dataclass
class TileEdge:
    src: int
    dst: int
    origin: EdgeOrigin = EdgeOrigin.Exact
```

ModelBuilder expands each operation into tile nodes at [model_builder.py](../models_blade/model_builder.py). It creates edges when a producer’s write footprint intersects a consumer’s read footprint.

The following pseudocode shows the footprint test.
[Tile edge construction](../models_blade/model_builder.py#L6201)

```python
for producer_tile in producer_tiles:
    write_regions = self._tile_footprint(producer, producer_tile, "write")
    for consumer_tile in consumer_tiles:
        read_regions = self._tile_footprint(consumer, consumer_tile, "read")
        if regions_overlap(write_regions, read_regions):
            add_edge(producer_tile, consumer_tile)
```

This is the main compiler-side mechanism for exposing legal concurrency.

### Tiling and Resource Estimation

Each stage has a `TilingSpec` in [models_blade/tiling/ops/kv_quant_sparse_flash_attention.py](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py). A spec supplies:

- a contract describing legal tiling dimensions;
- candidate generation and resolution;
- task count and block size;
- estimated UB/L1/workspace usage;
- read/write footprints for dependencies.

The selection path is called from `_register_op` through the generic tiling selector at [model_builder.py](../models_blade/model_builder.py).

Four-Operation Resource Summary

| Stage | Engine | Logical Tile | Primary Resources |
|---|---|---|---|
| Prepare | AIV | Batch, query, sparse-record block | Selected K/V staging |
| QK | AIC | Batch, query, head block, sparse block | Cube operands and score output |
| Softmax | AIV | Batch, query, head | Reduction temporaries and probability row |
| PV | AIC | Batch, query, head block, output panel | Probability and value operands and attention output |

These estimates describe the four-operation path. The fused schedules use their own per-query tiling and head-group geometry.

Resource estimates are essential scheduler constraints. A fusion or overlap plan is illegal if the combined live buffers exceed UB/L1/workspace capacity, even when its compute timeline looks attractive.

### Fine-Grained Sparse-Aware Dependency Footprints

#### Previous Conservative Behavior

The original single-stage specification assigned a whole-tensor footprint
to each tile. That can create false dependencies between tiles that access
separate batch/head records.

#### Mixed-Stage Footprints

The [tiling specifications](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py)
describe each task's region at its own granularity.

- Prepare owns a batch/query and a sparse-record block. Its staged outputs
  cover the corresponding K/V rows. Reads of the packed cache can be conservative
  when the cache-token addresses depend on sparse indices.
- QK owns a batch/query, a head block, and a sparse block. It reads its query
  and staged K region and writes the corresponding score slice.
- Softmax owns one batch/query/head row of scores and probabilities.
- PV owns a batch/query, a head block, and an output-feature panel. It reads
  the sparse probabilities and the matching staged V features.
- The fused schedules own one query token per task. The streaming spec treats
  its packed accumulator and denominator as a whole-tensor footprint.

Conceptually:

```python
def footprint(problem, tile_id, access):
    batch, query, head = decode_tile(tile_id)
    if access == "read":
        return regions_needed_by_this_batch_query_head
    return regions_written_by_this_batch_query_head
```

Expected Edges for the Four-Operation Graph

```text
prepare[batch, query, overlapping records] -> qk[batch, query, head block, sparse block]
qk[batch, query, overlapping heads and sparse blocks] -> softmax[batch, query, head]
softmax[batch, query, overlapping heads] -> pv[batch, query, head block, output panel]
prepare[batch, query, selected V records] -> pv[batch, query, head block, output panel]
```

These footprints let the scheduler keep independent tiles free of false dependencies.

#### What Was Tested

Host tests check the stage footprints, the sequence-length producer edge into
softmax, and task grouping for 2,048 sparse slots.
[Footprint tests](../test/ops/test_kv_quant_sparse_attention_footprints.py)

#### A5 Validation for Footprint Changes

The footprint change initially had host geometry and non-overlap tests.
A device validation of this scheduling change needs to check graph
serialization, numerical correctness, race-free execution, and overlap
relative to the cost of the scoreboard and callback.

### Runtime Dispatch and Scoreboard Metadata

The [driver](../models_blade/driver.cpp) uses the supplied TileGraph. The fallback constructs coarse, fully connected edges between dependent operations.

The callback plan builds predecessor and successor lists and records each
tile's number of prerequisites. The following pseudocode shows how the driver
builds the initial ready list. [Dependency tracking](../models_blade/driver.cpp#L1003)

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

The callback context includes the ready list, scheduler scoreboard, and
data-readiness counters. [CbCtxBase](../models_blade/include/cb_ctx.h#L48)

```cpp
const uint32_t *readyTiles{nullptr};
int32_t *scoreboard{nullptr};
int32_t *scoreboardProgress{nullptr};
int32_t *counters{nullptr};
```

The driver serializes this context and passes it to the device for launch.

#### Scoreboard Meaning

The scoreboard represents readiness/dependency state between tile tasks. A consumer must not observe an intermediate before its producer has completed it. Finer edges can increase concurrency, but they also increase metadata, update traffic, and scheduling work.

This creates a key trade-off:

```text
smaller tiles / finer dependencies
    -> more fusion and overlap opportunities
    -> more tasks, edges, scoreboard updates and AICPU overhead
```

### Four-Operation Tests and Development History

#### Mixed AIC/AIV A5 Test

The four-operation test is [test_kv_quant_sparse_flash_attention_cube_blade.py](../test/ops/test_kv_quant_sparse_flash_attention_cube_blade.py).

It:

1. creates the query tensor and packed KV records containing latent values, RoPE, and scales;
2. creates sparse indices and actual sequence lengths;
3. computes a trusted PyTorch reference;
4. asks ModelBuilder to construct the four-stage path;
5. verifies four operations are present;
6. requests mixed mode and checks the generated Cube calls and KV dtype;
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

#### Test Shape

The original decode fixture used these dimensions.

```python
B = 1
q_seq = 1
heads = 1
kv_capacity = 32
sparse_count = 16
```

This one-query decode fixture covers the original single-head baseline.

#### Reference Calculation

The tests use an independent PyTorch golden calculation. It gathers the selected KV positions, dequantizes them, performs QK, stable softmax, and PV independently of the Blade kernel.

#### Tolerance History

That original FP16 comparison used `rtol=0.005` and `atol=0.00005`. The absolute tolerance was changed from `2.5e-05` to `5e-05` after **1 of 512 values** differed by `2.86102294921875e-05`. No kernel formula or reference output was changed in that tolerance-only update.

The current four-operation test requires finite output and at least 99.5%
of values within the dtype-specific tolerance. For FP16 it uses
`rtol=0.005` and `atol=0.000025`.

#### Case 5: FP16 Query with HiFloat8 KV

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

##### Why Case 5 Also Required Task Grouping

The original case-5 schedule generated too many small staged tasks:

```text
per-stage tasks = (256, 128, 1, 4)
total tasks     = 389
result          = AICPU dispatch/scoreboard failure
```

Coarser Prepare and QK tasks processed more records per task and reduced
the total launch size.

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
control overhead. The later single-operation schedule reduces the AICPU and scoreboard pressure from launching four separate stages.

The staged case-5 A5 command is:

```bash
PYTHONPATH="$PWD/python:$PYTHONPATH" python3 -m \
triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_cube_blade \
--device 1 --case ascendc_5_fp16_hifloat8
```

### Scheduler-Design View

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

#### Recommended Compiler Structure

Use a combined top-down and bottom-up approach:

1. **Top-down constraints:** correctness dependencies, engine compatibility, UB/L1 capacity, supported layouts/dtypes, and legal fusion patterns.
2. **Bottom-up measurements:** measured stage duration, DMA bytes, scoreboard cost, queue delay, and AIC/AIV utilization from A5 traces.
3. **Candidate generation:** tile sizes, head grouping, clustering/fusion patterns, buffer placement, and pipeline depth.
4. **Fast analytical pruning:** reject illegal or clearly dominated candidates.
5. **Simulation/search:** estimate makespan with resource contention and dynamic sparse counts.
6. **Hardware calibration:** validate the best candidates and update the cost model.

#### Candidate Schedule Parameters

- tile size over batch/query/head/sparse blocks;
- number of heads grouped per tile;
- whether adjacent stages are clustered/fused;
- AIC/AIV core allocation;
- pipeline depth and double-buffer count;
- UB/L1 versus GM placement of intermediates;
- static versus runtime work assignment;
- granularity of scoreboard dependencies.

#### Why Static Plus Dynamic Scheduling Is Useful

Static compilation should decide legal structure and resource bounds. Runtime scheduling should adapt to values such as actual sparse counts, sequence lengths, or MoE-like imbalance. The compiler can emit a small set of safe schedule variants and let the runtime choose using observed metadata rather than searching an unlimited space online.

## Fused Triton Implementation

`ModelBuilder.make_kv_quant_sparse_flash_attention` registers one mixed
Vector/Cube operation with `B * S1` tasks. Its five inputs are packed KV,
sparse indices, query, actual KV lengths, and the block table. For `BSND`,
the builder supplies an unused placeholder when the caller omits the table.
`PA_BSND` translates logical tokens through the supplied table. The
attention result is the last output for both schedules.

The physical `SPARSE_COUNT` remains the row stride even when only a
prefix of a reused Top-K row participates. Both schedules apply the causal
or noncausal KV bound. The staged schedule always clips the negative
padding suffix. The streaming schedule clips it when `live_kv_only=True`.

| Schedule | Shared Outputs and Diagnostics | Private Outputs Before the Attention Result |
| --- | --- | --- |
| Staged | Selected K and V, unscaled FP32 QK scores, and query-dtype normalized probabilities in GM | Each 128-key chunk's FP32 maximum and exponential sum, rounded exponent weights, and the FP32 PV accumulator |
| Streaming | Selected K and V, score, and probability slots in the ABI. QK scores and PV weights stay on chip. | One FP32 GM allocation with aligned 512-value accumulator rows followed by the per-head denominator plane. Compact paths normalize in Vector UB. |

In the staged route, Vector prepares the rounded exponent weights at the
common row maximum for Cube PV. Vector divides the FP32 PV result by
the softmax denominator before the final output cast. The staged
registration protects the private workspaces and final output from memory
reuse across these phases. The streaming route preserves the same
arithmetic order. BF16 exponent and output casts use ties-away rounding.

Direct builder calls default to staged execution. `streaming=True` or
`live_kv_only=True` selects streaming. `direct_l1_kv` requires
`live_kv_only`, and `short_cube_kv` requires `direct_l1_kv`. The live-key
path expects valid Top-K entries followed by negative padding.

### Fused Tiling and Code Generation

Blade reserves 64 bytes per operation for tiling. Both fused schedules
pack the same 15 INT32 fields.

```text
B, S1, KV_CAPACITY, SPARSE_COUNT, TILE_RECORDS, RECORD_BLOCKS,
N1, HEAD_BLOCKS, SPARSE_BLOCKS, SPARSE_MODE, PV_HEAD_BLOCKS,
OUTPUT_BLOCKS, TILE_SPARSE, BLOCK_SIZE, MAX_BLOCKS
```

The [fused tiling specifications](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py)
provide fixed compiled blocks, accept compatible structured tiling pins, and
estimate resources for Cube and Vector. The [task code generator](../models_blade/tasks/kv_quant_sparse_flash_attention.py)
supplies these blocks, the scale, dtypes, layout, and streaming options.
The caller supplies `scale_value`. The streaming registration disables
automatic block synchronization injection to preserve the explicit
Vector/Cube handshake.

### Development of Shallow Fusion Through Global Memory

The original V0 gather assigned one task to each query and record block.
It wrote `selected_k[B,S1,SPARSE_COUNT,576]` and
`selected_v[B,S1,SPARSE_COUNT,512]` in the query dtype. The fused V0/C1
schedule gave each query its own mixed task. Two Vector workers
partitioned those record blocks and signaled event 0 after writing K/V.
Cube waited, wrote unscaled FP32 QK scores for the head/sparse blocks, and
signaled event 1. The V1 Vector workers split the heads, performed stable
scaled softmax over each row, and signaled event 2. C2 waited, computed
PV over head and output-feature tiles, and signaled event 3.

In this early ten-pointer ABI, V1 rounded the globally normalized
probabilities before C2 and C2 stored the final output. The current fused
ABI adds the workspaces above to support online softmax and post-PV
normalization. These paths have different rounding behavior.

The original fused tests checked exact gathered K/V, FP32 QK with
`rtol=atol=2e-4`, masked zeros, row sums, finite output, and output guards.
They covered multiple query tokens, tails, single and repeated selections,
64 heads, latent and RoPE contributions, causal rows, and empty rows.
The early V1 checks used `rtol=0.002, atol=2e-5` for FP16 and
`rtol=0.008, atol=5e-5` for BF16. The early end-to-end checks used
`rtol=0.005, atol=2e-4` for FP16 and `rtol=0.016, atol=0.001` for BF16.
Those are historical test settings. See the test for the tolerances and
precision cases in the current schedules.

### Fused Operator Validation

The [fused test](../test/ops/test_kv_quant_sparse_flash_attention_blade.py)
exercises the Blade registration and tiling contracts, CPU references, and
device execution. It uses the same entry point for the individual cases
and dtype combinations. `--dump-dir` retains the generated Blade source.

All outputs must be finite. For the numbered Ascend C and paged cases,
at least 99.5% of attention output elements must meet the dtype-specific
tolerance. The output tolerances are FP16 `rtol=0.005, atol=0.000025` and
BF16 `rtol=0.0078125, atol=0.0001`. The `pa_short_decode` case checks exact
equality. The streaming test verifies that the GM score and probability
buffers retain their initial sentinels.

```bash
# Host contract and CPU reference checks
PYTHONPATH=python python -m pytest -q python/triton_dist/mega_kernel_ascend/test/ops/test_kv_quant_sparse_flash_attention_blade.py
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --host-only
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --cpu-only

# A5 smoke test, supplied paged case, and case matrix
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case smoke --query-dtype fp16 --key-dtype int8
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case ascendc_7_fp16_fp8_pa_bsnd --query-dtype fp16 --key-dtype fp8
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case all --query-dtype all --key-dtype all

# Uniform weights with a sparse tail
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case tail --softmax-scale 0
```

## Current GLM 5.2 Streaming Path

In the GLM 5.2 test pipeline, `--td kv_quant_sparse_flash_attention` selects
the Triton-D backend for sparse attention. The GLM 5.2 adapter passes paged
KV (`PA_BSND`) and leaves `streaming` at its default of `None`. `ModelBuilder`
then automatically selects streaming for this route and enables live-key
bounds, direct L1 K/V handoff, and compact tiles.
[GLM 5.2 adapter](../models_blade/models/glm5_2/runtime_adapters.py#L378) · [Schedule selection](../models_blade/model_builder.py#L5318)

Standalone ModelBuilder calls can use the staged path described in the
[fused implementation section](#fused-triton-implementation).

The streaming kernel counts the valid sparse-index prefix within the
query's causal or noncausal KV bound. Cube and Vector use this live-key count
to select the same path.

| Live Keys per Query | Key Tile | Heads per Cube Group | PV Panel Width | Selected K/V | FP32 PV Accumulator and Denominator |
| --- | ---: | ---: | ---: | --- | --- |
| 0–16 | 16 | 64 | 512 | Direct L1 | Vector UB |
| 17–32 | 32 | 64 | 512 | Direct L1 | Vector UB |
| 33–64 | 64 | 64 | 256 | Direct L1 | Vector UB |
| 65–128 | 128 | [8 or 32](#four-heads-per-vector-worker-for-compact-128-key-tiles) | 128 | Direct L1 | Vector UB with up to 16 local heads, GM otherwise |
| More than 128 | 128 | 32 | 128 | Global memory | Global memory |

Streaming keeps QK scores and PV weights on chip in every path. With BF16
queries, Vector rounds the block-local exponentials with ties away from zero.
For the general 128-key path it then applies the block correction and casts the
result for Cube PV. After PV, Vector divides the FP32 result by the FP32
softmax sum and rounds the final output with ties away from zero.
[Sparse-attention kernel](../kernels/kv_quant_sparse_flash_attention.py)

The matched TP1 timings and exact validation are in
[A5 Streaming Decode After the BF16 Precision Fixes](#a5-streaming-decode-after-the-bf16-precision-fixes).

<br>

---


## Optimization History and A5 Results

### Early Milestones

The first optimizations to the [Blade implementation](https://gitcode.com/Ascend/Triton-distributed-ascend/pull/297)
produced a two-pass streaming prototype.

| Step | Optimization | What Changed |
| ---: | --- | --- |
| 0 | Reviewed implementation | A5 validation covered the supported four-operation cases and the shallow-fused paged KV case 7. |
| 1 | Shallow fusion | Brought Ascend C cases 0–5 and 7 into one mixed Vector/Cube operation. Aligning the case 1 inputs and Golden reference resolved its earlier mismatch. |
| 2 | Online softmax | Accumulated the running maximum and normalization sum across sparse blocks, with the mode-0 bound `min(actual_kv, sparse_count)`. Weights still went through GM. |
| 3 | QK query reuse | Used `BLOCK_N=128` and `TILE_SPARSE=128` to reuse one query fragment across all 128 sparse keys in case 7. |
| 4 | On-chip probability handoff | Moved weights from Vector UB to L1 for Cube PV, leaving the compatibility workspace untouched. Used rank-2 softmax state and scalar per-head reductions for A5 lowering. |
| 5 | On-chip QK scores | Used row-split Fixpipe to send a `32 × 128` QK tile as two `16 × 128` tiles to Vector UB, leaving the GM score workspace untouched. |
| 6 | Two-pass streaming | The first QK pass computed the final maximum and denominator. The second recomputed QK and sent weights through L1 for PV in four 128-column panels. This kept scores and weights on chip and avoided rescaling a live L0C accumulator. |

Test cases 0–5 and 7 passed on A5 at each step from shallow fusion through the
on-chip probability handoff. Steps 5 and 6 describe the prototype that
preceded the measured prefill experiments.

That prototype was the starting point for
[the four prefill stages](#original-prefill-optimization-plan),
which covered live-key preparation, direct L1 K/V handoff, short-row Cube
tiling, and short-row Vector softmax. The later
[BF16 precision and decode work](#a5-streaming-decode-after-the-bf16-precision-fixes)
changed the rounding and normalization order and added compact decode tiles.

### Historical A5 Prefill Experiments

The initial live-key and probability-reuse changes reduced the KV-Quant
Sparse FlashAttention (KVQSFA) span from **5.003 ms to 1.170 ms** in a
one-layer, eight-token GLM 5.2 prefill with tensor parallelism (TP) set to 1.
That was a **4.28× speedup** and a **76.6% reduction** in the operator span.
All 21 golden comparisons
passed. These captures and Stages 1–4 below record the original prefill
experiments before the later BF16 precision fixes. The early stages used
probabilities normalized before PV. The later decode schedule uses FP32
PV followed by normalization and the final cast.

#### Why the Previous Version Was Slow

The Top-K buffer had 2,048 slots per query. The saved tensor from this causal
prefill had 1 through 8 valid keys for the eight successive queries. The
original streaming loops ran all 16 sparse blocks of 128 slots for every query.
Softmax masked the padded positions after Cube had already computed scores.

The previous schedule ran two QK passes for each of the four 128-column PV
output slices. Pass 1 computed QK to derive the softmax maximum and denominator.
Pass 2 recomputed QK to produce normalized probabilities for PV. The same
head group and key block therefore went through QK eight times. The QK scores
and normalized probabilities are independent of the PV output columns.

#### Changes

##### Bound the Streaming Loops by the Live Key Count

The initial change gave Cube and Vector the same per-query
`effective_count`. The causal bound was
`actual_kv - q_seq + query_idx + 1` clamped to `[0, sparse_count]`.
The noncausal bound was `actual_kv` clamped to the same range.

- All four streaming sparse loops used `max(1, effective_count)` as their
  upper bound. Cube and Vector used `effective_count` to mask K/V loads,
  scores, and probabilities.
- The staged K/V buffers used the physical `sparse_count` as the row stride.
  V0 populated the caller-owned K/V workspaces.
- An empty row ran one fully masked block to produce a zero PV output and
  give both cores the same number of event handshakes.

##### Reuse a Single Probability Tile Across PV Output Slices

For up to 128 live keys, the initial kernel computed one QK tile per
32-head group and row-split it into the two Vector workers' Unified Buffers.
Each worker derived the normalization statistics for its 16 heads and used
the retained scores to produce one normalized probability tile.

Vector packed each tile in `zN` order and published it to L1. Cube read
the same pair of probability tiles for all four PV output slices and
released the L1 buffers after the final slice. Queries with more than 128
live keys used the two-pass schedule with the live-key bounds.

For that measured case, the 64 heads formed two Cube groups per query.
The following are source-level operation counts per query.

| Work | Before | After |
| --- | ---: | ---: |
| Sparse blocks traversed per pass | 16 | 1 |
| QK score tiles computed | 256 | 2 |
| PV dot tiles computed | 256 | 16 |
| Paired probability publications to Cube | 128 | 2 |

#### A5 Validation and Profiling

- The profiled GLM run on NPU 0 passed all 21 golden comparisons. The
  sparse-attention output and final logits both had maximum absolute error
  of `0.0`.
- The BF16/FP8 Blade `tail` case with 131 sparse slots passed and exercised
  the multi-block path. The `empty_causal` case passed and exercised
  zero-live-key rows.

| Profile Measurement | Before | After |
| --- | ---: | ---: |
| KVQSFA span | 5.003 ms | 1.170 ms |
| Full AI Core trace span | 8.023 ms | 4.144 ms |

The KVQSFA span runs from the earliest start to the latest end across the
eight query tiles. Each tile has one Cube span and two Vector
spans. These are elapsed times from one profiled capture per version and
include synchronization waits. [AICore profiling scope](aicore_profiling.md#measurement-scope-and-limits)

The runs used `PROFILE_FILTER_LEVEL=3` and `ENABLE_PROFILE_AICORE=ON`.
Each set of AI Core counters was converted with its launch metadata.
[Trace converter workflow](profile_trace_converter.md)

#### Original Prefill Optimization Plan

The plan started from the **1.170 ms** Triton-D result and used **17.2 µs**
from the Ascend C capture as the target for the eight-token prefill.
Ascend C prepared only the live keys and fed the same L1 tile to QK and PV.

| Stage | Change | What the Comparison Isolates |
| --- | --- | --- |
| 1. Live-only KV preparation | Gather, dequantize, and store only the valid Top-K prefix in the fused GLM route. Keep the physical workspace stride and GM handoff for this experiment. | Time spent preparing padded records. |
| 2. Direct L1 handoff | For queries that fit in one sparse tile, stage one dequantized latent tile in L1 for both QK and PV, with RoPE alongside it for QK. | Time spent writing and rereading selected K/V in GM. |
| 3. Short-row Cube tiling | Test a 16-key tile and wider QK reduction fragments independently. Use the profiles to evaluate a 64-head group and P reuse in L0A across PV slices. | Padded matrix dimensions, repeated operand loads, and Cube instruction overhead. |
| 4. Short-row Vector softmax | Load score rows directly, reduce over live lanes, and pack the Cube operand within the Vector stage. | Time spent on row extraction, reductions, and probability packing. |

The experiment plan called for repeated KVQSFA captures using the same A5
device, GLM case, and profiling settings. It called for recording individual
samples and their median and running jobs sequentially on the same device with
one build or test worker where configurable. The validation plan covered
all 21 GLM golden comparisons, empty and padded rows, and the 128/129-key boundary.
The plan also called for a longer prefix to exercise the multi-block route
and stage-level timing when the full mixed-task span left the bottleneck
unclear.

#### Stage 1 Result

The GLM adapter enabled `live_kv_only` for its private selected K/V
workspaces. This mode assumed a contiguous prefix of valid Top-K entries
followed by negative padding.
The kernel checked the last entry within the causal limit and searched
for the end of the valid prefix when that entry was negative.

V0, QK, and PV shared the resulting live count. V0 clipped both the number
of record blocks and the final block's record loop. Selected K/V passed
through their physical-stride GM workspaces. This reduced preparation from
16,384 slots to 36 live records for the eight-token case.

| Version | KVQSFA Samples | Median KVQSFA Span |
| --- | ---: | ---: |
| Before Stage 1 | 1,178.626 µs, 1,167.589 µs | 1,173.108 µs |
| Stage 1 | 64.601 µs, 65.715 µs | 65.158 µs |

Stage 1 was **18.0× faster**, with a **94.4% reduction** in the median
KVQSFA span. The full AI Core trace median fell from **4.187 ms to
3.062 ms**. All four profiled GLM runs passed all 21 golden comparisons.

##### Golden Comparison Criteria

Both Stage 1 reports recorded an absolute tolerance of `0.1` and a relative
tolerance of `0.02`. At those settings, each floating-point element had to
satisfy `abs(actual - golden) <= 0.1 + 0.02 * abs(golden)`. Integer values
had to match exactly. The harness also required matching shapes and dtypes
and rejected nonfinite values. [Comparison code](../test/models/compare_glm5_2_outputs.py)

Both Stage 1 runs recorded **zero mismatched elements** and
**`max_abs_error=0.0` for each of the 21 tensors**, including the
sparse-attention output and final logits.

The BF16/FP8 `live_prefix` test covered live counts 0, 1, 4, 127, 128,
and 129, including Top-K prefixes shorter than the causal limit. It
checked the live K/V values, padded-slot sentinels, output guards, and
attention output. The default-mode BF16/FP8 `tail` test checked the
existing full-workspace route.

#### Stage 2 Direct L1 Handoff

Stage 2 passed selected K/V directly from Vector to Cube for queries with
at most 128 live keys. Each Vector worker dequantized and packed its half
of the sparse rows in `zN` order. Cube used the same latent L1 allocation
for QK and PV and read a separate RoPE allocation for QK. The handoff waited
for both workers' UB-to-L1 copies. Rows with more than 128 live keys used
the Stage 1 GM workspace route. This build used 16-feature QK chunks
and 128-wide PV output slices.

The A5 compiler generated incorrect Cube offsets when a physical L1
subview was reshaped with `bl.to_tensor(..., target_shape=...)`. The
working version gave Cube logical feature-column subviews of the two
L1 allocations and used strided Vector copies to populate their physical
`zN` layout. It kept the direct and staged QK accumulators independent
through Fixpipe.

The BF16/FP8 `direct_l1` test on NPU 1 passed for 0, 1, 4, 127, 128, and
129 live keys. It verifies attention output, RoPE contribution, and buffer
guards. It also checks that the selected K/V GM slots remain untouched for
short rows and that only the live slots are written for the 129-key row.

##### Stage 2 Result

The GLM adapter enabled the direct path and supplied the selected K/V
workspaces for the fallback.

Both profiled Stage 2 runs and the Stage 1 comparisons used A5 NPU 0,
one GLM layer, eight prefill tokens, TP 1, `PROFILE_FILTER_LEVEL=3`, and
`ENABLE_PROFILE_AICORE=ON`. The jobs ran sequentially. The KVQSFA span
covers eight Cube and sixteen Vector tasks.

| Version | KVQSFA Samples | Median KVQSFA Span | Median Full AI Core Span |
| --- | ---: | ---: | ---: |
| Stage 1 | 64.601 µs, 65.715 µs | 65.158 µs | 3.062 ms |
| Stage 2 | 59.235 µs, 59.349 µs | 59.292 µs | 3.079 ms |

The median KVQSFA span fell by **5.866 µs (9.0%)**. Both Stage 2 captures
passed **all 21 GLM golden comparisons**, with zero mismatched elements and
`max_abs_error=0.0` for every tensor under the same comparison criteria
as Stage 1. The earlier NPU 1 run also passed all 21 comparisons exactly.

#### Stage 3 Short-Row Cube Tiling

Stage 3 introduced a 16-key tile for rows with up to 16 live keys. It
reduced the latent and RoPE L1 payload from 144 KiB to 18 KiB and reduced
the sparse dimension of QK, the score and probability tiles, and PV. Vector
dequantized each live record once and cleared its half of the packed tile.
This build used the 128-key direct L1 route for rows with 17 to 128 keys
and the GM fallback above 128.

Direct L1 QK switched to 128-feature latent reduction chunks and one
64-feature RoPE chunk. That reduced QK from 36 to five matmul calls per
head group. The staged GM path used 16-feature reduction chunks, and
Vector softmax used the Stage 2 recurrence.

For the 16-key tile, both Vector workers wrote their probability rows into
one L1 allocation. Cube used one PV matmul per 32-head group for all 512
output features. The A5 code lowered this to one probability load into L0A
per group. The earlier schedule used eight PV matmuls per group, one per
Vector worker and 128-feature output slice.

##### Stage 3 Measurements

All timed runs used A5 NPU 0 and the Stage 2 GLM profile settings, with
one layer, eight prefill tokens, and TP 1. The KVQSFA span covers
eight Cube and sixteen Vector tasks. The jobs ran sequentially.

| Variant | KVQSFA Span | Full AI Core Span |
| --- | ---: | ---: |
| Stage 2 median | 59.292 µs | 3.079 ms |
| Wider QK only | 54.463 µs | 3.067 ms |
| 16-key tiles only | 53.299 µs | 3.063 ms |
| 16-key tiles and wider QK | 45.281 µs | 3.044 ms |
| Combined with 64-head groups and full-width PV | 51.505 µs | 3.088 ms |
| Combined with 32-head groups and full-width PV, median | 42.782 µs | 3.049 ms |

The 64-head group used one fewer score handoff and PV matmul per
64-head query. It was slower in this experiment, where Vector workers
ran the per-head softmax over wider groups. The measured spans included
waits. The configuration selected for Stage 3 used the 32-head group
and full-width PV.
Its two KVQSFA samples were **42.672 µs** and **42.892 µs**, a median
improvement of **16.510 µs (27.8%)** over Stage 2.

Every profiled variant passed all 21 GLM golden comparisons, with zero
mismatched elements and `max_abs_error=0.0` for each tensor. The BF16/FP8
`short_cube` test passed with 65 heads and live counts 0, 1, 15, 16, 17,
and 129. It checks the RoPE contribution on the last head, output guards,
and selected K/V scratch sentinels, including the 129-key GM fallback.
The boundary test passed on NPU 0. The GLM adapter enabled the 16-key path
with `short_cube_kv=True`.

#### Stage 4 Short-Row Vector Softmax

In Stage 4, for rows with up to 16 live keys, each Vector worker read its
score rows directly from Fixpipe's UB buffer and applied the softmax scale
in FP32. It masked invalid keys and heads, subtracted the row maximum, and
normalized the exponentials before PV. Empty rows used a finite shift and
a denominator of one, giving zero probabilities. Each worker converted its
probabilities to the query dtype and copied them to its half of the shared
L1 tile. One 16-key fractal already matched the `zN` layout.

This replaced per-head extraction, the two passes over the short score
tile, and the running max and sum buffers on the short route. The 128-key
direct route and multi-block fallback used the earlier Vector recurrence.

The 65-head BF16/FP8 `short_cube` test covered empty and one-key rows,
15, 16, and 17 live keys, RoPE on the last head, and the 129-key GM
fallback. The `short_softmax` test used the same boundaries and
added live logits near ±128, a shifted score of −256, and a padded
lane that would dominate a negative row if it entered the reduction.

##### Stage 4 Measurements

The first comparison kept Stage 3's 32-head Cube geometry to measure
the softmax change by itself. With row-wise reductions, 64-head groups
reduced the number of QK and PV calls and Vector/Cube handoffs for the
model's 64 heads. Stage 4 selected that geometry for the 16-key path.

All Stage 4 captures used the same A5 NPU 0 profile settings as Stage 3,
with one GLM layer, eight prefill tokens, and TP 1. Jobs ran sequentially.
The Ascend C reference span also covers eight Cube and sixteen Vector tasks.

| Version | KVQSFA Samples | Median KVQSFA Span | Median Full AI Core Span |
| --- | ---: | ---: | ---: |
| Ascend C reference | 17.181 µs | 17.181 µs | 3.011 ms |
| Stage 3 | 42.672 µs, 42.892 µs | 42.782 µs | 3.049 ms |
| Stage 4, 32-head groups | 15.174 µs, 15.444 µs | 15.309 µs | 3.019 ms |
| Stage 4, 64-head groups | 13.550 µs, 13.476 µs | 13.513 µs | 3.022 ms |

The final Stage 4 configuration reduced the median operator span by
**68.4%** from Stage 3 and ran **21.3%** below the recorded Ascend C
operator span in this case. All four Stage 4 GLM captures passed all
21 golden comparisons, with zero mismatched elements and
`max_abs_error=0.0` for every tensor. The `short_cube` test passed with
32-head groups, and the `short_softmax` test passed with both geometries.

### A5 On-Chip PV Normalization for 128-Key Prefill Tiles

The direct-L1 streaming path uses compact PV normalization for queries with
65–128 live keys and at most 16 local query heads. Cube sends each FP32 PV
panel directly to the paired Vector UB buffers through row-split Fixpipe.
Vector keeps the FP32 softmax denominator in UB, divides each panel there,
and casts the final output to BF16 before storing it in GM.
Cube reuses the rounded weights in L1 across four 128-column panels. This
removes the GM workspace round trip for the FP32 numerator and denominator.
Rows with more than 128 live keys or more than 16 local heads continue to use
the general width-128 path when selected. [Runtime selection](../kernels/kv_quant_sparse_flash_attention.py#L2121) · [Cube-to-Vector PV handoff](../kernels/kv_quant_sparse_flash_attention.py#L1696)

### Balanced KV Preparation for Compact 128-Key Tiles

Splitting a 128-key tile at slot 64 would leave one Vector worker with
only one key when 65 keys are live. The per-key path splits the live
prefix at `ceil(live_keys / 2)`. The workers prepare 33 and 32 keys for
a 65-key prefix, or 60 each for a 120-key prefix. Both write each key to
its original L1 slot, preserving the order Cube reads.
[Grouped loads](#four-key-loads-for-sequential-paged-prefill) round the
split up to a multiple of four.

All slots below 64 hold live keys on this route. When padding is present,
worker 1 clears slots 64–127 before writing its live keys. Worker 0 skips the
clear and writes only slots below 64, so its writes stay disjoint from
worker 1's clear and writes. With 128 live keys, the two workers overwrite all
slots and skip clearing. Cube waits on the existing L1-ready event.
[Clear ownership](../kernels/kv_quant_sparse_flash_attention.py#L1916) · [Live-key split](../kernels/kv_quant_sparse_flash_attention.py#L1974) · [L1-ready signal](../kernels/kv_quant_sparse_flash_attention.py#L2253)

### Grouped Probability Copies for Compact 128-Key Tiles

After softmax, each Vector worker copies its packed weights from UB to L1.
For a 32-row Cube group, each worker writes 16 rows across eight 16-key
fractals. Two strided copies per worker cover all eight fractals, one
copy for each physical row position. Each worker writes 4,096 bytes of
BF16 weights to its own L1 addresses.
[Strided probability copies](../kernels/kv_quant_sparse_flash_attention.py#L1529)

### Four Heads per Vector Worker for Compact 128-Key Tiles

With eight local BF16 query heads, paged FP8 E4M3 KV and 65–128 live keys,
Cube uses eight logical rows for QK and PV. Row-split Fixpipe gives each
Vector worker four heads for softmax and normalization. The weights still
occupy a 16-row L1 fractal for alignment. Each worker publishes its four
rows across all eight key fractals in one strided copy. Other 128-key
tiles use 32 rows per Cube group.
[Tile selection](../kernels/kv_quant_sparse_flash_attention.py#L2126) · [Eight-head packing](../kernels/kv_quant_sparse_flash_attention.py#L1492)

### Four-Key Loads for Sequential Paged Prefill

For eight local BF16 query heads and paged E4M3 KV, the 32-, 64- and
compact 128-key tiles can prepare four consecutive keys together. This
covers 17–128 live keys. GLM's indexer produces a zero-based sequence for
fresh prefill below TopK. Each Vector worker checks that the entire live
prefix equals `0..live_keys-1` and fits on the first logical page. It
looks up that page in the batch's block table once. Reordered indices,
nonzero starts and cross-page rows retain per-key lookup.

Each group uses three strided loads for the FP8 latent, FP32 scales and
BF16 RoPE data. Vector applies each scale to 128 features in FP32, rounds
to BF16, and packs four keys per 16-feature slab for two UB-to-L1 copies.
For 32- and 64-key tiles, each worker owns half the slots. Compact
128-key tiles split at `4 * ceil(live_keys / 8)`, so worker 0 ends on a
four-key boundary at or below slot 64. Worker 1 owns the padded suffix.
The per-key loop handles up to three remaining keys. Cube sees the same
key order and waits on the same event.
[Four-key loads](../kernels/kv_quant_sparse_flash_attention.py#L1872) · [Eligibility and L1 copies](../kernels/kv_quant_sparse_flash_attention.py#L1980)

### Standalone TP8 Rank Measurements

The standalone test runs QSFA on **one A5/950 NPU**. It generates inputs
with the shapes and data types of one GLM 5.2 rank at TP=8. Each rank
sees all 120 prompt tokens and eight of the model's 64 query heads.
The test uses BF16 queries, paged FP8 E4M3 KV, 128 tokens per page,
`TopK=2048` and seed 7.
With no cached prefix, the causal mask gives successive queries 1 through
120 live keys. The last 56 queries exercise the compact 128-key path.

| Metric (µs) | Ascend C | TritonD | TritonD vs Ascend C |
| --- | ---: | ---: | ---: |
| Warmed replay | 411.61 | 407.88 | −0.9% |
| Operator span | 162.06 | 159.36 | −1.7% |
| Sum of 120 tile durations | 1,376.38 | 1,198.53 | −12.9% |
| Mean tile duration for 65–120 live keys | 12.11 | 9.04 | −25.4% |

TritonD spent **25.4% less time per tile** on average for the 56 longest
prefixes. Tiles overlap, so the time saved on individual tiles does not
translate directly into elapsed time. The two implementations had similar
operator spans. The observed ranges were 147.97–174.71 µs for TritonD and
151.95–170.50 µs for Ascend C.

- **Warmed replay** includes runtime overhead. Each of three runs used 10
  warmups and 100 NPU-event timings with profiling off. The table reports
  the median of the three run medians.
- **Profiled measurements** are medians of five captures per backend.
  Operator span runs from the first worker start to the last worker finish
  across all 120 tiles. Each tile duration uses the same rule for its one
  Cube and two Vector workers. The last row averages the 56 tile durations
  within each capture before taking the median.
- **Accuracy checks** compared each output with the CPU reference.
  Each backend passed all eight checks. The largest absolute error was
  `6.10352e-05` with `atol=0.001` and `rtol=0.016`.

The [two-NPU prefill test](#two-npu-prefill-without-decode-or-mtp) checks
model integration with 32 local heads. Measuring the eight-head path in
the full model requires a separate 78-layer run on eight NPUs with 120
prefill tokens, zero decode steps and zero MTP steps.

#### Running the Standalone Benchmark

From the repository root, use the A5 runtime environment configured for
GLM. Set `--device` to an available NPU.

```sh
export TRITON_DISABLE_FFTS=1
export TRITON_MEGAKERNEL=1
if [ -z "${MEGA_RUNTIME_HOME:-}" ] && [ -n "${MEGA_KERNEL_DIR:-}" ]; then
    export MEGA_RUNTIME_HOME="$MEGA_KERNEL_DIR"
fi

python3 -u -B -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_tp8 \
  --device 0 --tokens 120 --backend both --warmup 10 --iters 100
```

For [AI Core profiling](aicore_profiling.md), replace `--backend both`
with `--backend td --profile` or `--backend ascendc --profile`. Each
invocation captures a single launch. Export the events before the next
launch and convert them with the matching `profile_metadata.json`.

### A5 Streaming Decode After the BF16 Precision Fixes

#### BF16 Precision Baseline

The precision-corrected streaming path rounds the exponent weights to BF16
before Cube PV, then divides the FP32 accumulator by the FP32 softmax sum
before rounding the output to BF16. The first implementation of this order
used a global-memory workspace for the accumulator and softmax sum.
Both decode stages preserve that arithmetic order.

#### Decode Stage 1. On-Chip PV Normalization for Short Rows

For rows with up to 16 live keys, row-split Fixpipe sends the FP32 PV tile
directly from Cube to its two Vector workers. Vector keeps the softmax sums
in UB, divides the result there, and writes the final output. This removes
the global-memory accumulator write and reread. Mean prefill attention time
fell from 52.64 µs to 14.72 µs, and decode with 9–16 live keys fell from
49.83 µs to 12.02 µs.

#### Decode Stage 2. Compact 64-Key and 32-Key Tiles

The 64-key compact tile was measured first. The final direct-L1 path uses
32-key tiles for 17–32 live keys and 64-key tiles for 33–64 live keys.
Each compact tile uses a 64-head Cube group and row-wise softmax.
Vector packs the BF16 weights in L1 in `zN` order.
Cube sends the FP32 PV result to Vector UB for normalization, using one
512-column panel for the 32-key tile and two 256-column panels for the
64-key tile.

#### Matched A5 Measurements

The captures used one A5 NPU with CANN 9.1.1 and GLM 5.2 with randomly
initialized weights (seed 0). The workload used TP=1, 10 layers, 8 prefill
tokens, and 50 decode steps, with multi-token prediction (MTP) disabled.
Profiling used `PROFILE_FILTER_LEVEL=3` and `ENABLE_PROFILE_AICORE=ON`.
The Triton-D runs selected the streaming provider with
`--td kv_quant_sparse_flash_attention`. The GLM comparisons used
`--scope boundaries --atol 0 --rtol 0`.

Each attention invocation spans the earliest Cube or Vector worker start
to the latest worker finish for one layer and launch. The table gives the
mean of those spans in microseconds.

| Workload | Ascend C | BF16 Precision Baseline | Stage 1 On-Chip PV | Stage 2 Compact Tiles |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 18.99 | 52.64 | 14.72 | 15.51 |
| Decode, 9–16 live keys | 16.35 | 49.83 | 12.02 | 12.63 |
| Decode, 17–32 live keys | 16.80 | 88.38 | 88.81 | 16.42 |
| Decode, 33–58 live keys | 17.84 | 98.09 | 98.69 | 24.36 |
| All 50 decode steps | 17.27 | 87.26 | 81.66 | 19.94 |

The 64-key-only experiment averaged 20.96 µs across decode. Adding the
32-key tile brought the 17–32-key mean from 20.20 µs to 16.42 µs.
The final build reduced the all-decode mean by 75.6% relative to the
on-chip-PV build. The decode capture reached 58 live keys. Within that
workload, the 33–58-key range accounted for the remaining mean decode gap
to Ascend C.

The on-chip-PV and final compact-tile builds each passed 22,134 exact GLM
boundary comparisons on the profiled workload. Each also passed 483 exact
comparisons in a separate TP1 run with one layer, 8 prefill tokens, 2 decode
steps, and 2 MTP steps. The compact tiles matched the on-chip-PV build
exactly in paged BF16 tests at 32, 64, and 65 heads, including the 16/17,
32/33, 64/65, and 128/129-key boundaries. These measurements and
validation runs used TP1.

#### TP2 Operator Timings with MTP

This GLM 5.2 workload used two NPUs (TP=2), 20 layers, 8 prefill tokens,
50 decode steps, and `--mtp-steps 8`. The table reports mean KV-quant sparse
FlashAttention operator execution time.

| Implementation | Mean Operator Time (µs) |
| --- | ---: |
| Ascend C | 36.648 |
| Triton-D | 34.357 |

The Triton-D mean was 2.291 µs (6.25%) lower.

### Validation Policy

Validate each optimization on cases 0, 1, 2, 3, 4, 5, and 7.
Record the tested build with each result so later changes can be compared
under the same conditions.

Record the following for each measurement.

- device and software/container versions;
- case name and complete tensor configuration;
- warm-up and repeat counts;
- median and tail latency;
- speedup against a named baseline measured in the same environment;
- AIC/AIV utilization and GM traffic when profiling is available;
- correctness result and tolerance.

## End-to-End GLM 5.2 Performance

### Two-NPU Prefill Without Decode or MTP

The 20-layer GLM 5.2 test ran on two A5/950 NPUs with TP=2, zero decode
steps and zero MTP steps. Each rank had 32 query heads. In the 120-token
test, the final 56 queries used the general 128-key path. The
[standalone TP8 rank test](#standalone-tp8-rank-measurements) exercises
the eight-head specialization.

| Prefill tokens | Ascend C (ms) | TritonD (ms) | TritonD vs Ascend C |
| ---: | ---: | ---: | ---: |
| 50 | 35.941 | 36.100 | +0.44% |
| 120 | 72.688 | 74.328 | +2.26% |

For each prompt length, the two runs used the same checkpoint and inputs.
Only the QSFA backend changed. In `test_glm5_2_golden_pipeline.py`, use
`--td kv_quant_sparse_flash_attention` for TritonD or
`--op-backends '{"kv_quant_sparse_flash_attention":"ascendc"}'` for Ascend C.
All four runs matched the Golden final outputs exactly on both ranks
(`--scope final --atol 0 --rtol 0`).

Each value is the slower rank's NPU-event time for **full model prefill**
in the test pipeline. Each configuration had one measured replay after
preparation with profiling off. Small differences may reflect run-to-run
variation.

### Two NPUs with MTP

The recorded end-to-end run used two NPUs (TP=2), 20 layers, 8 prefill
tokens, 50 decode steps, and `--mtp-steps 8`. Cached decode TPOT is the
mean time per output token on decode cache hits.

| Metric | Ascend C | Triton-D |
| --- | ---: | ---: |
| Prefill latency | 10.28 ms | 10.43 ms |
| Cached decode TPOT | 9.30 ms | 9.15 ms |
| Mean decode latency | 20.78 ms | 21.97 ms |
| MTP phase latency | 13.05 ms | 11.98 ms |
| MTP sequence latency | 25.05 ms | 24.88 ms |
| Peak sampled NPU process memory per device | 60.069 GiB | 60.964 GiB |
| Peak PyTorch allocated NPU memory per rank | 57.439 GiB | 58.370 GiB |
| Peak CPU RSS per rank | 102.108 GiB | 102.283 GiB |

Prefill, cached decode TPOT, and MTP sequence latency were within 2%
of the Ascend C values. Triton-D's MTP phase latency was 8.2% lower,
and its mean decode latency was 5.7% higher.

### Eight NPUs Without MTP

A separate run used eight NPUs, 78 layers, 8 prefill tokens,
50 decode steps, and no MTP.

| Metric | Ascend C | Triton-D |
| --- | ---: | ---: |
| Time to first token (TTFT) | 233.41 ms | 227.89 ms |
| Cached decode TPOT | 233.47 ms | 236.92 ms |
| Mean decode latency | 479.92 ms | 491.22 ms |

All three Triton-D latency measurements were within 2.4% of Ascend C.

## Open Work

- Expand reference coverage across TND, variable sequence lengths, layouts,
  and hardware configurations. Extend HiFloat8 support beyond the two
  case-5 values before adding BF16/HiFloat8 case 6.
- Exercise partial blocks, repeated and invalid indices, empty and minimum
  rows, paged entries, and long sparse sequences independently. Record the
  dtype-specific tolerance and pass rate for each reference comparison.
- Validate footprint and scheduling changes on A5 with end-to-end numerical
  checks. Measure scoreboard and callback overhead, dependency races, and
  achieved AIC/AIV and DMA/compute overlap.
- Use the A5 measurements to calibrate the resource model and choose tile
  sizes, head grouping, buffer depth, and GM or on-chip placement. Explore
  static partitioning and fixed Vector/Cube pipelines for longer rows.

<br>

<hr>

<br>


# Background: How Triton-D QSFA Runs in GLM-5.2

**KV-Quant Sparse FlashAttention (QSFA)** lets a GLM-5.2 query attend to selected tokens. The indexer supplies their token positions. Vector gathers the selected records from the quantized KV cache. Cube computes the similarity scores and the weighted sum of values. Vector computes the softmax weights and writes the normalized result.

This guide follows the **streaming Triton-D path**. The same source file also contains staged implementations, which are explained where their math or memory traffic differs. The snippets are source excerpts with added reading comments. [Complete kernel source](../kernels/kv_quant_sparse_flash_attention.py)

## Why Seven Charts

A GLM forward pass, a runtime graph tile, and an inner key block are three different units of work. Following them separately makes it possible to see both the attention math and the performance changes.

| Chart | What to Look For |
|---|---|
| 1. Graph and runtime | Host graph construction, device-side scheduling, and the tensor-parallel boundary |
| 2. Live keys and block selection | How Top-K capacity, causal limits, and padding determine the work inside one query task |
| 3. Gather and dequantize KV | How a selected token position becomes a pair of Cube operands |
| 4. QK scores | How Cube builds the score matrix and sends it to two Vector workers |
| 5. Online softmax | How Vector finds a stable maximum, preserves rounding order, and prepares weights |
| 6. PV and final output | How Cube accumulates the weighted values and Vector normalizes and stores them |
| 7. Deep fusion and optimization map | Which buffers stay on chip, how signals protect them, and which fallbacks use global memory |

**Terms Used Throughout**

| Term | Meaning |
|---|---|
| Q, K, V | Query, key, and value. Q and K produce scores. The scores determine how much of each V to use. |
| Top-K | Up to K selected token positions per query, supplied by the indexer. The row can include negative padding. |
| Graph tile | One dispatchable task. The streaming QSFA graph has one tile per query position in a batch. |
| Key block | A group of 16, 32, 64, or 128 key slots processed inside one QSFA task. |
| Output panel | A slice of the 512 latent output columns. All panels for a head share the same attention weights. |
| AICPU | Device-side processor running the task scheduler. |
| Cube and Vector | AI Core workers that perform matrix multiplication and vector operations, respectively. One Cube and two Vector workers cooperate on a streaming query tile. |
| GM, L1, UB | Global device memory, on-chip memory used for Cube operands, and Vector's on-chip working buffer. |

### Source and Scope

ModelBuilder enables live-key clipping, direct L1 preparation, and compact tiles for the paged GLM Triton-D route. Standalone builder calls can select the staged path or explicitly request streaming. This is a code walkthrough. The linked A5 profiling and accuracy results are historical results recorded in the repository. [Builder path selection](../models_blade/model_builder.py#L5318) · [Streaming design and geometry](#current-glm-52-streaming-path) · [Recorded A5 measurements](#matched-a5-measurements)

## Outline of Sections

- [Chart 1 of 7 — From the GLM Graph to One NPU](#chart-1-of-7--from-the-glm-graph-to-one-npu)
- [Chart 2 of 7 — Live Keys and Block Width for Each Query](#chart-2-of-7--live-keys-and-block-width-for-each-query)
- [Chart 3 of 7 — From a Selected Token Position to K and V](#chart-3-of-7--from-a-selected-token-position-to-k-and-v)
- [Chart 4 of 7 — Cube Computes QK Scores](#chart-4-of-7--cube-computes-qk-scores)
- [Chart 5 of 7 — Vector Turns Raw Scores into Softmax Weights](#chart-5-of-7--vector-turns-raw-scores-into-softmax-weights)
- [Chart 6 of 7 — Cube Computes PV and Vector Writes the Output](#chart-6-of-7--cube-computes-pv-and-vector-writes-the-output)
- [Chart 7 of 7 — Deep Fusion, Buffers, and the Optimization Map](#chart-7-of-7--deep-fusion-buffers-and-the-optimization-map)

---

## Chart 1 of 7 — From the GLM Graph to One NPU

**The host describes the work. AICPU dispatches it. Cube and Vector execute it.** These are different parts of one model forward. The two panels show where the transition happens.

### 1A. Host Builds and Launches the Graph

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"padding": 20, "rankSpacing": 34}}}%%
flowchart TD
    A["Capture the GLM forward graph<br/>Record operations and the tensors they read and write"]
    B["Register streaming QSFA as a mixed operation<br/>Bind packed KV, Top-K, Q, sequence lengths, and block table"]
    C["Expand operations into dispatchable graph tiles<br/>Create B × S1 QSFA tiles, one per query position"]
    D["Connect each consumer to its producers<br/>QSFA needs its Q, updated KV, and Top-K data"]
    E["Prepare dependency tracking<br/>Count incoming edges, initialize data counters,<br/>and list tiles with zero prerequisites"]
    F["Submit the AI Core workers<br/>Launch the device-side AICPU scheduler"]
    A --> B --> C --> D --> E --> F
```

The Python forward pass creates the graph in capture mode. The model projects Q, updates the cache, and produces or reuses Top-K. The fourth input at the QSFA call is the list of selected token positions. GLM passes the same packed cache in the K and V argument positions.

```python
# Capture operations and tensor dependencies for this forward pass.
def _capture_forward(self, builder, input_ids, info, *, intermediate_tensors=None,
                     inputs_embeds=None, dump=False):
    with self.context.capture(builder, dump=dump):
        model = Glm52MegaModel(builder, self.args, run_attention=True)
        logits = model(info, input_ids, intermediate_tensors=intermediate_tensors,
                       inputs_embeds=inputs_embeds)
    return model, logits
```

Source · [runtime.py, lines 947–953](../models_blade/models/glm5_2/runtime.py#L947)

```python
# Prepare the packed KV cache and update the selected cache slots.
kv = self.kv_a_layernorm(kv_a, info.mla_sin_cache, info.mla_cos_cache,
                         info.k_cache[self.layer_id], info.slot_mapping)
# Some layers reuse Top-K from an earlier layer.
if force_reuse_topk or self.indexer is None:
    if prev_topk_indices is None:
        raise ValueError("attention top-k reuse has no preceding result")
    topk = prev_topk_indices
else:
    topk = self.indexer(info, hidden_state, q_a, q_scale, is_skip_topK=False)
# The attention kernel consumes [tokens, 1, topk].  The reference
# semantic boundary is [tokens, topk], so remove only the singleton
# ABI dimension in the recorded alias.
record(f"{self.prefix}.topk", topk.reshape(topk.shape[0], -1))
record(f"{self.prefix}.q", q)
# Pass the shared KV cache, selected positions, and sequence metadata to QSFA.
attn = self.builder.make_kv_quant_sparse_flash_attention(
    q, kv, kv, topk, info.block_tables, info.q_seq_len,
    info.kv_seq_len, self.args.qk_head_dim ** -0.5, 3, self.args.qk_rope_head_dim)
```

Source · [glm5_2_attention.py, lines 105–120](../models_blade/models/glm5_2/glm5_2_attention.py#L105)

ModelBuilder registers one mixed QSFA operation. Tiling expands it into tasks. The driver records incoming edges and builds the initial ready list. The driver code launches the scheduler from `libaicpu_manager.so`. [Streaming operator registration](../models_blade/model_builder.py#L5388) · [Runtime arguments and tile count](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L442) · [Initial ready list](../models_blade/driver.cpp#L1026) · [Data-readiness counters](../models_blade/driver.cpp#L1046) · [Scheduler library](../models_blade/driver.cpp#L653) · [Device launch](../models_blade/driver.cpp#L701)

```python
# Assign a graph-wide node ID to each scheduled tile of each operation.
for op_id in sorted(self._tiling):
    for tile_id in range(self._tiling[op_id].tilecnt):
        node_id[(op_id, tile_id)] = len(nodes)
        nodes.append(TileNode(id=len(nodes), op_id=op_id, tile_id=tile_id,
                              output_index=0))
if self._memory_policy == "planned":
    from .tile_optimizer import PlannedTileGraph
    bindings = []
    # Build dependency edges between producer and consumer tiles.
    edges = self._tile_edges(node_id, coarse_bindings=bindings)
    graph = PlannedTileGraph(nodes=nodes, edges=edges, coarse_bindings=tuple(bindings))
else:
    graph = TileGraph(nodes=nodes, edges=self._tile_edges(node_id))
```

Source · [model_builder.py, lines 6100–6111](../models_blade/model_builder.py#L6100)

```cpp
std::vector<std::vector<uint32_t>> tileToPostTiles(nodeCount);
std::vector<std::vector<uint32_t>> tileToPrevTiles(nodeCount);
// Count how many prerequisite edges each destination tile has.
storage.scoreboardBuf.assign(nodeCount, 0);
for (const auto &e : edges) {
    tileToPostTiles[e.src].push_back(e.dst);
    tileToPrevTiles[e.dst].push_back(e.src);
    storage.scoreboardBuf[e.dst] += 1;
}
```

Source · [driver.cpp, lines 1003–1010](../models_blade/driver.cpp#L1003)

### 1B. AICPU and AI Core Workers Execute the Graph on One NPU

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"padding": 20, "rankSpacing": 34}}}%%
flowchart TD
    A["AICPU dispatches producer tiles<br/>AI Cores produce Q, updated KV, and Top-K"]
    B["AI Core workers receive a QSFA task<br/>Read the operation ID, tile ID, and tile count"]
    C["If pre-dispatched, wait for the inputs<br/>The worker checks the graph data-readiness counters"]
    D["Two Vector workers prepare the selected KV<br/>Signal Cube when the input buffers are ready"]
    E["One Cube and two Vector workers compute attention<br/>Cube QK → Vector softmax → Cube PV"]
    F["Vector normalizes and stores the result<br/>Cube and Vector workers report completion"]
    G["GLM consumes this rank's result<br/>Value projection, quantization, and output projection"]
    A --> B --> C --> D --> E --> F --> G
```

The arrows follow the **data dependencies**. Pre-dispatch can deliver the task before its producers finish. Each generated worker waits for the data it needs and updates the downstream data counters when it completes. `tileid` is the query task's local ID within the operation, and `tilecnt` is the total task count for that operation. The intrakernel signals shown in Chart 7 coordinate workers inside this task. [Conditional pre-dispatch wait](../core/code_generator.py#L178) · [Completion and downstream publication](../core/code_generator.py#L192)

```python
if ring_idx != dmb_low:
    idx = ring_idx % TASK_RING_SIZE
    # Read the task that AICPU assigned to this worker.
    ring = lctx.fetch_task(idx)
    header = ring.get_dispatch_header()
    op_id = (header >> 48).to(tl.int32)
    ring_idx = ring_idx + 1

    if op_id == QUIT_OPCODE:
        running = False
    else:
        # Read the dispatch fields from the ring TaskEle; args come
        # from TaskEle.data (or the op's tiling region when data==0).
        # Read the current tile ID and total tile count from the packed header.
        tileid = ((header >> 32) & 0xFFFF).to(tl.int32)
        tilecnt = ((header >> 16) & 0xFFFF).to(tl.int32)
        dispatch_type = ring.get_dispatch_type()
```

Source · [code_generator.py, lines 105–119](../core/code_generator.py#L105)

At **TP=2**, each rank handles its assigned attention heads and executes its local QSFA tiles. After the downstream output projection, GLM uses all-reduce to sum contributions across ranks. At **TP=1**, the wrapper returns the local result directly. [TP head partition](../models_blade/models/glm5_2/glm5_2_attention.py#L65) · [All-reduce wrapper](../models_blade/models/glm5_2/communicator.py#L11)

```python
record(f"{self.prefix}.latent", attn)
# Project the results from latent features into the value space.
attn = self.builder.make_matmul_transpose(attn, self.w_vc)
record(f"{self.prefix}.value_projection", attn)
# Quantize the local attention result for the output projection.
attn, attn_scale = self.builder.make_dynamic_mx_quant(attn)
# Combine projected contributions across ranks when TP is greater than one.
return self.all_reduce(self.o_proj(attn, attn_scale)), topk
```

Source · [glm5_2_attention.py, lines 121–125](../models_blade/models/glm5_2/glm5_2_attention.py#L121)

---

## Chart 2 of 7 — Live Keys and Block Width for Each Query

The indexer supplies the selected token positions for a row with a fixed **Top-K capacity**. QSFA caps the number of usable slots by the sequence-length bound and trims any negative padding suffix. The remaining prefix gives the **live-key count**.

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"padding": 20, "rankSpacing": 34}}}%%
flowchart TD
    A["Start one query task<br/>Use tileid to locate its batch and query position"]
    B["Read Top-K capacity and actual KV length<br/>The indexer supplied the token positions"]
    C["Cap the usable slots by the sequence-length bound<br/>Causal mode counts the cached prefix and positions<br/>through this query, up to Top-K capacity"]
    D["Trim the negative padding suffix<br/>The remaining prefix gives effective_count"]
    E["Choose the smallest compiled key-block width<br/>0–16 → 16 · 17–32 → 32 · 33–64 → 64<br/>65 and above → 128"]
    F["Choose how to prepare K and V<br/>Use direct L1 when the live keys fit in one block<br/>Use a GM workspace for rows above 128 live keys"]
    G["Process blocks inside this query task<br/>Cube and Vector use the same live count and masks"]
    A --> B --> C --> D --> E --> F --> G
```

### Find the Count

With `q_seq` query positions per batch entry, `tileid // q_seq` finds the batch and `tileid % q_seq` finds the query's local position. Mode 3 uses `actual_kv - q_seq + query_index + 1` as the causal limit. Mode 0 uses `actual_kv`. The result is capped by the Top-K row width and floored at zero.

The live-key helper checks the last permitted slot. If it is negative, a binary search finds the start of the padding suffix. This assumes all valid token IDs precede the padding. The count determines how much work the workers do, while `sparse_count` remains the physical stride for rows of equal allocated width.

```python
# Interpret args as an array of 32-bit runtime tiling values.
arg_ptr = args.to(tl.uint64).to(tl.pointer_type(tl.int32))
# Load how many query positions belong to each batch entry.
q_seq = tl.load(arg_ptr + 1)
# Read the allocated Top-K row width. This is the stride between queries in sparse storage.
sparse_count = tl.load(arg_ptr + 3)
# Read the sparse attention mode. Mode 3 uses the causal query-position limit.
sparse_mode = tl.load(arg_ptr + 9)
# Interpret ios as an array of 64-bit tensor addresses.
pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
# Get the pointer to the actual KV length for every batch entry.
actual_kv_ptr = tl.load(pointers + 3).to(tl.pointer_type(tl.int32))
# Read how many KV positions are available for the batch entry owning this query.
actual_kv = tl.load(actual_kv_ptr + tileid // q_seq, mask=tileid < tilecnt, other=0)
# In causal mode, the query sees the cached prefix plus the current sequence through
# its own position. Then cap that count at the Top-K row capacity.
causal_count = actual_kv - q_seq + tileid % q_seq + 1
# Clamp the allowed key count between zero and the width of the Top-K row.
effective_count = tl.maximum(
    0, tl.minimum(sparse_count, tl.where(sparse_mode == 3, causal_count, actual_kv))
)
# The indexer supplies the selected IDs. This check shortens their usable prefix before
# Vector gathers records and before either core chooses its loop bounds.
if LIVE_KV_ONLY:
    # Get the INT32 pointer to the selected token positions.
    sparse_ptr = tl.load(pointers + 1).to(tl.pointer_type(tl.int32))
    # Shared by V0 and both sides of the streaming handshake.
    effective_count = _live_sparse_prefix_count(
        sparse_ptr + tileid * sparse_count, effective_count
    )
```

Source · [kv_quant_sparse_flash_attention.py, lines 2098–2114](../kernels/kv_quant_sparse_flash_attention.py#L2098)

```python
def _live_sparse_prefix_count(row_ptr, limit):
    """Clip a TopK row with a contiguous negative padding suffix."""
    # Check the end of the permitted prefix first. If it contains padding, binary-search
    # for the first negative ID. The caller has already applied the sequence-length limit.
    count = limit
    # An empty permitted prefix has no last entry to inspect.
    if limit > 0:
        # Fresh indexer output normally fills the causal prefix.
        if tl.load(row_ptr + limit - 1) < 0:
            # Start the search at the first Top-K slot.
            begin = 0
            # Initialize the upper end of the search from the permitted row length.
            end = limit - 1
            # The end is known to be padding. The search narrows the interval until begin is the
            # first padded slot, including the case where the first slot is already padding.
            while begin < end:
                # Probe the midpoint of the remaining search interval.
                middle = begin + (end - begin) // 2
                # Read the token ID at the midpoint to choose the next half of the interval.
                token = tl.load(row_ptr + middle)
                # A real token rules out padding at this slot and everything before it.
                begin = tl.where(token >= 0, middle + 1, begin)
                # A negative ID moves the upper search boundary to this slot.
                end = tl.where(token < 0, middle, end)
            # Use the first padded position as the count of live entries.
            count = begin
    # Return the live-key count used by the fused kernel.
    return count
```

Source · [kv_quant_sparse_flash_attention.py, lines 1854–1869](../kernels/kv_quant_sparse_flash_attention.py#L1854)

### Choose the Geometry and Memory Path

The GLM provider activates the live-key, direct-L1, and short-block options in ModelBuilder. The runtime selects the first eligible branch in the `if/elif` chain. A query with 20 live keys uses one 32-slot block and masks its 12 unused slots. A query with 150 live keys uses two 128-slot blocks inside its **one** graph tile.

| Live Keys | Key Slots per Block | Heads per Cube Group | PV Columns per Panel | Prepared K/V | FP32 PV and Denominator |
|---:|---:|---:|---:|---|---|
| 0–16 | 16 | 64 | 512 | L1 | Vector UB |
| 17–32 | 32 | 64 | 512 | L1 | Vector UB |
| 33–64 | 64 | 64 | 256 | L1 | Vector UB |
| 65–128 | 128 | [8 or 32](#four-heads-per-vector-worker-for-compact-128-key-tiles) | 128 | L1 | Vector UB with up to 16 local heads, GM otherwise |
| 129+ | 128 | 32 | 128 | GM | GM |

```python
# Start with all compact-width branches disabled until eligibility is computed.
use_short_tile = False
# The next flag will allow the 32-key variant if the live count fits.
use_32_key_tile = False
# This flag covers the 64-key variant.
use_64_key_tile = False
# Choose the smallest eligible compiled key width at runtime. Compact widths handle
# 16, 32, or 64 slots. The wider branches use 128 slots.
if SHORT_CUBE_KV:
    # The compact schedules require prepared K and V in L1.
    tl.static_assert(DIRECT_L1_KV)
    # Mark this block width as eligible if it holds every live key for the query.
    use_short_tile = effective_count <= 16
    # Mark this block width as eligible if it holds every live key for the query.
    use_32_key_tile = effective_count <= 32
    # Mark this block width as eligible if it holds every live key for the query.
    use_64_key_tile = effective_count <= 64
# Dispatch the 16-slot variant first. The wider branches follow this excerpt.
if use_short_tile:
    # Run the chosen key-width variant for this query's live keys.
    _run_streaming_sparse_attention(
        ios, args, arg_ptr, tileid, tilecnt, effective_count,
        BLOCK_D, BLOCK_ROPE, QUERY_DTYPE, KV_DTYPE, 64, 16,
        BLOCK_K, SOFTMAX_SCALE, 32, LATENT_DIM, 16,
        KV_IS_HIFLOAT8, KV_IS_PA, LIVE_KV_ONLY, DIRECT_L1_KV,
    )
```

Source · [kv_quant_sparse_flash_attention.py, lines 2116–2137](../kernels/kv_quant_sparse_flash_attention.py#L2116)

The inner block loop advances only over the needed slots and masks the tail. An empty row still goes through one fully masked block so the mixed-core events stay in step and the result is zero. Compact widths of 16, 32, and 64 keys use a 64-head Cube group. The compact 128-key route uses eight logical rows for eight BF16 heads with paged E4M3 KV and a 32-row group for the other supported head counts up to 16. The output panel width controls how much of the latent vector Cube handles at once. [GLM option defaults](../models_blade/model_builder.py#L5322) · [Default streaming tiling spec](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L493) · [Remaining width branches](../kernels/kv_quant_sparse_flash_attention.py#L2138) · [L1 eligibility](../kernels/kv_quant_sparse_flash_attention.py#L2235) · [Shared sparse loop bound](../kernels/kv_quant_sparse_flash_attention.py#L1447) · [Geometry and memory table](#current-glm-52-streaming-path)

---

## Chart 3 of 7 — From a Selected Token Position to K and V

The Top-K row contains token positions. Vector maps each live position to its packed KV record, converts the latent data to the query dtype, and prepares it where Cube can read it.

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"padding": 20, "rankSpacing": 34}}}%%
flowchart TD
    A["Split the live entries between two Vector workers<br/>Direct L1 gives each worker its own key slots"]
    B["Translate the selected token position<br/>Find logical page and offset within the page<br/>Use the block table to locate the physical page"]
    C["Read one 656-byte cache record<br/>512 quantized latent bytes, 64 RoPE values,<br/>and four FP32 scales"]
    D["Dequantize the latent values in Vector<br/>Multiply by one FP32 scale per 128 features<br/>Round to the query dtype"]
    E["Prepare Cube operands<br/>Direct path packs latent and RoPE into L1<br/>Fallback writes selected K and V to GM"]
    F["Signal that prepared KV is ready<br/>Cube waits on event 8 for L1 or event 0 for GM"]
    G["Reuse the prepared latent for both multiplies<br/>QK uses latent plus RoPE · PV uses latent"]
    A --> B --> C --> D --> E --> F --> G
```

### Follow a Token Through the Cache

The example below shows the per-key path. [Sequential paged prefill](#four-key-loads-for-sequential-paged-prefill) handles complete groups of four before this loop.

In paged KV (`PA_BSND`), `token // block_size` chooses the logical page and `token % block_size` chooses the slot in it. The table is indexed by batch and logical page. In contiguous KV (`BSND`), the record index is the batch offset plus the token position. Vector only visits live entries in its share of the direct-L1 block.

```python
# Choose this worker's live key range. Keep the fixed split for other direct-L1 paths.
if BALANCE_LIVE_KEYS:
    split = tl.cdiv(effective_count, 2)
    row_start = tl.where(worker == 0, 0, split)
    row_end = tl.where(worker == 0, split, effective_count)
else:
    row_end = tl.minimum(effective_count, row_start + HALF_ROWS)
# The block table resolves each selected position to a record in the paged cache.
for row in tl.range(row_start, row_end):
    # Read the logical token position from the selected slot in the Top-K row.
    token = tl.load(sparse_ptr + tileid * sparse_count + row)
    # Use the page-table route when the cache is paged.
    if KV_IS_PA:
        # Look up the physical page for the batch entry and logical token page.
        physical_block = tl.load(table + batch_idx * max_blocks + token // block_size)
        # Convert the token position into a packed-record index.
        record = physical_block.to(tl.int64) * block_size + token % block_size
    else:
        # For a contiguous cache, skip earlier batches and index the token directly.
        record = batch_idx.to(tl.int64) * kv_capacity + token
    # Dequantize the latent features and cast them to the dtype used by Cube's operands.
    latent = _dequant_quantized_latent(
        key_address, record, BLOCK_D, QUERY_DTYPE, KV_DTYPE, KV_IS_HIFLOAT8,
    ).to(QUERY_DTYPE)
    # Stage the dequantized values in groups of 16 features for the copy into Cube's zN layout.
    latent_ub = bl.to_buffer(
        latent.reshape(BLOCK_D // 16, 16), al.ascend_address_space.UB
    )
```

Source · [Live-key ranges and packed record lookup](../kernels/kv_quant_sparse_flash_attention.py#L1974)

### Read and Dequantize the Record

| Byte Range | Stored Data | Used By |
|---|---|---|
| 0–511 | 512 quantized latent values | K and V |
| 512–639 | 64 RoPE values in the query dtype | K |
| 640–655 | Four FP32 scales, one per 128 latent features | Latent dequantization |

The cache dtype determines how to interpret the encoded bytes. FP8 E4M3 and INT8 both occupy one byte. The GLM adapter can preserve FP8 storage as an INT8 byte view while carrying the real dtype in metadata. The kernel multiplies each latent value by its scale in FP32 and rounds to the query dtype before QK or PV. The RoPE values are read directly in the query dtype. [Packed-cache byte view](../models_blade/models/glm5_2/runtime_adapters.py#L367) · [Record constants](../kernels/kv_quant_sparse_flash_attention.py#L15) · [RoPE load and copy](../kernels/kv_quant_sparse_flash_attention.py#L1947) · [Numbered dtype coverage](#implementations-and-coverage)

```python
def _dequant_quantized_latent(
    key_address,
    record,
    BLOCK_D: tl.constexpr,
    QUERY_DTYPE: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    KV_IS_HIFLOAT8: tl.constexpr,
):
    """Load one packed quantized latent row and apply its FP32 scales."""
    # Create one feature offset for each quantized latent value in the record.
    dims = tl.arange(0, BLOCK_D)
    # The cache base is a byte address, so multiply the record index by its packed byte size.
    record_address = key_address + record.to(tl.uint64) * PACKED_K_DIM
    # Handle the limited HiFloat8 encoding used in the correctness fixtures.
    if KV_IS_HIFLOAT8:
        # The Ascend C correctness cases encode only HiFloat8 +1/-1 using
        # 0x08/0x88. Decode those bytes explicitly because Triton does not
        # currently expose a native HiFloat8 scalar type.
        quant_ptr = record_address.to(tl.pointer_type(tl.uint8))
        # Read the raw bytes so this branch can decode the HiFloat8 values explicitly.
        quant_bits = tl.load(quant_ptr + dims)
        # Convert the encoded quantized values into numbers used in the scale multiplication.
        quant = tl.where(
            quant_bits == 0x88,
            -1.0,
            tl.where(quant_bits == 0x08, 1.0, 0.0),
        )
    else:
        # The cache dtype determines how to decode each byte. Converting to FP32 lets the scale
        # multiplication happen at FP32 precision before rounding back to the query dtype.
        quant_ptr = record_address.to(tl.pointer_type(KV_DTYPE))
        # Convert the encoded quantized values into numbers used in the scale multiplication.
        quant = tl.load(quant_ptr + dims).to(tl.float32)
    # Locate the FP32 scales at the end of the packed record.
    scale_ptr = (record_address + SCALE_BYTE_OFFSET).to(
        tl.pointer_type(tl.float32)
    )
    # All 128 adjacent latent features in a group share the same FP32 scale.
    scale = tl.load(scale_ptr + dims // SCALE_GROUP)
    # The reference rounds each dequantized value to the query datatype
    # before using it in either QK or PV.
    # The last conversion widens the already rounded value. It retains the rounding.
    return (quant * scale).to(QUERY_DTYPE).to(tl.float32)
```

Source · [kv_quant_sparse_flash_attention.py, lines 57–88](../kernels/kv_quant_sparse_flash_attention.py#L57)

### Prepare and Hand Off the Operands

- **Direct L1.** Each worker gathers its live range and packs latent and RoPE into separate L1 tiles in the layout Cube expects. On the compact 128-key route, worker 1 clears the second 64 slots when padding is present. Other direct-L1 routes clear each worker’s own slots. Cube reads both tiles for QK and reuses the latent tile for PV.
- **GM fallback.** Workers alternate gather blocks. The live count clips the last block, while the full Top-K capacity still determines workspace strides. Vector writes the latent into both selected K and V and appends RoPE to selected K. Streaming still keeps QK scores and weights on chip.

The event identifies the memory path and tells Cube when it can read prepared data. This happens inside one query task. [L1 gather and packing](../kernels/kv_quant_sparse_flash_attention.py#L1892) · [GM output layout](../kernels/kv_quant_sparse_flash_attention.py#L172) · [KV preparation and ready signal](../kernels/kv_quant_sparse_flash_attention.py#L2253) · [QK uses both buffers](../kernels/kv_quant_sparse_flash_attention.py#L1229) · [PV reuses latent](../kernels/kv_quant_sparse_flash_attention.py#L1700)

```python
# On Cube, wait for the gather event matching the chosen storage path.
with al.scope(core_mode="cube"):
    # Use the on-chip KV tiles when the preceding gather selected the direct route.
    if use_l1:
        # Wait for Vector's prepared on-chip K/V in L1.
        al.sync_block_wait("vector", "cube", 8, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1)
    else:
        # Wait for Vector's prepared K/V workspace in GM.
        al.sync_block_wait("vector", "cube", 0)
```

Source · [kv_quant_sparse_flash_attention.py, lines 2273–2277](../kernels/kv_quant_sparse_flash_attention.py#L2273)

---

## Chart 4 of 7 — Cube Computes QK Scores

For one head and one selected key, the raw attention score is the dot product of their features. The kernel adds the contribution of the **512 latent features** and the **64 RoPE features** into one FP32 score. Vector applies the softmax scale after Cube publishes the scores.

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"padding": 20, "rankSpacing": 34}}}%%
flowchart TD
    A["Start QK for one query<br/>Loop over groups of attention heads and key blocks"]
    B["Wait until Vector releases its UB score buffer<br/>Event 4 gives Cube permission to write"]
    C["Load the matching slices of Q and K<br/>K is read from L1 or the prepared GM workspace<br/>Mask unused feature, head, or key lanes"]
    D["Cube computes Q × Kᵀ over the feature axis<br/>Accumulate latent and RoPE contributions in FP32"]
    E["Publish one score tile with head rows and key columns<br/>Fixpipe row-splits into two Vector UB buffers<br/>Event 5 tells Vector that the scores are ready"]
    F["Consume scores on chip<br/>Reuse the score block for a one-block row<br/>Replay QK during the weight pass for multi-block rows"]
    A --> B --> C --> D --> E --> F
```

### Read the Shape from the Matrix Multiply

For each key block, Q has shape **[heads in the Cube group, features]**, and K has shape **[key slots, features]**. Transposing K gives the result shape **[heads in the Cube group, key slots]**. A 64-head, 32-key compact block therefore produces a 64 × 32 score tile divided into two 32 × 32 halves. Masks cover a partial head group or a partial key block.

The direct-L1 route loops over feature slices and runs the latent and RoPE sections against the same accumulator. The GM route loads gathered K with both sections already in the same row. [L1 feature-slice multiply](../kernels/kv_quant_sparse_flash_attention.py#L1201) · [GM QK load and masks](../kernels/kv_quant_sparse_flash_attention.py#L1239) · [Cube head and key loops](../kernels/kv_quant_sparse_flash_attention.py#L1657)

```python
# Use one FP32 accumulator for the latent and RoPE contributions. The direct path reads
# separate L1 buffers. The GM fallback reads a K row that already contains both parts.
qk_accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
# Consume the latent and RoPE tiles prepared directly in L1.
if KV_ON_L1:
    # Add the latent feature contributions to the same FP32 score tile.
    qk_accumulator = _accumulate_streaming_l1_qk(
        query_ptr, query_linear, heads, qk_heads, qk_head_mask, latent_l1,
        qk_accumulator, 0, LATENT_DIM, BLOCK_N, 128,
    )
    # Add the RoPE feature contributions to the same FP32 score tile.
    qk_accumulator = _accumulate_streaming_l1_qk(
        query_ptr, query_linear, heads, qk_heads, qk_head_mask, rope_l1,
        qk_accumulator, LATENT_DIM, ROPE_DIM, BLOCK_N, 64,
    )
```

Source · [kv_quant_sparse_flash_attention.py, lines 1229–1238](../kernels/kv_quant_sparse_flash_attention.py#L1229)

### Send Scores Directly to Vector

Fixpipe moves the FP32 score tile from Cube to the Vector working buffers. `ROW_SPLIT` sends separate head rows to the two workers. Event 5 publishes the ready tile. The streaming path avoids a full global-memory score materialization. In the staged path, Cube writes FP32 scores to a GM workspace and the softmax stage reads them from there. [Scores-ready signal](../kernels/kv_quant_sparse_flash_attention.py#L1688) · [Staged score write](../kernels/kv_quant_sparse_flash_attention.py#L276)

```python
# Send half the head rows to each Vector worker's UB so it can run softmax on its own rows.
al.fixpipe(
    qk_accumulator,
    score_ub,
    dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT,
)
```

Source · [kv_quant_sparse_flash_attention.py, lines 1262–1266](../kernels/kv_quant_sparse_flash_attention.py#L1262)

### Keep a Block on Chip or Recompute It

When the live keys fit in one block, Vector can keep its scores on chip long enough to produce the weights once. Cube reuses those weights across output panels. For longer rows, the first QK pass finds the full-row maximum. The weight pass recomputes score blocks as needed, which trades some matrix multiplication work for keeping score storage on chip. The multi-block loop sits inside the PV output-panel loop. [Score-pass geometry](../kernels/kv_quant_sparse_flash_attention.py#L1450) · [One-block reuse](../kernels/kv_quant_sparse_flash_attention.py#L1570) · [Multi-block QK replay](../kernels/kv_quant_sparse_flash_attention.py#L1754)

---

## Chart 5 of 7 — Vector Turns Raw Scores into Softmax Weights

Softmax assigns more weight to keys with higher scores. For one attention head, Vector scales the QK scores, excludes padding, and subtracts a maximum before exponentiating. Each shifted exponential is at most `exp(0) = 1`.

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"padding": 20, "rankSpacing": 34}}}%%
flowchart TD
    A["Receive this worker's QK score rows in UB<br/>Scale scores and mask invalid keys"]
    B{"Compact or general path?"}
    C["Compact path, one key block<br/>Find each row maximum and sum exp(score − max)<br/>Retain the FP32 denominator in Vector"]
    D["Width 128, pass 1<br/>Find each block's maximum<br/>Merge maxima across live keys for each head"]
    E["Width 128, pass 2<br/>Reuse scores for one block or replay QK for many<br/>Shift every block to the same row maximum"]
    F["Accumulate the FP32 denominator<br/>Use unrounded exponentials for the sum"]
    G["Round the weights for Cube and pack in L1<br/>Keep the denominator for final normalization"]
    H["Cube consumes the L1 weights for PV<br/>Vector divides the FP32 PV result in Chart 6"]
    A --> B
    B -->|Compact, including eligible 128-key tiles| C
    B -->|General width 128| D
    D --> E --> F --> G --> H
    C --> G
```

### One Block

Cube supplies each worker's head rows. Vector sets invalid lanes to negative infinity. It subtracts the largest live score, sums the unrounded exponentials for the denominator, and casts the exponent weights for Cube. The empty-row guard uses a finite maximum so masked weights remain zero.

```python
# Compact path: one key block covers the query. Mask padding before taking the per-head
# maximum and sum, both of which reduce over key columns.
head_valid = (tileid < tilecnt) & local_head_mask[:, None]
# Create one offset per key slot in the selected block width.
key_lanes = tl.arange(0, BLOCK_N)
# Combine the head and key masks to identify the dot products that can contribute.
valid = head_valid & (key_lanes[None, :] < effective_count)
# Read the QK scores from Vector UB and apply the softmax scale.
scores = bl.to_tensor(score_ub, writable=False) * SOFTMAX_SCALE
# Use negative infinity for invalid scores so those keys contribute zero after
# exponentiation.
masked_scores = tl.where(valid, scores, -float("inf"))
# Keep the reduced key axis at length one so [heads, 1] broadcasts across all key columns.
row_max = tl.max(masked_scores, axis=1, keep_dims=True)
# Empty rows use a finite shift and produce all-zero weights.
row_max = tl.where(head_valid & (effective_count > 0), row_max, 0.0)
# Exponentiate the scores after subtracting the per-head maximum.
weights = tl.exp(masked_scores - row_max)
# Sum shifted exponentials over the key axis in FP32.
row_sum = tl.sum(weights, axis=1, keep_dims=True)
# Keep the denominator in FP32 and round the exponent weights before Cube multiplies by V.
pv_weights = _cast_pv_dtype(weights, QUERY_DTYPE)
```

Source · [kv_quant_sparse_flash_attention.py, lines 1472–1482](../kernels/kv_quant_sparse_flash_attention.py#L1472)

### Multiple Blocks and a Shared Maximum

A block computes a local maximum `m_block`. Pass 1 obtains a full-row maximum `m_row`. During pass 2, `exp(score - m_block)` is the block-local weight, and `exp(m_block - m_row)` shifts it to the full-row reference. For example, if `m_block = 2` and `m_row = 3`, the correction is `exp(-1)`.

```text
local_exp_i      = exp(scaled_score_i - m_block)
block_correction = exp(m_block - m_row)
denominator    += sum(local_exp_i) * block_correction
```

The **denominator** uses unrounded FP32 exponentials. The **Cube operand** rounds local exponentials to the query dtype, applies the block correction, then casts the corrected weights for PV. The denominator is calculated once for the first output panel because every panel uses the same set of scores. The general path also reuses the score block already in UB when the row has 65–128 live keys.

```python
# Read the QK scores from Vector UB and apply the softmax scale.
scores = bl.to_tensor(score_ub).to(tl.float32) * SOFTMAX_SCALE
# Set invalid scores to negative infinity so they give zero exponent weight.
scores = tl.where(valid, scores, -float("inf"))
# Read the full-row maximum found during the first pass.
final_max = bl.to_tensor(running_max_ub, writable=False)
# A single block already has the full row's maximum.
chunk_max = final_max
# For a multi-block row, find the current block's maximum.
if not single_sparse_block:
    # Reduce the scores across the keys to find a per-head maximum.
    chunk_max = _streaming_chunk_max(
        scores, head_lanes, PV_BLOCK_M
    )
# Pass 2: form exponentials relative to this block's maximum, then shift them to the
# full row's reference. exp(chunk_max - final_max) is the shift factor.
exp_scores = tl.exp(scores - chunk_max)
# Compute the factor that shifts a block's exponential weights to the full-
# row maximum.
correction = tl.exp(chunk_max - final_max)
# Round local exponentials before the cross-chunk scale.
rounded_exp = _cast_pv_dtype(exp_scores, QUERY_DTYPE).to(tl.float32)
# Prepare the rounded weight tile that Cube will multiply by V.
pv_weights = (rounded_exp * correction).to(QUERY_DTYPE)
# Compute the denominator only for the first PV output panel. Every panel uses the
# same keys and scores, so it will reuse the denominator saved in GM.
if output_block == 0:
    # Compute the FP32 normalization sum for the current head rows.
    denominator = _streaming_accumulate_denominator(
        exp_scores, correction,
        bl.to_tensor(running_sum_ub, writable=False),
        sparse_start, head_lanes, PV_BLOCK_M,
    )
    # The final key block completes the denominator. Save it once per head for the later Vector pass.
    if sparse_start + BLOCK_N >= sparse_limit:
        # Compute the flattened query/head row IDs for this Vector group.
        head_rows = query_linear * heads + local_heads[:, None]
        # Publish the completed FP32 denominator for the later normalization
        # step.
        tl.store(
            denominator_ptr + head_rows, denominator,
            mask=(tileid < tilecnt) & local_head_mask[:, None],
        )
```

Source · [kv_quant_sparse_flash_attention.py, lines 1584–1608](../kernels/kv_quant_sparse_flash_attention.py#L1584)

### Preserve the BF16 Rounding Order

The reference uses ties-away rounding for the BF16 exponent weights and final output. The helper recognizes finite FP32 values exactly at a BF16 midpoint, moves them one FP32 representable step away from zero, then uses the ordinary cast. Cube accumulates PV in FP32, and the final division happens before rounding the output. The staged route keeps chunk statistics and rounded weights in GM and applies the same order in its GLM fused path. [BF16 midpoint handling](../kernels/kv_quant_sparse_flash_attention.py#L25) · [Per-head FP32 denominator](../kernels/kv_quant_sparse_flash_attention.py#L1290) · [Staged online softmax](../kernels/kv_quant_sparse_flash_attention.py#L553) · [Staged final normalization](../kernels/kv_quant_sparse_flash_attention.py#L1024) · [L1 probability packing](../kernels/kv_quant_sparse_flash_attention.py#L1614)

```python
def _cast_pv_dtype(values, QUERY_DTYPE: tl.constexpr):
    # Apply the reference's BF16 midpoint rounding rule in this branch.
    if QUERY_DTYPE == tl.bfloat16:
        # AscendC uses CAST_ROUND for the exponent weights and the final PV
        # output. Move finite BF16 midpoints one FP32 ULP away from zero.
        # Reinterpret the FP32 bits to find values exactly halfway between two BF16 numbers.
        # For a finite midpoint, nudging the bits makes the ordinary cast round away from zero.
        bits = values.to(tl.uint32, bitcast=True)
        # BF16 keeps the high 16 bits of an FP32 value. A low half of 0x8000 marks an exact tie.
        # The finite check limits the adjustment to numeric values.
        midpoint = (bits & 0xFFFF) == 0x8000
        # Exclude infinity and NaN by checking the magnitude bits without the sign.
        finite = (bits & 0x7FFFFFFF) < 0x7F800000
        # Nudge only finite midpoint values one representable FP32 step farther from zero.
        bits = tl.where(midpoint & finite, bits + 1, bits)
        # Interpret the adjusted bits as FP32 again before the final dtype conversion.
        values = bits.to(tl.float32, bitcast=True)
    # Cast after the optional BF16 midpoint adjustment.
    return values.to(QUERY_DTYPE)
```

Source · [kv_quant_sparse_flash_attention.py, lines 25–34](../kernels/kv_quant_sparse_flash_attention.py#L25)

---

## Chart 6 of 7 — Cube Computes PV and Vector Writes the Output

PV is the weighted sum of the selected values. For one head, each selected token contributes its rounded weight times a 512-feature V vector. Cube calculates the numerator in FP32. Vector divides by the softmax denominator and rounds the result to the output dtype.

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"padding": 20, "rankSpacing": 34}}}%%
flowchart TD
    A["Vector publishes the rounded weights to L1<br/>Cube waits for event 7 before reading them"]
    B["Cube multiplies weights by a panel of V<br/>Reduce over live keys in FP32<br/>Repeat for the remaining latent columns"]
    C{"Where does the FP32 result go?"}
    D["Compact path<br/>Fixpipe sends the panel to Vector UB<br/>Event 5 publishes it with the same head split as QK"]
    E["General width-128 path<br/>Cube stores the numerator in GM<br/>Vector has saved the matching denominator in GM"]
    F["Vector waits on event 3 for the GM result<br/>Load numerator and denominator for each head"]
    G["Normalize and cast<br/>Divide by the FP32 denominator<br/>Use 1 as the divisor for an empty row"]
    H["Store the attention output in global memory<br/>GLM can consume the completed tensor"]
    A --> B --> C
    C -->|Compact, including eligible 128-key tiles| D
    C -->|General width 128| E
    D --> G
    E --> F --> G --> H
```

### Multiply Weights by V

The weights have shape **[heads, key slots]**. A V panel has shape **[key slots, output columns]**. Their product is **[heads, output columns]**. The key axis disappears in the sum. PV reads the **latent** data prepared in Chart 3.

In the compact widths, 16 and 32 keys use one 512-column panel, width 64 uses two 256-column panels, and compact width 128 uses four 128-column panels. Vector publishes the weights once for the head group, and Cube reuses them across panels. Cube releases the L1 weight buffer after the last panel has used it. [Compact PV and L1 weight reuse](../kernels/kv_quant_sparse_flash_attention.py#L1695)

```python
# Wait for the L1 weights before the first panel, then reuse them for the other panels.
# The output loop slices columns of V, so it does not change the weights for those keys.
if COMPACT_PV:
    # Perform this setup once for the first output panel of the head group.
    if output_block == 0:
        # Wait for Vector's published L1 weights.
        al.sync_block_wait(
            "vector", "cube", 7, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1
        )
    # Widths 16 and 32 take all 512 output columns at once. Width 64 uses two 256-column panels.
    if PV_BLOCK_N == LATENT_DIM:
        # Select which latent output columns Cube will multiply in this panel.
        v_panel = latent_l1
    else:
        # Select which latent output columns Cube will multiply in this panel.
        v_panel = bl.subview(
            latent_l1, [0, output_block * PV_BLOCK_N],
            [BLOCK_N, PV_BLOCK_N], [1, 1],
        )
    # Multiply this head group's weight tile by V to compute its panel contribution.
    accumulator = tl.dot(
        bl.to_tensor(probability_l1, writable=False),
        bl.to_tensor(v_panel, writable=False),
    )
    # Release the shared weight buffer after the final panel consumes it.
    if output_block == output_blocks - 1:
        # Signal Cube's release of the L1 weight buffer to Vector.
        al.sync_block_set(
            "cube", "vector", 6, al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3
        )
    # Before publishing another PV panel, wait for Vector to finish reading the previous panel.
    if output_block != 0:
        # Wait for Vector's release of the on-chip buffer for Cube to write again.
        al.sync_block_wait(
            "vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX
        )
    # Return the FP32 panel to Vector UB with the same head split as QK.
    al.fixpipe(
        accumulator, pv_ub,
        dual_dst_mode=al.FixpipeDualDstMode.ROW_SPLIT,
    )
    # Signal that the compact PV panel is ready for Vector.
    al.sync_block_set(
        "cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V
    )
```

Source · [kv_quant_sparse_flash_attention.py, lines 1695–1725](../kernels/kv_quant_sparse_flash_attention.py#L1695)

### Store the Result for the Two Output Paths

- **Compact widths.** Cube row-splits the FP32 result into the two Vector UB buffers. Vector divides within UB and writes the final output. This removes the intermediate GM write and reread for the numerator and denominator.
- **General width 128.** Cube stores FP32 output panels in GM. That workspace starts with the numerator rows and then holds one denominator per query/head. A 65–128-live-key row can still read selected KV from L1. Longer rows read selected V from GM, accumulating across all key blocks before storing the numerator.

```python
# Vector can normalize one PV output panel at a time. Every panel for the same head uses
# the same denominator. A zero-weight row stays zero when divided by 1.
safe_sum = tl.where(row_sum > 0.0, row_sum, 1.0)
# Compute the flattened query/head row IDs for this Vector group.
head_rows = query_linear * heads + local_heads[:, None]
# Visit the output feature panels that this phase needs.
for output_block in tl.range(0, output_blocks):
    # Wait for Cube to publish this compact PV panel.
    al.sync_block_wait(
        "cube", "vector", 5, al.PIPE.PIPE_FIX, al.PIPE.PIPE_V
    )
    # Event 5 now refers to a PV panel. Earlier in this head group it referred to QK scores.
    pv = bl.to_tensor(pv_ub, writable=False)
    # Divide the FP32 PV panel by the per-head denominator, then round for the
    # output.
    output = _cast_pv_dtype(pv / safe_sum, QUERY_DTYPE)
    # Select the global output positions for the current panel.
    output_offsets = output_block * PV_BLOCK_N + tl.arange(0, PV_BLOCK_N)
    # Write the normalized and rounded result for the valid output rows.
    tl.store(
        output_ptr + head_rows * LATENT_DIM + output_offsets[None, :],
        output, mask=head_valid,
    )
    # Release UB for the next PV panel or the next group's QK.
    al.sync_block_set(
        "vector", "cube", 4, al.PIPE.PIPE_V, al.PIPE.PIPE_FIX
    )
```

Source · [kv_quant_sparse_flash_attention.py, lines 1520–1536](../kernels/kv_quant_sparse_flash_attention.py#L1520)

```python
# Interpret ios as an array of 64-bit tensor addresses.
pointers = ios.to(tl.uint64).to(tl.pointer_type(tl.int64))
# Get the FP32 workspace holding the weighted sum before final normalization.
accumulator_ptr = tl.load(pointers + PV_WORKSPACE_INDEX).to(
    tl.pointer_type(tl.float32)
)
# Read the number of attention heads handled by this rank.
heads = tl.load(arg_ptr + 6)
# Multiply batch size by query length to find the number of query rows.
query_count = tl.load(arg_ptr).to(tl.int64) * tl.load(arg_ptr + 1)
# The GM workspace stores all FP32 PV rows first, followed by one denominator per head row.
denominator_ptr = accumulator_ptr + query_count * heads * LATENT_DIM
# Get the pointer to the output buffer in the dtype required by this stage.
output_ptr = tl.load(pointers + OUTPUT_INDEX).to(tl.pointer_type(QUERY_DTYPE))
# Split heads between the Vector workers. Each uses the same denominator for all
# 128-column slices of that head's output and casts after dividing.
for head in tl.range(al.sub_vec_id(), heads, 2):
    # Flatten the query and head so the numerator and denominator use the same row ID.
    head_row = tileid * heads + head
    # Read the denominator saved for this query and head.
    denominator = tl.load(denominator_ptr + head_row, mask=tileid < tilecnt, other=0.0)
    # Reuse the softmax denominator published by Vector. The accumulator already contains
    # Cube's weighted sum across all relevant key blocks.
    safe_sum = tl.where(denominator > 0.0, denominator, 1.0)
    # Normalize and store one 128-column slice at a time.
    for output_start in tl.static_range(0, LATENT_DIM, 128):
        # Map this head and feature slice to flat workspace offsets.
        offsets = head_row * LATENT_DIM + output_start + tl.arange(0, 128)
        # Read this slice of the unnormalized FP32 weighted sum.
        values = tl.load(accumulator_ptr + offsets, mask=tileid < tilecnt, other=0.0)
        # Write the normalized and rounded result for the valid output rows.
        tl.store(
            output_ptr + offsets, _cast_pv_dtype(values / safe_sum, QUERY_DTYPE),
            mask=tileid < tilecnt,
        )
```

Source · [kv_quant_sparse_flash_attention.py, lines 2182–2200](../kernels/kv_quant_sparse_flash_attention.py#L2182)

For the general width-128 path, the wrapper waits for Cube's event 3 before running final Vector normalization. The output cast follows the division. For BF16, the helper rounds finite ties away from zero. [Single-block width-128 PV](../kernels/kv_quant_sparse_flash_attention.py#L1726) · [Multi-block PV accumulation](../kernels/kv_quant_sparse_flash_attention.py#L1747) · [FP32 numerator stores](../kernels/kv_quant_sparse_flash_attention.py#L1309) · [Event 3 and final normalization](../kernels/kv_quant_sparse_flash_attention.py#L2292) · [Output rounding helper](../kernels/kv_quant_sparse_flash_attention.py#L25)

---

## Chart 7 of 7 — Deep Fusion, Buffers, and the Optimization Map

In the streaming kernel, **deep fusion keeps QK scores and PV weights on chip across the Cube–Vector handoffs**. The staged fused route uses GM to exchange those intermediates within one mixed task. Direct L1 bypasses the GM buffers for prepared K/V when the live keys fit in one block. Compact PV keeps the FP32 numerator and denominator on chip. The shared operator interface reserves GM buffers for the general path.

### Where the Data Moves

```mermaid
%%{init: {"themeVariables": {"fontSize": "17px"}, "flowchart": {"padding": 20, "rankSpacing": 34}}}%%
flowchart TD
    A["GM inputs<br/>Packed KV cache, Top-K, query, and sequence metadata"]
    B["Vector prepares selected KV<br/>Use L1 when the live keys fit<br/>Use selected-K/V GM workspace for longer rows"]
    C["Cube computes QK<br/>Fixpipe moves the score rows directly to Vector UB"]
    D["Vector scales, masks, and computes softmax state<br/>Pack rounded weights in L1 for Cube"]
    E["Cube computes PV<br/>Reuse a single block's weights across output panels<br/>Replay QK for multi-block rows as needed"]
    F{"Where is the FP32 PV result normalized?"}
    G["Compact path<br/>Cube publishes FP32 PV panels to Vector UB<br/>Vector divides and casts there"]
    H["General width 128<br/>GM holds the FP32 numerator and denominator<br/>Vector waits, reloads, divides, and casts"]
    I["GM output<br/>Write the final attention tensor for GLM"]
    A --> B --> C --> D --> E --> F
    F -->|Compact| G --> I
    F -->|General width 128| H --> I
```

### Which Signal Protects Which Buffer

These events belong to the Cube and Vector workers running **one query task**. The runtime's dependency counters from Chart 1 handle communication between graph tasks.

| Event | Direction | Meaning in This Kernel |
|---:|---|---|
| 0 | Vector → Cube | Prepared K/V in GM can be read. Also used by the staged fused gather. |
| 8 | Vector → Cube | The direct-L1 KV copies are ready. |
| 4 | Vector → Cube | Vector has released the UB handoff so Cube can publish the next tile or panel. |
| 5 | Cube → Vector | A QK score tile is ready, or a compact FP32 PV panel is ready during the output phase. |
| 6 | Cube → Vector | The L1 weight buffer is available for Vector to write again. |
| 7 | Vector → Cube | The rounded, packed weights in L1 are ready to read. |
| 3 | Cube → Vector | The general width-128 FP32 PV result is ready in GM for final normalization. Also used for staged PV completion. |

Vector and Cube drain the final buffer-release events before reusing event IDs for later work. The streaming task opts out of automatically injected block sync to preserve the explicit protocol. [Events 4–7](../kernels/kv_quant_sparse_flash_attention.py#L1454) · [Vector's final weight-buffer wait](../kernels/kv_quant_sparse_flash_attention.py#L1648) · [Cube's final UB-release wait](../kernels/kv_quant_sparse_flash_attention.py#L1802) · [Preparation events](../kernels/kv_quant_sparse_flash_attention.py#L2246) · [Final normalization event](../kernels/kv_quant_sparse_flash_attention.py#L2292) · [Streaming task registration](../models_blade/tasks/kv_quant_sparse_flash_attention.py#L168)

```python
# Pack the weight tile in the Cube L1 operand's zN order.
pv_weights = (
    pv_weights.reshape(
        PV_BLOCK_M // 16, 16, PV_BLOCK_K // 16, 16
    )
    .trans(2, 0, 1, 3)
    .reshape(PV_BLOCK_M, PV_BLOCK_K)
)
# Signal Vector's release of the on-chip buffer for Cube to write again.
al.sync_block_set(
    "vector", "cube", 4,
    al.PIPE.PIPE_V, al.PIPE.PIPE_FIX,
)
# Wait for Cube's last read of the previous L1 weights before reusing that storage.
al.sync_block_wait(
    "cube", "vector", 6,
    al.PIPE.PIPE_MTE1, al.PIPE.PIPE_MTE3,
)
# Each worker writes its own weight buffer. This branch is for worker 0.
if al.sub_vec_id() == 0:
    # Copy this worker's weights from Vector UB to an L1 operand that Cube
    # can read.
    al.copy(
        bl.to_buffer(
            pv_weights, al.ascend_address_space.UB
        ),
        probability_l1_0,
    )
else:
    # Copy this worker's weights from Vector UB to an L1 operand that Cube
    # can read.
    al.copy(
        bl.to_buffer(
            pv_weights, al.ascend_address_space.UB
        ),
        probability_l1_1,
    )
# Signal readiness for Vector's published L1 weights.
al.sync_block_set(
    "vector", "cube", 7,
    al.PIPE.PIPE_MTE3, al.PIPE.PIPE_MTE1,
)
```

Source · [kv_quant_sparse_flash_attention.py, lines 1614–1647](../kernels/kv_quant_sparse_flash_attention.py#L1614)

### Optimization Map

| Optimization | What Changed in the Kernel | Scope and Trade-Off |
|---|---|---|
| Four stages into a shallow fused task | Vector prepare, Cube QK, Vector softmax, and Cube PV use one mixed query task and explicit events. | GM carries the stage intermediates. This is the staged fused route. [Staged fused entry](../kernels/kv_quant_sparse_flash_attention.py#L1090) |
| Stable blockwise softmax | Keep maxima and sums per head and merge blocks with a common exponent reference. | Preserves the arithmetic across variable numbers of live keys. The staged implementation keeps statistics in GM. [Staged online softmax](../kernels/kv_quant_sparse_flash_attention.py#L553) · [Streaming passes](../kernels/kv_quant_sparse_flash_attention.py#L1537) |
| Reuse Q across a block of keys | A Q fragment is multiplied against a group of keys together. The earlier 128-key geometry increased the number of keys served by one query fragment. | The compact path now selects a smaller key width when it reduces padding. [Feature-slice QK](../kernels/kv_quant_sparse_flash_attention.py#L1201) · [Historical sequence](#early-milestones) |
| Keep the score handoff in UB | Row-split Fixpipe moves scores from Cube directly to two Vector workers. | The score workspace remains in the calling interface. Streaming reads its scores from UB. [QK Fixpipe](../kernels/kv_quant_sparse_flash_attention.py#L1262) |
| Keep the weight handoff in L1 | Vector packs rounded weights in the Cube operand layout and publishes them with event 7. | The probability buffer remains in the interface. Streaming publishes weights through L1. [Compact weight packing](../kernels/kv_quant_sparse_flash_attention.py#L1484) · [Width-128 weight packing](../kernels/kv_quant_sparse_flash_attention.py#L1614) |
| Stream or replay QK | A long row computes its maximum over score blocks, then replays QK blocks as PV consumes them. | Trades recomputation for a bounded on-chip score buffer. Output panels can repeat this work for multi-block rows. [Score pass](../kernels/kv_quant_sparse_flash_attention.py#L1666) · [Replay and PV](../kernels/kv_quant_sparse_flash_attention.py#L1754) |
| Bound gather and compute by live keys | Use the causal limit and the valid Top-K prefix to limit record blocks and attention loops. | The physical row stride still uses Top-K capacity. Padding in the last block is masked. [Live-key limit](../kernels/kv_quant_sparse_flash_attention.py#L2098) · [Live record-block bound](../kernels/kv_quant_sparse_flash_attention.py#L2260) |
| Direct-L1 K/V handoff and reuse | Vector dequantizes and packs latent plus RoPE into L1. Cube reuses latent as V. | Active when the live keys fit in one block. Longer rows prepare K/V in GM. [L1 gather](../kernels/kv_quant_sparse_flash_attention.py#L1892) · [Direct-path condition](../kernels/kv_quant_sparse_flash_attention.py#L2235) |
| Balance compact 128-key KV preparation | Divide the live prefix between Vector workers and clear the second half only when padding exists. | Keeps each selected record in its original L1 slot and reuses the existing ready event. [Balanced KV preparation](#balanced-kv-preparation-for-compact-128-key-tiles) |
| Group sequential paged KV loads | Verify the live prefix, resolve one page and prepare four keys per iteration. | Uses two UB-to-L1 copies for each group and retains per-key lookup for irregular indices. [Four-key loads](#four-key-loads-for-sequential-paged-prefill) |
| Wider feature chunks for direct-L1 QK | Process latent features in 128-feature chunks and RoPE in one 64-feature chunk. | Uses the L1 layout to reduce the number of dot operations needed across 576 features. [Direct QK geometry](../kernels/kv_quant_sparse_flash_attention.py#L1229) · [Historical QK measurement context](#stage-3-short-row-cube-tiling) |
| Compact 16-, 32-, and 64-key tiles | Choose a smaller width at runtime. The compact geometry uses 64 heads per Cube group and wider PV output panels. | Less padded math and smaller KV buffers for short rows. [Runtime width selection](../kernels/kv_quant_sparse_flash_attention.py#L2116) |
| Short-row Vector softmax | Reduce the compact score rows directly in UB. A 16-key tile can copy one already ordered key group to L1. | Avoids the multi-block max/sum machinery on compact rows. [Compact weights](../kernels/kv_quant_sparse_flash_attention.py#L1468) · [Compact packing](../kernels/kv_quant_sparse_flash_attention.py#L1487) |
| Reuse weights across output panels | Publish one compact or single-block set of weights and keep it live until Cube reads the final panel. | Cuts repeated QK or weight packing when a query fits in one key block. [Score-pass count](../kernels/kv_quant_sparse_flash_attention.py#L1450) · [Compact Cube panel reuse](../kernels/kv_quant_sparse_flash_attention.py#L1695) · [Width-128 panel reuse](../kernels/kv_quant_sparse_flash_attention.py#L1726) |
| Normalize compact PV on chip | Row-split the FP32 PV panel back to Vector UB and divide there. | Removes the intermediate GM numerator and denominator traffic for compact paths. [PV Fixpipe](../kernels/kv_quant_sparse_flash_attention.py#L1719) · [Compact divide and store](../kernels/kv_quant_sparse_flash_attention.py#L1520) |
| Preserve reference precision | Round exponent weights for Cube, accumulate numerator and denominator in FP32, divide, then round the output. | This is a correctness requirement that the performance paths preserve. [Tie handling](../kernels/kv_quant_sparse_flash_attention.py#L25) · [Width-128 rounding order](../kernels/kv_quant_sparse_flash_attention.py#L1592) |

### What Is Dynamic, and What Does That Mean for Scheduling?

A streaming QSFA task always owns one query. The live count can change its key-block width, its number of inner iterations, and its KV memory path. Cube and Vector share the same count, so both follow the matching sequence of events. AICPU schedules those query tasks. With MoE, token routing changes how many token rows each expert receives, which changes how much grouped matrix work each expert needs. These are two different sources of uneven work. The code walkthrough identifies the dependencies and storage choices. The performance notes report measurements for specific cases. [One query task](../models_blade/tiling/ops/kv_quant_sparse_flash_attention.py#L493) · [Shared work bounds](../kernels/kv_quant_sparse_flash_attention.py#L1447) · [MoE routing counts and grouped work](../models_blade/models/glm5_2/moe.py#L240) · [Recorded TP2 operator timings](#tp2-operator-timings-with-mtp)

### How to Read the Performance Evidence

The [standalone TP8 rank test](#standalone-tp8-rank-measurements) measures
one QSFA call on one NPU. The [two-NPU prefill test](#two-npu-prefill-without-decode-or-mtp)
times the entire 20-layer pipeline. Compare the backends within each test
because the two configurations use different head counts and timing scopes.

The operator tests exercise the L1 and GM paths, empty rows, partial head groups, the 16/17-key compact-width boundary, and the 128/129-key GM fallback boundary. [TP1 workload and measurements](#matched-a5-measurements) · [TP2 workload and measurements](#tp2-operator-timings-with-mtp) · [End-to-end GLM performance](#end-to-end-glm-52-performance) · [Live-prefix and L1 test setup](../test/ops/test_kv_quant_sparse_flash_attention_blade.py#L590) · [Compact path variants](../test/ops/test_kv_quant_sparse_flash_attention_blade.py#L325)
