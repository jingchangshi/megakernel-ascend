# KV-Quant Sparse FlashAttention: Ascend C Execution Flow

This document describes the Ascend C reference pipeline and the stages to
bring into `kv_quant_sparse_flash_attention_compute`. It is a design
reference; the fused Triton entry currently implements shallow V0/C1/V1/C2 fusion
through GM, always using the compact Blade ABI.

`kv_quant_sparse_flash_attention_compute` is now the canonical mixed V0/C1/V1/C2
entry. The old single-AIV full-attention implementation, its host method,
registration, and head-row tiling policy have been removed. The canonical
builder method uses the GM intermediate-buffer ABI described below; it does
not retain the old single-AIV API. The single canonical test is
`test_kv_quant_sparse_flash_attention_blade.py`.

Reference source:
`/home/a84369921/megakernel/examples/operators/kv_quant_sparse_flash_attention/`.
Paths below are relative to that directory.

## Overview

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

## 1. Decode the Megakernel Task

Each task owns `(batch index, query-token index, head group)`.

The host chooses `heads_per_tile = min(head_count, 64)`. For 128 heads,
there are two head-group tasks per query token. The total task count is
`B * S1 * head_tiles`.

`BuildDecodeTileParams` offsets the query, output, sparse-index,
sequence-length, and cache pointers to the task. For paged KV, it offsets
the block-table row and retains the global cache pointer. The original
query-token index is preserved for causal calculations even though the
inner kernel receives a one-token query slice.

Sources:

- `register/register_kv_quant_sparse_flash_attention.cpp`: host tiling.
- `register/op_kernel/kv_quant_sparse_flash_attention.h`: task decoding and dispatch.

## 2. Initialize Buffers and Synchronization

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

Source: `register/op_kernel/arch35/kv_quant_sparse_flash_attention_kernel_mla.h`,
particularly `Init` and `InitMMResBuf`.

## 3. Determine the Sparse Range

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

These limits select positions in the sparse list. Each selected position
then supplies a cache-token index. Do not replace this behavior with a
comparison against the token ID without checking the operator contract.

Sources:

- `register/op_kernel/arch35/kv_quant_sparse_flash_attention_kvcache.h`: `ComputeS2LoopInfo`.
- `kv_quant_sparse_flash_attention.cpp`: `BuildCpuGolden`.

## 4. Vector V0: Gather and Dequantize KV

The two Vector cores divide the selected tokens between them. They gather
packed records in small batches, dequantize the latent data, retain RoPE,
and write a Cube-compatible layout to L1.

Each packed record contains 656 bytes:

| Byte offset | Contents |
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

Source: `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h`,
particularly `ProcessVec0`, `ProcessSparseKv`, and `DequantKv`.

## 5. Cube C1: Compute QK Transpose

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

Source: `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_cube_mla.h`,
particularly `PrepareLeftMatrixBmm1QSFA` and `IterateBmm1QSFA`.

## 6. Vector V1: Online Softmax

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

Source: `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h`,
particularly `ProcessVec1` and `ProcessVec1SoftmaxDispatchQSFA`.

## 7. Cube C2: Compute the Block PV Contribution

```text
P:       [heads_in_tile, tokens_in_block], query dtype
V:       [tokens_in_block, 512], query dtype
partial: [heads_in_tile, 512], FP32

partial = P @ V
```

Fixpipe transfers the result from L0C to Vector UB. The rotating
KV/probability buffer becomes reusable only after PV has consumed it.

Source: `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_cube_mla.h`,
particularly `IterateBmm2QSFA`.

## 8. Vector V2: Update, Normalize, and Store

Vector maintains a running FP32 output numerator:

```text
O_new = alpha * O_old + partial
```

The first block initializes `O` from its PV result. On the final block,
Vector normalizes and casts the output:

```text
attention_out = cast_to_output_dtype(O_new / l_new)
```

The output slice has shape `[heads_in_tile, 512]` and is written to GM.
Empty ranges need an explicit initialization policy in the Triton port.

Source: `register/op_kernel/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h`,
particularly `ProcessVec2`.

## 9. Overlap Blocks and Drain the Pipeline

`ProcessMainLoop` schedules work with the following block offsets:

| Pipeline group | Block |
| --- | --- |
| V0 gather/dequantize and C1 QK | t |
| V1 softmax and C2 PV | t - 1 |
| V2 output update | t - 2 |

These groups are coordinated across Cube and Vector through buffer flags;
the table describes scheduling, not simultaneous execution of every stage.
Two extra iterations drain pending results. Cleanup waits for outstanding
cross-core transfers and releases local resources.

Source: `register/op_kernel/arch35/kv_quant_sparse_flash_attention_kernel_mla.h`,
particularly `ProcessMainLoop` and `ReleaseMegakernelResources`.

## Mapping to the Fused Triton Kernel

The existing staged Triton path has four graph nodes:

```text
prepare -> QK -> full softmax -> PV
```

It materializes gathered K/V, full scores, and normalized probabilities
in GM. The fused entry should instead iterate over token blocks and carry
`m`, `l`, and `O` between iterations:

```text
for each sparse token block:
    gather and dequantize KV
    calculate QK
    update online softmax and form block exponentials
    calculate PV
    rescale and update the output numerator
normalize and store the final output
```

Implement the stages and their buffer ownership before adding overlap.
Preserve query reuse, retain KV until PV completes, and explicitly handle
tail blocks, invalid sparse entries, and empty attention ranges.

Numerical validation must account for rounding differences: the current
staged path rounds globally normalized probabilities before PV, whereas
the reference rounds block exponentials and normalizes the accumulated
output at the end. These are mathematically equivalent in exact arithmetic
but need not produce identical FP16/BF16 results.

## Current V0 Implementation and Tests

V0 is validated through `test_kv_quant_sparse_flash_attention_blade.py` as
part of the fused V0/C1/V1/C2 workflow. It checks exact gathered/dequantized
K/V results and output guards; there is no dedicated prepare-only test.

The standalone `kv_quant_sparse_prepare_compute` gathers/dequantizes BSND packed KV into GM
using one task per query-token/record-block (eight records with current tiling).

```text
ios:  key, sparse_indices, selected_k, selected_v
args: B, S1, KV_CAPACITY, SPARSE_COUNT, TILE_RECORDS, RECORD_BLOCKS (INT32)
K:    [B, S1, SPARSE_COUNT, 576], query dtype
V:    [B, S1, SPARSE_COUNT, 512], query dtype
tasks: B * S1 * RECORD_BLOCKS
```

FP16/BF16 and INT8/FP8-E4M3FN are tested. Inputs must use BSND and valid
token indices. Paged addressing, actual-length clipping, causal limits,
sentinel handling, a validity mask, and inactive-task cache-load guards
remain deferred. Tests do not launch extra inactive tasks or malformed IDs.

Fused V0 checks now live in the unified V0/C1/V1/C2 Blade test described below.
The old direct V0 launcher and its separate test file have been removed.

## Shallow V0 + C1 Fusion

The canonical entry always runs prepare and raw Cube QK, followed by V1. Every
fused task owns one `(batch, query token)` rather than one record block.
The Ascend950 mixed 1:2 Cube/Vector layout uses two Vector workers; they
partition the existing prepare record-block tasks with a stride of two.
Each Vector worker signals completion after its GM writes through
`sync_block_set("vector", "cube", 0)`. Cube waits on the matching event before
reading K, then calls the existing `kv_quant_sparse_qk_cube_compute` for every
head-block/sparse-block tile belonging to the query token.

There is no global barrier or intermediate transfer through L1/UB. The
existing compute routines still use their normal hardware-local matmul
operands, but all communication between stages is through GM. K and V remain
available in GM, and C1 stores unscaled FP32 scores. V1 is described
below; online output updates remain future work.

The host derives the Cube tile counts from the compiled blocks:

```text
tasks: B * S1
scores: [B, S1, N1, SPARSE_COUNT], FP32
HEAD_BLOCKS = ceil(N1 / BLOCK_M)
SPARSE_BLOCKS = ceil(SPARSE_COUNT / BLOCK_N)
```

The unified mixed-kernel test uses the Blade host integration described below.
Block sizes come from the tiling spec, rather than a manual test launcher.
It launches only valid tasks and uses valid BSND indices; the previously
deferred validity/paged-addressing gaps are unchanged.

`test_kv_quant_sparse_flash_attention_blade.py` checks exact K/V output,
FP32 QK with `rtol=atol=2e-4` to allow reduction-order differences, and guard
regions on all output buffers. The original seven cases cover smoke, multiple query tokens,
head/token tails, a single selected token, repeated tokens, 64 heads, and
isolated latent/RoPE contributions, across four dtype combinations.

All numerical launches include V0, C1, V1, and C2 in one mixed op.

## Shallow V0 + C1 + V1 Fusion

Cube signals event 1 after writing
all raw scores to GM; both Vector workers wait before reading those scores.
Heads are partitioned between the two workers with a stride of two. Each
head calls the existing `kv_quant_sparse_softmax_compute`, which scans the
whole sparse row for stable scaled softmax and stores probabilities in GM.
This is full-row softmax, not the reference's blockwise online recurrence.

V1 reads the raw scores and writes probabilities using the compact Blade ABI:

```text
actual_seq_lengths_kv: [B], INT32
probabilities: [B, S1, N1, SPARSE_COUNT], QUERY_DTYPE
SOFTMAX_SCALE: required constexpr supplied by the caller
BLOCK_S: required constexpr supplied by host tiling (currently 128)
```

Mode 3 retains the existing causal-prefix count; mode 0 uses all selected
entries. Empty causal rows return zero. Masking is applied after scaling to
avoid `-inf * 0` for a zero scale. Deferred sparse-index validity and paged
addressing gaps remain unchanged.

The unified test always launches through C2 using Blade. It checks K/V,
raw scores, probabilities against both CPU QK and
device QK, exact masked zeros, row sums, finite outputs, and all buffer guards.
Nine cases include causal and empty causal rows, across four dtype pairs.
Probability tolerances are FP16 `rtol=0.002, atol=2e-5` and BF16
`rtol=0.008, atol=5e-5`; CPU references cover default, zero, and custom scales.

```bash
# V0 + C1 + V1 smoke.
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0

# All 36 case/dtype combinations.
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case all --query-dtype all --key-dtype all

# Uniform probabilities with a sparse tail; repeat with --softmax-scale 0.25.
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case tail --softmax-scale 0
```

## Blade Host Integration

`ModelBuilder.make_kv_quant_sparse_flash_attention` registers one mixed
V0/C1/V1/C2 op. It accepts query, packed key, sparse indices, KV lengths, and
caller-owned K/V/scores/probability/final-output buffers. `scale_value` is required, so
production code must supply the operator's scale. The fused kernel has no
block-size or scale defaults. C2 produces final normalized attention output.

The `kv_quant_sparse_flash_attention.query` tiling spec supplies compiled
blocks from the existing prepare/QK/softmax/PV policies, defaults `TILE_RECORDS`
to 8, and resolves one task per query token. Current block defaults remain
fixed correctness-first values, not autotuned performance choices. Structured
`tiling` pins are supported; incompatible fixed-block pins are rejected.
The op's dispatch type is mixed, while resource scoring uses the Cube task
unit and accounts for both Cube memory and Vector UB usage.

Blade has a 64-byte per-op tiling slot. The compact ABI shares shape fields
between stages and is the only supported layout for the canonical entry:

```text
ios: key, sparse_indices, query, actual_seq_lengths_kv, block_table,
     selected_k, selected_v, scores, probabilities, attention_out
INT32 args (60 bytes): B, S1, KV_CAPACITY, SPARSE_COUNT, TILE_RECORDS,
                      RECORD_BLOCKS, N1, HEAD_BLOCKS, SPARSE_BLOCKS, SPARSE_MODE,
                      PV_HEAD_BLOCKS, OUTPUT_BLOCKS, TILE_SPARSE, BLOCK_SIZE,
                      MAX_BLOCKS
```

Codegen emits every compiled block, the operator scale, dtypes, and whether
V0 must translate logical tokens through the PA block table.
For sparse rows of at least 2048 entries, host tiling uses 64 records per
prepare chunk and 64 sparse columns per QK task; shorter rows use 8 and 16.
The inherited HIFLOAT8 path supports FP16 queries and the reference +/-1
encodings (0x08/0x88), not a general HIFLOAT8 decoder.
Compile-time pointer/argument
index mappings let the fused entry reuse the stage computes with this ABI.
The stage computes' standalone defaults remain unchanged; callers of the
canonical entry must explicitly supply all block sizes and the softmax scale.
Graphs containing this manually synchronized fused op use compiler defaults
for automatic subblock tiling and dynamic CV pipelining. Device correctness
must be revalidated with these defaults.

```bash
# Host registration/tiling/codegen contracts; no device launch.
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --host-only

# Ascend C case 7: FP16 query, FP8-E4M3FN paged KV, PA_BSND.
PYTHONPATH=python python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade \
  --device 1 --case ascendc_7_fp16_fp8_pa_bsnd --query-dtype fp16 --key-dtype fp8

# CPU input/golden checks without loading Blade.
python python/triton_dist/mega_kernel_ascend/test/ops/test_kv_quant_sparse_flash_attention_blade.py --cpu-only

# Both host and CPU checks collected from the same file.
PYTHONPATH=python python -m pytest -q python/triton_dist/mega_kernel_ascend/test/ops/test_kv_quant_sparse_flash_attention_blade.py
```

All fused test data generation, CPU references, numerical checks, and host
contract checks are self-contained in this single file. `--entry` and
`--stage` switches have been removed. `--dump-dir` retains generated Blade
source; output sentinels and buffer guards remain enabled.

## Shallow C2: Final PV

After V1 stores the query-dtype probabilities to GM, both Vector workers
signal event 2 to Cube. Cube waits, then calls the existing
`kv_quant_sparse_pv_cube_compute` for each head/output-dimension tile.
The PV input pointers map to probabilities and selected V in GM; the output
pointer maps to `attention_out`. Cube signals event 3 after its output writes,
and both Vector workers wait before completing the query task.

```text
attention_out: [B, S1, N1, 512], QUERY_DTYPE
PV_BLOCK_M/N/K: required constexpr values from host tiling
current PV policy: 16 / 128 / 16 (independent of QK blocks)
PV_HEAD_BLOCKS = ceil(N1 / PV_BLOCK_M)
OUTPUT_BLOCKS = ceil(512 / PV_BLOCK_N)
output = (probabilities.float() @ selected_v.float()).to(QUERY_DTYPE)
```

Full-row V1 probabilities are already normalized. This GM implementation
therefore needs no separate V2 online rescaling/normalization stage. Its
query-dtype probability rounding is retained from the staged implementation.

The unified test keeps all intermediate checks and adds final output guards,
finite-output checks, exact zeros for empty rows, and comparison against both
the end-to-end CPU golden and PV using the device-produced probabilities/V.
End-to-end tolerances are FP16 `rtol=0.005, atol=2e-4` and BF16
`rtol=0.016, atol=0.001`. The isolated PV check uses `rtol=0.002` for FP16
and `rtol=0.008` for BF16 with the same absolute tolerances.

Run a smoke test (with triton_dist installed):

```bash
python -m triton_dist.mega_kernel_ascend.test.ops.test_kv_quant_sparse_flash_attention_blade --device 0 --case smoke --query-dtype fp16 --key-dtype int8
```
