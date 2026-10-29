# DynamicQuantV2 Implementation And Validation

## Purpose

This document is a technical reference for understanding and maintaining the
DynamicQuantV2 operator. It provides:

1. an overview of its interface and numerical contract,
2. explains the Triton implementation and Blade tiling/scheduler integration,
3. documents limitations and required workarounds, and
4. describes the correctness reference, test coverage, and test commands.

These details help maintainers:
1. debug failures,
2. extend the operator, and
3. plan performance optimizations,

while preserving numerical behavior and integration requirements.
Performance measurements and benchmarking results are outside the scope of this current implementation.


## Introduction

**OpenAI Codex was extensively used to write the code.**

The BF16-to-FP8 `dynamic_quant_v2` operator is adapted
from the [GitCode AscendC Megakernel implementation](https://gitcode.com/zaq15csdn/megakernel).
The source specification is in `examples/operators/dynamic_quant_v2/` in this
fork of the open-source AscendC Megakernel repository.
It integrates with the Ascend Blade model builder and scheduler.

The implementation was validated with CPU reference and host-interface tests,
offline compilation, and local A5 device tests on `Ascend950PR_9579`. The
described checks passed in their documented local environments, covering both
quantization modes and manual/automatic Blade tiling. Official CI also passed
all selected DynamicQuantV2 tests for an earlier revision of PR #287; that
result does not establish an official CI pass for later revisions.

The Blade integration followed patterns from the
[`select_v2` integration commit](https://gitcode.com/Ascend/Triton-distributed-ascend/commit/2ce3add483df3b46bb8aa3b488714f5d0f4c81c5),
which connected kernel exports, tiling, task registration, `ModelBuilder`, and
host/device tests. The
[`scatter_update_scalar` PR #286](https://gitcode.com/Ascend/Triton-distributed-ascend/pull/286),
reviewed at head `1260855`, also provided patterns for passing semantic attributes
through runtime tiling arguments, dtype-specific code generation, and test-runner
integration.

Existing implementations in [`norm.py`](../kernels/norm.py),
[`matmul.py`](../kernels/matmul.py), [`elementwise.py`](../kernels/elementwise.py),
and [`task_context.py`](../kernels/task_context.py) provided examples for the
compute, dispatch, and scheduler integration.

<br>

The operator supports two quantization **modes**: symmetric and asymmetric.
Blade supports two **tiling strategies**: manual (explicitly selected
tile sizes) and automatic (tile sizes selected by the tiling policy).


## Test Run Environments

- **Local test runs** are runs outside the official CI automation.
    - **Without NPU hardware**: the Docker development container on a machine without any NPUs.
    - **On A5**: the Docker execution container on a machine with A5 NPUs. Offline compilation in this environment does not launch device kernels.
- An **official CI test run** is the automated run triggered by posting `Start Run Test Framework` as a PR comment.
- An **unofficial CI test run** is a manual run performed while logged into the CI test user account provided by
the CI administrator, using an isolated private test directory.


## Known Limitations And Workarounds

### Standalone Automatic Block Mapping

**The block-256 standalone-Triton asymmetric tests are validated with automatic
block mapping disabled (`TRITON_ALL_BLOCKS_PARALLEL=0`). This is a workaround,
not a fix for automatic block mapping.**

This workaround applies only to standalone Triton execution in asymmetric mode
with `BLOCK_N=256`. It is not used for symmetric mode, other asymmetric block
sizes such as `BLOCK_N=128`, or Blade's manual and automatic tiling. The
workaround is specific to validation of the affected backend path and does not
change the operator specification.

During unofficial CI test runs, the inherited mapping setting produced
incorrect results in rows 56–68 for an input tensor of shape `69x128`
(69 rows and 128 columns), and rows 56–111 for an input tensor of shape
`112x128` (112 rows and 128 columns).

These results suggest a bug in the underlying backend mapping/iteration path.
The exact defect has not been established; investigating or fixing it is beyond
the scope of implementing DynamicQuantV2.

#### Disabled Automatic Block Mapping

The single standalone runner
[`test_dynamic_quant_v2_direct.py`](../test/ops/test_dynamic_quant_v2_direct.py)
sets `BLOCK_N=256` and disables automatic block mapping for the full asymmetric
suite and the `112x128` comparison in its default CI suite. Before each
configuration, the runner resets `TRITON_ALL_BLOCKS_PARALLEL` to its inherited
value; these two configurations then set it to `0` before loading their kernel.
The other seven configurations retain the inherited mapping setting.

For manual investigation without explicitly disabling mapping, run one
configuration through the same runner, for example:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_direct.py \
    --suite single --mode asymmetric --case 69x128 --block-n 256
```

This command uses the inherited mapping setting. The full asymmetric block-256
suite, its focused `69x128` baseline, and its `rows112` variant without the
workaround remain available through arguments, but are omitted from the default
CI suite because of the suspected backend bug. Passing runs with mapping
disabled do not validate the affected mapping-enabled path.

The workaround is local to the selected test configurations; it does not alter
global backend defaults, operator arithmetic, precision policy, or tolerances.
Automatic block mapping is distinct from **Blade automatic tiling**, which
remains enabled and does not require this workaround.

## Operator Specification

The target operator is a per-row dynamic quantization from BF16 to FP8 E4M3FN.
It has one input, three caller-owned outputs, and one `is_symmetrical` attribute
that selects symmetric or asymmetric quantization.

```python
op = builder.make_dynamic_quant_v2(
    x,
    y,
    scale,
    offset,
    is_symmetrical=False,
    # Supported Blade controls:
    # TILE_ROWS, tiling, tiling_options, configs
)
```

Tensor specification:

| Tensor   | Direction | Shape    | Dtype                 |
| -------- | --------- | -------- | --------------------- |
| `x`      | input     | `[M, N]` | `torch.bfloat16`      |
| `y`      | output    | `[M, N]` | `torch.float8_e4m3fn` |
| `scale`  | output    | `[M]`    | `torch.float32`       |
| `offset` | output    | `[M]`    | `torch.float32`       |

The host API requires positive 2-D shapes, contiguous tensors,
and a single shared device. The `is_symmetrical` attribute accepts
`bool` or integer `0`/`1`: `True` or `1` selects symmetric quantization, while
`False` or `0` selects asymmetric quantization (the default).
CPU tensors are supported for metadata validation; NPU tensors are accepted
by the host API for later device execution. All three outputs are required
in both symmetric and asymmetric modes.
The memory ranges of `y`, `scale`, and `offset` must not overlap one another.
Overlapping outputs, including views with different dtypes, raise `ValueError`
before the operation is registered. Disjoint contiguous views of one allocation
are allowed.

## Mathematical Specification

All runtime calculations for row statistics and scaling are performed in FP32.

The production kernel names the FP8 E4M3FN limits and scaling divisors as
compile-time `tl.constexpr` constants:

| Constant                   |    Value | Purpose                                                                 |
| -------------------------- | -------: | ----------------------------------------------------------------------- |
| `FP8_MAX`                  |  `448.0` | Maximum finite output value, asymmetric offset, and constant-row output |
| `FP8_MIN`                  | `-448.0` | Minimum finite output value                                             |
| `SYMMETRIC_SCALE_DIVISOR`  |  `448.0` | Normalize the row's maximum magnitude                                   |
| `ASYMMETRIC_SCALE_DIVISOR` |  `896.0` | Normalize the row's max-minus-min range to the full FP8 span            |

Scale calculations use reciprocal multiplication with the named divisors,
offset and constant-row handling use `FP8_MAX`, and clamping uses
`[FP8_MIN, FP8_MAX]`. The CPU oracle remains independent of these kernel constants.

The operator writes `scale` and `offset` as one FP32 value per input row.
`scale` controls how far apart input values are placed on the FP8 number line,
and `offset` shifts that placement. The output `y` contains the resulting FP8
values. An approximate reverse transformation is `x ≈ (y - offset) * scale`;
quantization and clamping mean that the recovered value may not be exact.

It is helpful to imagine the FP8 range as a ruler from `-448` to `+448`.
Symmetric quantization keeps this ruler centered on zero, so positive and
negative values have equal room: an input row with a largest magnitude of `4`
maps approximately from `-4` to `-448` and from `+4` to `+448`.

```text
FP8 range:  -448              0              +448
             |----------------|----------------|
                         zero stays centered
```

Symmetric mode:

```text
absmax = max(abs(x[row, :]))
scale = absmax * (1 / 448)
offset = 0
division_scale = 1 if absmax == 0 else scale
y = fp8_e4m3fn(x / division_scale)
```

Asymmetric quantization shifts the ruler so the row minimum and maximum use
the two endpoints. This can use the available range more efficiently when the
input values are mostly positive or mostly negative. For example, the row
`[2, 3, 4]` maps approximately as follows:

```text
input value:  2                 3                 4
FP8 value:  -448                0               +448
```

Asymmetric mode:

```text
xmax = max(x[row, :])
xmin = min(x[row, :])
scale = (xmax - xmin) * (1 / 896)
offset = 448 - xmax / scale
y = fp8_e4m3fn(x / scale + offset)
```

A degenerate row has no usable range: in symmetric mode, all values are zero
(`absmax == 0`); in asymmetric mode, all values are equal (`xmax == xmin`).
The normal formula produces a zero scale, so division needs explicit handling.
In symmetric mode, the reported scale remains `absmax / 448`, including zero;
only the internal divisor uses a fallback. This matches the GLM 5.2 integration
contract for symmetric quantization.

Degenerate-row policy:

- A symmetric row with `absmax == 0` writes `scale = 0`, `offset = 0`, and
  zero FP8 values. Use an internal divisor of `1` for that row to avoid `0 / 0`;
  this fallback must not be written to the caller-owned `scale` output.
- An asymmetric row with `xmax == xmin` should use `scale = 1`,
  `offset = 448 - xmax`, and `y = fp8_e4m3fn(448)` for every element.
- Symmetric mode should still write the caller-owned `offset` output with zero.

The original implementation in commit `11fbb804dc4bd7f0da0ac52a73e9c92c3fd48ea3`
reported `scale = 1` for symmetric zero rows. Its CPU oracle and tests used the
same fallback, so they did not detect the contract mismatch. The upstream C++
example's `goldenSym` also uses this fallback, whereas the actual AscendC kernel's
`ComputeScaleSymVF` stores `amax * FP8_MAX_INV` directly. The corrected oracle
reports zero, and regression tests assert the zero scale explicitly,
alongside finite zero FP8 output and small nonzero rows. The existing mixed
zero/nonzero `constants` fixture checks the same contract in the standalone
and manual/automatic Blade device suites. Earlier device validation results
in this document predate this correction.

FP8 conversion policy:

- Clamp finite converted values to the E4M3FN finite range `[-448, 448]`.
- Use native nearest-even FP8 conversion semantics.
- Do not introduce an intermediate integer rounding step.
- Numerical tests cover finite BF16 inputs. NaN and Inf input behavior is not validated.

Extreme finite-input limitation: in asymmetric mode, a row containing both
`-torch.finfo(torch.bfloat16).max` and `+torch.finfo(torch.bfloat16).max`
overflows the FP32 intermediate `xmax - xmin` to `inf`, despite both inputs
being finite. The resulting infinite scale can invalidate the quantization
results. The kernel and CPU reference use subtract-then-scale order for
AscendC compatibility, rather than scaling the endpoints separately. These
extremes are outside the intended DSA workload. Existing test results do not
establish correctness across the entire finite BF16 range.

## Correctness Oracle

Device tests compare against a CPU PyTorch reference implementation of the
specification above. The reference returns all three outputs:

```python
y_ref, scale_ref, offset_ref = dynamic_quant_v2_reference(
    x_cpu_bf16,
    is_symmetrical=False,
)
```

Comparison policy:

- Compare `y` by exact FP8 storage bytes.
- Compare FP32 `scale` and `offset` exactly, with zero tolerance.
- Check that output guard regions and the input tensor remain unchanged.

## Row Scheduling

Row scheduling means dividing the input's `M` rows into work items and deciding
when those work items can execute. In Blade, a work item for this operator is
called a **tile**: it owns a contiguous group of complete rows. The scheduler
dispatches these tiles to available compute workers when their input dependencies
are satisfied. A tile ID identifies its data region; it is not a physical core ID
and does not prescribe the execution order.

Rows are natural scheduling units because quantization is independent for each
row. Every row uses all `N` of its columns to calculate its own scale and offset,
then writes its own output row. There is no reduction across different rows, so
grouping rows into a tile does not combine their statistics. Separate tiles can
execute concurrently when their dependencies and available resources allow it.

### Scheduler Tiles And Inner Blocks

The outer scheduling unit and the inner computation have different sizes:

| Setting       | Meaning in the current Blade contract                             |
| ------------- | ----------------------------------------------------------------- |
| `TILE_ROWS`   | Runtime number of complete rows assigned to one dispatched tile.  |
| `BLOCK_M=1`   | Inner computation processes one row at a time within that tile.   |
| `BLOCK_N=256` | Inner computation visits up to 256 columns of that row per chunk. |

`BLOCK_M=1` and `BLOCK_N=256` are fixed inner-block settings; other values are
rejected by the current Blade tiling contract. These are settings of this
operator implementation, rather than hardware limits on how many rows can be
assigned to a scheduler task.

For example, `TILE_ROWS=4` assigns four rows to one tile. Within the tile, the row
helper is called for each row in turn; each row still gets a separate scale and
offset. `BLOCK_M=1` therefore does not require `TILE_ROWS=1`. The FP8 row helper
reads each row in two passes: one to calculate statistics, then another to
quantize and store the output.

The host resolves the selected row count into runtime metadata using:

```python
tilecnt = (M + TILE_ROWS - 1) // TILE_ROWS

# Row range owned by tile_id; row_end is exclusive.
row_start = tile_id * TILE_ROWS
row_end = min(row_start + TILE_ROWS, M)
```

The packed row metadata contains `M`, `N`, and `TILE_ROWS`. The scheduler supplies
the tile ID, and the compute entry must decode exactly the same row range as the
host tiling and dependency calculations.

Consider `x.shape == [19, 513]` with `TILE_ROWS=4`:

| Tile ID | Row range, with an exclusive end | Number of rows |
| ------- | -------------------------------- | -------------- |
| 0       | `[0, 4)`                         | 4              |
| 1       | `[4, 8)`                         | 4              |
| 2       | `[8, 12)`                        | 4              |
| 3       | `[12, 16)`                       | 4              |
| 4       | `[16, 19)`                       | 3              |

There are five tiles, with the final tile covering only the three remaining rows.
Within each row, `BLOCK_N=256` gives three column chunks: columns `0..255`,
`256..511`, and column `512`. The last chunk has only one valid element; masks
exclude the other lanes from the statistics and output stores. The row tail and
column tail are handled independently, covering every input element exactly once
per pass.

### Dependencies And Choosing A Row Tile Size

A tile's **footprint** is the tensor region it reads or writes. For a tile owning
rows `[row_start, row_end)`, the footprints are:

```python
x[row_start:row_end, :]       # Input values read by the tile.
y[row_start:row_end, :]       # Quantized values written by the tile.
scale[row_start:row_end]      # One scale per row.
offset[row_start:row_end]     # One offset per row.
```

The host uses overlapping producer and consumer footprints to build dependency
edges. A quantization tile depends on the producer tiles that write its input
rows. Consumers of `y`, `scale`, or `offset` depend on the quantization tiles that
write the regions they read. The producer, quantization, and consumer operators
can have different tile sizes; overlapping regions, rather than matching tile
IDs, determine their dependencies.

Changing `TILE_ROWS` changes the amount of work per dispatch, without changing
the per-row quantization formulas. Smaller tiles create more work items and can
provide more opportunities for parallel execution, but also require more
dispatches. Larger tiles reduce the number of dispatches but can leave fewer
independent work items than available workers. For the example above,
`TILE_ROWS=1` creates 19 tiles, `TILE_ROWS=4` creates five, and `TILE_ROWS=19`
creates one. Because rows are streamed one at a time, assigning more rows to a
tile does not require keeping all those rows in on-chip memory simultaneously.

The host accepts an explicit `TILE_ROWS` or selects a row count through the
existing tiling controls. With `prune=True`, the current automatic policy ranks
candidates analytically using estimated work and available parallelism; it does
not measure device execution time. A selected row count is therefore not evidence
of measured optimal performance.

### Standalone Triton And Integrated Blade Execution

The test-only `dynamic_quant_v2_direct` wrapper, created lazily by
`load_direct_kernel()` in
[`test_dynamic_quant_v2_direct.py`](../test/ops/test_dynamic_quant_v2_direct.py),
uses launch grid `(M,)`:
program `tl.program_id(0)` processes that same row index. It creates one logical
program per row and does not use Blade's `TILE_ROWS` grouping or task scheduler.
The program count is not the number of physical cores running simultaneously.

Blade's row ranges, packed metadata, and dependency footprints are validated
by the host tests. Each dispatched tile's row range is connected to the shared
FP8 row helper, preserving the host's row coverage and producer/consumer
dependencies. Host tests check producer/consumer dependencies; device tests
compare both quantization modes and manual/automatic tiling against the CPU
oracle across all 13 test inputs.

## CPU Reference

The [CPU reference](../test/ops/dynamic_quant_v2_reference.py) implements
both symmetric & asymmetric modes, explicit degenerate-row handling, clamping, and nearest-even FP8
conversion. Reusable inputs cover the AscendC Megakernel's examples, tails,
wide rows, constants, rounding boundaries, and its random BF16 `256x3072` case.
Device and reference comparisons use the same generated input tensor.

The suite in
[`test_dynamic_quant_v2_reference.py`](../test/ops/test_dynamic_quant_v2_reference.py)
contains 26 tests: 13 reference/conversion tests and 13 input/reporting/runner
tests. Conversion checks include the seven BF16 and eleven FP8 samples from
the AscendC Megakernel's example. These tests run without NPU hardware.

### Test Commands

This command runs all 26 reference and test-support checks entirely on the CPU.
They exercise the PyTorch reference calculation and the input-generation,
comparison, reporting, and runner logic. Device calls in the runner checks are
simulated: no Triton kernel is compiled or executed on an Ascend NPU.

Run it from the repository root in a Python environment with PyTorch CPU
support for BF16 and FP8 conversion. You can use a CPU-only machine or an A5
machine; this suite does not require NPU hardware or the Ascend compiler.
The test temporarily prevents PyTorch from automatically loading device
plugins during import, keeping these checks independent of the NPU runtime:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_reference.py -v
```

## Standalone Triton Kernel

The [standalone test wrapper](../test/ops/test_dynamic_quant_v2_direct.py)
processes one row per Triton program using the
[shared production row helper](../kernels/dynamic_quant_v2.py), which streams
columns in two masked passes and writes all three outputs in both modes.
The test-only launch entry is created lazily by `load_direct_kernel()` in the
direct test module. Both the device runner and offline compiler use this loader,
which imports the production row helper without importing Blade. Triton is
imported only when the loader is called, keeping CPU fixture imports lightweight.
The production execution entry is `dynamic_quant_v2_compute` for Blade.

FP32 arithmetic uses reciprocal multiplication and residual-refined division:
`q = div(a, b)`, `r = fma(-q, b, a)`, then `q + div(r, b)`.
The explicit residual FMA is retained while surrounding arithmetic uses
`enable_fp_fusion=False`. Degenerate rows and FP8 conversion follow the
specification above.

The direct device suite covers 45 cases across nine configurations. The full
asymmetric block-256 suite uses the automatic block-mapping workaround. Direct
offline compilation covers six cases: both modes at column widths 128, 513,
and 3072, without a device launch.

The runner reports mismatches using results copied to CPU and re-raises the
original exact-comparison assertion.

### Test Commands

Run the complete standalone suite on A5, from the repository root with the
CANN/Megakernel environment configured:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_direct.py
```

With no arguments, the runner uses `--suite ci`: nine configurations and 45
device cases. The configuration matrix appears under
[Tests And CI Coverage](#tests-and-ci-coverage).

To run all 13 inputs in just one quantization mode:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_direct.py \
    --suite single --mode symmetric
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_direct.py \
    --suite single --mode asymmetric --disable-auto-block-mapping
```

For a focused block-width comparison or a transformed-input check:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_direct.py \
    --suite single --mode asymmetric --case 69x128 --block-n 128
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_direct.py \
    --suite single --mode asymmetric --case 69x128 --block-n 256 \
    --input-variant rows112 --disable-auto-block-mapping
```

`--suite single` is required when supplying configuration arguments. In that
suite, the defaults are both modes, all 13 inputs, `BLOCK_N=256`, and the
inherited mapping setting; use the explicit workaround above for asymmetric
block-256 validation. Input variants require `--case 69x128` and accept
`first56`, `last13`, `duplicate_columns`, or `rows112`. Add `--report-rows` to
print CPU-side actual/reference row values, or use `--help` for the full CLI.

Standalone offline compilation; installed Ascend compiler required, no NPU
launch:

```bash
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -u \
    python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_compile.py --backend direct
```

## Blade Host Interface And Tiling

[`ModelBuilder.make_dynamic_quant_v2`](../models_blade/model_builder.py)
validates tensor shapes, dtypes, contiguity, devices, and `is_symmetrical`.
It also rejects overlap between any pair of `y`, `scale`, and `offset` buffers
in both modes.
All outputs are required. Manual and automatic tiling retain the existing
controls; the inner blocks are fixed at `BLOCK_M=1` and `BLOCK_N=256`.

Host tests cover row metadata, tail coverage, exact input/output footprints,
producer/consumer dependency edges, rejected API options, and stale tiling
policies. They also check the three-int32 payload `[M, N, TILE_ROWS]` among
operations with different payload sizes. Alias checks cover all three output
pairs, including FP8/FP32 views of the same bytes, partial overlaps, and
containment. Disjoint adjacent or separated output views of one allocation
are allowed. These cases exercise both modes and manual/automatic tiling.

The host suite contains 14 tests and does not launch device kernels.

### Test Commands

```bash
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -u \
    python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_host.py -v
```

## Blade Backend Integration

The [registered task](../models_blade/tasks/dynamic_quant_v2.py) decodes
fixed IO `[x, y, scale, offset]` and runtime metadata `[M, N, TILE_ROWS]`.
Code generation specializes `IS_SYMMETRICAL` and calls the same FP8 row helper
used by the standalone kernel.

DynamicQuantV2 follows the existing vector-only Blade operators, including
`add` and `dynamic_mx_quant`: register the compute function, emit its call from
the task code generator, and compile through the standard
[Blade compiler](../models_blade/compiler.py). On the supported A5 target,
the backend's existing `bisheng_options` mechanism links the scheduler/I/O
support in `megakernel_op.*.c310.bc`; no operator-specific compiler change is
required. The offline compile runner uses this standard target-selected route.

Host tests verify code generation, tiling metadata, and dependency construction
without NPU hardware. Offline compilation covers both quantization modes and
manual/automatic Blade tiling without a device launch.

### Test Commands

Uses the same host runner as the host-interface tests:

```bash
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -u \
    python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_host.py -v
```

For offline Blade compilation without a device launch (Ascend compiler and
Megakernel support bitcode required):

```bash
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -u \
    python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_compile.py --backend blade
```

The compiler test defaults to `--backend both`, checking standalone Triton
compilation and Blade compilation. Each check runs in a separate process with
its own temporary compiler cache. Select `--backend direct` for standalone
Triton or `--backend blade` for Blade. The default target is `Ascend910_9599`
for direct compilation and `Ascend950PR_9579` for Blade compilation. Use `--arch`
to override the target.
Offline compilation results apply to the tested local A5 toolchain; they do
not establish compatibility with other toolchain environments.

## Blade Device Tests

The Blade device suite covers 13 inputs with both quantization modes and
manual/automatic tiling: 26 checks per tiling strategy, or 52 checks in total.

Each device case checks exact FP8 bytes, exact FP32 scale/offset, output
guards, and input preservation. Blade runs each shape/tiling combination
in a fresh subprocess. The suites include the AscendC Megakernel's random
`256x3072` input alongside its source examples and edge cases.

These tests check correctness, not performance or asynchronous stream
interoperability. Producer/consumer dependency tests run on the host; the
device runner checks the quantization operator.

### Test Commands

Run both A5 Blade tiling strategies through the single runner:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_blade.py
```

The default is `--tiling both`: 13 shapes × two tiling strategies in 26 isolated
subprocesses, each checking both quantization modes (52 comparisons total).
Use `--tiling manual` or `--tiling automatic` to run just one strategy. The
framework timeout for this entry is 7200 seconds.

For a single Blade test case:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_blade.py \
    --case 8x128 --tiling automatic
```

## Tests And CI Coverage

Tests cover CPU behavior, host and compiler integration, offline compilation,
and NPU device execution. The framework invokes each test module directly.

### Test Files

There are six test/support files. Five are test scripts selected by
[`test_cases.conf`](../test/testFramework/test_cases.conf); the CPU oracle is
shared support code. CPU and host tests have execution headers with
120-second timeouts.

| File                                                                                   | Responsibility                                                                                                                      |
| -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| [`dynamic_quant_v2_reference.py`](../test/ops/dynamic_quant_v2_reference.py)           | Shared CPU oracle and FP8 conversion helpers                                                                                        |
| [`test_dynamic_quant_v2_reference.py`](../test/ops/test_dynamic_quant_v2_reference.py) | 26 CPU reference, input, reporting, and runner tests                                                                                |
| [`test_dynamic_quant_v2_host.py`](../test/ops/test_dynamic_quant_v2_host.py)           | All 14 host API, tiling, code-generation, and validation tests                                                                      |
| [`test_dynamic_quant_v2_direct.py`](../test/ops/test_dynamic_quant_v2_direct.py)       | Test-only standalone wrapper and lazy loader; nine configurations and 45 device cases                                               |
| [`test_dynamic_quant_v2_blade.py`](../test/ops/test_dynamic_quant_v2_blade.py)         | Both tiling strategies and quantization modes; 52 device comparisons                                                                |
| [`test_dynamic_quant_v2_compile.py`](../test/ops/test_dynamic_quant_v2_compile.py)     | Directly discovered offline compiler test; standalone Triton and Blade compilation paths by default, or one selected by `--backend` |

### CI Test Groups

|     | CI test group                     | Number of scripts | Test coverage                                                           | Uses A5 NPU? |
| --- | --------------------------------- | ----------------: | ----------------------------------------------------------------------- | ------------ |
| [A] | Standalone Triton tests on A5 NPU |                 1 | 45 A5 NPU device test cases                                             | Yes          |
| [B] | Blade tests on A5 NPU             |                 1 | 52 A5 NPU device test cases (13 shapes × 2 modes × 2 tiling strategies) | Yes          |
| [C] | CI tests without an NPU launch    |                 3 | 26 CPU tests, 14 host tests, and direct/Blade offline compilation       | No           |

#### [A] Standalone Triton tests on A5 NPU

[`test_dynamic_quant_v2_direct.py`](../test/ops/test_dynamic_quant_v2_direct.py)
launches 45 device cases on A5 using the following 9 configurations. Each
case checks exact FP8 bytes, exact FP32 scale and offset, output guard regions,
and input preservation.

|    # | Configuration                             | Mode       | Input selection                             | `BLOCK_N` | Mapping setting | Device cases |
| ---: | ----------------------------------------- | ---------- | ------------------------------------------- | --------: | --------------- | -----------: |
|    1 | `symmetric`                               | Symmetric  | All 13 fixtures                             |       256 | Inherited       |           13 |
|    2 | `asymmetric-block128`                     | Asymmetric | All 13 fixtures                             |       128 | Inherited       |           13 |
|    3 | `69x128-block64`                          | Asymmetric | Original `69x128` fixture                   |        64 | Inherited       |            1 |
|    4 | `69x128-block128`                         | Asymmetric | Original `69x128` fixture                   |       128 | Inherited       |            1 |
|    5 | `69x128-first56-block256`                 | Asymmetric | Rows `0:56` of `69x128`                     |       256 | Inherited       |            1 |
|    6 | `69x128-last13-block256`                  | Asymmetric | Rows `56:69` of `69x128`                    |       256 | Inherited       |            1 |
|    7 | `69x128-duplicate-columns-block256`       | Asymmetric | Duplicate `69x128` columns to `69x256`      |       256 | Inherited       |            1 |
|    8 | `69x128-rows112-block256-no-auto-mapping` | Asymmetric | Original 69 rows plus copies of rows `0:43` |       256 | Disabled (`0`)  |            1 |
|    9 | `asymmetric-block256-no-auto-mapping`     | Asymmetric | All 13 fixtures                             |       256 | Disabled (`0`)  |           13 |

These are 45 case executions, including repeated inputs under different
settings. Select an individual run with the CLI arguments shown under
[Standalone Triton Kernel](#standalone-triton-kernel); configuration names in the
table identify log entries.

#### [B] Blade tests on A5 NPU

[`test_dynamic_quant_v2_blade.py`](../test/ops/test_dynamic_quant_v2_blade.py)
launches 52 device checks on A5: 13 inputs, both quantization modes, and manual/
automatic tiling.

#### [C] CI tests without an NPU launch

These three selected scripts do not execute tests on an NPU:

| Test script                                                                            | Coverage                                                                                                                                                    |
| -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`test_dynamic_quant_v2_reference.py`](../test/ops/test_dynamic_quant_v2_reference.py) | 26 CPU reference, input, reporting, and runner tests                                                                                                        |
| [`test_dynamic_quant_v2_host.py`](../test/ops/test_dynamic_quant_v2_host.py)           | 14 API, tiling, code-generation, dependency, and validation tests                                                                                           |
| [`test_dynamic_quant_v2_compile.py`](../test/ops/test_dynamic_quant_v2_compile.py)     | Six direct compilation cases: both modes at widths 128, 513, and 3072; two Blade dispatch compilations, one per tiling strategy, each containing both modes |

The framework invokes each module as its own test process, just like other
operators. The compiler test checks standalone Triton and Blade compilation by
default. Each check uses an isolated process group and private compiler cache
with a 600-second timeout. It attempts both compilation paths even if one
fails, terminates compiler descendants on timeout or interruption, and exits
nonzero if either check fails. Its framework timeout is 1260 seconds, allowing
both compilation checks and process-management overhead.

### Test Commands

Run the non-device tests directly from the repository root with the usual
vendor environment configured. The host tests require the Ascend Python
packages; offline compilation also requires the compiler and Megakernel
support bitcode:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_reference.py -v
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -u \
    python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_host.py -v
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -u \
    python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_compile.py
```

Run the A5 checks from the repository root with the configured CANN/Megakernel
environment:

```bash
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_direct.py
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_blade.py
python -u python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_compile.py
```

<br>


### Direct Framework Discovery

`test_cases.conf` discovers all five DynamicQuantV2 `test_*.py` scripts directly:
CPU reference, host, offline compiler, direct device, and Blade device tests.
All five scripts are enabled. The shared oracle,
`dynamic_quant_v2_reference.py`, is the only support file outside this discovery
pattern. Each CPU/host/compiler check therefore runs once without duplicate
framework launches or operator-specific exclusions.

The remaining exclusion is `test_mlp_layer.py`, an existing upstream exclusion
unrelated to this work.
No unrelated project tests are temporarily disabled.


## References

- [DynamicQuantV2 C++ correctness example](https://gitcode.com/zaq15csdn/megakernel/blob/ffbaf1e505392da6bfba8beb5c6e88eed242c60e/examples/operators/dynamic_quant_v2/dynamic_quant_v2.cpp): source shapes, both modes, exact output comparisons, and BF16/FP8 conversion self-checks.
- [DynamicQuantV2 AscendC kernel](https://gitcode.com/zaq15csdn/megakernel/blob/ffbaf1e505392da6bfba8beb5c6e88eed242c60e/examples/operators/dynamic_quant_v2/register/op_kernel/dynamic_quant_v2.cpp): `ComputeScaleSymVF` stores the mathematical symmetric scale, including zero for all-zero rows.
- [DynamicQuantV2 Python test](https://gitcode.com/zaq15csdn/megakernel/blob/ffbaf1e505392da6bfba8beb5c6e88eed242c60e/python/blockrt/ops_test/test_dynamic_quant_v2.py): the active `256x3072` random BF16 case and graph execution.
- [`select_v2` Blade integration commit `2ce3add483df3b46bb8aa3b488714f5d0f4c81c5`](https://gitcode.com/Ascend/Triton-distributed-ascend/commit/2ce3add483df3b46bb8aa3b488714f5d0f4c81c5): an example of integrating a kernel through exports, tiling, task registration,
  `ModelBuilder`, and host/device tests.
- [`scatter_update_scalar` PR #286](https://gitcode.com/Ascend/Triton-distributed-ascend/pull/286) (reviewed at head `1260855`): an example of passing semantic attributes through runtime tiling arguments, using
  dtype-specific code generation, and test-runner integration for the associated
  unit tests.
- Repository integration examples: [`elementwise.py`](../kernels/elementwise.py),
  [`matmul.py`](../kernels/matmul.py), [`norm.py`](../kernels/norm.py), and
  [`task_context.py`](../kernels/task_context.py).
