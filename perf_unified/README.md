# Unified Ascend Operator Tests

This package provides declarative correctness and Torch Event performance tests for Ascend
operators. The operator file declares cases, the Golden implementation, and the custom
execution path. Operators that need aclshmem, special inputs, or process-level state also
declare the corresponding configuration and lifecycle interfaces. Operator files no longer
need to implement warmup, Event timing, synchronization, statistics, or CSV writing.

## 1. Operator File Requirements

| Export | Purpose | Required |
| --- | --- | --- |
| `OPERATOR_NAME` | Operator name shown in the terminal report | Recommended; the file name is used by default |
| `DTYPE` | dtype used when the framework creates input tensors automatically | Optional; defaults to `torch.bfloat16` |
| `make_cases(runtime)` | Defines all input shapes and CSV labels | Required |
| `golden(...)` | Produces the correctness reference result | Required |
| `custom_op(...)` | Direct invocation that needs no preallocated resources | Choose either this or `build_plan` |
| `build_plan(context)` | Preallocates outputs, workspace, aclshmem tensors, or a launcher | Choose either this or `custom_op` |
| `SHMEM` | Declares the MTE/UDMA engine and aclshmem memory pool | Required when aclshmem is used |
| `input_factory(case, runtime)` | Builds mixed dtypes, scalars, masks, or kwargs | Optional; use when inputs cannot be created with a simple `torch.randn()` call |

### Cases

Construct all cases through `make_cases(runtime)`:

```python
import torch
from operator_api import OperatorCase

OPERATOR_NAME = "qkv_all2all_udma"
DTYPE = torch.bfloat16


def make_cases(runtime):
    cases = []
    for sequence_length in (2048, 4096, 8192):
        for heads_per_rank in range(1, 8):
            global_heads = heads_per_rank * runtime.world_size
            shape = (sequence_length, global_heads, 128)
            cases.append(
                OperatorCase(
                    input_shapes=(shape, shape, shape),
                    labels={
                        "S": sequence_length,
                        "H": heads_per_rank,
                        "D": 128,
                    },
                )
            )
    return cases
```

The user defines `input_shapes` and `labels`.

`runtime` is the execution context for the current worker. It contains:

| Field | Meaning |
| --- | --- |
| `runtime.rank` | Rank of the current process, in the range `[0, world_size)` |
| `runtime.world_size` | Total number of cards used for this test, set by `--num-cards` |
| `runtime.local_rank` | Local rank on the current node. The first version supports single-node runs only, so it is the same as `rank` |
| `runtime.device` | NPU device bound to the current worker |
| `runtime.torch` | PyTorch module loaded by the runner, useful for creating inputs or querying dtypes |
| `runtime.dist` | Initialized `torch.distributed` module |

You can also call `runtime.barrier()` to synchronize ranks and `runtime.synchronize()` to wait
for the current NPU to finish.

### Custom Inputs

When you need to control input creation, implement `input_factory(case, runtime)`. For example,
the following creates a bfloat16 tensor and broadcasts it from rank 0 so that every rank uses
the same input:

```python
def input_factory(case, runtime):
    tensor = runtime.torch.randn(
        case.input_shapes[0],
        dtype=runtime.torch.bfloat16,
        device=runtime.device,
    )
    runtime.dist.broadcast(tensor, src=0)
    return (tensor,)
```

The return value is passed as positional arguments to `golden(...)` and `custom_op(...)`. Even
for a single input, return `(tensor,)`. To pass keyword arguments as well, return
`InputBundle(args=..., kwargs=...)`.

### aclshmem

Operators using MTE or UDMA must declare `SHMEM` and allocate aclshmem tensors, outputs, and
workspace in `build_plan(context)`:

```python
from operator_api import LaunchPlan, ShmemConfig, ShmemEngine

SHMEM = ShmemConfig(
    engine=ShmemEngine.UDMA,
    local_mem_size=SHMEM_BYTES,
)
```

`SHMEM_BYTES` must cover all aclshmem allocations that are alive simultaneously for one case.
At the end of each case, the framework automatically releases tensors created by
`context.shmem_tensor()`. After all cases finish, it calls `aclshmem_finalize()`.

### Operator Return Values

An operator may return a tensor or nested tensors composed of tuples, lists, and dictionaries.

### `build_plan(context)`

Implement `build_plan(context)` when the operator needs a workspace, output buffer, aclshmem
tensor, or a prebuilt launcher. `context` is the `PrepareContext` created by the framework. It
contains the current case, execution environment, and automatic resource cleanup:

| Field | Meaning |
| --- | --- |
| `context.case` | Current `OperatorCase`; provides access to `input_shapes` and `labels` |
| `context.inputs` | `InputBundle` created for the current case; positional arguments are in `inputs.args` and keyword arguments are in `inputs.kwargs` |
| `context.runtime` | `RuntimeContext` for the current worker; fields are listed in the runtime table above |
| `context.label(name)` | Reads `context.case.labels[name]`; raises an error if the label does not exist |
| `context.empty(shape, dtype=...)` | Creates a regular `torch.empty` tensor on the current NPU device |
| `context.shmem_tensor(shape, dtype=..., device_id=None)` | Creates an aclshmem tensor and releases it automatically at the end of the current case; requires `SHMEM` to be declared |
| `context.defer(callback)` | Registers a custom cleanup callback, invoked at the end of the current case in last-in, first-out order |

For example:

```python
from operator_api import LaunchPlan


def build_plan(context):
    (input_tensor,) = context.inputs.args
    rows = int(context.label("ROWS"))

    output = context.empty(
        (rows, *input_tensor.shape[1:]),
        dtype=input_tensor.dtype,
    )
    workspace = context.shmem_tensor(
        (input_tensor.numel(),),
        dtype=input_tensor.dtype,
    )
    launcher = prepare_launcher(
        input_tensor,
        output,
        workspace,
        context.rank,
        context.world_size,
    )
    return LaunchPlan(launch=launcher, outputs=output)
```

`LaunchPlan` is not a command-line argument or module-level configuration. It is the return value
of `build_plan(context)`. Only operators using `build_plan` need to create one; a simple
operator that directly implements `custom_op(...)` does not need `LaunchPlan`.

| Field | Required | Meaning |
| --- | --- | --- |
| `launch` | Required | A callable that takes no arguments. The framework calls it once to execute the custom operator; it is usually a prebuilt Triton launcher |
| `outputs` | Required | Tensor, or nested tensors composed of tuples, lists, and dictionaries, to compare with the Golden result after `launch()` runs |
| `before_golden` | Optional | A no-argument function called before each Golden invocation to restore inputs or prepare Golden state; excluded from the Event measurement interval |
| `before_custom` | Optional | A no-argument function called before each `launch` invocation to restore outputs, workspace, or input state; excluded from the Event measurement interval |
| `cleanup` | Optional | A no-argument resource cleanup function called once when the current case ends |
| `metadata` | Optional | Reserved operator metadata. It is not currently printed in terminal output or the performance CSV and usually does not need to be set |

The most common return value contains only the two required fields:

```python
return LaunchPlan(
    launch=launcher,
    outputs=output,
)
```

## 2. Running Tests

```bash
python3 perf_unified/launcher.py \
  path/to/operator.py \
  --num-cards 4 \
  --output /tmp/operator_torch_event.csv
```

By default, both correctness and Torch Event performance tests are run. Add
`--correctness-only` to run correctness tests only.

The command above uses cards `0,1,2,3` by default. To select other cards, set the variable before
the command, for example `ASCEND_RT_VISIBLE_DEVICES=3,4,5,6`. `--num-cards` cannot exceed the
number of explicitly listed cards. The launcher does not check whether cards are already in use.

`path/to/operator.py` is the Triton operator file.
`--output` specifies the CSV file for correctness and performance results.

## 3. Execution Semantics

The framework runs in two strictly ordered stages:

1. Run correctness tests for every shape in order. A failure does not stop the remaining shapes. The framework recursively calls `torch.testing.assert_close` against the Golden result with fixed `rtol=1e-3` and `atol=1e-3`.
2. Start the full performance test only after every shape passes correctness.

If any shape fails, the performance CSV contains only its header and no data rows, and the process
exits with a non-zero status. The failed shape and error details are printed in the terminal.

When all shapes pass, the shared timer processes each shape in two separate phases. It first
runs 5 Golden warmup calls followed by 50 timed Golden calls, then runs 5 custom/Triton warmup
calls followed by 50 timed custom/Triton calls. The timer also handles barriers outside the
Event measurement, NPU synchronization, cross-rank MAX for each iteration, and
min/max/median/average timing and speedup calculations.

## 4. CSV Output Fields

| Field | Meaning |
| --- | --- |
| Fields in `OperatorCase.labels` | Expanded into separate columns using the user-defined names, such as `S`, `H`, and `D` |
| `golden_*_us`, `custom_*_us` | Min/max/median/average timing for the two paths, in microseconds |
| `speedup_*` | The corresponding statistic calculated as `golden / custom`; a value greater than 1 means the custom operator is faster |

Dimensions that should appear in the performance table must be explicitly declared by the
operator through `labels`.

## 5. Example

The QKV operator example is located at
`perf_unified/examples/qkv_all2all_udma.py`.
