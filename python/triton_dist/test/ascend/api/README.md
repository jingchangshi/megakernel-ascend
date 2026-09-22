# Ascend API Tests

This directory contains API tests for Triton-distributed-ascend, covering symmetric memory addressing, data transfer, signal synchronization, barriers, and autotuning. The tests use pytest to verify interface behavior and result correctness.

## Prerequisites

- Complete [Installation](../../../../../docs_ascend/en/getting-started/installation.md) and [Build from Source](../../../../../docs_ascend/en/getting-started/build.md). Ensure that pytest, PyTorch, torch_npu, Triton, `triton_dist`, and shmem are installed in the current Python environment.
- Load the CANN environment variables in the current shell and configure the AscendNPU-IR tool paths as described in the build guide.
- Most tests that use multiple NPUs require 2 devices; the subgroup barrier test requires 4. At least 4 visible NPUs are needed to run the test selection below.
- UDMA runtime tests also require Ascend 950PR&950DT products with UDMA support and the corresponding software environment.

## Run the tests

Run the following command from the repository root:

```bash
pytest python/triton_dist/test/ascend/api -m dist
```

`-m dist` selects only tests marked `dist`; it does not run every test in this directory. For tests that use multiple NPUs, the test framework creates worker processes and configures ranks automatically. No additional `torchrun` command is needed.

If only 2 NPUs are available, start with the wait and notify interface tests:

```bash
pytest python/triton_dist/test/ascend/api/test_wait_notify.py -m dist
```

## Read the results

pytest summarizes the results at the end: `passed` indicates success, `failed` indicates an assertion or execution failure, `error` indicates a collection, setup, or teardown error, `skipped` indicates a skipped test, and `deselected` indicates a test excluded by the selection criteria. Skipped or deselected tests have not passed validation.

For failures, use the test name, traceback, and rank information in the pytest output to locate the problem.
