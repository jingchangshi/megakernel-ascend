# Ascend Triton Operator Examples

This directory contains standalone operator examples for Triton Distributed Ascend. Each `.py`
file can be used directly as an entry point for execution, correctness checking, and performance
benchmarking. Performance results are measured with `torch.npu.Event(enable_timing=True)` and
`EVENT_TIMING` is printed by rank 0. Except for the autotune example described separately, no
additional analysis or pytest driver is required.

## Prerequisites

- An Ascend NPU, CANN/torch_npu, Triton, and `triton_dist` must be installed and importable in
  the current Python environment.
- Multi-device examples use `torchrun` and HCCL; at least two devices are usually required.
- `ASCEND_RT_VISIBLE_DEVICES` must match the number of processes specified by
  `--nproc_per_node`; for example, `0,1` corresponds to two processes.
- The commands below assume that the current shell is in the repository root. Otherwise, replace
  the script paths with absolute paths.

Verify the environment first:

```bash
python - <<'PY'
import torch
import torch_npu  # noqa: F401
import triton
import triton_dist
print("torch/triton/torch_npu/triton_dist import: OK")
PY
```

## General Launch Method

Except for the UDMA autotune compilation probe, most examples can be launched as follows:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/<example-file>.py
```

shmem initialization is controlled by ASH_MASTER_ADDR and ASH_MASTER_PORT, and the scripts
combine them into tcp://{ASH_MASTER_ADDR}:{ASH_MASTER_PORT}.

| Environment variable | Default | Description |
| --- | ---: | --- |
| ASH_MASTER_ADDR | 127.0.0.1 | shmem master address |
| ASH_MASTER_PORT | 8666 | shmem master port |

Common profiling parameters:

| Environment variable | Default | Description |
| --- | ---: | --- |
| `ASCEND_PROFILE_WARMUP` | `5` | Number of warmup iterations for all MTE/UDMA/notify examples |
| `ASCEND_PROFILE_ITERS` | `50` | Number of timed iterations for all MTE/UDMA/notify examples |
| `QKV_BENCH_S` | Script-defined shape set | QKV sequence lengths, comma-separated |
| `QKV_BENCH_H` | `1,2,3,4,5,6,7` | Number of heads per rank for QKV, comma-separated |
| `A2A_BENCH_S` | Script-defined shape set | Transpose UDMA sequence lengths, comma-separated |
| `A2A_BENCH_H` | Script-defined shape set | Number of heads per rank for transpose UDMA, comma-separated |

For a quick smoke test, reduce the warmup and iteration counts, for example:

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 tutorials/ascend/01-ascend-allgather-gemm.py
```

## Example Overview and Launch Instructions

### 01–03: Distributed GEMM

These examples use fixed matrix sizes (the code defaults to `M=N=K=4096`, FP16) and HCCL +
ACLSHMEM on two or more devices. Each script runs both a Torch Golden reference and a Triton
kernel, checks the results, and prints Event latency and speedup.

| File | Operator | Launch command |
| --- | --- | --- |
| `01-ascend-allgather-gemm.py` | MTE AllGather + GEMM | `torchrun ... tutorials/ascend/01-ascend-allgather-gemm.py` |
| `01-ascend-allgather-gemm-udma.py` | UDMA AllGather + GEMM | `torchrun ... tutorials/ascend/01-ascend-allgather-gemm-udma.py` |
| `02-ascend-gemm-reduce-scatter.py` | MTE GEMM + ReduceScatter | `torchrun ... tutorials/ascend/02-ascend-gemm-reduce-scatter.py` |
| `02-ascend-gemm-reduce-scatter-udma.py` | UDMA GEMM + ReduceScatter | `torchrun ... tutorials/ascend/02-ascend-gemm-reduce-scatter-udma.py` |
| `03-ascend-gemm-allreduce-oneshot.py` | MTE GEMM + one-shot AllReduce | `torchrun ... tutorials/ascend/03-ascend-gemm-allreduce-oneshot.py` |
| `03-ascend-gemm-allreduce-oneshot-notify.py` | MTE notify/wait GEMM + AllReduce | `torchrun ... tutorials/ascend/03-ascend-gemm-allreduce-oneshot-notify.py` |

Complete example (using 02):

```bash
ASCEND_PROFILE_WARMUP=5 ASCEND_PROFILE_ITERS=50 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/02-ascend-gemm-reduce-scatter.py
```

Inputs for 01/02/03 are generated on the device by each rank, so no additional input files are
required. Each script warms up and times the Golden and Triton paths separately, then performs one
final correctness check.

### 04: Reverse All-to-All

| File | Version/Purpose | Launch command |
| --- | --- | --- |
| `04-ascend-reverse-all2all.py` | MTE wait/notify pipeline | `torchrun ... tutorials/ascend/04-ascend-reverse-all2all.py` |
| `04-ascend-reverse-all2all-udma.py` | UDMA Event-based performance version | `torchrun ... tutorials/ascend/04-ascend-reverse-all2all-udma.py` |
| `04-ascend-reverse-all2all-udma-autotune.py` | UDMA autotune experiment entry point | See the dedicated section below |

Run the MTE/UDMA Event version:

```bash
ASCEND_PROFILE_WARMUP=3 ASCEND_PROFILE_ITERS=10 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=9570 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/04-ascend-reverse-all2all-udma.py
```

By default, `04` iterates over the shape set defined in the script. The `golden`/`kernel` or
`golden`/`udma` values in the output are in milliseconds, and `speedup` is defined as Golden
latency divided by Triton/UDMA latency.

#### 04 UDMA Autotune

This example implements autotuning for the reverse-all-to-all operator:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=9579 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/04-ascend-reverse-all2all-udma-autotune.py
```

### 05: QKV All-to-All

| File | Version | Device requirements |
| --- | --- | --- |
| `05-ascend-qkv-all2all.py` | MTE | An Ascend environment supporting the Triton/ACLSHMEM MTE kernel |
| `05-ascend-qkv-all2all-udma.py` | UDMA | An Ascend environment supporting UDMA |

Both files iterate over multiple sequence lengths and numbers of heads per rank by default. To
run a smaller set of cases for a quick verification, use:

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
QKV_BENCH_S=2048,4096 QKV_BENCH_H=1,2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8666 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/05-ascend-qkv-all2all.py
```

Replace the filename with `05-ascend-qkv-all2all-udma.py` to test the UDMA version. For each case,
the script runs the Torch Golden reference first, then the Triton version, performs an accuracy
check, and prints `EVENT_TIMING`.

### 06: Transpose All-to-All

| File | Version | Launch method |
| --- | --- | --- |
| `06-ascend-transpose-all2all.py` | MTE | General launch method using `ASCEND_PROFILE_*` |
| `06-ascend-transpose-all2all-udma.py` | UDMA | General launch method using `ASCEND_PROFILE_*` |

MTE example:

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8899 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/06-ascend-transpose-all2all.py
```

UDMA example (run only a small number of cases):

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
A2A_BENCH_S=2048,4096 A2A_BENCH_H=1,2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8899 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/06-ascend-transpose-all2all-udma.py
```

The UDMA version may print `SKIP (OOM)` for an individual case and continue with subsequent cases;
this is expected protective behavior. UDMA examples print `EVENT_TIMING` only to the terminal and
do not generate additional CSV or analysis files.
