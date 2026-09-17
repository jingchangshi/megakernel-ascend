# Ascend Triton Operator Examples

This directory contains standalone operator examples for Triton Distributed Ascend. Each `.py`
file can be used directly as an entry point for execution and correctness checking: it runs the
Torch golden reference and the Triton kernel once, then verifies the results. Event timing and
speedup measurement live in the sibling [`perf/`](../../perf/README.md) directory; except for the
autotune example described separately, no additional analysis or pytest driver is required.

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

Shape sweep parameters (they select which cases run and are used by both the tutorials and the
perf scripts):

| Environment variable | Default | Description |
| --- | ---: | --- |
| `QKV_BENCH_S` | Script-defined shape set | QKV sequence lengths, comma-separated |
| `QKV_BENCH_H` | `1,2,3,4,5,6,7` | Number of heads per rank for QKV, comma-separated |
| `A2A_BENCH_S` | Script-defined shape set | Transpose UDMA sequence lengths, comma-separated |
| `A2A_BENCH_H` | Script-defined shape set | Number of heads per rank for transpose UDMA, comma-separated |

For event timing and speedup numbers, run the matching script under `perf/`; see
[perf/README.md](../../perf/README.md) for the `@prof` decorator and its
`ASCEND_PROFILE_WARMUP` / `ASCEND_PROFILE_ITERS` controls.

## Example Overview and Launch Instructions

### 01–03: Distributed GEMM

These examples use fixed matrix sizes (the code defaults to `M=N=K=4096`, FP16) and HCCL +
ACLSHMEM on two or more devices. Each script runs both a Torch golden reference and a Triton
kernel, then checks the results.

| File | Operator | Launch command |
| --- | --- | --- |
| `01-ascend-allgather-gemm.py` | MTE AllGather + GEMM | `torchrun ... tutorials/ascend/01-ascend-allgather-gemm.py` |
| `02-ascend-gemm-reduce-scatter.py` | MTE GEMM + ReduceScatter | `torchrun ... tutorials/ascend/02-ascend-gemm-reduce-scatter.py` |
| `02-ascend-gemm-reduce-scatter-udma.py` | UDMA GEMM + ReduceScatter | `torchrun ... tutorials/ascend/02-ascend-gemm-reduce-scatter-udma.py` |
| `03-ascend-gemm-allreduce-oneshot.py` | MTE GEMM + one-shot AllReduce | `torchrun ... tutorials/ascend/03-ascend-gemm-allreduce-oneshot.py` |
| `03-ascend-gemm-allreduce-oneshot-notify.py` | MTE notify/wait GEMM + AllReduce | `torchrun ... tutorials/ascend/03-ascend-gemm-allreduce-oneshot-notify.py` |

Complete example (using 02):

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/02-ascend-gemm-reduce-scatter.py
```

Inputs for 01/02/03 are generated on the device by each rank, so no additional input files are
required.

### 04: Reverse All-to-All

| File | Version/Purpose | Launch command |
| --- | --- | --- |
| `04-ascend-reverse-all2all.py` | MTE wait/notify pipeline | `torchrun ... tutorials/ascend/04-ascend-reverse-all2all.py` |
| `04-ascend-reverse-all2all-udma.py` | UDMA version | `torchrun ... tutorials/ascend/04-ascend-reverse-all2all-udma.py` |
| `04-ascend-reverse-all2all-udma-autotune.py` | UDMA autotune experiment entry point | See the dedicated section below |

Run the MTE/UDMA version:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=9570 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/04-ascend-reverse-all2all-udma.py
```

By default, `04` iterates over the shape set defined in the script and checks every case.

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
QKV_BENCH_S=2048,4096 QKV_BENCH_H=1,2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8666 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/05-ascend-qkv-all2all.py
```

Replace the filename with `05-ascend-qkv-all2all-udma.py` to test the UDMA version. For each case,
the script runs the Torch golden reference first, then the Triton version, and performs an
accuracy check.

### 06: Transpose All-to-All

| File | Version | Launch method |
| --- | --- | --- |
| `06-ascend-transpose-all2all.py` | MTE | General launch method |
| `06-ascend-transpose-all2all-udma.py` | UDMA | General launch method |

MTE example:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8899 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/06-ascend-transpose-all2all.py
```

UDMA example (run only a small number of cases):

```bash
A2A_BENCH_S=2048,4096 A2A_BENCH_H=1,2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8899 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/06-ascend-transpose-all2all-udma.py
```

The UDMA version may print `SKIP (OOM)` for an individual case and continue with subsequent cases;
this is expected protective behavior.

### 07–08: Fused Reverse A2A + RMSNorm + MatMul

| File | Operator | Shapes |
| --- | --- | --- |
| `07-reverse-a2a-norm-matmul.py` | reverse A2A of one tensor, then RMSNorm + MatMul | `tensor [S_total, H, D]`, `norm_weight [D]`, `linear_weight [N, D]` |
| `08-reverse-a2a-norm-matmul-2.py` | reverse A2A of two tensors, then two RMSNorms + one MatMul | `tensor_1`/`tensor_2 [S_total, H, D]`, `norm_weight [D]`, `linear_weight [N, 2*D]` |

Run the single default case (S=128, H=4, D=128, N=128):

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
G_IP_PORT=tcp://127.0.0.1:9571 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/07-reverse-a2a-norm-matmul.py
```

| Environment variable | Default | Description |
| --- | ---: | --- |
| `FUSED_RUN_BENCH` | unset | Set to `1` to sweep all built-in cases instead of the single case |
| `FUSED_S` | `128` | Sequence length per rank for the single case |
| `FUSED_H` | `4` | Hidden groups per rank for the single case |
| `FUSED_D` | `128` | Feature dimension for the single case |
| `FUSED_N` | `128` | Output dimension (07 only; 08 uses `N = D`) |
| `FUSED_EPS` | `1e-6` | RMSNorm epsilon |
| `FUSED_ASH_SIZE_MB` | `1024` | shmem heap size per rank, MiB (positive multiple of 2) |
| `FUSED_COMM_BLOCK_S` | `1024` | Communication block size along S |

### 10: AllToAllV-GMM

| File | Version | Device requirement |
| --- | --- | --- |
| `10-ascend-alltoallv-gmm.py` | MTE | Ascend 910B3 and compatible environments |
| `10-ascend-alltoallv-gmm-udma.py` | UDMA | Ascend 950 |

MTE two-card fixed case:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
HCCL_NPU_SOCKET_PORT_RANGE=auto ASH_MASTER_PORT=28980 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/10-ascend-alltoallv-gmm.py
```

UDMA two-card fixed case (Ascend 950):

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
HCCL_NPU_SOCKET_PORT_RANGE=auto \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=28980 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/10-ascend-alltoallv-gmm-udma.py
```
