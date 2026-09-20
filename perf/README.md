# Ascend Perf Scripts

Event timing and speedup measurement for the Ascend operator examples. Each script here pairs
with a correctness tutorial under [`tutorials/ascend/`](../tutorials/ascend/README.md): it
re-uses the tutorial's kernel and golden functions, decorates the launch functions with `@prof`
for `torch.npu.Event(enable_timing=True)` timing, prints the report, and then re-checks
correctness after timing.

## Launch

Every script runs standalone under `torchrun` from the repository root:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  perf/<script-file>.py
```

shmem-based scripts additionally honor `ASH_MASTER_ADDR` / `ASH_MASTER_PORT` exactly like the
tutorials (see the tutorials README for the defaults).

## The @prof Decorator (`prof.py`)

`prof.py` hosts the shared timing decorator:

```python
from prof import check_all_ranks_close, load_tutorial, prof, prof_report

tut = load_tutorial("01-ascend-allgather-gemm")   # import tutorials/ascend/<name>.py by path

@prof(label="allgather_gemm")                     # warmup + timed rounds around each call
def run_kernel():
    return tut.allgather_gemm(A, B, C, peer_mem, ...)

@prof(label="torch_allgather_gemm")
def run_golden():
    return tut.torch_allgather_gemm(A, B, world_size)

C_golden = run_golden()
run_kernel()
prof_report(run_golden, run_kernel)               # prints the EVENT_TIMING line on rank 0
check_all_ranks_close(C, C_golden, rtol=1e-3, atol=1e-3, context="C")
```

Every round is `prepare() -> barrier -> sync -> invoke -> sync -> barrier`, and timed rounds
additionally record NPU events around the invoke, so state resets stay outside the measured
window:

- `prepare=` — optional hook run at the start of every round, before the barrier and outside the
  event window. It is the hook for resets that must precede each launch, such as
  `signal_mem.fill_(0)` for wait/notify kernels or `C.zero_()` before accumulate-style kernels.
- `barrier=` — optional custom rank barrier. Defaults to `dist.barrier()`; UDMA scripts pass the
  TCPStore `host_barrier` wrapper instead, because HCCL collectives may not be submitted after
  ACLSHMEM UDMA has begun.
- `label=` — name used in the `EVENT_TIMING` output.
- `warmup=` / `iters=` — round counts. Resolution order: `ASCEND_PROFILE_WARMUP` /
  `ASCEND_PROFILE_ITERS` environment variables (when set) > decorator arguments > defaults
  (`5` / `50`).

Timings land on the wrapper's `.prof` attribute (`run_kernel.prof.times_ms`); the record is
overwritten on every call, so shape-loop scripts can report per shape.
MoE Dispatch/Combine additionally use `distributed_max_times()` and `timing_stats()` from
`prof.py` to report the per-iteration slowest-rank latency and its mean/median/range.

## Timing Controls

| Environment variable | Default | Description |
| --- | ---: | --- |
| `ASCEND_PROFILE_WARMUP` | `5` | Number of warmup rounds per timed function |
| `ASCEND_PROFILE_ITERS` | `50` | Number of timed rounds per timed function |

Shape sweeps use the same `QKV_BENCH_S` / `QKV_BENCH_H` / `A2A_BENCH_S` / `A2A_BENCH_H`
variables as the tutorials. For a quick smoke run:

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  perf/01-ascend-allgather-gemm.py
```

## Script Overview

| Script | Operator | Notes |
| --- | --- | --- |
| `01-ascend-allgather-gemm.py` | MTE AllGather + GEMM | |
| `01-ascend-allgather-gemm-udma.py` | UDMA AllGather + GEMM | |
| `02-ascend-gemm-reduce-scatter.py` | MTE GEMM + ReduceScatter | `prepare=C.zero_` (atomic accumulation) |
| `02-ascend-gemm-reduce-scatter-udma.py` | UDMA GEMM + ReduceScatter | Normalized-error check |
| `03-ascend-gemm-allreduce-oneshot.py` | MTE GEMM + one-shot AllReduce | `prepare=C.zero_` |
| `03-ascend-gemm-allreduce-oneshot-notify.py` | MTE notify/wait GEMM + AllReduce | Resets `C` and `signal_mem` |
| `04-ascend-reverse-all2all.py` | MTE reverse A2A | Shape loop, `prepare=signal_mem.fill_(0)` |
| `04-ascend-reverse-all2all-udma.py` | UDMA reverse A2A | 45×11 shape sweep |
| `05-ascend-qkv-all2all.py` | MTE QKV A2A | `QKV_BENCH_S` / `QKV_BENCH_H` |
| `05-ascend-qkv-all2all-udma.py` | UDMA QKV A2A | `QKV_BENCH_S` / `QKV_BENCH_H` |
| `06-ascend-transpose-all2all.py` | MTE transpose A2A | |
| `06-ascend-transpose-all2all-udma.py` | UDMA transpose A2A | Keeps the `SKIP (OOM)` guard |
| `07-reverse-a2a-norm-matmul.py` | Fused reverse A2A + RMSNorm + GEMM | Per-case timing via nested `@prof` |
| `08-reverse-a2a-norm-matmul-2.py` | Dual-tensor fused variant | |
| `10-ascend-alltoallv-gmm.py` | MTE AllToAllV-GMM | Reports `ALLTOALLV_GMM_FIRST_WARMUP` (Triton compile) |
| `10-ascend-alltoallv-gmm-udma.py` | UDMA AllToAllV-GMM | Ascend 950; times the torch_npu reference before UDMA init and syncs through TCPStore `host_barrier` afterwards |
| `11-ascend-moe-dispatch-udma.py` | UDMA MoE Dispatch | Full-recipe timing; max latency across ranks; supports `MOE_PROFILE_WARMUP` / `MOE_PROFILE_ITERS` |
| `12-ascend-moe-combine-udma.py` | UDMA MoE Combine | Full-recipe timing; max latency across ranks; supports `MOE_PROFILE_WARMUP` / `MOE_PROFILE_ITERS` |
