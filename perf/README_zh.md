# Ascend 性能测试脚本

Ascend 算子示例的 Event 计时与 speedup 测试。这里的每个脚本与
[`tutorials/ascend/`](../tutorials/ascend/README_zh.md) 下的校验用例一一对应：复用教程的
kernel 和 golden 函数，用 `@prof` 装饰 launch 函数完成 `torch.npu.Event(enable_timing=True)`
计时，打印报告，并在计时结束后再做一次正确性校验。

## 启动方式

每个脚本都可以在仓库根目录下用 `torchrun` 直接运行：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  perf/<脚本文件>.py
```

基于 shmem 的脚本与教程一样支持 `ASH_MASTER_ADDR` / `ASH_MASTER_PORT`（默认值见教程 README）。

## @prof 装饰器（`prof.py`）

`prof.py` 提供共享的计时装饰器：

```python
from prof import check_all_ranks_close, load_tutorial, prof, prof_report

tut = load_tutorial("01-ascend-allgather-gemm")   # 按路径导入 tutorials/ascend/<name>.py

@prof(label="allgather_gemm")                     # 每次调用包含 warmup + 计时轮
def run_kernel():
    return tut.allgather_gemm(A, B, C, peer_mem, ...)

@prof(label="torch_allgather_gemm")
def run_golden():
    return tut.torch_allgather_gemm(A, B, world_size)

C_golden = run_golden()
run_kernel()
prof_report(run_golden, run_kernel)               # rank 0 打印 EVENT_TIMING 行
check_all_ranks_close(C, C_golden, rtol=1e-3, atol=1e-3, context="C")
```

每一轮的流程是 `prepare() -> barrier -> sync -> invoke -> sync -> barrier`，计时轮额外在
invoke 两侧记录 NPU event，因此状态重置的开销不会进入计时窗口：

- `prepare=` — 可选钩子，在每轮开头、barrier 之前、event 窗口之外执行。用于必须在每次
  launch 前完成的重置，例如 wait/notify kernel 的 `signal_mem.fill_(0)`，或累加型 kernel
  之前的 `C.zero_()`。
- `barrier=` — 可选的自定义 rank 同步。默认 `dist.barrier()`；UDMA 脚本传入 TCPStore
  `host_barrier` 包装，因为 ACLSHMEM UDMA 启动之后不能再提交 HCCL 集合通信。
- `label=` — `EVENT_TIMING` 输出中使用的名称。
- `warmup=` / `iters=` — 轮数。解析优先级：`ASCEND_PROFILE_WARMUP` /
  `ASCEND_PROFILE_ITERS` 环境变量（若已设置）> 装饰器参数 > 默认值（`5` / `50`）。

计时结果保存在包装函数的 `.prof` 属性上（`run_kernel.prof.times_ms`）；每次调用都会覆写，
因此 shape 循环脚本可以逐 shape 输出。
MoE Dispatch/Combine 还复用 `prof.py` 的 `distributed_max_times()` 和 `timing_stats()`，
按每轮最慢 rank 统计均值、中位数和范围。

## 计时参数

| 环境变量 | 默认值 | 作用 |
| --- | ---: | --- |
| `ASCEND_PROFILE_WARMUP` | `5` | 每个被计时函数的预热轮数 |
| `ASCEND_PROFILE_ITERS` | `50` | 每个被计时函数的计时轮数 |

shape 遍历使用与教程相同的 `QKV_BENCH_S` / `QKV_BENCH_H` / `A2A_BENCH_S` / `A2A_BENCH_H`
变量。快速 smoke 运行：

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  perf/01-ascend-allgather-gemm.py
```

## 脚本总览

| 脚本 | 算子 | 备注 |
| --- | --- | --- |
| `01-ascend-allgather-gemm.py` | MTE AllGather + GEMM | |
| `01-ascend-allgather-gemm-udma.py` | UDMA AllGather + GEMM | |
| `02-ascend-gemm-reduce-scatter.py` | MTE GEMM + ReduceScatter | `prepare=C.zero_`（原子累加） |
| `02-ascend-gemm-reduce-scatter-udma.py` | UDMA GEMM + ReduceScatter | 归一化误差校验 |
| `03-ascend-gemm-allreduce-oneshot.py` | MTE GEMM + one-shot AllReduce | `prepare=C.zero_` |
| `03-ascend-gemm-allreduce-oneshot-notify.py` | MTE notify/wait GEMM + AllReduce | 重置 `C` 与 `signal_mem` |
| `04-ascend-reverse-all2all.py` | MTE reverse A2A | shape 循环，`prepare=signal_mem.fill_(0)` |
| `04-ascend-reverse-all2all-udma.py` | UDMA reverse A2A | 45×11 shape 扫描 |
| `05-ascend-qkv-all2all.py` | MTE QKV A2A | `QKV_BENCH_S` / `QKV_BENCH_H` |
| `05-ascend-qkv-all2all-udma.py` | UDMA QKV A2A | `QKV_BENCH_S` / `QKV_BENCH_H` |
| `06-ascend-transpose-all2all.py` | MTE transpose A2A | |
| `06-ascend-transpose-all2all-udma.py` | UDMA transpose A2A | 保留 `SKIP (OOM)` 保护 |
| `07-reverse-a2a-norm-matmul.py` | 融合 reverse A2A + RMSNorm + GEMM | 每 case 嵌套 `@prof` 计时 |
| `08-reverse-a2a-norm-matmul-2.py` | 双 tensor 融合变体 | |
| `10-ascend-alltoallv-gmm.py` | MTE AllToAllV-GMM | 输出 `ALLTOALLV_GMM_FIRST_WARMUP`（Triton 编译时间） |
| `10-ascend-alltoallv-gmm-udma.py` | UDMA AllToAllV-GMM | Ascend 950；torch_npu 参考在 UDMA init 之前计时，之后经 TCPStore `host_barrier` 同步 |
| `11-ascend-moe-dispatch-udma.py` | UDMA MoE Dispatch | 完整 recipe 计时；取跨 rank 最大耗时；支持 `MOE_PROFILE_WARMUP` / `MOE_PROFILE_ITERS` |
| `12-ascend-moe-combine-udma.py` | UDMA MoE Combine | 完整 recipe 计时；取跨 rank 最大耗时；支持 `MOE_PROFILE_WARMUP` / `MOE_PROFILE_ITERS` |
