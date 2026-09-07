# Ascend Triton 算子用例

本目录包含 Triton Distributed Ascend 的独立算子示例。每个 `.py` 文件都可以直接作为一个
运行/校验/性能测试入口；性能结果使用 `torch.npu.Event(enable_timing=True)` 计时，并在 rank 0
打印 `EVENT_TIMING`。除特别注明的 autotune 用例外，不需要额外的 analysis 或 pytest 驱动。

## 运行前提

- Ascend NPU、CANN/torch_npu、Triton 和 `triton_dist` 已安装并可在当前 Python 环境导入。
- 多卡用例使用 `torchrun` 和 HCCL；通常需要至少 2 张卡。
- `ASCEND_RT_VISIBLE_DEVICES` 应与 `--nproc_per_node` 的进程数一致，例如 `0,1` 对应 2 进程。
- 当前 shell 已在仓库根目录时，可直接使用下文命令；否则请把脚本路径改为绝对路径。

先确认环境：

```bash
python - <<'PY'
import torch
import torch_npu  # noqa: F401
import triton
import triton_dist
print("torch/triton/torch_npu/triton_dist import: OK")
PY
```

## 通用启动方式

除 UDMA autotune 编译探针外，多数示例按下面方式启动：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/<用例文件>.py
```

shmem 初始化地址由 ASH_MASTER_ADDR 和 ASH_MASTER_PORT 控制，脚本会拼成 tcp://{ASH_MASTER_ADDR}:{ASH_MASTER_PORT}。

| 环境变量 | 默认值 | 作用 |
| --- | ---: | --- |
| ASH_MASTER_ADDR | 127.0.0.1 | shmem master 地址 |
| ASH_MASTER_PORT | 8666 | shmem master 端口 |

常用计时参数：

| 环境变量 | 默认值 | 作用 |
| --- | ---: | --- |
| `ASCEND_PROFILE_WARMUP` | `5` | 所有 MTE/UDMA/notify 用例的预热轮数 |
| `ASCEND_PROFILE_ITERS` | `50` | 所有 MTE/UDMA/notify 用例的计时轮数 |
| `QKV_BENCH_S` | 脚本默认 shape 集合 | QKV 的序列长度，逗号分隔 |
| `QKV_BENCH_H` | `1,2,3,4,5,6,7` | QKV 每 rank 的 head 数，逗号分隔 |
| `A2A_BENCH_S` | 脚本默认 shape 集合 | transpose UDMA 的序列长度，逗号分隔 |
| `A2A_BENCH_H` | 脚本默认 shape 集合 | transpose UDMA 每 rank 的 head 数，逗号分隔 |

快速 smoke test 可以把 warmup/iterations 调小，例如：

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 tutorials/ascend/01-ascend-allgather-gemm.py
```

## 用例总览与运行指引

### 01–03：分布式 GEMM

这些示例是固定矩阵尺寸（代码默认 `M=N=K=4096`、FP16）的两卡/多卡 HCCL + ACLSHMEM
用例。每个脚本都会执行 Torch Golden 与 Triton kernel，校验结果并打印 Event 延迟和 speedup。

| 文件 | 算子 | 启动命令 |
| --- | --- | --- |
| `01-ascend-allgather-gemm.py` | MTE AllGather + GEMM | `torchrun ... tutorials/ascend/01-ascend-allgather-gemm.py` |
| `01-ascend-allgather-gemm-udma.py` | UDMA AllGather + GEMM | `torchrun ... tutorials/ascend/01-ascend-allgather-gemm-udma.py` |
| `02-ascend-gemm-reduce-scatter.py` | MTE GEMM + ReduceScatter | `torchrun ... tutorials/ascend/02-ascend-gemm-reduce-scatter.py` |
| `02-ascend-gemm-reduce-scatter-udma.py` | UDMA GEMM + ReduceScatter | `torchrun ... tutorials/ascend/02-ascend-gemm-reduce-scatter-udma.py` |
| `03-ascend-gemm-allreduce-oneshot.py` | MTE GEMM + one-shot AllReduce | `torchrun ... tutorials/ascend/03-ascend-gemm-allreduce-oneshot.py` |
| `03-ascend-gemm-allreduce-oneshot-notify.py` | MTE notify/wait GEMM + AllReduce | `torchrun ... tutorials/ascend/03-ascend-gemm-allreduce-oneshot-notify.py` |

完整示例（以 02 为例）：

```bash
ASCEND_PROFILE_WARMUP=5 ASCEND_PROFILE_ITERS=50 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/02-ascend-gemm-reduce-scatter.py
```

01/02/03 的输入由各 rank 在设备上生成，不需要额外的输入文件。每个脚本会先对 Golden
和 Triton 路径分别预热、计时，再执行一次最终正确性校验。

### 04：Reverse All-to-All

| 文件 | 版本/用途 | 启动命令 |
| --- | --- | --- |
| `04-ascend-reverse-all2all.py` | MTE，wait/notify 流水线 | `torchrun ... tutorials/ascend/04-ascend-reverse-all2all.py` |
| `04-ascend-reverse-all2all-udma.py` | UDMA，Event 性能版本 | `torchrun ... tutorials/ascend/04-ascend-reverse-all2all-udma.py` |
| `04-ascend-reverse-all2all-udma-autotune.py` | UDMA autotune 实验入口 | 见下方专节 |

运行 MTE/UDMA Event 版本：

```bash
ASCEND_PROFILE_WARMUP=3 ASCEND_PROFILE_ITERS=10 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=9570 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/04-ascend-reverse-all2all-udma.py
```

`04` 默认会遍历脚本内定义的 shape 集合。输出中的 `golden`/`kernel` 或
`golden`/`udma` 单位为毫秒，`speedup` 定义为 Golden 除以 Triton/UDMA。

#### 04 UDMA autotune

该用例实现reverse-alltoall算子的自动调优功能：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=9579 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/04-ascend-reverse-all2all-udma-autotune.py
```

### 05：QKV All-to-All

| 文件 | 版本 | 设备要求 |
| --- | --- | --- |
| `05-ascend-qkv-all2all.py` | MTE | 支持该 Triton/ACLSHMEM MTE kernel 的 Ascend 环境 |
| `05-ascend-qkv-all2all-udma.py` | UDMA | 支持 UDMA 的 Ascend 环境 |

两个文件都默认遍历多个序列长度和每 rank head 数。为了快速验证，可限制 case：

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
QKV_BENCH_S=2048,4096 QKV_BENCH_H=1,2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8666 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/05-ascend-qkv-all2all.py
```

将文件名替换为 `05-ascend-qkv-all2all-udma.py` 即可测试 UDMA 版本。每个 case 会先运行
Torch Golden，再运行 Triton 版本，最后做精度校验并打印 `EVENT_TIMING`。

### 06：Transpose All-to-All

| 文件 | 版本 | 启动方式 |
| --- | --- | --- |
| `06-ascend-transpose-all2all.py` | MTE | 通用启动方式，使用 `ASCEND_PROFILE_*` |
| `06-ascend-transpose-all2all-udma.py` | UDMA | 通用启动方式，使用 `ASCEND_PROFILE_*` |

MTE 示例：

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8899 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/06-ascend-transpose-all2all.py
```

UDMA 示例（只跑少量 case）：

```bash
ASCEND_PROFILE_WARMUP=1 ASCEND_PROFILE_ITERS=2 \
A2A_BENCH_S=2048,4096 A2A_BENCH_H=1,2 \
ASCEND_RT_VISIBLE_DEVICES=0,1 \
ASH_MASTER_ADDR=127.0.0.1 ASH_MASTER_PORT=8899 \
torchrun --standalone --nproc_per_node=2 \
  tutorials/ascend/06-ascend-transpose-all2all-udma.py
```

UDMA 版本可能在单个 case 分配失败时输出 `SKIP (OOM)` 并继续后续 case；这是预期的保护行为。
UDMA 用例仅在终端打印 `EVENT_TIMING`，不会生成额外 CSV 或 analysis 文件。
