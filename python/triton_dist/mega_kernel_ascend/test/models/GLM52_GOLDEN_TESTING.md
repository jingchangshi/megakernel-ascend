# GLM5.2 Golden 逐层验收说明

`test_glm5_2_golden_pipeline.py` 只负责一条模型验收链：生成或复用 BlockRT Golden，运行当前 TD 模型，然后按 rank、按命名边界逐项比较。普通验收不在 pipeline 中注入 callback、static fusion、HCCL 或 DCCI 诊断逻辑。

## 运行入口

在已经激活的 Python/CANN 环境中，从 Triton 仓库根目录执行：

```bash
export MEGA_RUNTIME_HOME={PathTo}/megakernel
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py \
  --model-path /path/to/checkpoint \
  --golden-root {PathTo}/Golden-mega \
  --layers 1 --tokens 8 --tp-size 1 --device-id 0 \
  --scope boundaries
```

普通验收只需要确定四类参数：

| 类别 | 参数 |
| --- | --- |
| 参考与输出目录 | `MEGA_RUNTIME_HOME`、`--model-path`、`--golden-root`、`--actual-dir`；参考和运行时共用同一套 megakernel |
| 模型规模 | `--layers` 或 `--full-model`、`--tp-size`、`--device-id` |
| 输入 | `--tokens`、`--token-id`，或显式 `--input-ids` |
| 检查范围 | `--scope final` 或 `--scope boundaries` |

`--layers N` 运行 checkpoint 前 N 层；`--full-model` 运行全部 target 层并优先于 `--layers`。TP 只支持 `1/2/4/8`，rank 使用从 `--device-id` 开始的连续设备。

`MEGA_RUNTIME_HOME` 默认是 Triton 工作区同级的 `megakernel` 目录，也可以显式指定：

```bash
export MEGA_RUNTIME_HOME={PathTo}/megakernel
```

如需显式覆盖环境变量，可传 `--runtime-home PATH`；它优先于
`MEGA_RUNTIME_HOME`，并会将同一路径传给 Golden 子进程。

Golden 和 TD 读取同一套已编译 runtime，不会在测试过程中调用 `install.sh` 或切换 CANN 中的 device package。
子进程保留已激活环境的 `PATH`、`LD_LIBRARY_PATH`、`PYTHONPATH`、临时目录和
SHMEM 启动变量；仅传递显式选择的 runtime 目录。各 worker 在进程内选择对应的 Python 源码目录。

## 将 TD dispatch 编译提前

默认开启 `--precompile-dispatch`，可用 `--no-precompile-dispatch` 关闭。
TD worker 在首次 forward 前按已保存的 Golden 请求布局预编译主模型、
MTP phase 和 sequence；不创建 GraphStorage/Session，不执行模型或改写 KV。
调用方的输入、batch/KV 缓冲需存在；权重可在建图时完成首次转换。
编译按 PR360/PR418 分为 TA 算子导出、CMake 独立构建和 MK 调度链接。
相同 manifest 的算子构建可在进程内复用；dispatch 缓存按实际链接的算子目标文件和运行时 bitcode
内容判断，临时目录不同不会单独触发重编译。环境需要支持 `export_device`
的 triton-ascend，旧版编译器无法运行这条导出路径。

每个 rank 打印 `TD_PRECOMPILE_BEGIN/DONE/READY`，并在自身输出目录保存
`precompile.json`。布局数不等于二进制编译次数：多个布局可以命中同一份
dispatch。实际编译状态看报告中的 `whole_graph.cache_hit`，进程内 dispatch
复用看 `whole_graph.dispatch_cache_hit`。

`TD_PRECOMPILE_READY ... frozen=true` 表示已加载 driver 并调用
`freeze_dispatch()`。缺少算子目标文件时，`compile_ops()` 仍会编译该算子；
缺少最终调度二进制时，运行时会在编译调度内核前报错。
首次执行仍需创建图、存储和 Session。SGLang 的 worker 启动接入方式见
[模型侧接口](../../models_blade/models/glm5_2/README.md#preparing-dispatch-binaries-before-inference)。

## 真实权重与随机权重

传入 `--model-path` 时加载指定 checkpoint；省略时生成固定种子的随机 checkpoint：

```bash
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tokens 9 --tp-size 4 --seed 0 --scope boundaries
```

随机模式默认沿用 GLM5.2 的模型维度，按 `--layers` 或 `--full-model` 生成目标层，
因此显存和磁盘占用仍随模型规模增长。可以通过 `--random-config /path/to/config.json`
指定另一套模型配置；该参数与 `--model-path` 互斥。未启用 MTP 时不生成 NextN 权重。

整网随机测试可加 `--random-layer-sharing`：磁盘只保存一个 Dense 层和一个 MoE 层模板，
同类 target 层通过索引映射复用数据；各 expert 和 NextN 层仍独立生成。
78 层、1 层 NextN 的默认配置，tensor payload 从约 386.81 GiB 降至 15.86 GiB。
生成与复用校验只处理实际保存的模板文件，完整层数、形状及设备权重存储保持不变。
该选项与 `--model-path` 互斥；已生成的模板目录可直接作为后续运行的 `--model-path`。

```bash
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py \
  --full-model --tp-size 8 --tokens 50 --decode-steps 50 --mtp-steps 8 \
  --seed 0 --random-layer-sharing
```

模板目录使用扩展的 `random_layer_templates` 索引元数据。TD 加载器直接解析它，
pipeline 在 Golden 的 CPU 文件读取阶段应用同一映射，随后由两边的正式加载器完成
原有 TP 切分和格式转换。此目录不能直接交给未适配模板索引的第三方加载器。
模板模式会改变激活及 MoE 路由分布，只用于合成测试；真实性能基线应使用真实 checkpoint，
排查层号错配时应使用默认的逐层独立随机模式。

生成器把同一份原始 ND 权重写入 safetensors checkpoint，Golden 和 TD 各自通过
正式加载器读取同一目录；TP 切分、融合和设备布局转换由各自加载器负责。随机张量
根据 `--seed` 和参数名确定，不依赖 worker 的随机数状态。Dense/shared MLP 和
Attention 使用 MXFP8，routed experts 使用 packed FP4；E8M0 scale 写入编码字节。

随机 checkpoint 保存在 `<golden-root>-random-checkpoints/<key>`，`random.json`
记录种子、配置、生成器版本和文件哈希。相同条件复用已验证的数据；改变种子产生新数据。
精度比较与真实权重模式相同：默认生成 Golden 后运行 TD 并比较，`--generate-only`
才会只生成 Golden。随机权重用于验证两套实现对相同输入和参数的计算一致性。

需要把指定算子切换到 TD 时使用 `--td`，可以重复传入或用逗号分隔；未指定的算子继续采用当前默认 provider：

```bash
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tokens 8 --tp-size 2 \
  --td allreduce --td all_gather
```

`--op-backends` 仍可用于完整 JSON 路由配置；同一个算子同时通过 `--td` 和 JSON 指定时必须都选择 `td`。

默认输入是 token `1` 重复 `8` 次，positions 从零连续递增。需要固定输入时使用：

```bash
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py \
  --model-path /path/to/checkpoint \
  --golden-root /path/to/Golden-mega \
  --layers 4 --tokens 4 --input-ids '[1,2,3,4]' \
  --tp-size 1 --scope boundaries
```

## BS1 MTP fused extend

当 `--mtp-steps` 大于 1 时，pipeline 默认调用两侧的 `forward_mtp_fused_extend()`。
例如 `--tokens 120 --decode-steps 7 --mtp-steps 8`。Golden 运行时需提供此接口。
pipeline 从 target 输出构造
最近 9 个 token 的窗口，把前缀写入独立的 NextN KV 池，再测量包含 8 步 draft 的 replay。
TD 在启动阶段准备 Session，首轮及后续调用验证复用。精度检查覆盖 draft tokens、
首步 hidden 和 top-k、末步 hidden 和位置。

KV 页长为 128。target 的 127 个 token 仍在第一页，MTP 后缀会在预留的连续 slot 中跨到第二页。
固定宽度的 block table 在 replay 时原地更新。

## 推荐测试顺序

先做单卡逐层边界验收：

```bash
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 1 --tokens 8 --tp-size 1 --scope boundaries
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 2 --tokens 8 --tp-size 1 --scope boundaries
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tokens 8 --tp-size 1 --scope boundaries
```

然后使用相同层数扩大 TP：

```bash
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tokens 8 --tp-size 2 --scope boundaries
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tokens 8 --tp-size 4 --scope boundaries
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tokens 8 --tp-size 8 --scope boundaries
```

最后再跑整网：

```bash
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --full-model --tokens 8 --tp-size 8 --scope final
```

`boundaries` 要求参考 BlockRT 使用 `-p A5 -t Dump` 构建，会保存每层命名边界；`final` 只比较 `final_hidden` 和 `logits`，适合整网快速验收。逐层定位时优先使用 `boundaries`。

## Golden 与 TD 的调用边界

BlockRT worker 只通过公开 facade 运行：

```python
model = Glm52MegaKernel(model_args, weights, tp_size=tp, tp_rank=rank)
logits = model.forward(info, input_ids, positions, None, None)
```

pipeline 不替换 `DAGCapture.build()` 或 `WeightLoader`，不改写 dense 前缀的
`n_routed_experts`，不为加载器单独裁剪 `first_k_dense_replace`。
callback、inactive-tile 调度和 static fusion 均由模型入口决定；pipeline 不覆盖它们。
如果模型的截断前缀路径出错，应修复模型或正式加载器。

`--mtp-steps 1` 或显式设置 `--no-mtp-fused-extend` 时，MTP 先通过
`forward_mtp_phase("mtp_prefill", ...)` 填充独立的 NextN cache，
再通过 `forward_mtp_sequence("mtp_decode", ...)` 执行每个请求一行的递归输入。
Golden 保存同一份 token、position 和 target hidden fixture，TD 复用该输入，
避免将主模型的误差混入 MTP 比较。`--mtp-steps 1` 对齐 Golden 的 hidden-only
语义，只比较 prefill hidden、final hidden 和 final position；此路径不运行
LM head/argmax，也不比较未写入的 draft token buffer。步数大于 1 时执行
greedy draft，并额外比较生成的 token。

权重加载要求双方
正式的 `load_glm5_2_weights(..., include_mtp=True)` 接口。当前参考版本的加载器
没有该参数，启用 `--mtp-steps` 会在通信初始化和 forward 前明确报错。
原先 pipeline 内的层号重映射、私有量化配置调用和手工 head 切分已移除；
应由正式 MTP 加载接口提供这些语义。

## 超时与结果判断

`--timeout` 是单个 worker 的最长等待时间，默认 7200 秒。`--heartbeat-seconds` 控制存活心跳间隔。
`--launch-timeout` 监控 TD 从 `TD_REPLAY_BEGIN` 到 `TD_REPLAY_END` 的用时，默认 1200 秒，设为 `0` 可关闭此监控。

命令只有在顶层 `comparison.json` 的 `passed` 为 `true` 且进程退出码为 0 时才算通过。以下信息都不能单独作为通过依据：

- 某个 rank 输出 `launch OK`；
- 只生成了 Golden 文件；
- 只有 `final_hidden` 通过；
- 某个中间边界通过。

`boundaries` 模式下，最早失败的边界是定位线索。应从该边界向前检查，直到找到第一个不一致的命名输出。

## 输出与缓存

默认目录结构为：

```text
Golden-mega/
  cases/<key>/                 # 可复用的 BlockRT Golden
    state.json
    request.pt
    complete.json
    rank_0/semantic/*.pt
  runs/<key>/<stamp>/          # 本次 TD 运行
    td.log
    comparison.json
    rank_0/semantic/*.pt
    rank_0/semantic/comparison.json
```

缓存 key 包含 checkpoint、层数、TP、输入、RoPE、参考源码和 CANN 版本信息。只有 `complete.json`、所有 rank manifest 和输出哈希都完整时才会命中。参考源码或构建产物变化后使用：

```bash
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py ... --force-golden
```

`--generate-only` 只生成或复用 Golden，不运行 TD，不能作为模型通过证据。

## 性能比较

每轮性能比较都重新运行 Golden，并用该轮请求测 TD。延迟 worker 始终关闭 `npu-smi` 采样。
Prefill 在双方各准备一次后计时。四项延迟都包含 replay 输入更新和模型调用，
按同一阶段、step、输入行数、K 和计时来源配对。Decode 和 MTP 只选双方已执行过
对应图的样本。每个样本取最慢 rank，再计算均值。MTP phase 仅统计 decode，
MTP sequence 统计完整 K 步。配对 step 可在 `performance.json` 中查看。

`--memory-sample-seconds` 默认为 `0`，跳过独立显存采样。设为正数后，pipeline 在
延迟和精度测量后额外启动 Golden、TD 两组 worker，以相同工作负载采集进程显存峰值。
例如 `--memory-sample-seconds 0.1` 将目标采样间隔设为 100 ms。
`--no-performance` 和 `--generate-only` 也不启动额外内存轮。
额外轮会再次加载权重和准备模型，增加测试总时长；其延迟不进入主表。
数值精度比较失败仍执行内存轮；worker 执行失败则结束测试，并保留已有测量。

表中的“NPU 进程显存观测峰值（下界）”来自这两组独立 worker：每次查询只统计
该 launcher 及其子进程，同一卡先相加，再取所有采样、所有卡的最大值，包含驱动
可见的 native 分配。优先并行执行各卡 `npu-smi info -t proc-mem -i <ID>`；
不支持、格式不兼容或无法匹配 worker PID 时回退至完整 `npu-smi info` 进程表。
只保存峰值和采样质量统计，不保存完整时间序列。每轮查询结束后才会开始下一轮，
实际间隔受管理命令耗时限制，未必达到 100 ms，也不能保证捕获瞬时绝对峰值。

`memory_measurement/{golden,td}/external_memory.json` 记录各卡峰值、有效样本数、
观测卡数、实际平均/最大间隔、查询耗时及回退原因。主 `performance.json` 引用
这两组内存结果；worker 未完整退出、卡数不全或查询出错时不计算显存比值，
已读到的峰值仍保留供诊断。PyTorch allocated 和 CPU RSS 继续取无采样延迟轮
推理结束时各 rank 峰值的最大值，均包含加载阶段，与独立轮的驱动显存统计范围不同。

## 失败排查边界

本 pipeline 只判断模型逐层输出，不再承载独立 HCCL、DCCI、参数物理布局或 storage alias 诊断。遇到通信算子自身失败时，使用对应的 `test_ascendc_*` 或 `test_all_gather_blade.py`；遇到模型边界不一致时，使用 `--scope boundaries` 查看最早失败层和边界。

如果多个 rank 没有同时进入 worker，先检查设备占用、CANN runtime 和端口；不要把通信环境诊断混入 Golden 模型验收结果。

## Python 工作负载接口

外部工具可加载本文件并调用 `get_pipeline_api(1)`。该接口只在执行工作负载时加载
Torch/NPU；参数解析、launcher 构造及 JSON 汇总本身可在无 NPU 环境使用。
`PipelineAPI.run_worker(args)` 与 CLI 共用 `_worker`，统一管理准备、固定输入缓冲、
decode/MTP、计时和资源清理。benchmark 不应直接调用或复制私有推理 helper。

可选 observer 是带 `target_complete(*, step, rows, builder)` 方法的 context manager。
回调发生在正式 target 调用完成等待之后、计时之外，预热不回调；builder 仅可在回调期间借用。
观察器不得执行模型、替换固定输入或接管 Session；回调失败必须使 workload 失败并进入正常清理。
`profile_observer()` 提供仓库内维护的 A5 采集器，保存原有 `prefill.json` schema。
`audit_outputs=True` 启用导出前的有限值/全零检查，`reuse_exports=True` 仅复用当前
worker 内内容身份一致的不可变编译产物，不共享 Session、SHMEM 或其他进程的设备状态。
