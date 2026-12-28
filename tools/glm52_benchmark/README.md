# GLM5.2 一键算子与 pipeline 性能测试

入口文件为 `glm52_benchmark.py`，本 README 提供使用说明。Python 文件可复制到仓库外，
用 `--repo-root` 指向待测的 Triton-distributed-ascend checkout。
两个文件位于同一个目录，拉取包含本次修改的 `bugfix` 分支后即可找到：

```text
tools/glm52_benchmark/
  glm52_benchmark.py
  README.md
```

不需要安装脚本。通过仓库提供的版本化 Pipeline API v1 执行工作负载，
不自行实现模型、Session、预编译、decode/MTP 循环或资源清理；运行时不改写仓库文件或系统环境配置。
不依赖开发机器桌面上的文件、临时验证脚本或额外的 C++ observer。

## 运行前提

- Linux Ascend A5/950 环境，已安装与当前 checkout 匹配的 TD、Torch/Torch NPU、CANN 和 native runtime。
- 按[仓库构建说明](../../README.md)准备依赖，按[AICore 插装说明](../../python/triton_dist/mega_kernel_ascend/docs/aicore_profiling.md)确认 native/bitcode 支持原有 task profiling。
  切换包含 native/compiler 变更的提交后，应先完成相应重编。
- 已激活该运行环境，`MEGA_KERNEL_HOME` 指向其已构建的 runtime artifacts；保留环境的库路径和编译器配置。
- 提供包含 target 和 NextN/MTP 权重的 checkpoint。模型权重、CANN、构建产物不随本工具提交。

脚本复用的 pipeline、请求构造和 runtime Python 模块都已由同一仓库提供，
无需从本地 report 目录复制其他文件；缺少必要接口时会提前报告。

## 一条命令得到三类结果

先激活已经完成 TD/CANN/native runtime 构建的 Python 环境，保留该环境设置的
`MEGA_KERNEL_HOME`、库路径和编译器配置，再运行：

```bash
# 在仓库根目录运行；输出目录可在中断后继续使用。
python tools/glm52_benchmark/glm52_benchmark.py \
  --repo-root . \
  --model-path /path/to/GLM5.2-checkpoint \
  --tp-size 8 \
  --output /path/to/benchmark-result \
  --outperf /path/to/benchmark-report
```

默认使用完整 target 层数，串行运行五项工作负载。五项统一使用 120-token 真实 Prefill、
3500-token 合成 KV 前缀、1500 个接受输出 token、7-step MTP、每轮固定接受 6 tokens
（包含 bonus），共 250 轮 Verify/Extend，capacity 默认 6144：

| 结果 | Prefill / Verify 轮数 / MTP steps | 算子选择 | AICore 插装 |
|---|---|---|---|
| 算子基线 | 120/250/7 | AscendC | ON |
| 算子对照 | 120/250/7 | TD | ON |
| pipeline Golden | 120/250/7 | Golden 原生算子 | OFF |
| pipeline 基线 | 120/250/7 | AscendC | OFF |
| pipeline 对照 | 120/250/7 | TD | OFF |

Target Verify 每轮输入 8 行（7 个 draft token 加 1 个 target token），fused MTP
直接消费当前 8 行窗口。KV 前缀每轮按接受数量推进，未接受的推测位置后续覆盖。
该测试使用分开的 Target Verify 和 fused MTP Extend 提交，不是联合 Verify/MTP 提交。

120-token Prefill 后，在计时外重复参考侧 packed KV 记录构造 3500-token 前缀；
对照配置使用相同种子。它不执行真实的 3500-token Prefill，不代表真实长文本 KV 内容。
Target 和 NextN 使用独立持久缓存；6144-token capacity 对应 48 列页表、49 个物理页
（包含保留的第 0 页）。`kv-lifecycle.json` 校验接受预算、各轮位置和存储稳定性，
并检查已提交前缀的抽样内容。

五项 workload 是最小断点单元，包括 `profile-ascendc`、`profile-td`、
`pipeline-golden`、`pipeline-ascendc`、`pipeline-td`。每项成功后会在
`stage-hashes/<stage>.json` 写入哈希。哈希由当前 benchmark/TD 提交、AscendC
runtime 提交、脚本内容和固定 workload 配置组成；下一次启动时，哈希一致且阶段
完整的 workload 直接复用，其他阶段单独重跑。可用 `--td-commit` 和
`--ascendc-commit` 显式提供无法从 Git checkout 自动解析的提交号。
benchmark 已合入主仓，默认 `TD commit` 记录被测 TD checkout 的当前提交 `HEAD`，
不再使用父提交。脚本在仓库外运行时，以 `--repo-root` 指定的 TD checkout 为准；
也可通过 `--td-commit`（或 `TD_COMMIT` 环境变量）显式指定实际被测源码版本。
离线分析继续沿用采集时记录的提交，不用当前分支覆盖历史版本。

如果输出目录已有 `suite.json`，脚本会校验整体 benchmark 哈希。提交、runtime、
脚本或请求配置变化会清理旧阶段并从头建立新的身份；目录存在但不是本工具的
结果会立即报错。任何 worker 或阶段失败都会立即停止后续 workload，并保留日志，
修复问题后重新执行同一命令即可从最近一个成功阶段继续。

`--outperf DIR` 生成一个独立的 `DIR/report.md`，同时包含算子看板和端到端三行
pipeline 表。端到端表用同一组调用计算各实现的均值和相对 Golden 的倍数。
Prefill、target decode 和 MTP fused extend 各有一张算子表，均列出 span、task work、调用数和 task 数。省略 `--outperf`
时报告写入结果目录的 `report.md`。

最终报告包含启动时间和结束时间，统一显示 UTC+08:00。断点续跑保留首次启动时间，
结束时间记录本次完成或阶段失败的时刻；离线重生成报告沿用采集时间，旧记录缺少时间时
显示“未记录”。报告不展示原始数据文件链接或存储位置说明。

所有 Markdown 报告只展示三项版本标识：`Golden commit`（参考 Megakernel/BlockRT
仓库提交）、`TD commit`（被测 TD 仓库提交）、`Script version (SHA256)`（采集时
实际运行脚本的文件内容哈希）。不再展示冗余的 current commit 或 benchmark identity
hash；内部断点哈希仍保留在 JSON 中。离线分析沿用采集版本，不用当前脚本版本覆盖
历史标识；旧数据缺少相应版本时显示 `unknown`。

每张表后附带完整的中文列说明，包含单位、公式、跨 rank 汇总方式和异常值语义。
报告分别解释 op 调用实例、逻辑 task/tile、worker、累计 span、task work 和整网时间，
以及同一 120/250/7 工作负载插装 ON 与 OFF 的区别；精度表单独说明比较方向与容差。

默认性能记录要求每个 rank 完整写出 502 次调用，包括 1 次 prefill、250 次
target verify 和 251 次 `forward_mtp_fused_extend()`（含 bootstrap）。Prefill 输入
120 行，其余 target 调用输入 8 行，每次 fused extend 使用 7-step MTP 配置。
逐算子采样不减少这些计时和精度记录。worker 进程即使退出码为 0，若
`performance.json` 缺少调用，benchmark 也会将该阶段标记为性能采集失败并停止，
不会用部分 rank 数据伪造端到端指标；精度仍单独记录。

需要把成功结果发布到 GitCode 时，设置仅存在于当前 shell 的 `GITCODE_TOKEN`，并加上
`--create-issue`。默认发布到 `Timi3/ascend-profiling-info`，标题使用 benchmark 结束时间
（UTC+08:00），格式如 `2026-12-08-11-45-02`；旧记录没有结束时间时使用发布时间。
可通过 `--gitcode-repo OWNER/REPO` 指定其他仓库：

```bash
export GITCODE_TOKEN=<TOKEN>
python tools/glm52_benchmark/glm52_benchmark.py \
  --repo-root . --model-path /path/to/GLM5.2-checkpoint --tp-size 8 \
  --output /path/to/benchmark-result --outperf /path/to/benchmark-report \
  --create-issue
```

只有五个 workload 的 worker 和阶段都成功、算子分析与完整计时记录检查成功时才会创建 Issue。
精度结果保留在报告中，不作为发布条件。部分模式、阶段失败或分析失败时跳过发布，
仍保留本地报告。普通运行与离线分析均使用同一发布条件。`gitcode-issue.json` 用于断点重启
幂等，避免同一份报告重复创建 Issue。Token 只从环境变量读取，不会写入结果文件。
发布调用 GitCode 的 `POST /api/v5/repos/:owner/issues`，请求体包含 `repo`，
通过 `PRIVATE-TOKEN` 头认证。发布失败时保留本地报告，写入脱敏的
`gitcode-issue-error.json` 并非零退出；不自动重试 POST，以免网络响应丢失时重复创建。
GitCode 发布请求直接跳过 TLS 证书校验，以兼容自签名证书链；无需额外参数。
可用下面的离线分析命令加 `--create-issue` 重新生成报告并发布，无需重跑五项 workload。

每项运行在新的 worker 进程中，由 pipeline 执行原有资源清理后退出；
下一项在前一组进程退出后启动。benchmark 不额外插入全设备同步或自行关闭 Session。
这样驱动、Session、SHMEM 和插装设备状态不会跨项残留。
八卡实测中，复用进程从插装切换到普通运行会报 507015；独立 pipeline 可通过。
因此不以复用设备状态换取少加载权重：TD target 每 rank 加载四次，Golden 一次。
各阶段共用一份 MTP 权重副本；编译缓存和公共模型文件缓存可复用。
权重加载、编译和资源回收均在模型调用计时之外。

TD 默认沿用当前环境的 Triton 编译缓存。可用 `--compile-cache-dir /path/to/local-cache`
给 TD worker 指定持久目录，复测时沿用同一路径。TA 按内容校验缓存，相同算子专门化
可跨阶段、跨次复用。插装开关会改变 dispatch，首次遇到新布局、算子或编译配置时仍需编译。
每项的总耗时记录在
`suite.json` 的 `workers.*.wall_seconds`，TD 的 dispatch 缓存命中和准备耗时可从
各 rank 的 `precompile.json`、`performance.json` 查看。

同一 TD worker 内还会复用已导出的不可变 DeviceFunction，避免 target、decode、
MTP 各张图重复执行相同专门化的 Python/IR 导出流程。该复用仅在当前工作负载生效，
按源码专门化、目标、核心类型、编译参数、环境和 runtime bitcode 身份区分，并核对
缓存文件的内容哈希。缺失、变化或 `TRITON_ALWAYS_COMPILE=1` 时正常重新导出。
每个 rank 的 `device-exports.json` 记录请求数、命中数和导出耗时；
`[SUITE_EXPORT_CACHE]` 同步输出摘要。它不复用模型图、Session 或运行时地址，
也不会跳过精度检查。不同源码/布局首次出现仍需编译，不能保证固定的提速倍数。

只需要逐算子看板时用 `--operator-only`，只需要三方 pipeline 表时用
`--pipeline-only`。算子模式运行 AscendC 和 TD 两个阶段。端到端模式使用 Golden、AscendC 和 TD，Golden 支持复用已有结果。

Golden pipeline 可以显式复用上一轮已完成的结果：

```bash
python tools/glm52_benchmark/glm52_benchmark.py \
  --repo-root . --model-path /path/to/checkpoint --tp-size 8 \
  --golden-cache-dir /path/to/previous-result/pipeline-golden \
  --pipeline-only --output /path/to/new-result
```

脚本会校验每个 rank 的 manifest、请求 key、输出目录及 decode/MTP 轮数和 fused extend 标记；
通过后直接复用 Golden trace、输出和性能文件，跳过 Golden 权重加载、MTP 权重处理、
图构建和执行。`--pipeline-only` 不要求提供 Golden cache：不提供时依次运行 Golden、
AscendC 和 TD；提供有效缓存时跳过 Golden。完整运行也可提供该参数。缓存只读，
源目录不会被修改。

显式复用会同时复用历史 Golden 性能文件，不是本轮新测 Golden 时间。比较设备负载、
频率或环境变化后的性能时，应省略该参数并使用新结果目录获取当前 Golden 基线；
同一目录的断点续跑也可能沿用此前成功阶段。

TD 和 Golden 均使用 pipeline 原有的进程组与模型通信路径。
benchmark 不再独立建立 Gloo 控制组或跨 rank 交换阶段状态；父进程检查 worker 退出码及各 rank 的状态文件。
模型与 workspace 生命周期由待测 checkout 的 runtime 和规划器管理，benchmark 不改写待测源码。
清理或设备执行失败时退出当前进程组，并立即停止后续 workload；日志和已完成阶段
仍会保留，重新启动可断点续测。
`--timeout` 是每个工作负载的预算。

五个 worker 结束后，精度比较、算子统计、pipeline 汇总和 Markdown 生成均在独立
CPU 子进程中执行。父进程每 30 秒输出 `[SUITE_ANALYSIS_HEARTBEAT]`，显示当前
配对、rank、张量或统计阶段；这只是存活/进度信息，不代表该阶段已成功。
`--analysis-timeout` 单独限制整个统计阶段，默认 1800 秒；超时会终止并回收统计子进程，
将 `suite.json` 的 `analysis.status` 标记为 `timeout` 并失败退出，不发布 Issue。
详细输出保存在 `analysis.log`，最新进度写入 `analysis-progress.json`。

逐算子默认只导出 1 次 Prefill、10 次 Decode、10 次 MTP 的 Metrics。
250 轮时统一抽取第 `25,50,75,100,125,150,175,200,225,250` 轮，两种 provider
和所有 rank 使用同一组选点；MTP 不将第 0 轮 bootstrap 计入这 10 次。
八卡两种 provider 共 336 份采集文件，原先全量为 8032 份，减少约 95.8%。
`--profile-samples N` 调整每阶段采样数，`0` 恢复全量采集；轮数不足 N 时保留全部正轮次。
预热和未选轮次跳过设备逐 Tile 读钟、写记录及 Metrics 回拷。选中的多卡调用在开始计时前同步各 Rank。
完整模型执行、精度比较和端到端计时仍覆盖 250 轮。独立 Pipeline 和 Golden 不增加采样同步。
算子累计时间与占比仅代表所列采样调用，不外推全量。采样数参与断点身份校验。
旧结果离线分析默认沿用原采集范围，不会自动丢弃历史调用。

逐算子统计默认按物理 rank 并行，最多 8 个 CPU 进程（八卡默认 8 个），
可通过 `--operator-analysis-workers N` 调整。每个进程逐调用累计指标，全部 rank、
全部选中调用均参与统计；主进程按 rank 顺序合并，避免在进程间传输海量 task。
进度显示 phase、provider、rank、step、已处理文件数及记录数，rank 日志另含吞吐。
`--accuracy-cpu-threads` 仍只控制精度比较使用的 PyTorch 线程。

默认生成算子表和精简的 schema4 `summary.json`，保留原始采集 JSON；
完整 task/invocation CSV 改为按需导出：加 `--export-operator-details`。
已有结果无需重跑 NPU，可执行：

```bash
python tools/glm52_benchmark/glm52_benchmark.py \
  --repo-root . --analyze-only <RESULT_DIR> --operator-analysis-workers 8
# 需要全部明细时，再加 --export-operator-details
```
`--analyze-only` 同样受此 watchdog 保护。

`add_rms_norm`、`rms_norm_dynamic_mxfp8`、`rms_norm_rope_scatter` 是不同的融合算子，
按表中的 provider 选择，脚本不会把它们一并改为另一种实现。
两套配置都显式请求 provider。MoE gate/up + SwiGLU UB 和 down + finalize UB
目前由 AscendC 实现，TD 配置通过 runtime adapter 使用相同实现。这两行仍参与算子统计，
报告标注 `AscendC fallback`，CSV 保留实际 provider。

算子工作负载由 AscendC 配置在采集算子时间的同时生成参考请求和输出，TD 配置重放这些请求。MoE UB 融合沿用模型开关，两条 UB 路由在 TD 配置中由 runtime adapter 回退到 AscendC。
Golden 使用其原生 RMSNorm，算子基线使用 AscendC RMSNorm，算子对照使用 TD RMSNorm。
需要所选 target 层的权重和恰好一层 NextN/MTP 权重，benchmark 默认选择完整 target，capacity 默认 6144。
端到端运行的 `--runtime-home` 指定 Golden 源码及构建产物，默认 `MEGA_RUNTIME_HOME` 或 checkout 旁的
`megakernel`。必须已构建并匹配当前 ABI；脚本记录参考 runtime 的文件哈希。
所有运行检查输出有限且 logits、final hidden 非全零。算子工作负载逐 rank 比较 target logits、hidden，以及 fused MTP 的 draft tokens、首步 hidden 和 top-k、末步 hidden 和位置。
端到端工作负载逐 rank 对三套配置两两比较 target 和 fused MTP 的同一组输出。
默认 `--atol 0 --rtol 0`，可按实际验收口径显式设置浮点容差，整数仍要求完全相等。

精度默认 `--accuracy-mode summary`：仍检查全部配对、全部 rank、全部输出和全部元素，
不抽样、不跳步。完全相同且有限的张量直接生成零误差摘要；其余张量分块计算误差、
超容差元素数和非有限元素数，避免原比较器的整张量临时结果和重复断言扫描。
shape、dtype、NaN/Inf 和缺失文件检查均保留，整数要求 dtype 相同且逐元素相等。
需要原比较器的详细错误和首个错误坐标时，使用 `--accuracy-mode full`。
统计子进程默认 `--accuracy-cpu-threads 1`，避免大量小张量比较反复启动大线程池；
可按机器调整。此设置只作用于统计子进程，不修改模型 worker、项目源码或环境配置。
两种模式的比较结果均写入 `accuracy.json`，实际加速幅度取决于张量规模和磁盘速度。

同一张卡/同一组卡上有其他计算任务时，数值只适合验证功能，不宜作为性能基线。
`--tp-size 8` 会启动八个物理 rank，不会在两卡机上自动模拟八卡。

## 结果 1：每次算子调用的累计 task 耗时对比

两套插装配置共享 120-token Prefill、合成长 KV 种子、RoPE 表和 checkpoint。
AscendC 运行生成全部 250 轮 Target Verify 的 token、位置及 MTP 输入，TD 使用同一份请求。
默认每个 rank 导出 1 次 Prefill、10 次 Target Verify 和 10 次 fused Extend 的 Metrics。
每个 fused Session 消费当前 8 个 target 行；bootstrap 使用 Prefill 末尾 8 行，
之前的前缀用于计时外预热。设置 `--profile-samples 0` 可导出全部 502 次调用。
AscendC 用同布局的占位输入预建 Session，正式输入写回固定缓冲。预编译、建图、MTP 的 KV 前缀填充和首次预热都在采集区间之外。

沿用原有 benchmark 命令和 `--profile-samples`。更新代码后需重建 TD 的设备 bitcode 和 C++ Session。
采样时，AI Core 复用任务完成屏障取时，先通知调度器和下游，再写入 TaskStat。
Observer 在计时结束并完成设备同步后，从 `runtime_report()['aic_context']` 读取并校验 Metrics，
直接保存含任务标签的 JSON，避免重复转储。

Prefill 产物写在 `operator-profile/analysis/`，decode 和 MTP 产物写在其 `decode/` 和 `mtp_fused_extend/` 子目录。

报告开头注明 NPU 型号和参与的物理 rank/card 数。算子主表按
`AscendC span/op × AscendC op 调用数` 的累计 span 从大到小排序，并显示累计毫秒数
和占所有 AscendC 算子累计 span 之和的比例；TD 同样显示累计毫秒数及占所有 TD 算子累计
span 之和的比例（每阶段、每个 provider 各自合计 100%）。汇总报告的「结果 1」包含 Prefill、Decode、MTP 三张算子表。
各阶段的详细报告还列出 tile/task 数差异。显示名称按 GLM5.2 runtime adapter 归一化，CSV 同时保留
`operator_raw_names` 以便回溯 native trace 名称。

| 列 | 定义 |
|---|---|
| AscendC span（us/op call） | 每次调用从最早 task 开始到最晚 task 结束的 span，再除以调用次数 |
| TD span（us/op call） | TD 配置下同一口径的每次调用平均 span |
| TD/AscendC | TD span per call ÷ AscendC span per call |
| AscendC / TD task work（us/op call） | 同类算子全部逻辑 task 耗时之和 ÷ 调用次数；包含并行 task 的累计工作 |
| AscendC op count | 所有 rank 的调用实例总数，不是单卡调用数 |
| AscendC span total（ms） | span（us/op）× 所有 rank 的调用数 ÷ 1000；未除以卡数 |
| AscendC span share（主表） | 该行累计 span ÷ 所有算子行的累计 span 之和，合计 100% |
| TD span total（ms） | TD span（us/op）× TD 所有 rank 的调用数 ÷ 1000；未除以卡数 |
| TD span share（主表） | 该行 TD 累计 span ÷ 所有算子行的 TD 累计 span 之和，合计 100% |
| ascendc_span_share / td_span_share（CSV） | 各 rank 的算子调用 span 累计之和 ÷ 各 rank 整网 task 首尾窗口之和；可能合计超过 100% |

task 数由各自 tiling 决定，不要求两种实现相同。每 task 均值保留在 CSV，
不再作为主表的性能比值；它不能代表处理相同输入的整算子延迟。
同一 replay 内的 `(op_id, tile_id)` 标识一个逻辑 task。
MIX task 可包含 cube/vector 多条记录，合并为该 task 的首次开始到最后结束，
避免把 28 个 task 重复计为 84 个。逐 task 时间、原始 worker 记录数可通过
`--export-operator-details` 导出。

主表以 op span 为主：一次调用全部 task 首次开始到最后结束，再除以模型内该类算子的调用次数。
跨 rank 汇总时，分子和分母均覆盖相同 ranks。调用次数包含 callback 完全跳过的调用，
其 span 为零。task work 作为辅助列，逐 task 求和后除以同一调用次数。
整网窗口是所有有效 task 的首次开始到最后结束，不是耗时总和。
算子可能重叠，CSV 中以整网窗口为分母的 span share 之和可能超过 100%；
主表以全部算子累计 span 为分母，各 provider 的占比之和为 100%。

每个 rank 在自己的时钟域中计算，span per call 和 task work per call 均在相同调用集合上汇总；
CSV 同时保留 rank 累计耗时的最小值、最大值和全部 rank 的原始总和。
占比用各 rank 的算子 span 累计除以各 rank 整网窗口之和。
不直接相减不同设备的时间戳。task total 相加会重复计算并行执行的时间，
因此主表反映算子关键路径，辅助列反映累计资源开销；task work 不等同于算子首尾 span 或整网延迟。

callback 完全跳过的调用 span 记零；若基线总耗时为零则倍数显示 `n/a`。
调用次数、task 数、跳过调用数均导出；TP1 identity 通信不会注册 task。
图顺序、provider、rank 或记录容量不匹配会报错，保留部分数据。
插装会改变执行行为，不能用这里的数值当成未插装的 TTFT/TPOT。

## 结果 2、3：Golden / AscendC / TD 的长 KV pipeline 性能

三组未插装工作负载显式设置 `ENABLE_PROFILE_AICORE=OFF`、`PROFILE_FILTER_LEVEL=0`、
`ENABLE_PROFILE=OFF`、`GLM52_TRACE_REPLAY=0`，避免 debug replay 额外等待 Session。
保留 pipeline 原有的 NPU Event 计时和完成同步。不安装算子 labeling/metadata 回调，不读取 Metrics。
TD 两种配置使用公开 `Glm52Runtime`，Golden 调用仓库现有 BlockRT worker；
三者使用相同 checkpoint、初始请求、8-row verify-shaped target 输入、NPU Event 计时、完成同步和性能聚合方法。
Golden 按 greedy token 选择及固定模拟接受长度生成 Verify token window、position 和 MTP hidden 请求；
两种 TD 配置都在计时循环前读取这同一份 trace，避免输入分叉。
不启动 120-token 的 Golden 算子插装测试。
trace 读取、写盘和性能报告均不在单次前向的计时范围内。

TD 启动期复用 Golden 请求准备 target prefill、8 行 verify-shaped target 调用、MTP 前缀和 fused extend 的
Session。Target 和 NextN 使用固定 48 列 block table 和独立的 49 页物理缓存；
KV 前缀从 3500 增长至 5000 tokens，并额外保留推测写入空间。
首轮在计时之外预热 target Prefill、填充 MTP 前缀 KV 并预热 fused Session；
合成长前缀的种子填充也不计入模型调用时间。

每个配置有 1 次计时的 Prefill、250 次 8-row Target Verify 和 251 次 7-step fused Extend，
共 502 次计时调用。
pipeline 报告给出：

- 主表展示 Prefill、缓存命中的 Target Verify 窗口耗时和 MTP fused Extend 均值。
- JSON 保存入选 step、每次调用耗时、缓存命中情况、内存峰值和各阶段耗时。
- 全量 Decode 均值保留在 JSON 的 `decode_all` 和 CSV 的 `decode_mean_ms` 中供诊断。

最终表固定三行：Golden、ascendc、td。每项有效时间后附本列的相对 Golden 倍数。
基准和候选均需完成相应调用并通过对应校验才计算倍数。参与比较的实现使用共同命中的
step，并校验输入行数、MTP steps、计时来源、KV 长度、页表宽度、接受长度和 selection。
Prefill 使用准备后的一次配对样本。
全套是否通过同时取决于 TD 对 AscendC 的直接精度比较。
多卡时先对相应调用取最慢 rank，再汇总均值。保留每个 rank 原始记录。
这些时间与原 pipeline 一样使用 NPU Event，**不是包含加载/编译的 TTFT，
也不是 SGLang 请求延迟或 MTP 接受率**。循环 wall time 单独保留。
外部 `npu-smi` 内存采样不在本工具中开启，避免管理查询影响时间。
每项在自己的进程中重置 PyTorch NPU 峰值；RSS 是该工作负载进程的生命周期峰值。
各实现的 workload setup 包含权重加载，预编译耗时另行记录；setup 不作为模型执行性能比值。
模型调用的 Prefill/Verify/MTP 均不包含加载时间。

报告另给出共同缓存命中的 Verify/Extend 轮次上的 `Model ms / accepted output token`：
两阶段耗时之和除以这些轮次接受的 token 数。它不包含 SGLang 调度、接受判断、采样和
HTTP 开销，也不测量真实接受率，不能作为实测服务 TPOT。

## 输出与失败处理

```text
result/
  suite.json                     # 五阶段状态、命令/插装环境、版本和脚本 SHA256
  stage-hashes/<stage>.json      # 每个已完成 workload 的可复用身份哈希
  gitcode-issue.json             # --create-issue 成功后的幂等发布记录
  gitcode-issue-error.json       # 发布失败时的脱敏错误；成功后删除
  analysis.log                  # CPU 精度/统计/报告子进程日志
  analysis-progress.json        # watchdog 显示的最新阶段、配对/rank/张量
  report.md                      # 三类结果总入口
  accuracy.json                  # 全部配对及逐 rank、逐张量精度指标
  accuracy.csv                   # 每个配对的精度摘要
  pipeline-performance.csv       # Golden / AscendC / TD 三组未插装 pipeline 汇总
  pipeline-performance.json      # 调用明细、缓存计数、内存和阶段状态
  pipeline-golden/rank_N/         # Golden 性能、实际请求 trace、输出和完成标志
  pipeline/request/              # 三组 pipeline 的同一份 120-token 初始请求
  worker-{profile,pipeline}-{ascendc,td}/
    td.log                       # 一个独立工作负载的完整日志
    rank_N/exports/
  pipeline-{ascendc,td}/
    rank_N/{performance,lifecycle,kv-lifecycle,kv-seed,output-audit,providers,stage-status}.json
    rank_N/kv-seed.pt             # 与参考侧一致的合成长 KV 种子
  operator-profile/
    request/
    {ascendc,td}/rank_N/stage-status.json
    ascendc/rank_N/              # AscendC 采集时保存的请求与参考输出
    {ascendc,td}/metrics/rank_N/{prefill,decode_*,mtp_fused_extend_*}.json
    {ascendc,td}/profile-metadata/
    analysis/{operators.csv,report.md,summary.json}
    analysis/{ascendc,td}_{tasks,instances}.csv  # 仅 --export-operator-details
    analysis/{decode,mtp_fused_extend}/
  <outperf>/report.md             # --outperf 指定时的独立汇总 Markdown
```

输出目录可以是新目录，也可以是此前被中断的同一结果目录；不会把不同提交身份的
结果混合使用。仓库内使用 `.cache/`。
各阶段共用临时 NextN 权重副本，结束后清理；原 checkpoint、请求 trace、
编译缓存、日志和输出保留。脚本实现只使用标准库；实际运行时，主进程的输入准备和
模型子进程都需要仓库运行依赖。离线算子分析不需要 Torch、CANN 或 NPU。

不会屏蔽原 finite 检查，额外检查 logits/final_hidden 是否全零。
算子或模型执行失败时立即非零退出并保存失败详情；修复后重启只重跑失败或哈希
不一致的阶段。
阶段之间只复用文件和编译缓存，不复用模型或设备上下文。
Golden trace 没有完整生成时，两种 TD pipeline 明确报缺失输入，不生成替代数据。
失败阶段的时间戳/计时可以保留作诊断，**不能作为有效性能结论**。
完整运行仅在五个阶段退出 0、调用数完整且算子分析完整时返回 0；精度失败会保留在
报告中作为诊断，不改变 workload 成功状态。当前发布条件也不以精度 PASS 为门槛，
因此创建了 Issue 不等于精度验收通过，必须另行检查报告中的 Accuracy。

有结果目录时，可用 CPU PyTorch 重新核对精度和生成看板。该操作读取已保存的
输出和计时，不启动 worker 或编译。若只传独立的 operator-profile 目录，可用
标准库重算原始 task 时间；缺少精度记录的结果只供诊断。
完整结果目录默认使用原运行记录的容差，可追加 `--atol` 或 `--rtol` 重新核对。

```bash
python glm52_benchmark.py --analyze-only /path/to/result
```

## 仓库变化与兼容性

无需把这两个文件放进待测仓库。`--repo-root` 选择其 Python 源码，
不复制、重置或改写 checkout，子进程使用同一个脚本绝对路径。
选算子列表从目标仓库的 adapter 自动读取，没有复制一张固定算子名单。
正常未插装路径只传显式 `op_backends`，不替换 provider 的实现方法。

benchmark 只加载 pipeline 的 `get_pipeline_api(1)`，不探测私有函数签名，
也不直接调用 `_ReplayInputs`、`_precompile_td_dispatches`、`_run_mtp_round`
等内部接口。缺少 v1 或版本不兼容时，在权重加载和 NPU 初始化前明确报错。
单独复制本 Python 文件和 README 时，目标 `--repo-root` 也必须包含该 API 及其仓库内观察器模块。

`PipelineAPI.run_worker()` 与 pipeline CLI 共用同一个 worker。它统一拥有权重加载、
固定输入缓冲、图/存储/Session 准备、冻结、target/MTP 调用、计时、导出和清理。
预构建和首轮执行使用同一套 replay 缓冲，不再由 benchmark 复制执行逻辑或猜测接口版本。
双方性能计时继续沿用被测 pipeline 的统计边界；setup 现在包含各自的权重加载。

逐算子采集通过 API 创建的 profile observer 实现。pipeline 在正式 target 或 fused MTP 调用完成并同步后、
计时区间外通知观察器，预热不触发通知。观察器只读取这次调用的 Metrics，不额外运行模型。
语义标签、native Metrics ABI、不可变 DeviceFunction 导出复用的适配代码由仓库内的
`glm5_2_pipeline_observers.py` 管理，不再嵌在可复制的 benchmark 脚本里。
其中语义标签和 metadata 包装只在插装 worker 作用域内生效，退出时恢复。
未插装 workload 不安装这些 profile 包装；独立 worker 的编译导出缓存仍可复用。

五阶段、断点哈希和输出目录结构保留；逐算子 summary 升为 schema4，移除内嵌的
全部 invocation 对象，改为算子聚合与逐调用整网 span，明细由可选 CSV 提供。
内核、模型生命周期或私有 helper 的后续变化，只需在 pipeline/API 一侧适配；
对外 v1 的参数、回调时机及 JSON 语义若发生不兼容变化，应提升版本并让旧客户端明确失败。
这不保证未来任意 ABI 变化都无需维护，但无需在 benchmark 再维护一套推理流程。

快速功能验证可显式缩小层数和物理 TP：

```bash
python tools/glm52_benchmark/glm52_benchmark.py \
  --repo-root . --model-path /path/to/checkpoint \
  --layers 4 --tp-size 1 --device-id 0 --output /path/to/new-smoke
```

仅缩小层数和物理 TP，仍执行完整的 120-token Prefill、3500-token 合成 KV 前缀、
1500-token 输出预算和 250 轮 Verify/Extend。不要将 capacity 缩小到 256：
它无法容纳此固定工作负载。4 层 TP1 结果不能替代整网/TP8 验收。

## 单独运行 pipeline 与路由默认值

Pipeline CLI 的 `--op-backends` 默认 `None`，不注入全量路由，沿用 runtime adapter
的选择；显式 `td` / `ascendc` 覆盖全部可路由算子，JSON 仅覆盖列出的算子。
benchmark 为建立两组对照，会显式请求 AscendC 和 TD，不能在 benchmark 入口再次覆盖路由。

```bash
python python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py \
  --full-model --tp-size 8 --tokens 120 --kv-prefix-tokens 3500 \
  --output-tokens 1500 --mtp-steps 7 --capacity 6144 \
  --model-path /path/to/checkpoint --golden-root /path/to/pipeline-result
# 需要全 TD 对照时追加 --op-backends td
```

旧 Golden fused MTP facade 的 `[1,128]` 页表形状检查由仓库内兼容模块在测试进程中
调整为当前页表宽度，保留计算和绑定校验，不修改安装文件。
适配结果与原方法源码哈希记录在 `golden-page-compatibility.json`；无法识别预期检查时直接失败。
