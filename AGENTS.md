# AGENTS.md — MegaKernel Ascend Global Engineering Contract

> **常青单点入口（Single Root · Evergreen · Tool-Agnostic）**：
> - 全仓**仅根目录**设此唯一 `AGENTS.md`（严控 `<= 120` 行且 `<= 5,500` UTF-8 字节）；严禁子目录设 `AGENTS.md`，严禁提交 `.agents/`、`.claude/`、`.cursor/`、`CLAUDE.md` 等私有配置，严禁写入临时分支或具体 PR 编号。
> - 本文件仅定义**全仓通用公理与目录路由**；修改子系统前**必须**先读第 1 节对应文档。

## 1. 子系统路径路由表（按触碰目录按需下钻）

| 触碰目录范围 | 子系统边界与硬约束 | 必读领域文档 / 入口 |
| :--- | :--- | :--- |
| `csrc/`, `include/`, `lib/`, `shmem/`, `3rdparty/` | C++ MLIR/HIVM 通道、Driver 与对称内存；须原生重编译与真机回归 | `.clang-format`、`code-format.sh` |
| `python/.../kernels/`, `tasks/`, `tiling/` | AscendC / TLA 算子核与 Tiling；严守片上预算与编译锁确定性 | `python/triton_dist/mega_kernel_ascend/docs/megakernel_auto_tilling_guide.md` |
| `python/.../core/`, `models_blade/`, `models/` | 图引擎、双调度、算子路由与模型隔离舱；严守单向无环分层 | **`python/triton_dist/mega_kernel_ascend/docs/models_blade_architecture.md`** |
| `python/.../tools/`, `dev_tools/`, `perf_unified/` | Profiling、Trace、评测与静态门禁；默认路径零运行时开销 | `python/triton_dist/mega_kernel_ascend/docs/aicore_profiling.md` |
| `python/setup.py`, `test/`, `unittest/` | `setup.py` 白名单**不打包 `test/`**；`test/host/` 纯 CPU 运行并用 `_file_import.py` 加载 | `python/triton_dist/mega_kernel_ascend/test/Makefile` |

## 2. 三条全局工程公理

1. **先减后增**：禁堆砌无故障场景的 `try/except` 吞错、未声明 fallback、`*_v2.py`/`*_backup.py` 影子文件或 `# Copied from` 复制。
2. **机械门禁优先**：确定性边界固化入 `test/host/` 与 `dev_tools/check_agent_harness.py`，依 `[REMEDIATION]` 闭环自愈。
3. **单一变更轴**：每个 PR 仅归属下表唯一主类；跨类需求按 `Mode-R → Mode-K / Mode-C → Mode-M` 拆为 Stacked PR。

## 3. 全仓六类正交 PR 准入契约（MECE）

PR 顶部须含人类手写 **3–5 行架构意图与回滚方案** + `--receipt` 回执；Commit 尾部带 `Assisted-by: <tool>/<model>`。

| 模式 | 覆盖范围与物理禁区 | 机械准入判据（Oracle）与检视焦点 |
| :--- | :--- | :--- |
| **Mode-R（重构）** | 模块解耦、搬迁、清理；**禁改**数学逻辑、调度、精度或 ABI | 图序列化/编译产物 **100% 等价** + 棘轮 `0` 违例；仅审职责边界 |
| **Mode-K（算子）** | 算子核、Tiling、构建与路由（建议 `<= 400` LoC）；**禁写**模型词与隐式拷贝 | 全链路登记 + `setup.py` + 毒化回放 + 双后端 `atol=0, rtol=0` + 同卡测速 |
| **Mode-C（编译运行时）** | C++/MLIR、`shmem/`、图优化、双调度、符号图 IR 与通用 Pass；**禁塞**模型特判 | 原生编译 + Host 不变量单测 + NPU 多卡（TP/EP）并发防死锁与双后端零误差 |
| **Mode-M（模型）** | 仅限 `models/<arch>/**`、模型单测、`setup.py` 与禁止词追加；**核心层 0 行为修改** | 零跨模型互导、新模型词入禁止表、CPU 构图单测 + NPU 端到端对齐基准精度 |
| **Mode-B（修缺陷）** | 任一层功能、精度、死锁或打包故障的最小根因修复；**禁吞异常掩盖症状** | 强制附 **Fail-Before / Pass-After** 最小复现回归单测 |
| **Mode-I（基建文档）** | Profiling、评测、静态门禁、测试框架、CI 与 `docs/`；**零单工具私有锁定** | 静态门禁全绿 + 新增门禁正负例单测 + 安装态 `make test_host` 通过 |

## 4. 反测试作弊红线与提交前必跑门禁

1. **禁买绿灯**：禁调大 `atol`/`rtol`、加 `@skip`/`expectedFailure`/`xfail`、删断言或吞异常。
2. **禁自授豁免**：`AGENTS.md`、`docs/` 契约、`check_agent_harness.py` 及 `test/host/` 棘轮受 `CODEOWNERS` 保护，仅许单向收紧。
3. **禁伪造核心**：禁 `MagicMock`/`SimpleNamespace`/`__new__` 绕过真实构造器；`mock.patch` 须锚定真实定义模块。

并行会话须用独立 `git worktree`。推送前导出 `--review-brief` 交**全新上下文**只读会话按 `file:line` 挑刺，并跑通下方门禁（`Mode-K/C/M` 及设备侧 `Mode-B` 另须在 NPU 跑通 `make -f python/triton_dist/mega_kernel_ascend/test/Makefile ci`）：

```bash
python3 python/triton_dist/mega_kernel_ascend/dev_tools/check_agent_harness.py --strict-diff --receipt
python3 python/triton_dist/mega_kernel_ascend/dev_tools/check_agent_harness.py --review-brief
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES= \
  python3 -m unittest discover -s python/triton_dist/mega_kernel_ascend/test/host -p "test_*.py" -v
```
