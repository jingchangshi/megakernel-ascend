# `models_blade` 架构分层、算子登记与模型隔离契约

> **定位**：本文档位于 `python/triton_dist/mega_kernel_ascend/docs/models_blade_architecture.md`，是由根目录 `AGENTS.md` 按路径路由触发的 `models_blade` 领域级常青规范。修改 `core/`、`models_blade/` 或 `models_blade/models/<arch>/` 前必须完整遵守本契约。

## 1. 严格下三角依赖分层（Strict Lower-Triangular DSM）

`models_blade/` 采用严格单向无环分层（`L0 → L9`）。运行时 `import` 只允许由高层指向低层；同层或跨层逆向类型注解必须置于 `if TYPE_CHECKING:` 块内。

| 层级 | 模块路径（相对于 `models_blade/`） | 职责边界 | 允许的运行时依赖上限 |
| :--- | :--- | :--- | :--- |
| **L0** | `tensor_meta.py`, `memory.py`, `shmem.py`, `input_shapes.py`, `profile_metadata.py`, `runtime_artifacts.py`, `inactive_experts.py` | 形状张量元数据（`ShapeTensor`, `ParameterSpec`）、存储重叠检测、对称内存堆基础结构与未激活专家校验 | 标准库、`torch`、`mega_triton_kernel.core` |
| **L1** | `tiling/**`, `weights/{layouts,binding_context}.py` | 硬件画像、算子 Tiling 规格（含 `packed_fp4.py`）、显式上下文权重绑定（`ShapeOnlyContext`, `RuntimeContext`）与 `register_weight_deriver` 钩子 | `L0` |
| **L2** | `op_builders/{_base,_checks,common,td/*,ascendc/*}.py` | 按后端（`common` / `td` / `ascendc`）与算子域正交拆分的 15 个无状态 Leaf Mixin（110 个构建方法）及操作数守卫 | `L0`–`L1`（**严禁**运行时导入 `model_builder`, `op_registry`, `tasks`, `compiler`, `driver`, `triton`） |
| **L3** | `op_registry.py`, `tasks/**`, `static_fusion.py`, `fusion_cache.py`, `tile_optimizer.py`, `decentralized_graph.py`, `compiler.py`, `driver.py`, `decentralized_runner.py`, `model_builder.py` | `ModelBuilder` 核心状态机、OpGraph/TileGraph 构建、静态融合、进程间 `flock` 编译锁、`aicpu` 与 `decentralized` 执行驱动 | `L0`–`L2` |
| **L4** | `providers/{contracts,builder,routed_builder}.py` | 模型无关图构建器 `BladeGraphBuilder`、TD/AscendC ABI 兼容性谓词、`@routed` 装饰器与 `RuntimeProviderBuilder` | `L0`–`L3` |
| **L5** | `engine/{cache,distributed_shmem,session,visualize}.py` | 编译会话 `CompiledSessionBuilder`、`RuntimePlan`、`ModelCache`、`SymmetricMemory`（`MK_*` 环境变量）与可视化导出 | `L0`–`L4` |
| **L6–L8** | *预留层*（规划中，当前仓库未落盘） | 为未来符号图编译器层（图 IR / 前端 / 通用 Pass / Emitter）预留的分层位点 | 落地后仅允许向下依赖 `L0`–`L5` |
| **L9** | `models/<arch>/**` | 具体模型结构定义、架构专属 `WeightDeriver` 注册、KV 状态封装及历史向后兼容只读薄垫片 | `L0`–`L8`（**严禁** `models/<arch_A>` 导入 `models/<arch_B>`） |

### 四条 AST 机械红线（由 `test/host/` 强制阻断）

1. **上三角逆向导入边数 = `0`**：非 `models/` 核心层禁止任何指向 `models_blade.models*` 的绝对或相对导入。
2. **模块依赖 Tarjan SCC 环数 = `0`**：`model_builder.py` + `op_builders/**/*.py` 的运行时导入图必须保持严格 DAG（无自环、无强连通分量 `len(scc) > 1`）。
3. **`op_builders/` 函数体内零延迟相对导入**：方法体内若需惰性导入 `L1` `tiling.ops.*` 校验器，**必须写完整绝对包路径**（如 `from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.rms_norm import validate_rms_norm`）；任何 `ast.FunctionDef` 内的 `from .xxx import ...`（`level > 0`）均会被 `test_model_builder_architecture.py` 直接判败。
4. **核心层模型硬编码词 = `0`（含 Docstring 与异常字面量）**：Python AST 会将模块、类、函数的 Docstring 解析为 `ast.Constant(str)`。非 `models/` 核心层的代码、Docstring 与报错文案严禁出现 `_FORBIDDEN_MODEL_TOKENS`（唯一白名单为 `_ALLOWED_LEGACY_ENV_STRINGS` 中的 3 个历史环境变量回退键）。

## 2. `ModelBuilder` 与 `op_builders/` 两级互斥及派发契约

1. **核心水位线与零算子直挂棘轮**：`model_builder.py` 行数严禁突破 **3,100 行**；`class ModelBuilder` 仅保留 `build_opgraph`、`build_tilegraph` 与 `BuilderCoreProtocol` 核心钩子（`_register_op`, `_allocate_tensor`, `_comm_tensor`, `_claim_comm_workspace`, `_default_matmul_wire_name`, `_ascendc_tiling`, `_unsupported`），严禁直接定义任何 `make_*` 方法。
2. **两级互斥防 Python MRO 静默遮蔽**：
   - **包导入期**：`op_builders/__init__.py` 调用 `_verify_disjoint_mixins(ALL_LEAF_MIXINS)` 遍历 15 个叶子 Mixin 的 `__dict__`，任何跨 Mixin 同名方法或属性立刻抛出 `TypeError`；
   - **单测期**：`test_model_builder_architecture.py` 校验 15 个 Mixin 的全部方法与 `ModelBuilder.__dict__` 交集为空，且精确匹配 `EXPECTED_MOVED_METHODS`。
3. **显式签名保真与双向动态派发**：`make_*` 必须保留具名参数签名，禁止退化为 `(*args, **kwargs)`。由于 `BladeGraphBuilder` 通过 `super().make_ascendc_*` 派发、而 `RuntimeProviderBuilder` 通过未绑定类调用 `ModelBuilder.make_*(self, ...)` 派发，Mixin 内只能经 `self._register_op(...)` 与 `self._ascendc_tiling(...)` 交互。

## 3. 新增算子（`Mode-K`）与新增模型（`Mode-M`）准入清单

### 新增算子全链路 6 步登记（`Mode-K`）
1. 在 `tiling/ops/` 与 `kernels/`（或 `tasks/`、`op_registry.py`）注册算子核与 Tiling 规格；
2. 在 `op_builders/td/<domain>.py` 及/或 `op_builders/ascendc/<domain>.py` 实现构建方法，调用 `_checks._assert_same_npu` 与 `_checks._assert_no_io_overlap`；
3. 在 `providers/{builder,contracts,routed_builder}.py` 补齐 `BladeGraphBuilder`、`ASCENDC_DEBUG_BACKENDS`、兼容性谓词与 `@routed`（**严禁在路由层偷偷插入隐式 dtype 转换或拷贝节点**）；
4. 若未来扩展至符号图 IR 层，同步更新对应 IR 算子表与校验器；
5. 将新方法名加入 `test/host/test_model_builder_architecture.py` 的 `EXPECTED_MOVED_METHODS`；
6. 若新建了任何子包目录（含 `__init__.py`），同步加入 `python/setup.py` `get_packages()` 并在 `test_blade_layering_and_parity.py` 补充包覆盖断言。

### 新增模型零底座侵入 5 步清单（`Mode-M`）
1. 若新模型缺少通用算子、Tiling 或编译 Pass，**必须先拆分并合入前置 `Mode-K` / `Mode-C` PR**；`Mode-M` PR 对非 `models/` 核心层的行为修改必须为 `0` 行；
2. 在 `models_blade/models/<new_arch>/` 独立建包，**严禁**导入或 `# Copied from` 复制其他 `models/<other_arch>/`；
3. 打包权重的拆分/转置派生统一在 `models/<new_arch>/weight_layout.py` 中通过 `register_weight_deriver(layout, fn, source_consumers=(...))` 注册，并显式传入 `ShapeOnlyContext` / `RuntimeContext`（严禁新增 `ContextVar`）；
4. 将 `triton_dist/mega_kernel_ascend/models_blade/models/<new_arch>` 加入 `python/setup.py` `get_packages()`，并将 `<new_arch>` 架构标识与专属派生布局名**单向追加**至 `test_blade_layering_and_parity.py` 的 `_FORBIDDEN_MODEL_TOKENS`；
5. 补齐纯 CPU 零真实权重 I/O 的合成形状构图单测（`test/host/`）及 NPU 双调度后端端到端精度对齐测试。

## 4. 垫片冻结、Mock 定位与双调度后端不变量

1. **兼容薄垫片只读冻结**：`models/glm5_2/{context,graph_builder,inactive_experts,runtime_adapters,symmetric_memory,tiling,visualize}.py` 及 `runtime.py` 中的历史重导出/`RuntimeModelBuilder` 垫片仅作过渡只读冻结（`runtime.py` 主体保留模型专属 `PagedKVState` 与 `Glm52Runtime` 装配），严禁向垫片写入新逻辑或从垫片路径导入底座符号。
2. **真实定义点 Patch 与 AST 单测同步**：`unittest.mock.patch` 必须锚定真实定义子模块（如 `models_blade.op_builders._checks._assert_same_npu`，禁 patch `model_builder`）；若移动 Mixin 方法，必须同步 `test/ops/` 中通过 `ast.parse` 抽取源码函数体的无设备单测。
3. **`aicpu` & `decentralized` 双后端硬约束**：集合通信 `tilecnt` 不得超过常驻核预算 `_intended_block_dim`（防设备侧静态队列死锁），工作区须经 `_claim_comm_workspace` 登记；MoE 算子须保留完整 `INT64[experts]` 图依赖端口与 `mark_no_reuse()` 生命周期保护；纯结构重构（`Mode-R`）必须通过固定起始指针下的 `build_opgraph()`、`_op_table` 与 `tiling_report_json` **100% 逐字节等价**校验。
