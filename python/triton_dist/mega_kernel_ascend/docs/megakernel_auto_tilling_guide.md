# Megakernel Auto Tiling 框架说明与算子接入指南

本文描述 `mega_kernel_ascend` 当前可用的 megakernel auto tiling 框架。文档同时面向两类读者：

- 模型与框架开发者：了解一个算子从 `make_*()` 注册到选择 tiling、编译、生成 TileGraph、下发运行时参数的完整链路。
- 算子开发者：为新 compute 选择已有 tiling 行为，或实现新的 tiling 插件，并保证 contract、codegen、kernel 和运行时 ABI 一致。

本文只说明已经由当前代码实现的行为。特别需要先明确：

- `prune=True` 会生成候选、做硬件资源过滤并使用解析代价模型排序，结果是 `origin="provisional"`，不是设备实测结果。
- `autotune=True` 预留给“编译并实测多个候选后选最快值”的能力；当前尚未实现，会明确抛出 `NotImplementedError`。
- `autotune=False` 不测量候选，只取候选表中第一个通过校验和硬件过滤的值。
- 默认不启用候选探索，而是使用算子插件的 `baseline()`。

## 1. 框架解决的问题

Megakernel auto tiling 中，一个算子的切分同时影响编译产物和运行时调度。框架将它们分成三个角色：

| 角色 | 含义 | 例子 | 生命周期 |
|---|---|---|---|
| `InnerBlock` | compute 内层一次处理的块大小，决定 constexpr 和片上常驻资源 | `BLOCK_N`、`BLOCK_SIZE_M/N/K` | 编译时写入生成源码；改变后需要重新编译 |
| `TileGeometry` | 外层一个 tile 覆盖的逻辑范围，决定 TileGraph 如何拆分工作 | `TILE_ROWS`、`TILE_M`、`TILE_N` | 运行时参数；在相同 `InnerBlock` 下可复用编译产物 |
| runtime derived state | 根据当前 tensor shape 和完整 selection 推导的运行时值 | `M/N/K`、`NUM_TILES_N`、`tilecnt`、`packed_args` | 每次构图时重新计算，不是用户配置的第二份数据源 |

这里的 runtime derived state 是 `resolve()` 的输出概念，不是 contract 中第三组可选字段；contract 的选择字段只有 `inner_block_fields` 和 `tile_geometry_fields`。

这种划分有两个直接结果：

1. 编译签名由 compute、运行时 ABI 和 `InnerBlock` 决定；仅修改 `TileGeometry` 不会改变 codegen 注入的 constexpr。
2. plan 保存 `InnerBlock + TileGeometry`，回放时仍针对当前 shape 重新执行 `resolve()`，重新得到 `tilecnt` 和 ABI payload。

框架还统一处理以下工作：

- 用户约束和 `triton.Config` 的规范化；
- 候选生成、去重和数量限制；
- AIV 的 UB、AIC 的 L1/L0A/L0B/L0C 容量过滤；
- 确定性的解析代价排序；
- 每个算子的 runtime args 打包和设备侧寻址；
- 根据每个 tile 的 tensor footprint 建立 TileGraph 依赖；
- tiling 决策报告、plan 导出和严格回放；
- 算子 tiling 插件与 task/codegen 的自动发现。

### 1.1 快速使用

调用入口保持 `make_*() → compile() → run()`：

```python
from triton_dist.mega_kernel_ascend.models_blade import ModelBuilder

builder = ModelBuilder()
op_id = builder.make_matmul(a, b, output)

# make_* 完成后即可检查结构化 tiling，无需等待设备 launch。
decision = builder.tiling_report()[op_id]
print(dict(decision.resolved.inner_block))
print(dict(decision.resolved.tile_geometry))
print(dict(decision.resolved.runtime.args))
print(decision.resolved.tilecnt)

builder.compile()
builder.run(device_id=0)
```

只想构图、检查 contract、导出 OpGraph/TileGraph 或查看 tiling decision 时，可以停在 `make_*()` 之后，不需要执行设备 launch。候选预排序、显式参数和 plan 用法见第 5 节。

## 2. 总体架构

### 2.1 模块分工

```text
models_blade/
├── model_builder.py
│   └── 公共 make_* API、选择流程、OpGraph/TileGraph、compile/run
├── op_registry.py
│   └── 算子注册视图及 compute/codegen/contract 一致性检查
├── tasks/
│   ├── __init__.py
│   └── <op>.py
│       └── codegen_<op>() 与 registry.register_op(...)
└── tiling/
    ├── __init__.py          稳定公开 API
    ├── types.py             核心不可变数据类型、contract 与统一校验
    ├── selector.py          候选编排、配置导入、资源过滤入口、评分
    ├── hardware.py          硬件画像、设备查询、容量硬约束
    ├── catalog.py           tiling 插件发现、注册和完整性校验
    ├── plan.py              plan 序列化、加载、查找和回放校验
    └── ops/
        ├── __init__.py      按模块名确定性发现插件
        ├── _base.py         固定 InnerBlock、行切分的公共实现
        ├── _contracts.py    共享 contract 工厂
        ├── _selection.py    selection 合并与固定值校验
        └── <op>.py          算子族自己的 shape、候选、模型和 footprint

kernels/<op>.py              设备 compute；读取 args，使用 constexpr
core/registry.py             OpSpec、OpIOPolicy 和中心 registry 数据类型
core/task_base.py            OpTask，其中只保存 codegen 所需的 InnerBlock
core/code_generator.py       生成 op_id 分发和 args 指针选择逻辑
models_blade/driver.cpp      将 per-op ABI payload 复制到 AicCtx
```

`tasks/` 和 `tiling/ops/` 都采用目录扫描，不维护中心 import 列表。新增公开 `.py` 文件后：

- task 模块在导入时执行 `registry.register_op(...)`；
- tiling 模块导出不可变元组 `TILING_SPECS = (...)`；
- catalog 首次访问时加载并验证全部插件。

以下划线开头的模块被视为内部公共组件，不作为独立插件扫描。

### 2.2 端到端控制流

```text
用户调用 ModelBuilder.make_*() / make_op()
                 │
                 ▼
        core.registry.OpSpec
 compute + codegen + tiling_spec_key + IO policy
                 │
                 ▼
       catalog.get_tiling_spec(key)
                 │
                 ▼
 TilingRequest 规范化并按 TilingContract 分角色
                 │
                 ▼
 TilingProblem(inputs, outputs, hardware,
               intended_block_dim, semantic_attrs)
                 │
                 ▼
       SelectionSourceChain 查询 plan
           │命中                  │未命中
           ▼                      ▼
  校验并恢复 selection       按 TilingOptions 选择路径
                                  ├── builtin: baseline()
                                  ├── default_config: 取首个可行候选
                                  └── provisional: 生成、过滤、排序
           │                      │
           └──────────┬───────────┘
                      ▼
          spec.resolve(problem, selection)
                      │
                      ▼
       RuntimeTiling(args, tilecnt)
                      │
                      ▼
       ResolvedTiling + TilingDecision
          │                         │
          ├── InnerBlock → OpTask → codegen → .o/.npubin
          ├── tilecnt/footprint → TileGraph
          └── args → contract.pack() → packed_args
                                      │
                                      ▼
                         64-byte per-op runtime slot
                                      │
                                      ▼
                           driver → AicCtx → kernel args
```

所有正常入口最终都汇合到“完整 `TilingSelection` 经 `resolve()` 得到 `RuntimeTiling`”这一条路径。候选、plan 和用户固定值不会各自维护 `tilecnt` 或 packed bytes。

## 3. 核心数据模型

### 3.1 类关系

```text
TilingContract
├── inner_block_fields: frozenset[str]
├── tile_geometry_fields: frozenset[str]
├── packed_layout: PackedLayout
└── config_aliases: Mapping[str, str]

TilingRequest                         TilingProblem
├── inner_block: partial Mapping      ├── op_type
├── tile_geometry: partial Mapping    ├── inputs / outputs
└── tiling_spec_key                  ├── hardware
                                      ├── intended_block_dim
                                      └── semantic_attrs
             │                              │
             └──────── selection ───────────┘
                            │
                            ▼
TilingSelection                       RuntimeTiling
├── inner_block: complete Mapping      ├── args: shape-specific Mapping
└── tile_geometry: complete Mapping    └── tilecnt
             │                              │
             └──────────────┬───────────────┘
                            ▼
ResolvedTiling
├── contract
├── selection
├── runtime
└── packed_args property = contract.pack(runtime)

ResolvedTiling + selection diagnostics → TilingDecision
```

这些 dataclass 都是 frozen 对象。传入的 mapping 会先复制，再包装成只读映射；序列会转换成 tuple。这样可以防止调用方在决议后修改原始 dict，导致 codegen、TileGraph 和 runtime payload 看到不同值。

### 3.2 `TilingRequest`

`TilingRequest` 表达用户的部分约束，而不是完整结果：

```python
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingRequest

request = TilingRequest(
    inner_block={"BLOCK_SIZE_M": 64},
    tile_geometry={"TILE_M": 128, "TILE_N": 256},
)
```

字段必须放在 contract 声明的角色中。把 `TILE_M` 放入 `inner_block`，或把 `BLOCK_SIZE_M` 放入 `tile_geometry`，都会被拒绝。框架不会依赖字段名前缀猜测角色。

普通请求中，`inner_block` 和 `tile_geometry` 是选择约束；`tiling_spec_key`
只能指定 catalog 中的 canonical key。`tilecnt` 和 packed bytes 是 resolve 的派生
结果，不能由普通请求输入。

当前不提供 raw packed args 逃生口。需要底层调试能力时，应建立与普通请求、plan、
候选生成完全隔离的 API。

### 3.3 `TilingSelection`

`TilingSelection` 是可以执行 resolve 的完整选择：

```python
TilingSelection(
    inner_block={
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
    },
    tile_geometry={"TILE_M": 128, "TILE_N": 256},
)
```

它只保存选择变量。shape 和由 shape 推导的字段不能塞回 selection，否则会形成双数据源。

### 3.4 `RuntimeTiling` 与 `ResolvedTiling`

`OpTilingSpec.resolve(problem, selection)` 返回：

```python
RuntimeTiling(
    args={
        "M": M,
        "N": N,
        "K": K,
        "TILE_M": 128,
        "TILE_N": 256,
        "NUM_TILES_N": ceil_div(N, 256),
    },
    tilecnt=ceil_div(M, 128) * ceil_div(N, 256),
)
```

`ResolvedTiling` 将 contract、selection 和 runtime 组合起来，并提供：

- `inner_block`、`tile_geometry` 的只读快捷属性；
- `tilecnt` 的快捷属性；
- `packed_args`：按 `PackedLayout.fields` 的固定顺序，将 `runtime.args` 编码为 little-endian int32。

### 3.5 `TilingProblem`

selector 不理解某个算子的 M、N、K 含义，只传递只读上下文：

- `op_type`；
- 输入和输出 tensor；
- `HardwareProfile`；
- 期望的 `block_dim`；
- `semantic_attrs`，例如 norm 的 epsilon。

shape 解释由具体插件负责。这一边界避免新增算子时修改中心 selector。

## 4. Contract：参数角色和运行时 ABI

`TilingContract` 是 compute、codegen、selector、plan 和 driver 之间的协议。它声明：

- `inner_block_fields`：必须通过 `OpTask.inner_block` 注入 codegen 的字段；
- `tile_geometry_fields`：可由用户、候选生成或 plan 选择的运行时 geometry；
- `PackedLayout.fields`：runtime args 的字段集合与 ABI 顺序；
- `config_aliases`：仅用于把外部 config 拼写转换为 canonical 名称。

例如矩阵乘 contract 的职责可以表示为：

```text
InnerBlock fields:
  BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K

TileGeometry fields:
  TILE_M, TILE_N

Packed runtime layout:
  M, N, K, TILE_M, TILE_N, NUM_TILES_N
```

contract 不负责“选哪个值”。插件负责生成/接受 selection，并通过 `resolve()` 构造严格匹配有序 `PackedLayout.fields` 的 runtime args。

`PackedLayout.pack()` 会同时检查缺字段和多字段。ABI 顺序不是 dict 顺序，而是 `PackedLayout.fields` 的声明顺序。每个字段固定编码为 4 字节有符号整数。

### 4.1 当前内置 contract

| 算子切分类型 | InnerBlock | TileGeometry | runtime args | tilecnt |
|---|---|---|---|---|
| 1D elementwise | `BLOCK_N` | `TILE_N` | `N, TILE_N` | leading rows × `ceil(N / TILE_N)` |
| row elementwise | `BLOCK_M, BLOCK_N` | `TILE_ROWS` | `M, N, TILE_ROWS` | `ceil(M / TILE_ROWS)` |
| add + RMS norm | `BLOCK_M, BLOCK_N` | `TILE_ROWS` | `M, N, TILE_ROWS` | `ceil(M / TILE_ROWS)` |
| row argmax | `BLOCK_N` | `TILE_ROWS` | `BATCH, VOCAB_SIZE, TILE_ROWS` | `ceil(BATCH / TILE_ROWS)` |
| row cumsum | `BLOCK_N` | `TILE_ROWS` | `ROWS, N, TILE_ROWS` | `ceil(ROWS / TILE_ROWS)` |
| row concat | `BLOCK_M, BLOCK_N` | `TILE_ROWS` | `M, N1, N2, TILE_ROWS` | `ceil(M / TILE_ROWS)` |
| dynamic MX quant | `BLOCK_M, BLOCK_N` | `TILE_ROWS` | `M, N, TILE_ROWS` | `ceil(M / TILE_ROWS)` |
| dynamic MX quant 3D | `BLOCK_M, BLOCK_N` | `TILE_EXPERTS` | `M, N, TILE_ROWS`（拍平行 ABI：M=`E*M`、N=K、TILE_ROWS=`TILE_EXPERTS*M`） | `ceil(E / TILE_EXPERTS)` |
| MoE finalize routing | `BLOCK_H`（原生列块向上取 2 的幂） | `TILE_ROWS`（原生行分块） | AscendC CutH 的 29 个 int64 字段 | `usedCoreNum` |
| RMS norm + dynamic MXFP8 | `BLOCK_M, BLOCK_N` | `TILE_ROWS` | `M, N, TILE_ROWS` | `ceil(M / TILE_ROWS)` |
| MN matmul | `BLOCK_SIZE_M/N/K` | `TILE_M, TILE_N` | `M, N, K, TILE_M, TILE_N, NUM_TILES_N` | `ceil(M/TILE_M) × ceil(N/TILE_N)` |
| N-only matmul | `BLOCK_SIZE_M/N/K` | `TILE_N` | 与 MN matmul 相同；`TILE_M=M` 由 shape 推导 | `ceil(N / TILE_N)` |

1D elementwise 中的 `N` 是最后一维宽度；前导维度展平成 row 数并参与 `tilecnt`。每个 tile 只处理一个 row 的 `TILE_N` 列，kernel 再以 `BLOCK_N` 为内循环推进。

row 类算子中，`TILE_ROWS` 是一个 tile 覆盖的外层行数，`BLOCK_M/BLOCK_N` 是 kernel 内部向量化块。二者不是同一个概念。

矩阵乘中，tile id 按 `NUM_TILES_N` 解码为 `(pid_m, pid_n)`；kernel 在 `TILE_M × TILE_N` 外层窗口中按 `BLOCK_SIZE_M × BLOCK_SIZE_N` 循环，并以 `BLOCK_SIZE_K` 推进 K 维。

### 4.2 当前算子与 tiling 插件的绑定

`op_type` 与 tiling 行为通过 `OpSpec.tiling_spec_key` 显式绑定。当前注册关系为：

| `op_type` | tiling spec key | 计算/布局特点 |
|---|---|---|
| `add` | `add.rows` | 二维 row elementwise |
| `add_1d` | `add.1d` | 最后一维切分的 1D elementwise |
| `equal_scalar_1d` | `equal.1d` | 最后一维切分的 1D equal |
| `abs` | `add.rows` | 与 add 相同的二维 row elementwise 调度 |
| `concat_d` | `concat_d.rows` | 两个输入列宽均为 runtime shape 的 row copy |
| `silu_mul_up` | `silu_mul_up.rows` | row elementwise，输入最后一维由 gate/up 两半组成 |
| `add_rms_norm` | `add_rms_norm.rows` | row reduction |
| `arg_max_v2` | `arg_max_v2.rows` | 按 batch row 切分，词表宽度通过 runtime args 传入 |
| `cumsum` | `cumsum.rows` | 合并前导维度为 rows，沿最后一维逐行 scan |
| `dynamic_mx_quant` | `dynamic_mx_quant.rows` | row 量化：bf16 入 / fp8 出，E8M0 scale 按对（pair-packed `[M, S, 2]`，S=ceil(N/64)），沿最后一维每 32 元素一块 |
| `dynamic_mx_quant_3d` | `dynamic_mx_quant_3d.experts` | 3D `[E, M, K]` 量化，coarse tile 覆盖整数个 expert，scale 布局 `[E, M, S, 2]` |
| `moe_gating_topk` | `moe_gating_topk.rows` | GLM 全输出 sigmoid 路由：256 个专家、Top-8、FP32 输入和 bias，输入及权重经 BF16 舍入，逐行原生分块 |
| `moe_init_routing_v3` | `moe_init_routing_v3.rows` | 预排序 BF16 → MXFP8，Top-8、H 为 1024 的倍数，按原生索引批次与列分块 |
| `moe_finalize_routing_v2` | `moe_finalize_routing_v2.rows` | BF16 Top-8 CutH（key 20033），按 GLM 舍入顺序加残差 |
| `rms_norm_dynamic_mxfp8` | `rms_norm_dynamic_mxfp8.rows` | FP32/BF16 RMS row reduction 后按 32 元素量化，scale 为 flat `[M, ceil(N/32)]` uint8 E8M0 bytes |
| `Matmul`, `matmulA5` | `matmul.mn.kn` | B 为 `[K, N]`，MN tile-id 分解 |
| `matmul_colmajor`, `qkv_proj`, `o_proj` | `matmul.mn.nk` | weight 为 `[N, K]`，MN tile-id 分解 |
| `mlp_fc1` | `matmul.mn.nk.fc1` | FC1 专用 compiled block，weight 为 `[N, K]` |
| `mlp_fc2` | `matmul.mn.nk.fc2` | FC2 专用 compiled block，weight 为 `[N, K]` |
| `matmul_lmhead` | `matmul.n.kn` | B 为 `[K, N]`，只沿 N 切分 |

多个 `op_type` 可以复用同一 spec；同一 kernel family 也可以因 compiled block、weight layout 或 tile-id 分解不同而绑定不同 spec。判断依据是调度语义，而不是算子名称是否相似。

## 5. 用户接口和选择语义

### 5.1 默认行为

```python
builder = ModelBuilder()
op_id = builder.make_matmul(a, b, out)
```

默认路径调用插件的 `baseline(problem, request)`。它不枚举候选，也不要求完整硬件画像。当前固定 InnerBlock 的插件会使用自己的 compiled block 和默认 geometry，再应用用户明确给出的约束。

如果没有硬件画像，`intended_block_dim` 回退为 24；提供画像时默认取 AIC 数量。这里使用 AIC 数量是因为 megakernel 的调度单元是 AI Core，即使 AIV 数量通常更多，launch 的 `block_dim` 仍按 AIC 侧计数。

### 5.2 直接指定 tiling 参数

各算子的 `make_*()` 接口可以直接接收常用的 tiling 参数：

```python
builder.make_matmul(
    a,
    b,
    out,
    BLOCK_SIZE_M=64,
    BLOCK_SIZE_N=128,
    BLOCK_SIZE_K=64,
    TILE_M=128,
    TILE_N=256,
)
```

也可以传递结构化请求：

```python
builder.make_op(
    "Matmul",
    [a, b],
    [out],
    tiling=TilingRequest(
        inner_block={"BLOCK_SIZE_M": 64},
        tile_geometry={"TILE_M": 128, "TILE_N": 256},
    ),
)
```

同一个字段不能既在 `tiling=` 中给出，又通过平铺参数给出冲突值。当前内置插件的 InnerBlock 是固定的，因此不同于固定值的 InnerBlock 约束会直接报错；它不会被静默改回默认值。

当用户固定 contract 的全部 geometry 维度时，候选唯一，decision 的 `origin` 为 `pinned`。

### 5.3 使用候选表

候选表可由 dict、`TilingRequest` 或 `triton.Config` 组成：

```python
configs = [
    {"TILE_M": 64, "TILE_N": 128},
    {"TILE_M": 128, "TILE_N": 256},
]

builder = ModelBuilder(
    tiling_options=TilingOptions(prune=True, max_candidates=8),
    hardware=HardwareProfile.pinned("910B"),
)
builder.make_matmul(a, b, out, configs=configs)
```

也可以按 `op_type` 预注册候选空间：

```python
builder.set_configs("Matmul", configs)
```

config key 通过目标 contract 规范化。矩阵乘可把外部的 `BLOCK_M/N/K` 映射为 `BLOCK_SIZE_M/N/K`，但 alias 是 contract 局部规则，不是全局字符串替换。一个 config 同时使用 alias 和 canonical 名设置同一字段会被拒绝。

CUDA/ROCm 风格的 `num_warps`、`num_stages`、`num_ctas`、`maxnreg` 和 `pre_hook` 在 megakernel auto tiling 中没有对应语义。框架会记录并报告这些被忽略的属性，不会把它们当作 Ascend tiling 字段。

未知 key 默认报错。只有调用方明确传 `ignore_config_keys=(...)` 时才会丢弃指定 key。

### 5.4 `TilingOptions`

```python
TilingOptions(
    autotune=None,
    prune=None,
    configs=None,
    ignore_config_keys=(),
    max_candidates=8,
    fallback="builtin",
)
```

选择模式如下：

| 配置 | 路径 | 结果来源 |
|---|---|---|
| 均未设置 | `builtin` | 插件 `baseline()` |
| `autotune=False` | `default_config` | 按输入顺序取第一个通过所有检查的候选 |
| `prune=True` | `provisional` | 对全部可行候选按解析 score 取最小值 |
| `autotune=True` | 未实现 | 立即抛出 `NotImplementedError` |

`autotune` 与 `prune` 不能同时设置。`configs=` 也不能在默认 `builtin` 路径下悄悄生效：调用方必须明确选择 `prune=True` 或 `autotune=False`。

`max_candidates` 在候选组合或 config 规范化后截断搜索空间。`fallback` 只处理插件生成候选全部不可行的情况：

- `builtin`：若 baseline 本身通过资源检查，则返回 baseline，并在 decision 中记录 fallback 原因；
- `error`：不回退，直接报错。

调用方显式提供的 `configs` 若全部不可行不会回退到 builtin，因为那会掩盖用户候选表的问题。

### 5.5 优先级

同一个算子的决议顺序是：

```text
显式加载且匹配的 plan selection
             │
             ├── 与用户字段约束冲突：报错
             ▼
候选探索（prune=True / autotune=False）
             │
             ▼
插件 baseline
```

在候选内部，通过 `TilingRequest` 或 `make_*()` 参数传入的值会约束对应维度，并在去重后参与校验。这些值不会被代价模型改写。

builder 级 `tiling_options` 可被单次 `make_*()` 的 `tiling_options=` 整体覆盖；`configs=` 是单次调用的候选表入口。

## 6. 候选生成、硬件过滤和评分

### 6.1 候选组合

`generate_candidates()` 执行两层组合：

```text
for inner_block in spec.generate_inner_blocks(problem, request):
    for geometry in spec.generate_tile_geometries(
        problem, inner_block, request
    ):
        yield TilingSelection(inner_block, geometry)
```

每个 selection 使用 canonical `candidate_key` 去重。key 将 InnerBlock 和 TileGeometry 合并，按字段名排序，形成稳定的 `name=value;...` 字符串。它用于去重、诊断和 score 的最终确定性 tie-break，不是性能指标。

当前内置插件的 InnerBlock 固定，因此通常只会生成一个 InnerBlock，再为它生成少量 Geometry：

- row 类策略根据 `intended_block_dim` 和 AIV 并行上限，按 1、2、4 wave 反推 `TILE_ROWS`，并加入算子定义的固定候选；
- 1D elementwise 枚举少量 `TILE_N`；
- MN matmul 枚举少量 `(TILE_M, TILE_N)`；
- N-only matmul 枚举少量 `TILE_N`。

### 6.2 shape 和 contract 校验

每个候选先经过插件 `resolve()`。这里检查算子语义和 geometry 合法性，例如：

- tensor rank 和矩阵 weight layout 是否符合插件预期；
- matmul block 是否为正的 2 次幂；
- `TILE_M` 是否是 `BLOCK_SIZE_M` 的正整数倍；
- `TILE_N` 是否是 `BLOCK_SIZE_N` 或 `BLOCK_N` 的正整数倍；
- N-only matmul 的 M 是否能放入对应 compiled block；
- `tilecnt` 是否为正数；
- runtime args 是否与 contract ABI 完全一致。

用户传入的参数约束如果校验失败会立即抛错，不会换一个值继续尝试。

### 6.3 硬件画像

`HardwareProfile` 包含：

```text
UB, L1, L0A, L0B, L0C 容量
AIC 数量
AIV 数量
画像名称、来源以及各字段来源
```

画像可以由调用方显式构造、按已知型号固定、从设备查询，或从 plan snapshot 恢复。设备查询值会做基本正数和可信范围校验；缺失字段可由已知型号表补齐。

候选探索要求至少有一种 engine 的画像完整；注册具体算子时再检查该算子所用 engine：

- AIV 插件必须给出 `ub_bytes` 和 `aiv_count`；
- AIC 插件必须给出 `l1_bytes`、`l0a_bytes`、`l0b_bytes`、`l0c_bytes` 和 `aic_count`。

### 6.4 资源模型

资源是否合法只由 `InnerBlock` 决定：

```text
spec.estimate_resources(problem, selection.inner_block)
    → ResourceEstimate
    → fits_hardware(profile, estimate)
```

共享同一 InnerBlock 的 Geometry 候选复用一次资源检查。Geometry 表示外层工作范围，不应被当成全部常驻在片上缓存中。

当前模型的主要口径：

- 1D/row elementwise：按 compiled block 内输入输出元素大小、block 面积和 UB buffer depth 估算；
- add + RMS norm：显式计入 BF16 输入转 FP32、FP32 中间值、offset/mask、列状态、逐行 reduction 和 rstd 状态，并区分按 cell、按列、按行的存储；
- matmul：按 `BLOCK_SIZE_M/N/K` 估算 L0A、L0B、FP32 L0C，以及 L1 中 A/B block 的 buffer depth。

`ResourceEstimate.engine` 同时决定容量检查和并行度字段：AIV 使用 `aiv_parallelism_limit`，AIC 使用 `aic_parallelism_limit`。

### 6.5 当前解析 score

通过硬约束的候选按以下 tuple 升序排列：

```python
active = min(intended_block_dim, engine_parallelism_limit)
waves = ceil(tilecnt / active)
utilization = tilecnt / (waves * active)
utilization_bucket = floor(utilization * 16)

score = (
    -utilization_bucket,
    -tile_volume,
    padding,
    candidate_key,
)
```

含义依次为：

1. 优先选择 wave 内核利用率更高的候选。利用率量化为 16 个 bucket，避免微小比例差异支配后续指标。
2. 在同一利用率 bucket 中，优先单 tile 工作量更大的候选。
3. 再优先 padding 更少的候选。
4. 完全相同时按 canonical key 保证跨进程和跨运行的确定性。

`tile_volume` 和 `padding` 由各插件通过 `estimate_work()` 提供：row 类按 row window 计算；matmul 按补齐后的 M/N/K MAC 数计算。

当前 score 没有显式的 `tilecnt * dispatch_cost`，也没有设备测量时间。因此它只能用于候选预排序，不能解释为真实性能结论。

## 7. 编译时数据流

### 7.1 从 op 注册到 `OpTask`

`ModelBuilder._register_op()` 得到 `ResolvedTiling` 后，以原子方式提交 tensor 声明、Graph node、task 和 tiling：

```text
ResolvedTiling.inner_block
        │
        ▼
OpTask(inner_block=...)
        │
        ▼
OpSpec.codegen_func(task)
        │
        ▼
compute(..., BLOCK_*=literal)
```

`OpTask` 不携带 TileGeometry。codegen 只读取 `task.inner_block` 并向 compute 注入 constexpr，防止运行时 geometry 被错误烘进 `.o`。

`op_registry` 在注册时检查 compute 的 `tl.constexpr` 参数是否由 codegen 传入。检查基于函数签名注解，不依赖硬编码参数名。

### 7.2 编译快照

`compile()` 之前会完成 plan 的模型签名和未消费条目检查，然后基于 `OpTask` 生成统一 megakernel dispatch 源码并编译。

builder 保存已编译 tiling 快照和 `intended_block_dim`。运行前若影响编译的 tiling 已发生变化，会拒绝使用过期二进制。

## 8. Runtime Args 数据流

### 8.1 payload 生成

```text
spec.resolve(problem, selection)
    → RuntimeTiling.args
    → contract.packed_layout.pack(args)
    → ResolvedTiling.packed_args
```

每个算子的 payload 最多占 64 字节。`ModelBuilder._pack_tiling_data()` 按 `op_id` 顺序：

1. 获取 `resolved.packed_args`；
2. 检查不超过 per-op slot；
3. 右侧补零到固定 slot 大小；
4. 拼接成整个模型的 tiling table。

64 字节是每个 op 的固定 ABI 槽位，不是全模型共享上限。增加 tile 数不会增加 payload 大小；它只改变 `tilecnt` 和 TileGraph 节点数量。一个新 contract 若声明超过 slot 容量的 layout，会在 catalog 校验时失败。

### 8.2 host 到 device

```text
ModelBuilder.run()
    │
    ├── tiling_data = _pack_tiling_data()
    ▼
MegaKernelDriver / driver.cpp
    │
    ├── 校验 len == op_count × 64
    ├── 将整张表复制进 AicCtx
    └── OpCtx[op_id].tiling_offset 指向本 op 的 slot
```

上下文首次建立时会复制完整 table；复用上下文时也会刷新 tiling table，因此相同编译产物可配合新的 runtime Geometry 使用。

### 8.3 device 侧读取

生成的 megakernel 对每个 task 取得：

```text
tileid  = ring.get_tileid()
tilecnt = ring.get_tilecnt()
ios     = ctxData + opctx.args_offset()
```

args 指针按以下规则决定：

```text
ring inline data 非零 → args = inline data
否则                 → args = ctxData + opctx.tiling_offset()
```

之后进入 `op_id` 对应的 codegen branch：

```python
compute(ios, args, tileid, tilecnt, BLOCK_*=compiled_literal)
```

kernel 通过固定索引 `tl.load(args + index)` 读取 contract 中的 runtime fields。因此 `PackedLayout.fields` 的顺序必须与 kernel 读取索引一一对应。

## 9. TileGraph 与 tile 依赖

### 9.1 节点展开

每个 op 根据 `ResolvedTiling.tilecnt` 展开为相同数量的 TileNode。节点携带 op id、tile id 和 tile count，供 runtime dispatch。

### 9.2 footprint 和边

当上游 op 输出的 tensor 被下游 op 读取时，builder 分别调用两端插件的：

```python
tile_footprint(resolved, tile_id, tensor, role=..., index=...)
```

`TileFootprint(start_indices, sizes)` 表示一个 tile 对该 tensor 访问的切片。producer 写切片和 consumer 读切片在 tensor 有效 shape 内相交，就建立一条精确 tile 依赖边。

典型解码方式：

- 1D elementwise：tile id 解码为前导 row 和最后一维 tile；
- row 类：tile id 对应连续 `TILE_ROWS` 行；
- MN matmul：tile id 解码为 `(m_idx, n_idx)`，A、B、输出分别返回各自窗口；
- N-only matmul：输入 activation 通常是 whole tensor，weight 和输出按 N window 切分。

如果一个 tensor 无法按该插件的 shape 解释，插件可返回 `None`；对于无需细分的 tensor 可返回 `TileFootprint.whole(tensor)`。

### 9.3 dependency gap

以下情况可能使 producer/consumer pair 无法建立完整边：

- 插件没有提供可用 footprint；
- tensor shape 与插件预期不匹配；
- tile pair 数超过保护上限。

`tile_dependency_gap()` 会重建 TileGraph 并返回具体缺口。当前 `run()` 默认记录 warning；设置 `BLADE_TILING_DISPATCH_READY=1` 后，缺口会成为错误。

设备侧 wait/release 的 tile 同步包装目前尚未启用。因此 TileGraph 已能表达和导出精确依赖，但不应把它理解为设备端完整同步已经生效。

`save_tilegraph(path)` 写出运行时使用的二进制，并默认在同目录生成 SVG，便于检查 tile 数、分解和依赖边。

## 10. Plan：导出和回放结构化 selection

### 10.1 plan 保存什么

plan 的每个 op 条目保存：

- 稳定定位信息：`op_type`、同类型出现序号；
- 精确 tensor shape/dtype/layout 指纹；
- tiling spec key、policy version 和有序 packed ABI 字段；
- `inner_block`；
- `tile_geometry`；
- 决策 `origin`；

plan 不把 `packed_args` 和 `tilecnt` 当作权威数据保存。它们由当前 shape 和 selection 重新解析，避免 plan 中出现与 selection 不一致的派生副本。

### 10.2 导出

```python
builder.export_tiling_plan("tiling_plan.json")
```

只有可提交来源才能导出，例如用户固定值、显式默认 config 或已有 plan。`builtin` 和 `provisional` 不是对当前硬件确认过的稳定选择，因此导出会失败。

plan 还保存完整模型结构签名、硬件画像快照和 tiling 兼容性元数据。JSON 以确定性格式写出，便于审查和纳入构建输入。

### 10.3 回放

```python
builder = ModelBuilder(tiling_plan="tiling_plan.json")
```

加载和使用分为几类检查：

1. 构造 builder 时解析 schema、硬件画像和兼容性元数据；离线环境可从 snapshot 恢复画像。
2. 每次 `make_*()` 按稳定 locator 查找条目，并校验精确 tensor 签名、tiling spec key、policy version 和有序 packed fields。
3. selection 经当前插件的统一 `resolve()` 重新生成 runtime state。
4. 重新执行当前硬件资源检查。
5. 用户显式约束仍作为断言；与 plan 冲突时直接报错。
6. `compile()` 前比较完整模型结构签名，并拒绝未消费的 plan 条目。

显式 plan 是严格输入，不是可忽略的 cache miss。硬件、模型或条目不匹配时，框架不会静默退回自动候选。

`SelectionSource` 和 `SelectionSourceChain` 是 plan 与未来其他复用来源的统一边界。source 只返回结构化 `SelectionRecord`，后续 resolve、资源复查和用户约束检查仍复用同一条主链。

## 11. 决策可观测性

### 11.1 查询结果

```python
resolved_by_op = builder.tiling_table()
decisions_by_op = builder.tiling_report()
```

`tiling_table()` 返回 `op_id -> ResolvedTiling`，适合检查最终参数和 ABI。

`tiling_report()` 返回 `op_id -> TilingDecision`，其中包括：

- `resolved`；
- `origin`；
- `rationale`；
- 候选数量；
- 每个被拒候选的原因；
- 硬件 fingerprint 和来源；
- fallback 原因；
- 从 config 中发现但没有 Ascend 对应语义的字段。

常见 origin：

| origin | 含义 |
|---|---|
| `builtin` | 未探索候选，使用插件 baseline |
| `pinned` | 调用方固定了完整 geometry，候选唯一 |
| `default_config` | `autotune=False`，采用首个可行 config |
| `provisional` | `prune=True` 的解析模型选择，未经设备实测 |
| `plan` | 来自严格校验后的 plan |

### 11.2 常见错误定位

| 现象 | 优先检查 |
|---|---|
| contract 报 unknown field | 字段是否属于目标 op，是否放在正确角色，是否需要局部 alias |
| fixed InnerBlock 不可用 | 用户给出的 compiled block 是否等于插件当前支持值 |
| runtime args missing/unexpected | `resolve()` 返回字段是否与 `PackedLayout.fields` 完全一致 |
| packed payload 长度错误 | contract 的有序 `PackedLayout.fields` 是否与 kernel 读取一致 |
| 所有候选被过滤 | `rejected_reasons`、资源估算和硬件画像容量 |
| tile decomposition 不符 | `tilecnt` 公式、tile-id 解码、`tile_footprint()` |
| plan 无法回放 | locator、shape/layout、硬件 fingerprint、policy identity、未消费条目 |
| run 拒绝旧二进制 | compile 后是否改变了 spec identity 或 InnerBlock，运行时 `block_dim` 是否等于编译记录值 |

## 12. 算子开发指南

### 12.1 先决定是否需要新的 tiling 行为

如果新算子的参数角色、runtime ABI、tile-id 解码、候选生成、资源模型和 footprint 与已有插件完全一致，应直接复用已有 `tiling_spec_key`。

此时最小改动通常只有：

```text
kernels/<op>.py              实现 compute
models_blade/tasks/<op>.py   实现 codegen 并注册 OpSpec
test/ops/test_<op>.py        覆盖 resolve、codegen、TileGraph 或运行结果
```

如果任一项不同，应新增 tiling 插件：

```text
models_blade/tiling/ops/<op>.py
```

不要为了复用名称相似的参数而挂到不匹配的 contract 上。尤其是 tile-id 遍历顺序、weight layout 或 N-only/MN 分解不同，都应使用不同的 spec key，并在语义变化时提升 `policy_version`。

### 12.2 实现 kernel

设备 compute 的推荐签名形态：

```python
@triton.jit
def my_compute(
    ios,
    args,
    tileid,
    tilecnt,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    M = tl.load(args + 0)
    N = tl.load(args + 1)
    TILE_ROWS = tl.load(args + 2)
    ...
```

约束如下：

- runtime shape 和 TileGeometry 从 `args` 读取；
- InnerBlock 以 `tl.constexpr` 参数接收；
- `args + index` 必须和 contract 的 layout 顺序一致；
- `tileid` 解码必须和 `resolve().tilecnt`、`tile_footprint()` 一致；
- 外层 tile 内可以用 InnerBlock 做循环，但不能默认二者相等；
- 尾块必须用 shape 和 tile 边界共同 mask。

### 12.3 实现 task/codegen 并注册算子

```python
def codegen_my_op(task):
    return f"""
my_compute(
    ios, args, tileid, tilecnt,
    BLOCK_M={task.inner_block['BLOCK_M']},
    BLOCK_N={task.inner_block['BLOCK_N']},
)
"""


registry.register_op(
    op_type="my_op",
    compute=my_compute,
    codegen_func=codegen_my_op,
    device_core="aiv",
    tiling_spec_key="my_op.rows",
    wire_op_name="MyOp",
    io_policy=OpIOPolicy(external=True),
)
```

`OpSpec` 的职责：

| 字段 | 用途 |
|---|---|
| `compute` | 生成 megakernel branch 时引用的 Triton compute |
| `codegen_func` | 从 `OpTask` 生成调用源码 |
| `device_core` | 指定算子运行的核类型（`aic`、`aiv` 或 `mix`） |
| `tiling_spec_key` | 绑定 tiling catalog 中的插件 |
| `wire_op_name` | OpGraph 使用的名称；省略则使用 `op_type` |
| `io_policy` | tensor 是否 external，以及哪些输入是 weight |
| `opgraph_omit_attrs/deps` | wire metadata 输出策略 |

`OpIOPolicy` 应在注册处声明，避免每个 `make_*()` 重复传 external/weight 规则。

task 模块由目录扫描自动导入，不需要修改 `tasks/__init__.py` 的手工列表。

### 12.4 定义 contract

```python
MY_CONTRACT = TilingContract(
    packed_layout=PackedLayout(
        ("M", "N", "TILE_ROWS"),
    ),
    inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
    config_aliases={"BLOCK_ROWS": "TILE_ROWS"},
)
```

定义时需要逐项回答：

1. 哪些值会改变生成源码或片上常驻块？它们属于 InnerBlock。
2. 哪些值只改变一个 runtime tile 的外层覆盖范围？它们属于 TileGeometry。
3. kernel 需要按什么顺序读取 shape、geometry 和解码辅助值？它们属于 `PackedLayout`。
4. 哪些外部拼写确实表示同一个 canonical 字段？只把这些写入局部 aliases。
5. tile-id 或 footprint 语义变化时，是否同步提升了插件 `policy_version`？

不要把 `tilecnt`、`NUM_TILES_N` 或 shape 字段加入 `tile_geometry_fields`。它们是 resolve 的输出，不是独立选择变量。

### 12.5 实现 `OpTilingSpec`

每个插件对象必须是 frozen dataclass，并提供以下属性：

```python
key: str
policy_version: str
contract: TilingContract
engine: Literal["aic", "aiv"]
buffer_depths: Mapping[str, int]
default_configs: tuple
```

其中：

- `key` 是 `OpSpec.tiling_spec_key` 使用的唯一 catalog key；
- `policy_version` 是 plan 判断策略语义兼容性的标记；
- `engine` 决定容量过滤和并行度口径；
- `buffer_depths` 供插件资源模型使用；
- `default_configs` 只在 `autotune=False` 且调用方未给 configs 时使用。

必须实现的方法如下。

#### `baseline(problem, request) -> TilingSelection`

返回默认完整 selection，并应用用户部分约束。固定 InnerBlock 插件必须验证用户提供的 InnerBlock 与可编译值相同。

#### `generate_inner_blocks(problem, request)`

返回有序的 InnerBlock 候选。当前可使用 `FixedInnerBlockSpec` 复用固定 block 的校验和生成逻辑。未来增加多个 compiled block 时，也只需要扩展插件，不需要修改 selector。

#### `generate_tile_geometries(problem, inner_block, request)`

返回与该 InnerBlock 兼容的少量有序 Geometry。必须应用用户固定 geometry、去重，并保持确定性顺序。

#### `resolve(problem, selection) -> RuntimeTiling`

这是最关键的单一派生入口。它负责：

- 解释 tensor shape 和 layout；
- 校验 InnerBlock 与 Geometry 的关系；
- 构造完整且仅包含 layout 字段的 runtime args；
- 计算正数 `tilecnt`。

它必须是确定性的，不能根据隐藏全局状态改变结果。

#### `estimate_resources(problem, inner_block) -> ResourceEstimate`

只按 InnerBlock 估算常驻资源。AIV 插件至少提供 UB，AIC 插件至少提供 L1/L0A/L0B/L0C。不要将整个外层 Geometry 乘进片上常驻资源，除非 kernel 确实同时常驻该范围。

#### `estimate_work(problem, selection, runtime) -> WorkEstimate`

返回：

- `logical_work`：shape 的逻辑工作量；
- `executed_work`：考虑 padding 后的执行量；
- `tile_volume`：单 tile 的工作量代理；
- `padding`：额外执行量。

selector 只消费这些事实，不应在中心代码加入算子 shape 分支。

#### `tile_footprint(...) -> Optional[TileFootprint]`

对每个 input/output 和 tile id 返回访问窗口。实现必须与 kernel 的 tile-id 解码相同。无法安全描述时返回 `None`，不能编造一个可能丢依赖的窗口。

### 12.6 复用公共实现

`FixedInnerBlockSpec` 复用：

- fixed block baseline；
- 用户 InnerBlock 断言；
- InnerBlock 候选；
- Geometry pin 合并与去重。

`RowTilingSpec` 在此基础上继续复用：

- 二维 row shape 解释；
- 默认均分行；
- 1/2/4 wave Geometry 候选；
- `TILE_ROWS` resolve 和 tilecnt；
- row work estimate；
- row footprint。

只有真正满足这些语义的算子才应继承。若一个算子的 footprint、shape 或 tile-id 解码不同，宁可实现独立 spec，也不要为了少写函数而扭曲 contract。

### 12.7 导出插件

在插件模块底部导出 immutable tuple：

```python
MY_OP = MyOpSpec(...)
TILING_SPECS = (MY_OP,)
```

catalog 会验证：

- spec 是 frozen dataclass 实例；
- key 全局唯一；
- contract、engine、buffer depth 和默认 configs 类型正确；
- ABI payload 不超过 per-op slot；
- 所有必选方法均可调用。

无需修改 `catalog.py` 或 `tiling/ops/__init__.py`。

### 12.8 何时需要增加 `make_*()` 包装

`builder.make_op(op_type, inputs, outputs, ...)` 已能通过统一路径注册 catalog-backed op。若算子需要：

- 更友好的 shape 断言；
- 特定输出顺序；
- wire 名称选择；
- 语义属性；
- 对外稳定的算子接口；

可以增加薄的 `make_<op>()` 包装。包装只负责整理输入、输出、attrs 和公开 tiling 字段，最终仍调用 `_register_op()`。不要在 wrapper 中复制候选、资源或 resolve 逻辑。

## 13. 测试要求

新增或修改 tiling 行为至少覆盖以下层面。

### 13.1 纯 Python 结构测试

- request mapping 的不可变性；
- InnerBlock/TileGeometry 角色校验；
- config alias、unknown key 和重复 key；
- 候选生成顺序、去重和 `max_candidates`；
- fixed InnerBlock 断言；
- `resolve()` 的 runtime args、tilecnt 和 packed bytes；
- 资源模型随 InnerBlock 变化，不随 Geometry 错误膨胀；
- score 和 `candidate_key` 的确定性。

### 13.2 builder 集成测试

- `make_op()` 和 `make_*()` 得到相同结构化结果；
- `OpTask.inner_block` 只包含 compiled fields；
- codegen 注入全部 `tl.constexpr`；
- `_pack_tiling_data()` 为每个 op 生成独立固定 slot；
- `tiling_report()` 的 origin、候选数和拒绝原因正确；
- plan 导出、回放、冲突和模型签名校验。

### 13.3 TileGraph 测试

- 节点数等于所有 op 的 `tilecnt` 之和；
- tile id 到 footprint 的映射与 kernel 一致；
- producer/consumer 切片相交产生期望边；
- 大 tile 数触发依赖保护时能通过 `tile_dependency_gap()` 观察；
- 二进制和 SVG dump 可生成。

### 13.4 设备测试

有可用环境时再验证：

- runtime args 从 host 复制到正确的 per-op slot；
- kernel 对 args 的索引读取正确；
- 修改 TileGeometry 后可复用相同 InnerBlock 的编译产物；
- 尾块 mask、数值结果和多 op dispatch 正确。

纯结构测试不应依赖设备；设备不可用时也应能完成 contract、selection、资源、plan、codegen 字符串和 TileGraph 的验证。

## 14. 当前能力边界

使用框架时应把以下限制纳入设计：

1. `autotune=True` 的设备实测选择尚未实现；`prune=True` 只提供解析排序。
2. 当前内置插件固定 InnerBlock，候选探索主要发生在 TileGeometry；接口已经允许插件返回多个 InnerBlock。
3. 解析 score 未显式建模每 tile dispatch 固定开销。
4. TileGraph 能生成依赖，但设备 compute 外层的 wait/release 同步包装尚未启用。
5. 依赖边存在 pair 数保护上限；超限或 footprint 缺失会产生可查询的 dependency gap。
6. 当前没有绕过结构化 resolve 的 raw packed args 调试入口。
7. plan 是严格、可审查的 selection 输入，不是跨 shape 或跨硬件的通用性能缓存。

这些边界不会改变算子插件的核心职责：声明 contract，生成完整 selection，通过唯一的 `resolve()` 派生 runtime state，按 InnerBlock 建模资源，并用 footprint 描述 tile 的真实 tensor 访问范围。
