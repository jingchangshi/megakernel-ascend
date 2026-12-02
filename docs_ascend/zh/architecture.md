# 分布式架构设计

本章节介绍 Triton-distributed-ascend 在 Ascend 平台上的整体架构：从 Python 分布式原语到 NPU 硬件执行，中间经历了哪些 IR 层次、由哪些组件负责、以及对称内存运行时如何支撑跨卡通信。

文中涉及的专业术语与缩写，请参见 [术语缩略表](reference/glossary.md)。

## 整体架构

### 分层设计

![整体架构图](../images/architecture.png)

**核心设计理念**：Distributed Dialect 是平台无关的中间表示。各平台通过不同的 Conversion Pass 将其映射到各自的通信库，业务侧的 `dl.*` 代码不需要因平台而改写。

Ascend 平台的落点是 `hivm.custom` 操作——Distributed Dialect 的每个操作被转换为一条带符号名的 custom op，符号在设备端模板库中静态存在，由后端在链接期解析。编译期结束后不需要任何运行时的 module patch，这与 A/B 路径有本质区别（通信原语的运行时细节见 [通信原语的运行时实现](api/triton_dist_semantics.rst)）。

### 与 GPU 路径的架构差异

| | GPU | Ascend NPU |
| --- | --- | --- |
| 通信库符号如何绑定 | 编译出二进制后，host 侧把 SHMEM 上下文指针 patch 进 device module | 编译期生成 `hivm.custom` 符号，链接期静态解析 |
| device 端如何找到通信状态 | 通过被 patch 进去的全局变量 | 位于架构固定的 GM 地址，无需传参 |
| 运行时初始化开销 | 每次加载 module 都要 patch | 无 |

这个差异决定了 Ascend 上 `dl.rank()` 这类操作可以做成无额外参数的纯函数——设备状态的地址是编译期已知的常量。

## Distributed Dialect

### Dialect 定义

Distributed Dialect 详见 [DistributedOps.md](DistributedOps.md)。

### 内存副作用模型

副作用不在 TableGen 中声明，而是在 C++ 侧实现 `MemoryEffectsOpInterface`：

| Op | 副作用 |
| --- | --- |
| `WaitOp` | 只有 `Read` |
| `ConsumeTokenOp` | 空——纯粹的 IR 依赖锚点 |
| `SymmAtOp` | 只有 `Read` |
| `NotifyOp` | `Read`、`Write` |
| `ExternCallOp` | `pure=true` 时无副作用，否则 `Write`、`Read` |

## ConvertTritonDistributedToHIVM Pass

### Pass 概览

- Pass 名：`convert-triton-distributed-to-hivm`
- 作用域：`ModuleOp`
- 依赖方言：`hivm::HIVMDialect`、`triton::distributed::DistributedDialect`

### 驱动逻辑

Pass 的 `runOnOperation()` 做两件事：

1. 扫描是否存在 `triton::DotOp` / `DotScaledOp`，得到 `existDot` 标志。没有 `tl.dot` 就说明这是纯 AIV kernel，后续 core type 推导要用到这个信息。
2. 注册七个 distributed op 的重写模式。

### aclshmem 接口 OP 生成

转换模板类为每个操作生成一个符号名：

| 源 op | 对应 aclshmem 接口名 |
| --- | --- |
| `SymmAtOp` | `aclshmem_ptr_<typename>`，如 `aclshmem_ptr_float` |
| `GetRankOp` | `aclshmem_my_pe` |
| `GetNumRanksOp` | `aclshmem_n_pes` |
| `NotifyOp`（i32 信号） | `aclshmemx_signal_op` |
| `NotifyOp`（ui64 / i64 信号） | `aclshmem_uint64_p` / `aclshmem_int64_p` |
| `ConsumeTokenOp` | `aclshmem_consume_token_<typename>`，如 `aclshmem_consume_token_float_ptr_1d` |
| `WaitOp` | `aclshmem_wait_<typename>`，如 `aclshmem_wait_int32` |
| `ExternCallOp` | 沿用 op 自带的 `symbol` 属性 |

### 属性设置

**TCoreType**（决定这条操作在哪类核上执行）：

Triton-distributed 的 Python 前端会给每一个 externalCallOp  打上 `distributed.core_type` 字符串属性，按照该标注推导出下游直接可用的`hivm::TCoreType`属性。

| `distributed.core_type` | `hivm::TCoreType` |
| --- | --- |
| `cube` | CUBE |
| `vector` | VECTOR |
| `cube_and_vector` | CUBE_AND_VECTOR |
| `cube_or_vector` | CUBE_OR_VECTOR |

转换过程保留 `CUBE_OR_VECTOR`，交由下游决定执行核类型，不再通过 `tl.dot` 推导。其他 distributed 方言操作也使用这个灵活的核类型。

对于externalCallOp，无 `distributed.core_type` 属性或者无法识别的取值，都会在pass中直接报错，这保证了当pass更新时，python前端也必须同步更新，否则可能推导出错误的 `TCoreType`。

该标注当前由 `libaclshmem_device` 原语发出。从其他途径产生的 `distributed.extern_call` 也需要显式指定 `distributed.core_type`，否则无法通过pass。

各原语对应的core_type见下表：

| Python 原语 | `distributed.core_type` |
| --- | --- |
| `aclshmem_barrier_all` / `aclshmem_barrier` / `aclshmem_sync` / `aclshmem_sync_all` | `cube_and_vector` |
| `aclshmemx_barrier_all_vec` / `aclshmemx_barrier_vec` / `aclshmemx_sync_vec` / `aclshmemx_sync_vec_all` | `vector` |
| 批量 RMA、UDMA 和原子操作 API | `vector` |
| 标量读取（`g`） | `cube_or_vector` |
| 其他 | `cube_or_vector` |

`aclshmem_barrier_all` 被标为 CUBE_AND_VECTOR 这一点很重要：它意味着 barrier 在 kernel 被拆分为 cube func 与 vector func 之后同时存在于两个 func 中，这正是计算-通信重叠得以成立的机制。

`distributed.core_type` 只是前端标注：op 降为 `hivm.custom` 之后，pass 会把它移除，只留下推导出的 `hivm.tcore_type`。

**其余属性**：

| 属性 | 取值 | 说明 |
| --- | --- | --- |
| `PIPE` | `PIPE_S` | 无条件设置 |
| `VFMode` | `SIMD` | 无条件设置 |
| `hivm.is_distributed` | UnitAttr | 下游标记，供内存作用域推导、块指针分析、mix kernel 拆分等多个后续阶段识别分布式操作 |
| `symbol` | StrAttr | 裸符号名 |
| `no_side_effect` | UnitAttr（条件） | 仅当源 op 的内存副作用为空时设置 |
| `gm_addr_args_indices` | DenseI32Array | 收集「既是指针类型、又是 `tt.func` 入口块参数」的操作数下标。张量指针与 `tt.addptr` 的结果都不计入 |

### 结果构造与替换

对每个 `RankedTensorType` 结果，先创建 `tensor::EmptyOp` 作为 DPS（destination-passing style）的 init 值，再构造 `hivm::CustomOp`。最后：无结果则 `eraseOp`，有结果则 `replaceOp`。

## 编译链路

### 完整链路与各阶段入口

```text
  Python AST → Triton IR（用 DistributedOpBuilder 生成 distributed.* 操作）
  │     builder 绑定：create_distributed_wait / consume_token / get_rank /
  │                   get_num_ranks / symm_at / notify / extern_call
  ↓
【stage "ttir"】
        标准 Triton 优化：inliner / combine / canonicalize / cse / licm / loop_unroll
  ↓
【stage "ttadapter"】
        add_convert_triton_distributed_to_hivm(pm)
        —— 在单卡编译的所有后续 pass 之前执行，
           distributed 操作在进入 TTIR→Linalg 转换前就已变成 hivm.custom
  ↓
【stage "npubin"】
        单卡 NPU 编译与二进制生成
        （TTIR → Linalg IR → AscendNPU IR → 机器码）
  ↓
  Ascend NPU 可执行 kernel
```

### 符号如何变成真实代码（AscendNPU-IR）

这是理解整个架构的最后一环：Pass 只生成了一个字符串符号名，它是怎么变成可执行代码的？

**第一步：符号名 mangle**

加入 `mlir_ciface` 前缀，即 `symbol = "aclshmem_my_pe"` → 链接名 `_mlir_ciface_aclshmem_my_pe`。

**第二步：模板库中的静态实现**

Pass 生成的每一个符号，在设备端模板库中都有对应的 `_mlir_ciface_` 实现。几个代表性的例子：

- `_mlir_ciface_aclshmem_my_pe` / `_mlir_ciface_aclshmem_n_pes` —— 直接读设备状态
- `ACLSHMEM_PTR_WRAPPER` 宏 —— 展开出 12 种类型的 `aclshmem_ptr_<T>`，把 `aclshmem_ptr()` 的结果包回 memref 结构
- `ACLSHMEM_P_WRAPPER` 宏 —— 展开出 `aclshmem_int64_p` / `uint64_p` 等
- `ACLSHMEM_WAIT_WRAPPER` 宏 —— 展开出 `aclshmem_wait_int32/64` 等

`CONSUME_TOKEN_*_WRAPPER` 的实现体则是把输入原样返回，是给编译器制造数据依赖的屏障，无任何运行时开销。

**第三步：编译为 bitcode 并链接**

模板库源码会被编译为四个变体（`aic` / `aiv` / `mix_aiv` / `mix_aic`）的 bitcode，在最终生成 kernel 二进制时链入。

这就是"为什么 Pass 只需要生成一个字符串符号名"的完整答案：符号在模板库里静态存在，由后端在链接期解析。

## 跨平台分发机制

### 分发结构

```text
dl.wait / dl.notify / dl.symm_at / dl.rank / dl.num_ranks / dl.consume_token
   → 静态，无 proxy → _builder.create_* → distributed 方言 → (Ascend) HIVM Pass
   ※ 唯一的后端条件分支：dl.notify 的 dtype 校验

libshmem_device.<f>  → ModuleProxy 动态分发
   → (Ascend) libaclshmem_device.<f> → extern_call → ExternCallOp → aclshmem_* 符号
```

核心的 `dl.*` 原语走静态路径——它们直接创建 MLIR 操作，平台差异完全由 Conversion Pass 承担，Python 层没有分支。这是跨平台可移植性的基础。

`libshmem_device.*` 走动态路径——因为不同平台的 SHMEM 库函数集不完全相同，需要运行时按平台选择模块。

### ModuleProxy

分发的唯一原语是 `ModuleProxy`，逻辑很简单：

1. 构造时对 `[(predicate, module), ...]` 逐一求值，断言恰好有一个 predicate 为真；
2. `__getattr__` 把属性访问透传到选中的模块；
3. `dispatch` 装饰器让被装饰函数在调用时才按 `func.__name__` 去 active module 查找同名函数。

### 后端信息获取

后端判定全部基于 `shutil.which(<厂商 smi 工具>)` ：

| 函数 | 判据 |
| --- | --- |
| `is_ascend()` | `shutil.which("npu-smi")` |
| `is_cuda()` | `shutil.which("nvidia-smi")` |
| `is_hip()` | `shutil.which("rocm-smi")` |
| `is_maca()` | `shutil.which("mx-smi")` |

### Ascend 分支清单

| 位置 | Ascend 分支做了什么 |
| --- | --- |
| `libshmem_device.py` | 把 `ascend.libaclshmem_device` 加入 proxy 列表 |
| `language_extra.py` | 把 `ascend.language_extra` 加入 proxy 列表（当前为空模块） |
| `distributed_ops.py` | `dl.notify` dtype 校验：Ascend 允许 int32（set 和 add），int64/uint64 仅 set；其他平台只允许 int64/uint64 |
| `utils.py` | 导入期 Ascend 分支为空，不导入任何厂商 SDK |
| 编译器 | 在 `ttadapter` 阶段插入 HIVM Pass |
| pybind 层 | 构建 Ascend 版本时挂载 `ascend_passes` 子模块 |
