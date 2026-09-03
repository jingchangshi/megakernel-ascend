# 分布式架构设计

## 术语缩写表

**编译与 IR**

| 缩写 | 英文全称 | 中文说明 |
| --- | --- | --- |
| IR | Intermediate Representation | 中间表示 |
| AST | Abstract Syntax Tree | 抽象语法树 |
| MLIR | Multi-Level Intermediate Representation | 多级中间表示，LLVM 生态下可扩展的编译器基础设施，Distributed Dialect / HIVM Dialect 均构建于其上 |
| TTIR | Triton IR | Triton 方言层面的中间表示，也是编译流程中一个 stage 的名字 |
| LLVM | （项目专名，不再对应缩写展开） | GPU 路径的下沉目标 IR / 后端基础设施 |
| HIVM | Ascend 后端核心 IR 方言名 |  `AscendNPU-IR`/`bishengir` 代码中作为专有名词使用，暂未见官方缩写全称展开 |
| DPS | Destination-Passing Style | 目标传递风格：通过预先分配的 init/输出值来传递计算结果的 IR 设计模式 |
| CSE | Common Subexpression Elimination | 公共子表达式消除 |
| LICM | Loop-Invariant Code Motion | 循环不变代码外提 |
| `TT_*`（如 `TT_Type`/`TT_Ptr`/`TT_IntLike`） | Triton Type | TableGen 中 Triton 方言类型约束的前缀 |

**硬件与执行单元**

| 缩写 | 英文全称 | 中文说明 |
| --- | --- | --- |
| NPU | Neural Processing Unit | 神经网络处理器，本文指华为昇腾 AI 处理器 |
| GPU | Graphics Processing Unit | 图形处理器 |
| GM | Global Memory | 全局内存，Device 侧全局可寻址内存 |
| UB | Unified Buffer | 统一缓冲区，AICore 片上临时缓冲区 |
| AIC | AI Cube Core | 矩阵单元，负责矩阵运算 |
| AIV | AI Vector Core | 向量单元，负责向量计算与低时延通信 |
| PE | Processing Element | 处理单元，对应一个 rank / 进程 / 设备参与方 |

**通信引擎与协议**

| 缩写 | 英文全称 | 中文说明 |
| --- | --- | --- |
| SHMEM | Symmetric Hierarchical Memory / Shared Memory | 对称内存通信库，本文指 `shmem`/`aclshmem` 对称堆通信库 |
| ACLSHMEM | ACL（AscendCL）+ SHMEM | 本文对称堆通信接口/符号的前缀命名 |
| MTE | Memory Transfer Engine | 内存传输引擎，昇腾 AICore 侧数据搬运引擎 |
| SDMA | System Direct Memory Access | 系统直接内存访问 |
| UDMA | UB Direct Memory Access | 统一直接内存访问 |
| RDMA | Remote Direct Memory Access | 远程直接内存访问 |
| RoCE / ROCE | RDMA over Converged Ethernet | 基于融合以太网的 RDMA |
| TLS | Transport Layer Security | 传输层安全协议 |
| QP | Queue Pair | 队列对 |
| SQ | Send Queue | 发送队列 |
| SQE | Send Queue Element | 发送队列元素 |
| WQE | Work Queue Element | 工作队列元素 |
| SGE | Scatter/Gather Element | 分散/聚合元素 |

**其他**

| 缩写 | 英文全称 | 中文说明 |
| --- | --- | --- |
| SIMD | Single Instruction Multiple Data | 单指令多数据 |
| SDK | Software Development Kit | 软件开发工具包 |

---

本章节介绍 Triton-distributed-ascend 在 Ascend 平台上的整体架构：从 Python 分布式原语到 NPU 硬件执行，中间经历了哪些 IR 层次、由哪些组件负责、以及对称内存运行时如何支撑跨卡通信。

---

## 一、整体架构

### 1.1 分层设计

![整体架构图](../images/architecture.png)

**核心设计理念**：Distributed Dialect 是**平台无关的中间表示**。各平台通过不同的 Conversion Pass 将其映射到各自的通信库，业务侧的 `dl.*` 代码不需要因平台而改写。

Ascend 平台的落点是 `hivm.custom` 操作——Distributed Dialect 的每个操作被转换为一条带符号名的 custom op，符号在设备端模板库中静态存在，由后端在链接期解析。编译期结束后不需要任何运行时的 module patch，这与 A/B 路径有本质区别（通信原语的运行时细节见 [通信原语的运行时实现](api/triton_dist_semantics.rst)）。

### 1.2 与 GPU 路径的架构差异

| | GPU | Ascend |
| --- | --- | --- |
| 通信库符号如何绑定 | 编译出二进制后，host 侧把 SHMEM 上下文指针 **patch 进 device module** | 编译期生成 `hivm.custom` 符号，**链接期静态解析** |
| device 端如何找到通信状态 | 通过被 patch 进去的全局变量 | 位于**架构固定的 GM 地址**，无需传参 |
| 运行时初始化开销 | 每次加载 module 都要 patch | 无 |

这个差异决定了 Ascend 上 `dl.rank()` 这类操作可以做成无额外参数的纯函数——设备状态的地址是编译期已知的常量。

---

## 二、Distributed Dialect

### 2.1 Dialect 定义

Distributed Dialect 详见 [DistributedOps.md](DistributedOps.md)。

### 2.2 内存副作用模型

副作用不在 TableGen 中声明，而是在 C++ 侧实现 `MemoryEffectsOpInterface`：

| Op | 副作用 |
| --- | --- |
| `WaitOp` | 只有 `Read` |
| `ConsumeTokenOp` | **空**——纯粹的 IR 依赖锚点 |
| `SymmAtOp` | 只有 `Read` |
| `NotifyOp` | `Read` **+** `Write` |
| `ExternCallOp` | `pure=true` 时无副作用，否则 `Write` + `Read` |

---

## 三、ConvertTritonDistributedToHIVM Pass

### 3.1 Pass 概览

- Pass 名：`convert-triton-distributed-to-hivm`
- 作用域：`ModuleOp`
- 依赖方言：`hivm::HIVMDialect`、`triton::distributed::DistributedDialect`

### 3.2 驱动逻辑

Pass 的 `runOnOperation()` 做两件事：

1. **扫描是否存在 `triton::DotOp` / `DotScaledOp`**，得到 `existDot` 标志。**没有 `tl.dot` 就说明这是纯 AIV kernel**，后续 core type 推导要用到这个信息。
2. 注册七个distributed op的重写模式。

### 3.3 aclshmem接口OP生成

转换模板类为每个操作生成一个符号名：

| 源 op | 对应aclshmem接口名 |
| --- | --- |
| `SymmAtOp` | `aclshmem_ptr_<typename>`，如 `aclshmem_ptr_float` |
| `GetRankOp` | `aclshmem_my_pe` |
| `GetNumRanksOp` | `aclshmem_n_pes` |
| `NotifyOp`（i32 信号） | `aclshmemx_signal_op` |
| `NotifyOp`（ui64 / i64 信号） | `aclshmem_uint64_p` / `aclshmem_int64_p` |
| `ConsumeTokenOp` | `aclshmem_consume_token_<typename>`，如 `aclshmem_consume_token_float_ptr_1d` |
| `WaitOp` | `aclshmem_wait_<typename>`，如 `aclshmem_wait_int32` |
| `ExternCallOp` | 沿用 op 自带的 `symbol` 属性 |


### 3.4 属性设置

**TCoreType**（决定这条操作在哪类核上执行）：

推导顺序是：先查前缀映射表，未命中则按 `existDot` 决定。

| 符号前缀 | Core Type |
| --- | --- |
| `aclshmem_barrier_all` | CUBE_AND_VECTOR |
| `aclshmemx_barrier_all_vec` | VECTOR |
| `aclshmem_putmem` / `getmem` / `putmem_nbi` / `getmem_nbi` / `putmem_signal` / `putmem_signal_nbi` | VECTOR |
| `remote_ptr` / `wait` / `consume_token` / `my_pe` / `n_pes` / `team_translate_pe` | `existDot ? CUBE_AND_VECTOR : VECTOR` |

`aclshmem_barrier_all` 被标为 CUBE_AND_VECTOR 这一点很重要：它意味着 barrier 在 kernel 被拆分为 cube func 与 vector func 之后**同时存在于两个 func 中**，这正是计算-通信重叠得以成立的机制。

**其余属性**：

| 属性 | 取值 | 说明 |
| --- | --- | --- |
| `PIPE` | `PIPE_S` | 见下方说明 |
| `VFMode` | `SIMD` | 无条件设置 |
| `hivm.is_distributed` | UnitAttr | 下游标记，供内存作用域推导、块指针分析、mix kernel 拆分等多个后续阶段识别分布式操作 |
| `symbol` | StrAttr | 裸符号名 |
| `no_side_effect` | UnitAttr（条件） | 仅当源 op 的内存副作用为空时设置 |
| `gm_addr_args_indices` | DenseI32Array | 收集「既是指针类型、又是 `tt.func` 入口块参数」的操作数下标。张量指针与 `tt.addptr` 的结果都不计入 |


### 3.5 结果构造与替换

对每个 `RankedTensorType` 结果，先创建 `tensor::EmptyOp` 作为 DPS（destination-passing style）的 init 值，再构造 `hivm::CustomOp`。最后：无结果则 `eraseOp`，有结果则 `replaceOp`。

---

## 四、编译链路

### 4.1 完整链路与各阶段入口

```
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

### 4.2 符号如何变成真实代码（AscendNPU-IR）

这是理解整个架构的最后一环：Pass 只生成了一个字符串符号名，它是怎么变成可执行代码的？

**第一步：符号名 mangle**

加入mlir_ciface前缀，即 `symbol = "aclshmem_my_pe"` → 链接名 `_mlir_ciface_aclshmem_my_pe`。

**第二步：模板库中的静态实现**

Pass 生成的每一个符号，在设备端模板库中都有对应的 `_mlir_ciface_` 实现。几个代表性的例子：

- `_mlir_ciface_aclshmem_my_pe` / `_mlir_ciface_aclshmem_n_pes` —— 直接读设备状态
- `ACLSHMEM_PTR_WRAPPER` 宏 —— 展开出 12 种类型的 `aclshmem_ptr_<T>`，把 `aclshmem_ptr()` 的结果包回 memref 结构
- `ACLSHMEM_P_WRAPPER` 宏 —— 展开出 `aclshmem_int64_p` / `uint64_p` 等
- `ACLSHMEM_WAIT_WRAPPER` 宏 —— 展开出 `aclshmem_wait_int32/64` 等

`CONSUME_TOKEN_*_WRAPPER` 的实现体则**就是把输入原样返回**，是给编译器制造数据依赖的屏障，无任何运行时开销。

**第三步：编译为 bitcode 并链接**

模板库源码会被编译为四个变体（`aic` / `aiv` / `mix_aiv` / `mix_aic`）的 bitcode，在最终生成 kernel 二进制时链入。

**这就是"为什么 Pass 只需要生成一个字符串符号名"的完整答案：符号在模板库里静态存在，由后端在链接期解析。**

---

## 五、跨平台分发机制

### 5.1 分发结构

```
dl.wait / dl.notify / dl.symm_at / dl.rank / dl.num_ranks / dl.consume_token
   → 静态，无 proxy → _builder.create_* → distributed 方言 → (Ascend) HIVM Pass
   ※ 唯一的后端条件分支：dl.notify 的 dtype 校验

libshmem_device.<f>  → ModuleProxy 动态分发
   → (Ascend) libaclshmem_device.<f> → extern_call → ExternCallOp → aclshmem_* 符号
```

**核心的 `dl.*` 原语走静态路径**——它们直接创建 MLIR 操作，平台差异完全由 Conversion Pass 承担，Python 层没有分支。这是跨平台可移植性的基础。

**`libshmem_device.*` 走动态路径**——因为不同平台的 SHMEM 库函数集不完全相同，需要运行时按平台选择模块。

### 5.2 ModuleProxy

分发的唯一原语是 `ModuleProxy`，逻辑很简单：

1. 构造时对 `[(predicate, module), ...]` 逐一求值，断言**恰好有一个** predicate 为真；
2. `__getattr__` 把属性访问透传到选中的模块；
3. `dispatch` 装饰器让被装饰函数在**调用时**才按 `func.__name__` 去 active module 查找同名函数。

### 5.3 后端信息获取

后端判定全部基于 `shutil.which(<厂商 smi 工具>)` ：

| 函数 | 判据 |
| --- | --- |
| `is_ascend()` | `shutil.which("npu-smi")` |
| `is_cuda()` | `shutil.which("nvidia-smi")` |
| `is_hip()` | `shutil.which("rocm-smi")` |
| `is_maca()` | `shutil.which("mx-smi")` |

### 5.4 Ascend 分支清单

| 位置 | Ascend 分支做了什么 |
| --- | --- |
| `libshmem_device.py` | 把 `ascend.libaclshmem_device` 加入 proxy 列表 |
| `language_extra.py` | 把 `ascend.language_extra` 加入 proxy 列表（当前为空模块） |
| `distributed_ops.py` | `dl.notify` dtype 校验：Ascend 允许 int32（set + add），int64/uint64 **仅 set**；其他平台只允许 int64/uint64 |
| `utils.py` | 导入期 Ascend 分支为空，不导入任何厂商 SDK |
| 编译器 | 在 `ttadapter` 阶段插入 HIVM Pass |
| pybind 层 | 构建 Ascend 版本时挂载 `ascend_passes` 子模块 |
