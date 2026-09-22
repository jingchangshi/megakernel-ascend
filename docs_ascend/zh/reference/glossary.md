# 术语缩略表

本文汇总 Triton-distributed-ascend 文档涉及的专业术语与缩写，按类别列出，便于查阅。

## 编译与 IR

| 缩写 | 英文全称 | 中文说明 |
| --- | --- | --- |
| IR | Intermediate Representation | 中间表示 |
| AST | Abstract Syntax Tree | 抽象语法树 |
| MLIR | Multi-Level Intermediate Representation | 多级中间表示，LLVM 生态下可扩展的编译器基础设施，Distributed Dialect / HIVM Dialect 均构建于其上 |
| TTIR | Triton IR | Triton 方言层面的中间表示，也是编译流程中一个 stage 的名字 |
| LLVM | （项目专名，不再对应缩写展开） | GPU 路径的下沉目标 IR / 后端基础设施 |
| HIVM | Ascend 后端核心 IR 方言名 | `AscendNPU-IR`/`bishengir` 代码中作为专有名词使用，暂未见官方缩写全称展开 |
| DPS | Destination-Passing Style | 目标传递风格：通过预先分配的 init/输出值来传递计算结果的 IR 设计模式 |
| CSE | Common Subexpression Elimination | 公共子表达式消除 |
| LICM | Loop-Invariant Code Motion | 循环不变代码外提 |
| `TT_*`（如 `TT_Type`/`TT_Ptr`/`TT_IntLike`） | Triton Type | TableGen 中 Triton 方言类型约束的前缀 |

## 硬件与执行单元

| 缩写 | 英文全称 | 中文说明 |
| --- | --- | --- |
| NPU | Neural Processing Unit | 神经网络处理器，本文指华为昇腾 AI 处理器 |
| GPU | Graphics Processing Unit | 图形处理器 |
| GM | Global Memory | 全局内存，Device 侧全局可寻址内存 |
| UB | Unified Buffer | 统一缓冲区，AICore 片上临时缓冲区 |
| AIC | AI Cube Core | 矩阵单元，负责矩阵运算 |
| AIV | AI Vector Core | 向量单元，负责向量计算与低时延通信 |
| PE | Processing Element | 处理单元，对应一个 rank / 进程 / 设备参与方 |

## 通信引擎与协议

| 缩写 | 英文全称 | 中文说明 |
| --- | --- | --- |
| SHMEM | Symmetric Hierarchical Memory / Shared Memory | 对称内存通信库，本文指 `shmem`/`aclshmem` 对称堆通信库 |
| ACLSHMEM | ACL（AscendCL）与 SHMEM 的组合 | 本文对称堆通信接口/符号的前缀命名 |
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

## 其他

| 缩写 | 英文全称 | 中文说明 |
| --- | --- | --- |
| SIMD | Single Instruction Multiple Data | 单指令多数据 |
| SDK | Software Development Kit | 软件开发工具包 |
