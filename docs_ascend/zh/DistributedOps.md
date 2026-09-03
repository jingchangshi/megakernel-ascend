# Distributed Dialect 操作

## distributed.consume_token (triton::distributed::ConsumeTokenOp)

消费一个 token，并在 wait 操作与输入之间建立数据依赖。


语法：

```
operation ::= `distributed.consume_token` $input `,` $token `,`
              attr-dict `:` type($input) `,` type($token) `->` type($result)
```

该操作创建一个 consume 节点，用于表示以下两类节点之间的数据依赖：产生 token 的 wait 节点，以及使用输入数据的另一个节点（例如 load）。

示例：

```mlir
distributed.consume_token() {input, token}
```

特征：`Elementwise`

接口：`InferTypeOpInterface`、`MemoryEffectOpInterface`

### 操作数（distributed.consume_token）：

| 操作数 | 描述 |
| :-----: | ----------- |
| `input` | Triton IR 类型系统中的浮点值或浮点值排序张量、整数值或整数值排序张量、指针或指针值排序张量、指针，或 Tensor 描述符类型（`::mlir::triton::TensorDescType`） |
| `token` | 整数值或整数值排序张量 |

### 结果（distributed.consume_token）：

| 结果 | 描述 |
| :----: | ----------- |
| `result` | Triton IR 类型系统中的浮点值或浮点值排序张量、整数值或整数值排序张量、指针或指针值排序张量、指针，或 Tensor 描述符类型（`::mlir::triton::TensorDescType`） |

## distributed.extern_call (triton::distributed::ExternCallOp)

语法：

```
operation ::= `distributed.extern_call` operands attr-dict `:` functional-type(operands, $result)
```

调用由 `$libpath/$libname` 中的 `$symbol` 实现的外部函数，参数为 `$args`。
返回 `$libpath/$libname:$symbol($args...)` 的结果。

接口：`ConditionallySpeculatable`、`MemoryEffectOpInterface`

### 属性（distributed.extern_call）：

| 属性 | MLIR 类型 | 描述 |
| :--: | --------- | ---- |
| `libname` | `::mlir::StringAttr` | 字符串属性 |
| `libpath` | `::mlir::StringAttr` | 字符串属性 |
| `symbol` | `::mlir::StringAttr` | 字符串属性 |
| `pure` | `::mlir::BoolAttr` | 布尔属性 |

### 操作数（distributed.extern_call）：

| 操作数 | 描述 |
| :-----: | ----------- |
| `srcs` | 浮点值或浮点值排序张量、整数值或整数值排序张量、指针或指针值排序张量，或指针的可变数量参数 |

### 结果（distributed.extern_call）：

| 结果 | 描述 |
| :----: | ----------- |
| `result` | 浮点值或浮点值排序张量、整数值或整数值排序张量、指针或指针值排序张量，或指针的可变数量结果 |

## distributed.get_num_ranks (triton::distributed::GetNumRanksOp)

获取程序中运行的 PE 数量。


语法：

```
operation ::= `distributed.get_num_ranks` $axis attr-dict `:` type($result)
```


特征：`AlwaysSpeculatableImplTrait`

接口：`ConditionallySpeculatable`、`InferTypeOpInterface`、`NoMemoryEffect (MemoryEffectOpInterface)`

作用：`MemoryEffects::Effect{}`

### 操作数（distributed.get_num_ranks）：

| 操作数 | 描述 |
| :-----: | ----------- |
| `axis` | 32 位无符号整数（signless integer） |

### 结果（distributed.get_num_ranks）：

| 结果 | 描述 |
| :----: | ----------- |
| `result` | 32 位无符号整数（signless integer） |

## distributed.get_rank (triton::distributed::GetRankOp)

调用方 PE 的 rank。


语法：

```
operation ::= `distributed.get_rank` $axis attr-dict `:` type($result)
```


特征：`AlwaysSpeculatableImplTrait`

接口：`ConditionallySpeculatable`、`InferTypeOpInterface`、`NoMemoryEffect (MemoryEffectOpInterface)`

作用：`MemoryEffects::Effect{}`

### 操作数（distributed.get_rank）：

| 操作数 | 描述 |
| :-----: | ----------- |
| `axis` | 32 位无符号整数（signless integer） |

### 结果（distributed.get_rank）：

| 结果 | 描述 |
| :----: | ----------- |
| `result` | 32 位无符号整数（signless integer） |

## distributed.notify (triton::distributed::NotifyOp)

在指定 rank 上，使用 sigOp 操作将 sigAddr 更新为 signalVal。


接口：`MemoryEffectOpInterface`

### 属性（distributed.notify）：

| 属性 | MLIR 类型 | 描述 |
| :--: | --------- | ---- |
| `sigOp` | `::mlir::triton::distributed::SignalOpAttr` | 允许的 32 位无符号整数（signless integer）取值：1、2。枚举值：set（`SET`）、add（`ADD`） |
| `commScope` | `::mlir::triton::distributed::CommScopeAttr` | 允许的 32 位无符号整数（signless integer）取值：1、2、3。枚举值：gpu（`GPU`）、intra_node（`INTRA_NODE`）、inter_node（`INTER_NODE`） |

### 操作数（distributed.notify）：

| 操作数 | 描述 |
| :-----: | ----------- |
| `sigAddr` | 指针 |
| `signalVal` | 64 位无符号整数（signless integer） |
| `rank` | 32 位无符号整数（signless integer） |

## distributed.symm_at (triton::distributed::SymmAtOp)

获取指定 Rank 上的对称地址。


语法：

```
operation ::= `distributed.symm_at` $symmAddr `,` $rank `,` attr-dict `:` qualified(type($symmAddr))
```


接口：`InferTypeOpInterface`、`MemoryEffectOpInterface`

### 操作数（distributed.symm_at）：

| 操作数 | 描述 |
| :-----: | ----------- |
| `symmAddr` | 指针 |
| `rank` | 32 位无符号整数（signless integer） |

### 结果（distributed.symm_at）：

| 结果 | 描述 |
| :----: | ----------- |
| `remoteAddr` | 指针 |

## distributed.wait (triton::distributed::WaitOp)

等待信号就绪（变为 1）并生成一个 token。


语法：

```
operation ::= `distributed.wait` $barrierPtr `,` $numBarriers `,` $waitValue `,`
              `scope` `=` $scope `semantic` `=` $semantic
              attr-dict `:` type($barrierPtr) `,` type($numBarriers) `,` type($waitValue) `->` type($token)
```

该操作创建一个 wait 节点，用于表示自旋锁等待：等待 `barrierPtr` 指向的信号列表就绪（值变为 1）。

示例：

```mlir
token = distributed.wait() {barrierPtr, num_barriers, scope = 1 : i32, semantic = 0 : i32}
```

接口：`MemoryEffectOpInterface`

### 属性（distributed.wait）：

| 属性 | MLIR 类型 | 描述 |
| :--: | --------- | ---- |
| `scope` | `::mlir::triton::MemSyncScopeAttr` | 允许的 32 位无符号整数（signless integer）取值：1、2、3。枚举值：gpu（`GPU`）、cta（`CTA`）、sys（`SYSTEM`） |
| `semantic` | `::mlir::triton::MemSemanticAttr` | 允许的 32 位无符号整数（signless integer）取值：1、2、3、4。枚举值：relaxed（`RELAXED`）、acquire（`ACQUIRE`）、release（`RELEASE`）、acq_rel（`ACQUIRE_RELEASE`） |

### 操作数（distributed.wait）：

| 操作数 | 描述 |
| :-----: | ----------- |
| `barrierPtr` | 指针或指针值排序张量 |
| `numBarriers` | 整数值或整数值排序张量 |
| `waitValue` | 整数值 |

### 结果（distributed.wait）：

| 结果 | 描述 |
| :----: | ----------- |
| `token` | 整数值或整数值排序张量 |
