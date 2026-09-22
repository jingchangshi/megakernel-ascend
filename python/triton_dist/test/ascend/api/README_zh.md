# Ascend API 测试

本目录包含 Triton-distributed-ascend 的 API 测试，覆盖对称内存寻址、数据传输、信号同步、屏障和自动调优等功能。测试由 pytest 运行，用于验证接口行为及结果正确性。

## 运行前提

- 按照[安装](../../../../../docs_ascend/zh/getting-started/installation.md)和[从源码构建](../../../../../docs_ascend/zh/getting-started/build.md)完成环境准备，确保当前 Python 环境中已安装 pytest、PyTorch、torch_npu、Triton、`triton_dist` 和 shmem。
- 当前 shell 已加载 CANN 环境变量，并按构建文档配置 AscendNPU-IR 工具路径。
- 多数多卡测试使用 2 张 NPU，子通信组屏障测试使用 4 张 NPU。运行下方整组测试命令时，至少需要 4 张可见的 NPU。
- UDMA 运行测试还需要支持 UDMA 的 Ascend 950PR&950DT系列产品及对应的软件环境。

## 运行测试

在仓库根目录执行：

```bash
pytest python/triton_dist/test/ascend/api -m dist
```

`-m dist` 只选择标记为 `dist` 的用例，不代表运行本目录中的所有测试。多卡用例由测试框架自动创建工作进程并配置 rank，无需额外使用 `torchrun`。

如果只有 2 张 NPU，可以先运行等待与通知接口测试：

```bash
pytest python/triton_dist/test/ascend/api/test_wait_notify.py -m dist
```

## 查看结果

pytest 会在结束时汇总结果：`passed` 表示用例通过，`failed` 表示断言或执行失败，`error` 表示收集、准备或清理阶段出错，`skipped` 表示跳过，`deselected` 表示未被筛选条件选中。跳过或未选中的用例不代表验证通过。

出现失败时，根据 pytest 输出中的用例名称、异常堆栈以及 rank 信息定位问题。
