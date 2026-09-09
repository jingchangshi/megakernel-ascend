# 安装

本页介绍 Triton-distributed-ascend 的硬件与软件前置要求，以及在从源码构建之前如何准备环境。

Triton-distributed-ascend 目前没有发布预编译的 wheel 包，因此安装即意味着从源码构建。请先完成本页内容，然后参阅 [从源码构建](build.md)。

## 硬件要求

Triton-distributed-ascend 面向以下昇腾产品：

- Ascend 950PR/Ascend 950DT
- Atlas A3 训练系列产品/Atlas A3 推理系列产品
- Atlas A2 训练系列产品/Atlas A2 推理系列产品

分布式 kernel 需要主机上至少有两张可见的 NPU，因为所有教程和测试都会为每张设备启动一个进程。单设备机器足以构建本项目，但无法运行通信示例。

## 软件要求

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| CANN | 9.1.0 及以上 | 提供工具包、毕昇编译器以及 `set_env.sh` |
| Python | 3.8 及以上 | 建议使用虚拟环境或 conda 环境 |
| PyTorch | 2.0 及以上 | `requirements.txt` 中固定为 2.7.1 |
| torch_npu | 与所用 PyTorch 及 CANN 版本匹配 | `requirements.txt` 中固定为 2.7.1.post8 |
| CMake | 3.19 及以上 | C++/MLIR 构建所需 |
| GLIBC | 2.28 及以上 | 更低版本的发行版无法加载预编译的 LLVM |
| libstdc++ | 3.4.30 及以上 | 更低版本的发行版无法加载预编译的 LLVM |

```{note}
PyTorch 与 torch_npu 的版本必须匹配。每个 torch_npu 版本都是针对某个特定的 PyTorch 次版本构建的，在其他版本上导入会失败。

`requirements.txt` 中固定的组合（torch 2.7.1 搭配 torch-npu 2.7.1.post8）是本项目测试验证过的组合。
```

## 安装 CANN

毕昇编译器是 CANN 的内置组件，随 CANN 软件包一同发布，不提供独立安装包；编译器接收 AscendNPU IR 作为输入，经编译优化输出昇腾 NPU 可执行二进制，为本项目编译构建提供核心能力支撑。

请前往[CANN 快速安装](https://www.hiascend.com/cann/download)页面，按页面指引完成安装。

> **说明**：必须安装 `toolkit` 开发套件包，请勿仅安装 runtime 运行包。`toolkit` 面向开发编译场景，支持算子与应用的开发编译；runtime 运行包面向推理部署场景，不支持源码编译开发。

安装完成后，source 环境脚本。默认根目录为 `/usr/local/Ascend`：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

该脚本会设置 `ASCEND_HOME_PATH`，后续构建步骤依赖此变量。执行以下命令校验环境变量是否正常赋值：

```bash
echo $ASCEND_HOME_PATH
```

如果该变量为空，说明脚本没有正确执行，AscendNPU-IR 与 shmem 的构建将会失败。每开一个新的 shell 都需要重新 source 该脚本，因此建议将其加入 shell 配置文件。

验证驱动能够识别你的 NPU：

```bash
npu-smi info
```

## 安装 PyTorch 与 torch_npu

请为你的环境安装对应的 PyTorch 版本以及匹配的 torch_npu 插件。兼容性矩阵与安装方式请参阅 [Ascend Extension for PyTorch](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md) 文档。

## 安装 Python 依赖

在仓库根目录执行：

```bash
pip install -r requirements.txt
```

这会安装固定版本的 torch 与 torch-npu 组合、用于 Python 绑定的 `pybind11`，以及 CANN 自身所需的 Python 包（`attrs`、`cython`、`numpy`、`decorator`、`sympy`、`cffi`、`pyyaml`、`pathlib2`、`psutil`、`protobuf`、`scipy`、`requests`、`absl-py`）。

```{note}
`requirements.txt` 从 CPU wheel 索引源拉取 torch。设备支持由 torch_npu 提供，而不是来自
特定设备的 torch 构建版本，因此这是预期行为。
```

## 验证环境

在继续之前，请检查基础软件栈能够正常导入并识别你的硬件：

```bash
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__); print(torch.npu.device_count())"
```

如果设备数为零，说明 torch_npu 无法访问驱动。请重新检查 `npu-smi info`，并确认已在当前 shell 中 source 了 `set_env.sh`。

## 后续步骤

- [从源码构建](build.md)：编译 Triton-distributed-ascend 及其依赖。
- [快速开始](quick-start.md)：运行你的第一个分布式 kernel。
