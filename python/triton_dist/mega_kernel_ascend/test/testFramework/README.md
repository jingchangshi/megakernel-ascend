# Triton-distributed-ascend 测试框架指导手册

> 本手册面向代码提交者和项目维护者，介绍如何通过简单的评论触发自动化测试、如何配置测试范围，以及如何阅读测试结果回执。

---

## 目录

1. [快速入门：3 步触发你的第一次测试](#1-快速入门3-步触发你的第一次测试)
2. [核心概念：它是什么，怎么工作的？](#2-核心概念它是什么怎么工作的)
3. [测试范围配置 (test_cases.conf)](#3-测试范围配置-test_casesconf)
4. [命令与变量配置 (test_commands.conf)](#4-命令与变量配置-test_commandsconf)
5. [测试文件注释头 (高级用法)](#5-测试文件注释头-高级用法)
6. [PR 评论回执含义解析](#6-pr-评论回执含义解析)
7. [常见问题与排查 (FAQ)](#7-常见问题与排查-faq)

---

## 1. 快速入门：3 步触发你的第一次测试

1. **提交代码**：向目标分支（如 `feature/megakernel`）提交一个 PR。
2. **发表评论**：在 PR 的评论区发送一条包含 `Start Run Test Framework` 的评论。
3. **等待回执**：大约 10~15 分钟后，机器人会在同一 PR 下回复测试结果（`Testframework: PASS` 或 `Testframework: FAIL` 及失败详情）。

---

## 2. 核心概念：它是什么，怎么工作的？

本框架由一个定时任务（每 15 分钟轮询一次）驱动，自动执行以下流程：

1. **检索 PR**：调用 gitcode API，找出所有未合入的 PR。
2. **检查评论**：扫描每个 PR 的评论区，寻找包含 `Start Run Test Framework` 的评论。
3. **去重**：每条评论只会触发一次测试。如果想重测，请发**新的评论**。
4. **结果反馈**：根据测试通过/失败情况，将结果汇总成评论发回给该 PR。

---

## 3. 测试范围配置 (test_cases.conf)

这个文件决定了“**测哪些文件**”和“**不测哪些文件**”。采用 INI 风格，使用相对路径。

```ini
# ============================================================
#  测试用例清单 (test_cases.conf)
# ============================================================

[ALL-TEST-CASE]
# 下面列出需要扫描的目录，框架会递归查找其中的 test_*.py 文件
../../../mega_triton_kernel/test/ops/
../ops/

[EXCLUDE-TEST-CASE]
# 下面列出需要屏蔽（跳过）的测试，支持文件或目录前缀匹配
# 例如：屏蔽某个会卡死的测试
../ops/test_super_slow.py
```

### 规则说明
- **递归扫描**：`[ALL-TEST-CASE]` 下的目录会被递归扫描，找出所有以 `test_` 开头的 `.py` 文件。
- **精确屏蔽**：`[EXCLUDE-TEST-CASE]` 支持精确匹配文件，或匹配目录前缀（屏蔽整个目录）。
- **相对路径**：路径基于本文件所在路径计算。如果文件不在该路径下（如兄弟目录 `../../`），框架也能正确处理。

---

## 4. 命令与变量配置 (test_commands.conf)

这个文件定义了“**怎么测**”，包括执行命令、环境变量和运行条件。

```ini
[condition]
condition =
  ASCEND


[internal-var]
  prepare_cmd = bash python/triton_dist/mega_kernel_ascend/test/testFramework/project_build.sh
  test_cmd = bash python/triton_dist/mega_kernel_ascend/test/testFramework/test.sh -p {test}
  python = ~/home/user/.local/python3.11/bin/python3.11
  first_test_args = 1
```

### 字段说明

| 字段名 | 作用 | 示例 |
|---|---|---|
| `prepare_cmd` | **环境准备命令**。在所有测试开始前执行一次，用于编译 megakernel、安装 Triton。 | `bash project_build.sh` |
| `test_cmd` | **默认测试命令**。如果测试文件没有写注释头，就用这个命令跑。必须包含 `{test}` 占位符。 | `bash test.sh -p {test}` |
| `first_test_args` | 传给 `prepare_cmd` 的参数。`1` 表示执行完整构建，`0` 表示跳过构建。 | `1` |
| `python` | Python 解释器路径，供测试头里的 `%python` 变量使用。 | `/usr/bin/python3` |

### 自定义变量
你可以在 `[internal-var]` 下随便添加变量，在测试头里通过 `%变量名` 引用：
```ini
[internal-var]
  my_flag = --fast
```
在测试文件里：
```python
# EXEC: %python %test %my_flag
```

---

## 5. 测试文件注释头

如果某个测试文件需要**特殊的执行命令**或**需要输入参数**，可以在文件的最开头写注释头。

### 支持的指令

| 指令 | 作用 | 示例 |
|---|---|---|
| `# EXEC:` | 自定义执行命令。支持 `%var` 替换和 `{test}` (或 `%test`) 替换为文件路径。 | `# EXEC: %test_cmd -p 950` |
| `# INPUT:` | 给测试脚本的标准输入 (stdin) 提供内容。 | `# INPUT: 128 256` |
| `# CONDITION:` | 条件筛选。不匹配 `[condition]` 则跳过该测试。 | `# CONDITION: ASCEND` |

### 替换规则
- `%变量名`：替换为 `test_commands.conf` 里的值。
- `{test}` 或 `%test`：替换为当前测试文件的绝对路径。

### 示例

**场景 1：给测试传入参数 `-p 950`**
```python
# EXEC: %test_cmd -p 950
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
import torch
...
```
这会被解析为：`bash test.sh -p /path/to/test.py -p 950`。

**场景 2：从 stdin 读取输入**
如果测试脚本里有 `input()`，可以通过 `# INPUT:` 传入：
```python
# INPUT: M N K
import argparse
...
```

**场景 3：无注释头**
默认走 `test_cmd`：`bash test.sh -p /path/to/test.py`。

---

## 6. PR 评论回执含义解析

测试跑完后，机器人会在 PR 评论区发回执。

### 6.1 测试通过

如果所有测试用例都通过（或被跳过，没有失败的），会回复：
```text
Testframework: PASS

**Pass summary:**
```
Passed         : 5
Excluded       : 2
```
```

### 6.2 测试失败

只要有 1 个测试用例失败，就会回复详细的失败信息：
```text
Testframework: FAIL (PR #206, commit `8129da0a3f30`)

**Failure summary:**
```
Passed         : 3
Failed         : 2
Excluded       : 0
```

**Failed tests:**
```
  [FAIL] test_add.py
         Path  : python/triton_dist/mega_kernel_ascend/test/ops/test_add.py
         Reason: AssertionError: Tensor-likes are not equal!
  [FAIL] test_two_matmul.py
         Path  : python/triton_dist/mega_kernel_ascend/test/ops/test_two_matmul.py
         Reason: test_two_matmul.py: error: the following arguments are required: -p/--platform
```
```

### 字段含义
- **Passed**：通过的测试数量。
- **Failed**：失败的测试数量。
- **Excluded**：被 `test_cases.conf` 屏蔽跳过的数量。
- **Path**：测试文件的相对路径（从 `python/` 开始，方便定位）。
- **Reason**：失败原因（通常是 Python Traceback 的最后一行）。

---

## 7. 常见问题与排查 (FAQ)

**Q1: 我发了评论 `Start Run Test Framework`，但一直没反应？**
- 检查评论是否拼写正确（严格区分大小写和空格）。
- 定时任务每 15 分钟轮询一次，请耐心等待。
- 如果同一评论已经触发过测试，不会重复触发。请发**新的评论**重测。
